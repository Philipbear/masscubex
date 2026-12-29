"""Bounded file scheduling and a streaming JSON-lines job report."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import sys

from . import __version__
from .config import Config, TUNABLE_FIELDS
from .formats import file_format
from .reporting import BatchReport, InputFailure, error_result, retry_sources


DEFAULT_WORKER_RECYCLE_FILES = 8


def _supported(path):
    try:
        file_format(path, sniff=False)
        return True
    except ValueError:
        return False


def _walk_files(directory):
    # os.walk materializes every filename in a directory. Keep scandir iterators
    # instead so even a single directory containing millions of files is lazy.
    stack = []
    try:
        try:
            stack.append((directory, os.scandir(directory)))
        except OSError as error:
            yield InputFailure(
                error_result(directory, error, stage="discovery", input_kind="directory")
            )
            return
        while stack:
            try:
                entry = next(stack[-1][1])
            except StopIteration:
                stack.pop()[1].close()
                continue
            except OSError as error:
                failed, iterator = stack.pop()
                iterator.close()
                yield InputFailure(
                    error_result(failed, error, stage="discovery", input_kind="directory")
                )
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    try:
                        stack.append((entry.path, os.scandir(entry.path)))
                    except OSError as error:
                        yield InputFailure(
                            error_result(
                                entry.path, error, stage="discovery", input_kind="directory"
                            )
                        )
                elif entry.is_file() and _supported(entry.name):
                    yield Path(entry.path)
            except OSError as error:
                yield InputFailure(error_result(entry.path, error, stage="discovery"))
    finally:
        for _, iterator in stack:
            iterator.close()


def iter_inputs(paths, manifest=None, retry_errors=None):
    """Lazy directory/manifest traversal: never collect a million input paths."""
    for raw in paths:
        path = Path(raw)
        try:
            if path.is_dir():
                yield from _walk_files(path)
            else:
                yield path
        except OSError as error:
            yield InputFailure(error_result(path, error, stage="discovery"))
    if manifest:
        manifest = Path(manifest).absolute()
        try:
            with manifest.open(encoding="utf-8") as stream:
                for line in stream:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        path = Path(line)
                        yield path if path.is_absolute() else manifest.parent / path
        except (OSError, UnicodeError) as error:
            yield InputFailure(
                error_result(manifest, error, stage="discovery", input_kind="manifest")
            )
    if retry_errors:
        for source, kind in retry_sources(retry_errors):
            if kind == "manifest":
                yield from iter_inputs([], manifest=source)
            else:
                yield from iter_inputs([source])


def output_for(source, output_dir, output_format="parquet"):
    """128-bit path IDs avoid collisions; a prefix shards large output folders."""
    path = Path(source).resolve()
    digest = hashlib.sha256(os.fsencode(path)).hexdigest()[:32]
    # Keep long input basenames from exceeding filesystem filename limits.
    name = path.name.encode("utf-8")[:100].decode("utf-8", errors="ignore")
    if output_format not in {"parquet", "tsv"}:
        raise ValueError("Output format must be parquet or tsv")
    return Path(output_dir) / digest[:2] / f"{name}.{digest}.features.{output_format}"


def _job(source, output_dir, config, resume, overwrite, output_format="parquet"):
    from .pipeline import process_file

    try:
        return asdict(
            process_file(
                source,
                output_for(source, output_dir, output_format),
                config=config,
                resume=resume,
                overwrite=overwrite,
            )
        )
    except Exception as error:
        return error_result(source, error)


def _initialize_worker(output_format="parquet"):
    from .worker_runtime import initialize

    initialize(output_format)


def _worker_ready():
    """Return only after this process's numerical initializer has succeeded."""
    return True


def run_batch(
    paths,
    output_dir,
    config,
    *,
    workers=1,
    executor="process",
    resume=False,
    overwrite=False,
    output_format="parquet",
    worker_recycle_files=DEFAULT_WORKER_RECYCLE_FILES,
):
    """Yield each outcome as soon as ready, with at most 2 * workers futures."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if executor not in {"process", "thread"}:
        raise ValueError("executor must be process or thread")
    if output_format not in {"parquet", "tsv"}:
        raise ValueError("Output format must be parquet or tsv")
    if type(worker_recycle_files) is not int or worker_recycle_files < 0:
        raise ValueError("worker_recycle_files must be a nonnegative integer")
    if workers == 1:
        for path in paths:
            yield (
                path.result
                if isinstance(path, InputFailure)
                else _job(path, output_dir, config, resume, overwrite, output_format)
            )
        return
    if executor == "thread":
        _initialize_worker(output_format)

    def new_pool():
        pool = (
            ThreadPoolExecutor(max_workers=workers)
            if executor == "thread"
            else ProcessPoolExecutor(
                max_workers=workers,
                initializer=_initialize_worker,
                initargs=(output_format,),
                mp_context=multiprocessing.get_context("spawn"),
            )
        )
        if executor == "process":
            try:
                # Validate before input jobs; keep the numerical runtime in a
                # useful worker rather than in the lightweight coordinator.
                pool.submit(_worker_ready).result()
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
        return pool

    iterator = iter(paths)
    pool = new_pool()
    pending = {}
    missing = object()
    deferred = missing
    processed_in_pool = 0
    pool_limit = worker_recycle_files * workers if executor == "process" else 0
    try:
        exhausted = False
        while pending or not exhausted:
            while (
                not exhausted
                and len(pending) < 2 * workers
                and (not pool_limit or processed_in_pool + len(pending) < pool_limit)
            ):
                try:
                    if deferred is missing:
                        path = next(iterator)
                    else:
                        path, deferred = deferred, missing
                except StopIteration:
                    exhausted = True
                    break
                if isinstance(path, InputFailure):
                    yield path.result
                    continue
                try:
                    future = pool.submit(
                        _job, path, output_dir, config, resume, overwrite, output_format
                    )
                except BrokenProcessPool:
                    # This input was not submitted. Drain the failed pool first,
                    # then dispatch it into a fresh one without losing its path.
                    for future, affected in pending.items():
                        try:
                            yield future.result()
                        except Exception as error:
                            yield error_result(affected, error, stage="worker")
                    pending.clear()
                    pool.shutdown(wait=True, cancel_futures=True)
                    pool = new_pool()
                    processed_in_pool = 0
                    future = pool.submit(
                        _job, path, output_dir, config, resume, overwrite, output_format
                    )
                pending[future] = path
            if pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    path = pending.pop(future)
                    try:
                        result = future.result()
                        # Resume hits avoid XML parsing. Count inspected DIA
                        # exclusions toward recycling alongside extraction jobs.
                        processed_in_pool += (
                            result.get("status") != "skipped"
                            or result.get("skip_reason") == "dia_acquisition"
                        )
                        yield result
                    except Exception as error:
                        processed_in_pool += 1
                        yield error_result(path, error, stage="worker")
            elif not exhausted and pool_limit and processed_in_pool >= pool_limit:
                # Drain before recycling: no file is interrupted or retried.
                # A whole-pool bound supports Python 3.10 as well as newer
                # versions; average files per worker is at most the setting.
                pool.shutdown(wait=True, cancel_futures=True)
                # Peek once so an exact final batch does not start an empty
                # replacement pool. A single deferred path avoids accumulating
                # nested iterator wrappers across millions of files.
                for path in iterator:
                    if isinstance(path, InputFailure):
                        yield path.result
                        continue
                    deferred = path
                    pool = new_pool()
                    processed_in_pool = 0
                    break
                else:
                    exhausted = True
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


# Every processing setting is available through JSON; routine controls also have flags.
_SETTING_FLAGS = (
    ("dia_policy", "--dia-policy", str),
    ("ion_mobility_policy", "--ion-mobility-policy", str),
    ("tuning_min_peaks", "--tuning-min-peaks", int),
    ("tuning_max_peaks", "--tuning-max-peaks", int),
    ("tuning_min_gaussian_similarity", "--tuning-min-gaussian-similarity", float),
    ("tuning_mass_sigma", "--tuning-mass-sigma", float),
    ("tuning_search_ppm", "--tuning-search-ppm", float),
    ("tuning_search_da", "--tuning-search-da", float),
    ("tuning_peak_limit", "--tuning-peak-limit", int),
    ("tuning_block_scans", "--tuning-block-scans", int),
    ("tuning_block_seconds", "--tuning-block-seconds", float),
    ("mz_tolerance_ppm", "--mz-ppm", float),
    ("mz_tolerance_da", "--mz-da", float),
    ("centroid_mz_tolerance_da", "--centroid-mz-da", float),
    ("quant_method", "--quant-method", str),
    ("noise_mode", "--noise", str),
    ("noise_estimator", "--noise-estimator", str),
    ("noise_layout", "--noise-layout", str),
    ("noise_fraction", "--noise-fraction", float),
    ("noise_window_da", "--noise-window-da", float),
    ("scan_cache_mb", "--scan-cache-mb", float),
    ("noise_sigma", "--noise-sigma", float),
    ("noise_clip_sigma", "--noise-clip-sigma", float),
    ("noise_iterations", "--noise-iterations", int),
    ("noise_min_neighbors", "--noise-min-neighbors", int),
    ("min_intensity", "--min-intensity", float),
    ("min_scans", "--min-scans", int),
    ("max_gap_scans", "--max-gap-scans", int),
    ("max_gap_seconds", "--max-gap-seconds", float),
    ("profile_mode", "--profile-mode", str),
    ("profile_min_points", "--profile-min-points", int),
    ("profile_gap_factor", "--profile-gap-factor", float),
    ("smoothing_sigma", "--smoothing-sigma", float),
    ("smoothing_seconds", "--smoothing-seconds", float),
    ("peak_prominence", "--peak-prominence", float),
    ("peak_noise_score_limit", "--peak-noise-score-limit", float),
    ("peak_distance", "--peak-distance", int),
    ("peak_distance_seconds", "--peak-distance-seconds", float),
    ("segmentation_passes", "--segmentation-passes", int),
    ("ms2_mz_tolerance_ppm", "--ms2-mz-ppm", float),
    ("ms2_mz_tolerance_da", "--ms2-mz-da", float),
    ("ms2_rt_tolerance", "--ms2-rt-tolerance", float),
    ("ms2_min_intensity", "--ms2-min-intensity", float),
    ("ms2_relative_intensity", "--ms2-relative-intensity", float),
    ("ms2_max_isolation_width", "--ms2-max-isolation-width", float),
    ("ms2_gapfill_rt_window", "--ms2-gapfill-rt-window", float),
    ("ms2_seed_rt_tolerance", "--ms2-seed-rt-tolerance", float),
    ("gapfill_mz_tolerance_ppm", "--gapfill-mz-ppm", float),
    ("gapfill_mz_tolerance_da", "--gapfill-mz-da", float),
    ("gapfill_noise_fraction", "--gapfill-noise-fraction", float),
    ("precursor_max_age_seconds", "--precursor-max-age-seconds", float),
    ("gapfill_max_gap_seconds", "--gapfill-max-gap-seconds", float),
    ("best_ms2", "--best-ms2", str),
    ("group_mz_tolerance_ppm", "--group-mz-ppm", float),
    ("group_mz_tolerance_da", "--group-mz-da", float),
    ("group_rt_tolerance", "--group-rt-tolerance", float),
    ("group_eic_mz_tolerance_da", "--group-eic-mz-da", float),
    ("isotope_rel_int_limit", "--isotope-rel-int-limit", float),
    ("group_min_correlation", "--group-min-correlation", float),
    ("isf_min_relative_intensity", "--isf-min-relative-intensity", float),
    ("isf_max_peaks", "--isf-max-peaks", int),
)
_CHOICES = {
    "dia_policy": ("skip", "process", "error"),
    "ion_mobility_policy": ("collapse", "error"),
    "quant_method": ("peak_height", "peak_area"),
    "noise_mode": ("adaptive", "none"),
    "noise_estimator": ("robust", "low_tail", "clipped", "consistency"),
    "noise_layout": ("bins", "sliding"),
    "profile_mode": ("centroid", "reject"),
    "best_ms2": ("purity_weighted", "fragment_intensity", "precursor_intensity", "apex"),
}


def _config_options(parser):
    parser.add_argument(
        "--config", type=Path, help="JSON processing configuration; explicit flags override it"
    )
    parser.add_argument("--adducts", help="Ion IDs/ranges or exact names, e.g. 1-15,22,23")
    parser.add_argument(
        "--adduct-file",
        type=Path,
        help="JSON list of additional ion definitions with unique IDs/names",
    )


def _resolve_config(args):
    from .adducts import Adduct, parse_selection

    values = json.loads(args.config.read_text()) if args.config else {}
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object")
    if args.adduct_file:
        values["custom_adducts"] = json.loads(args.adduct_file.read_text())
    for name in Config.__dataclass_fields__:
        if hasattr(args, name):
            values[name] = getattr(args, name)
    if hasattr(args, "tuning_mz_breaks"):
        values["tuning_mz_regions"] = None
    locked = set(values.get("tuning_locked", []))
    locked.update(name for name in TUNABLE_FIELDS if hasattr(args, name))
    values["tuning_locked"] = sorted(locked)
    if args.adducts:
        custom = tuple(Adduct(**row) for row in values.get("custom_adducts", []))
        values["adduct_ids"] = list(parse_selection(args.adducts, custom))
    return Config.from_dict(values)


def _parser():
    parser = argparse.ArgumentParser(
        description="Stream mzML/mzXML to feature Parquet/TSV tables with calibration, MS2 references and ion grouping."
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="Extract files, directory trees, or a path manifest")
    extract.add_argument("inputs", nargs="*", help="Files or recursively scanned directories")
    extract.add_argument("-o", "--output-dir")
    extract.add_argument("--manifest", help="UTF-8 paths, one per line, relative to the manifest")
    extract.add_argument(
        "--retry-errors", type=Path, help="Retry inputs from a previous errors.tsv report"
    )
    extract.add_argument(
        "--report-dir",
        type=Path,
        help="Parent for unique run reports (default: OUTPUT_DIR/reports)",
    )
    extract.add_argument("--workers", type=int, default=1, help="File workers (default: 1)")
    extract.add_argument("--executor", choices=("process", "thread"), default="process")
    extract.add_argument(
        "--worker-recycle-files",
        type=int,
        default=DEFAULT_WORKER_RECYCLE_FILES,
        help=(
            "Recycle process pools after N * workers extraction attempts "
            f"(default: {DEFAULT_WORKER_RECYCLE_FILES}; 0 disables; workers >1; resume hits excluded)"
        ),
    )
    extract.add_argument(
        "--format",
        choices=("parquet", "tsv"),
        default="parquet",
        help="Feature table format (default: parquet, Zstd compressed)",
    )
    mode = extract.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true", help="Verify and skip completed jobs; repair stale results"
    )
    mode.add_argument("--overwrite", action="store_true")
    _config_options(extract)
    extract.add_argument(
        "--print-config", action="store_true", help="Print resolved JSON settings and exit"
    )
    defaults = Config()
    layout = extract.add_mutually_exclusive_group()
    layout.add_argument(
        "--tuning-mz-breaks",
        nargs="+",
        type=float,
        default=argparse.SUPPRESS,
        help="Fixed m/z boundaries (default: 200 500); final region is unbounded",
    )
    layout.add_argument(
        "--tuning-mz-regions",
        type=int,
        default=argparse.SUPPRESS,
        help="Use this many equal-width regions across the acquired range instead of fixed boundaries",
    )
    for name, flag, type_ in _SETTING_FLAGS:
        help_ = name.replace("_", " ") + f" (default: {getattr(defaults, name)})"
        if name in TUNABLE_FIELDS:
            help_ += "; calibrated only with --auto-tune unless explicitly overridden"
        if name == "ms2_min_intensity":
            help_ = "Absolute MS2 fragment floor (default: 0.0; relative filter via --ms2-relative-intensity)"
        if name == "quant_method":
            help_ = "Primary output measurement: peak_height (default) or peak_area"
        if name == "dia_policy":
            help_ = "Confirmed DIA: process MS1 only (default), skip, or error; unknown modes are reported"
        if name == "ion_mobility_policy":
            help_ = "Drift-time/1/K0 MS1: collapse frames to 2D MS1 (default) or error; FAIMS CVs are rejected"
        if name in {"ms2_rt_tolerance", "group_rt_tolerance"}:
            help_ += "; seconds"
        if name == "ms2_max_isolation_width":
            help_ += "; full width in Da, 0 disables the optional MS2 association cutoff"
        if name == "ms2_gapfill_rt_window":
            help_ += "; seconds on each side of the first unmatched MS2 in a seeded feature"
        if name == "noise_fraction":
            help_ += "; weakest positive fraction in (0, 1], low_tail only"
        if name == "noise_estimator":
            help_ += "; robust (default) adapts automatically to sparse Orbitrap and dense Q-TOF spectra"
        if name == "noise_sigma":
            help_ += "; sigma multiplier above background (default: 3.5)"
        if name == "scan_cache_mb":
            help_ += "; per-worker decoded scan budget in MiB; 0 disables replay"
        if name == "tuning_peak_limit":
            help_ += "; strongest centroids per m/z region per MS1 scan"
        if name == "noise_min_neighbors":
            help_ += (
                "; low_tail/clipped minimum background count; sliding windows exclude the candidate"
            )
        if name in {"noise_clip_sigma", "noise_iterations"}:
            help_ += "; clipped estimator only"
        extract.add_argument(
            flag,
            dest=name,
            type=type_,
            default=argparse.SUPPRESS,
            choices=_CHOICES.get(name),
            help=help_,
        )
    for name, flag, help_ in (
        (
            "include_peak_area",
            "--include-peak-area",
            "Add peak_area alongside the primary output measurement",
        ),
        (
            "include_ion_relations",
            "--include-ion-relations",
            "Export detailed ion_relations; grouping labels are always retained",
        ),
        (
            "include_apex_noise_threshold",
            "--include-apex-noise-threshold",
            "Export the local noise threshold at the feature apex",
        ),
        (
            "include_gaussian_similarity",
            "--include-gaussian-similarity",
            "Export the Gaussian peak-shape score",
        ),
        (
            "include_tuning_representatives",
            "--include-tuning-representatives",
            "Include verbose per-peak representative lists in the JSON tuning sidecar",
        ),
        (
            "auto_tune",
            "--auto-tune",
            "Calibrate mass/MS2 timing parameters independently for each polarity (default: on)",
        ),
        ("segment", "--segment", "Split chromatographic peaks"),
        (
            "peak_shape_guard",
            "--peak-shape-guard",
            "Keep traces unsplit above the trace-noise limit and reject low-Gaussian sawtooth artifacts",
        ),
        (
            "assume_centroid",
            "--assume-centroid",
            "Allow missing mode metadata; never relabel profile scans",
        ),
        (
            "infer_ms1_representation",
            "--infer-ms1-representation",
            "Infer profile vs centroid representation across scans when MS1 representation metadata is missing",
        ),
        ("associate_ms2", "--ms2", "Associate MS2 scans and select a representative scan"),
        (
            "ms2_seeded_features",
            "--ms2-seeded-features",
            "Create unmatched MS2 precursor features and gap-fill raw MS1 (default: on)",
        ),
        (
            "group_ions",
            "--group-ions",
            "Annotate candidate isotope, adduct, neutral-loss and source-fragment relationships",
        ),
        (
            "group_isf",
            "--isf",
            "Include MS2-supported in-source fragment candidates during grouping",
        ),
    ):
        extract.add_argument(
            flag,
            dest=name,
            action=argparse.BooleanOptionalAction,
            default=argparse.SUPPRESS,
            help=help_ + f" (default: {getattr(defaults, name)})",
        )

    # Study-level pipeline subcommands
    cohorts = sub.add_parser(
        "cohorts",
        help="Inspect extracted feature tables and report automatic pre-alignment cohort groups",
    )
    cohorts.add_argument("inputs", nargs="*", help="Feature Parquet/TSV files or directories")
    cohorts.add_argument("--manifest", type=Path, help="UTF-8 feature table path list")
    cohorts.add_argument("--sample-table", type=Path, help="Optional verified sample metadata table")
    cohorts.add_argument("--raw-root", type=Path, default=None, help="Root directory resolving relative raw paths in archive .metadata.json")
    cohorts.add_argument("--raw-dir", type=Path, default=None, help="Fallback flat directory for raw files")
    cohorts.add_argument(
        "--cohort-mode", choices=("auto", "polarity", "none"), default="polarity"
    )
    cohorts.add_argument("--min-metadata-confidence", type=float, default=0.8)

    align = sub.add_parser(
        "align",
        help="Group cohorts, correct RT (CV-gated LOWESS), align features, and optionally refine ion networks",
    )
    align.add_argument("inputs", nargs="*", help="Feature Parquet/TSV files or directories")
    align.add_argument("-o", "--output-dir", required=True)
    align.add_argument("--manifest", type=Path, help="UTF-8 feature table path list")
    align.add_argument("--sample-table", type=Path, help="Optional verified sample metadata table")
    align.add_argument("--cohort-mode", choices=("auto", "polarity", "none"), default="polarity")
    align.add_argument(
        "--rt-correction", choices=("cv_gated", "lowess", "linear", "none"), default="cv_gated"
    )
    align.add_argument("--align-mz-da", type=float, default=None)
    align.add_argument("--align-mz-ppm", type=float, default=None)
    align.add_argument("--align-rt-tol", type=float, default=None)
    align.add_argument("--min-samples", type=int, default=1)
    align.add_argument("--min-detection-rate", type=float, default=0.0)
    align.add_argument(
        "--keep-ms2-singletons",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retain single-sample features carrying MS2 even when --min-samples >= 2 (default: on)",
    )
    align.add_argument(
        "--ms2-disambig",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use on-demand MS2 matching to disambiguate close-eluting isomers (default: on)",
    )
    align.add_argument(
        "--ion-network",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run cross-sample clique adduct/isotope/ISF refinement (default: on)",
    )
    align.add_argument("--group-rt-tol", type=float, default=3.0)
    align.add_argument("--raw-root", type=Path, default=None, help="Root directory resolving archive relative raw paths")
    align.add_argument("--raw-dir", type=Path, default=None, help="Fallback flat directory for raw files")
    align.add_argument("--min-metadata-confidence", type=float, default=0.8)

    gapfill = sub.add_parser(
        "gapfill",
        help="Stream raw mzML/mzXML files to re-integrate missing aligned observations",
    )
    gapfill.add_argument("study_dir", type=Path, help="Aligned study or cohort directory")
    gapfill.add_argument("--cohort", default=None, help="Specific cohort_id to process")
    gapfill.add_argument("--raw-root", type=Path, default=None, help="Root directory resolving archive relative raw paths")
    gapfill.add_argument("--raw-dir", type=Path, default=None, help="Fallback directory for raw files")
    gapfill.add_argument("--mz-da", type=float, default=None)
    gapfill.add_argument("--mz-ppm", type=float, default=None)
    gapfill.add_argument("--rt-margin", type=float, default=1.5)
    gapfill.add_argument("--min-half-window", type=float, default=2.5)
    gapfill.add_argument("--max-half-window", type=float, default=8.0)
    gapfill.add_argument("--min-peak-height", type=float, default=0.0)
    gapfill.add_argument("--min-scans", type=int, default=2)
    gapfill.add_argument("--min-snr", type=float, default=2.0)
    gapfill.add_argument(
        "--reject-edge-clipped",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject monotonic boundary-climbing neighbor shoulders (default: on)",
    )
    gapfill.add_argument("--include-not-found", action="store_true")
    gapfill.add_argument("--workers", type=int, default=1)
    gapfill.add_argument("--scan-cache-mb", type=float, default=32.0)

    group = sub.add_parser(
        "group",
        help="Run post-gapfill cross-sample ion network (adducts/isotopes/MS2-ISFs) and blank fold-change",
    )
    group.add_argument("study_dir", type=Path, help="Aligned/gapfilled study or cohort directory")
    group.add_argument("--cohort", default=None)
    group.add_argument("--raw-root", type=Path, default=None, help="Root directory resolving archive relative raw paths")
    group.add_argument("--raw-dir", type=Path, default=None)
    group.add_argument("--rt-tol", type=float, default=3.0)
    group.add_argument("--mz-da", type=float, default=None)
    group.add_argument("--mz-ppm", type=float, default=None)
    group.add_argument("--quant-field", choices=("peak_height", "peak_area"), default="peak_height")
    group.add_argument("--ms2-isf", action=argparse.BooleanOptionalAction, default=True)

    normalize = sub.add_parser(
        "normalize",
        help="Float64 sample normalization (PQN/TIC/median/ISTD/none) and verified QC-RLSC",
    )
    normalize.add_argument("study_dir", type=Path, help="Aligned study or cohort directory")
    normalize.add_argument("--cohort", default=None)
    normalize.add_argument("--sample-table", type=Path, default=None)
    normalize.add_argument(
        "--method", choices=("pqn", "tic", "median", "istd", "none"), default="pqn"
    )
    normalize.add_argument(
        "--quant-field", choices=("peak_height", "peak_area"), default="peak_height"
    )
    normalize.add_argument(
        "--qc-rlsc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run QC-RLSC drift/batch correction when verified QC + injection_order exist (default: on)",
    )
    normalize.add_argument("--qc-min-points", type=int, default=4)
    normalize.add_argument(
        "--istd-features",
        default=None,
        help="Comma-separated aligned_feature_id integers for ISTD normalization",
    )
    normalize.add_argument("--istd-table", type=Path, default=None)
    normalize.add_argument("--min-metadata-confidence", type=float, default=0.8)

    annotate = sub.add_parser(
        "annotate",
        help="Polarity-strict exact-match MS/MS identity search (entropy + cosine) and m/z-RT matching",
    )
    annotate.add_argument("study_dir", type=Path, help="Aligned study or cohort directory")
    annotate.add_argument("--cohort", default=None)
    annotate.add_argument("--msms-library", type=Path, default=None, help=".msp, .mgf, .json, or .parquet")
    annotate.add_argument("--mzrt-library", type=Path, default=None, help=".csv or .tsv")
    annotate.add_argument("--raw-root", type=Path, default=None, help="Root directory resolving archive relative raw paths")
    annotate.add_argument("--raw-dir", type=Path, default=None)
    annotate.add_argument("--ms1-da", type=float, default=0.01)
    annotate.add_argument("--ms1-ppm", type=float, default=15.0)
    annotate.add_argument("--ms2-da", type=float, default=0.02)
    annotate.add_argument("--ms2-ppm", type=float, default=0.0)
    annotate.add_argument("--entropy-cutoff", type=float, default=0.75)
    annotate.add_argument("--cosine-cutoff", type=float, default=0.70)
    annotate.add_argument("--match-logic", choices=("any", "all"), default="any")
    annotate.add_argument("--min-matched-peaks", type=int, default=3)
    annotate.add_argument("--mzrt-mz-da", type=float, default=0.01)
    annotate.add_argument("--mzrt-mz-ppm", type=float, default=10.0)
    annotate.add_argument("--mzrt-rt-tol", type=float, default=15.0)

    stats = sub.add_parser(
        "stats",
        help="Pure NumPy/SciPy SVD PCA and verified-group differential statistics with BH-FDR",
    )
    stats.add_argument("study_dir", type=Path, help="Aligned study or cohort directory")
    stats.add_argument("--cohort", default=None)
    stats.add_argument("--sample-table", type=Path, default=None)
    stats.add_argument(
        "--intensity-field",
        choices=("auto", "norm_intensity", "peak_height", "peak_area"),
        default="auto",
    )
    stats.add_argument("--impute-fraction", type=float, default=0.20)
    stats.add_argument("--pca-scaling", choices=("auto", "pareto", "center"), default="auto")
    stats.add_argument("--control-group", default=None, help="Reference group for 2-group log2_fc")
    stats.add_argument("--min-blank-fc", type=float, default=0.0, help="Exclude features with blank_fold_change below this")
    stats.add_argument("--max-qc-rsd", type=float, default=None, help="Exclude features with qc_rsd_after above this")
    stats.add_argument("--exclude-redundant-ions", action="store_true", help="Exclude confirmed isotopes & ISFs from PCA/FDR")
    stats.add_argument("--min-metadata-confidence", type=float, default=0.8)

    lookup_usi = sub.add_parser(
        "lookup-usi",
        help="Map MS/MS USIs (e.g. MASST matches) back to aligned features and cohort quantification",
    )
    lookup_usi.add_argument(
        "study_dirs",
        nargs="+",
        type=Path,
        help="One or more aligned study or cohort directories",
    )
    lookup_usi.add_argument(
        "--usi",
        action="append",
        default=[],
        help="MS/MS USI to look up (repeatable)",
    )
    lookup_usi.add_argument(
        "--usi-file",
        type=Path,
        default=None,
        help="Plain-text USI list (one per line) or MASST CSV/TSV with a USI column",
    )
    lookup_usi.add_argument("--cohort", default=None, help="Restrict lookup to one cohort_id")
    lookup_usi.add_argument("-o", "--output-dir", type=Path, default=None, help="Write matches & quant tables here")
    lookup_usi.add_argument("--format", choices=("parquet", "tsv"), default="parquet")
    lookup_usi.add_argument(
        "--quant",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include full per-sample cohort quantification for matched features (default: on)",
    )
    lookup_usi.add_argument(
        "--include-missing",
        action="store_true",
        help="Include explicit missing/zero rows for undetected samples in the quant table",
    )

    study = sub.add_parser(
        "study",
        help="Stage 2 on-demand study pipeline on pre-extracted tables: align -> gapfill -> group -> normalize -> annotate -> stats",
    )
    study.add_argument("inputs", nargs="*", help="Extracted feature Parquet/TSV files or directories")
    study.add_argument("-o", "--output-dir", required=True)
    study.add_argument("--manifest", type=Path, default=None)
    study.add_argument("--raw-root", type=Path, default=None, help="Root directory resolving archive relative raw paths")
    study.add_argument("--raw-dir", type=Path, default=None, help="Fallback flat directory for raw files")
    study.add_argument("--sample-table", type=Path, default=None)
    study.add_argument("--msms-library", type=Path, default=None)
    study.add_argument("--mzrt-library", type=Path, default=None)
    study.add_argument("--cohort-mode", choices=("auto", "polarity", "none"), default="polarity")
    study.add_argument(
        "--rt-correction", choices=("cv_gated", "lowess", "linear", "none"), default="cv_gated"
    )
    study.add_argument("--align-mz-da", type=float, default=None)
    study.add_argument("--align-mz-ppm", type=float, default=None)
    study.add_argument("--align-rt-tol", type=float, default=None)
    study.add_argument("--min-samples", type=int, default=1)
    study.add_argument("--min-detection-rate", type=float, default=0.0)
    study.add_argument(
        "--keep-ms2-singletons",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retain single-sample features carrying MS2 even when --min-samples >= 2 (default: on)",
    )
    study.add_argument("--gapfill", action=argparse.BooleanOptionalAction, default=True)
    study.add_argument("--group", action=argparse.BooleanOptionalAction, default=True)
    study.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    study.add_argument(
        "--norm-method", choices=("pqn", "tic", "median", "istd", "none"), default="pqn"
    )
    study.add_argument(
        "--quant-field", choices=("peak_height", "peak_area"), default="peak_height"
    )
    study.add_argument("--istd-features", default=None)
    study.add_argument("--istd-table", type=Path, default=None)
    study.add_argument("--qc-rlsc", action=argparse.BooleanOptionalAction, default=True)
    study.add_argument("--entropy-cutoff", type=float, default=0.75)
    study.add_argument("--cosine-cutoff", type=float, default=0.70)
    study.add_argument("--match-logic", choices=("any", "all"), default="any")
    study.add_argument("--min-matched-peaks", type=int, default=3)
    study.add_argument("--stats", action=argparse.BooleanOptionalAction, default=True)
    study.add_argument("--workers", type=int, default=1)
    study.add_argument("--min-metadata-confidence", type=float, default=0.8)

    workflow = sub.add_parser(
        "workflow",
        help="Run Stage 1 extract + Stage 2 study end-to-end (or Stage 2 only with --from-extracted)",
    )
    workflow.add_argument("inputs", nargs="*", help="Raw mzML/mzXML files/dirs, or extracted tables with --from-extracted")
    workflow.add_argument("-o", "--output-dir", required=True)
    workflow.add_argument("--manifest", type=Path, default=None)
    workflow.add_argument("--from-extracted", action="store_true")
    workflow.add_argument("--extract-dir", type=Path, default=None)
    workflow.add_argument("--config", type=Path, default=None, help="Optional JSON extract config")
    workflow.add_argument("--sample-table", type=Path, default=None)
    workflow.add_argument("--msms-library", type=Path, default=None)
    workflow.add_argument("--mzrt-library", type=Path, default=None)
    workflow.add_argument("--cohort-mode", choices=("auto", "polarity", "none"), default="polarity")
    workflow.add_argument(
        "--rt-correction", choices=("cv_gated", "lowess", "linear", "none"), default="cv_gated"
    )
    workflow.add_argument("--align-mz-da", type=float, default=None)
    workflow.add_argument("--align-mz-ppm", type=float, default=None)
    workflow.add_argument("--align-rt-tol", type=float, default=None)
    workflow.add_argument("--min-samples", type=int, default=1)
    workflow.add_argument("--min-detection-rate", type=float, default=0.0)
    workflow.add_argument(
        "--keep-ms2-singletons",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retain single-sample features carrying MS2 even when --min-samples >= 2 (default: on)",
    )
    workflow.add_argument("--gapfill", action=argparse.BooleanOptionalAction, default=True)
    workflow.add_argument("--group", action=argparse.BooleanOptionalAction, default=True)
    workflow.add_argument("--raw-root", type=Path, default=None, help="Root directory resolving archive relative raw paths")
    workflow.add_argument("--raw-dir", type=Path, default=None, help="Fallback directory for raw files")
    workflow.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    workflow.add_argument(
        "--norm-method", choices=("pqn", "tic", "median", "istd", "none"), default="pqn"
    )
    workflow.add_argument(
        "--quant-field", choices=("peak_height", "peak_area"), default="peak_height"
    )
    workflow.add_argument("--istd-features", default=None)
    workflow.add_argument("--istd-table", type=Path, default=None)
    workflow.add_argument("--qc-rlsc", action=argparse.BooleanOptionalAction, default=True)
    workflow.add_argument("--entropy-cutoff", type=float, default=0.75)
    workflow.add_argument("--cosine-cutoff", type=float, default=0.70)
    workflow.add_argument("--match-logic", choices=("any", "all"), default="any")
    workflow.add_argument("--min-matched-peaks", type=int, default=3)
    workflow.add_argument("--stats", action=argparse.BooleanOptionalAction, default=True)
    workflow.add_argument("--workers", type=int, default=1)
    workflow.add_argument("--executor", choices=("process", "thread"), default="process")
    workflow.add_argument("--overwrite", action="store_true")
    workflow.add_argument("--min-metadata-confidence", type=float, default=0.8)

    sub.add_parser("warmup", help="Compile/load numerical kernels before a large run")
    sub.add_parser("defaults", help="Print all default processing parameters as JSON")
    adducts = sub.add_parser("adducts", help="List numbered ion forms and their default selection")
    _config_options(adducts)
    adducts.add_argument(
        "--json", action="store_true", help="Print machine-readable ion definitions"
    )
    return parser


def _run_study_command(args, parser):
    try:
        if args.command == "cohorts":
            from .cohorting import discover_feature_tables, partition_cohorts
            from .study_io import load_sample_table

            if not args.inputs and not args.manifest:
                parser.error("Provide inputs or --manifest")
            lookup = (
                load_sample_table(args.sample_table, min_confidence=args.min_metadata_confidence)
                if args.sample_table
                else None
            )
            tables = discover_feature_tables(args.inputs, manifest=args.manifest)
            res = partition_cohorts(
                tables,
                cohort_mode=args.cohort_mode,
                sample_lookup=lookup,
                raw_root=args.raw_root or args.raw_dir,
            )
            payload = {
                "cohort_mode": res.cohort_mode,
                "n_cohorts": len(res.cohorts),
                "excluded_inputs": res.excluded,
                "cohorts": [c.to_summary_dict(".") for c in res.cohorts],
            }
            print(json.dumps(payload, indent=2))
            return 0

        if args.command == "align":
            from .alignment import AlignConfig, align_inputs

            if not args.inputs and not args.manifest:
                parser.error("Provide inputs or --manifest")
            cfg = AlignConfig(
                cohort_mode=args.cohort_mode,
                rt_correction=args.rt_correction,
                mz_tol_da=args.align_mz_da,
                mz_tol_ppm=args.align_mz_ppm,
                rt_tol_seconds=args.align_rt_tol,
                min_samples=args.min_samples,
                min_detection_rate=args.min_detection_rate,
                keep_ms2_singletons=args.keep_ms2_singletons,
                ms2_isomer_disambiguation=args.ms2_disambig,
                refine_ion_network=args.ion_network,
                group_rt_tol_seconds=args.group_rt_tol,
                min_metadata_confidence=args.min_metadata_confidence,
                raw_root=args.raw_root,
                raw_dir=args.raw_dir,
            )
            res = align_inputs(
                args.inputs,
                args.output_dir,
                manifest=args.manifest,
                sample_table=args.sample_table,
                config=cfg,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "gapfill":
            from .study_gapfill import GapFillConfig, gapfill_study

            cfg = GapFillConfig(
                mz_tol_da=args.mz_da,
                mz_tol_ppm=args.mz_ppm,
                rt_margin_seconds=args.rt_margin,
                min_half_window_seconds=args.min_half_window,
                max_half_window_seconds=args.max_half_window,
                min_peak_height=args.min_peak_height,
                min_scans=args.min_scans,
                min_snr=args.min_snr,
                reject_edge_clipped=args.reject_edge_clipped,
                include_not_found=args.include_not_found,
                workers=args.workers,
                scan_cache_mb=args.scan_cache_mb,
                raw_root=args.raw_root,
                raw_dir=args.raw_dir,
            )
            res = gapfill_study(args.study_dir, cohort_id=args.cohort, config=cfg)
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "group":
            from .ion_network import GroupConfig, group_study

            cfg = GroupConfig(
                rt_tol_seconds=args.rt_tol,
                mz_tol_da=args.mz_da,
                mz_tol_ppm=args.mz_ppm,
                quant_field=args.quant_field,
                use_ms2_isf=args.ms2_isf,
                raw_root=args.raw_root,
                raw_dir=args.raw_dir,
            )
            res = group_study(args.study_dir, cohort_id=args.cohort, config=cfg)
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "normalize":
            from .normalization import NormalizeConfig, normalize_study

            istd_ids = ()
            if args.istd_features:
                istd_ids = tuple(int(x.strip()) for x in args.istd_features.split(",") if x.strip())
            cfg = NormalizeConfig(
                method=args.method,
                quant_field=args.quant_field,
                qc_rlsc=args.qc_rlsc,
                qc_min_points_per_batch=args.qc_min_points,
                istd_feature_ids=istd_ids,
                istd_table=args.istd_table,
                min_metadata_confidence=args.min_metadata_confidence,
            )
            res = normalize_study(
                args.study_dir,
                cohort_id=args.cohort,
                config=cfg,
                sample_table=args.sample_table,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "annotate":
            from .annotation import AnnotateConfig, annotate_study

            cfg = AnnotateConfig(
                ms1_tol_da=args.ms1_da,
                ms1_tol_ppm=args.ms1_ppm,
                ms2_tol_da=args.ms2_da,
                ms2_tol_ppm=args.ms2_ppm,
                entropy_cutoff=args.entropy_cutoff,
                cosine_cutoff=args.cosine_cutoff,
                match_logic=args.match_logic,
                min_matched_peaks=args.min_matched_peaks,
                mzrt_mz_tol_da=args.mzrt_mz_da,
                mzrt_mz_tol_ppm=args.mzrt_mz_ppm,
                mzrt_rt_tol_seconds=args.mzrt_rt_tol,
                raw_root=args.raw_root,
                raw_dir=args.raw_dir,
            )
            res = annotate_study(
                args.study_dir,
                cohort_id=args.cohort,
                msms_library=args.msms_library,
                mzrt_library=args.mzrt_library,
                config=cfg,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "stats":
            from .stats import StatsConfig, stats_study

            cfg = StatsConfig(
                intensity_field=args.intensity_field,
                impute_fraction=args.impute_fraction,
                pca_scaling=args.pca_scaling,
                control_group=args.control_group,
                min_blank_fold_change=args.min_blank_fc,
                max_qc_rsd=args.max_qc_rsd,
                exclude_redundant_ions=args.exclude_redundant_ions,
                min_metadata_confidence=args.min_metadata_confidence,
            )
            res = stats_study(
                args.study_dir,
                cohort_id=args.cohort,
                config=cfg,
                sample_table=args.sample_table,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "study":
            from .alignment import AlignConfig
            from .annotation import AnnotateConfig
            from .ion_network import GroupConfig
            from .normalization import NormalizeConfig
            from .stats import StatsConfig
            from .study_gapfill import GapFillConfig
            from .workflow import StudyConfig, run_study

            if not args.inputs and not args.manifest:
                parser.error("Provide inputs or --manifest")
            istd_ids = ()
            if args.istd_features:
                istd_ids = tuple(int(x.strip()) for x in args.istd_features.split(",") if x.strip())
            scfg = StudyConfig(
                align_config=AlignConfig(
                    cohort_mode=args.cohort_mode,
                    rt_correction=args.rt_correction,
                    mz_tol_da=args.align_mz_da,
                    mz_tol_ppm=args.align_mz_ppm,
                    rt_tol_seconds=args.align_rt_tol,
                    min_samples=args.min_samples,
                    min_detection_rate=args.min_detection_rate,
                    keep_ms2_singletons=args.keep_ms2_singletons,
                    min_metadata_confidence=args.min_metadata_confidence,
                    raw_root=args.raw_root,
                    raw_dir=args.raw_dir,
                ),
                gapfill_config=GapFillConfig(
                    workers=args.workers,
                    raw_root=args.raw_root,
                    raw_dir=args.raw_dir,
                ),
                group_config=GroupConfig(
                    quant_field=args.quant_field,
                    raw_root=args.raw_root,
                    raw_dir=args.raw_dir,
                ),
                normalize_config=NormalizeConfig(
                    method=args.norm_method,
                    quant_field=args.quant_field,
                    qc_rlsc=args.qc_rlsc,
                    istd_feature_ids=istd_ids,
                    istd_table=args.istd_table,
                    min_metadata_confidence=args.min_metadata_confidence,
                ),
                annotate_config=AnnotateConfig(
                    entropy_cutoff=args.entropy_cutoff,
                    cosine_cutoff=args.cosine_cutoff,
                    match_logic=args.match_logic,
                    min_matched_peaks=args.min_matched_peaks,
                    raw_root=args.raw_root,
                    raw_dir=args.raw_dir,
                ),
                stats_config=StatsConfig(
                    intensity_field="auto" if args.normalize else args.quant_field,
                    min_metadata_confidence=args.min_metadata_confidence,
                ),
                run_gapfill=args.gapfill,
                run_group=args.group,
                run_normalize=args.normalize,
                run_stats=args.stats,
                workers=args.workers,
                raw_root=args.raw_root,
                raw_dir=args.raw_dir,
            )
            res = run_study(
                args.inputs,
                args.output_dir,
                manifest=args.manifest,
                sample_table=args.sample_table,
                msms_library=args.msms_library,
                mzrt_library=args.mzrt_library,
                raw_root=args.raw_root,
                config=scfg,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "workflow":
            from .alignment import AlignConfig
            from .annotation import AnnotateConfig
            from .ion_network import GroupConfig
            from .normalization import NormalizeConfig
            from .stats import StatsConfig
            from .study_gapfill import GapFillConfig
            from .workflow import WorkflowConfig, run_workflow

            if not args.inputs and not args.manifest:
                parser.error("Provide inputs or --manifest")
            ex_cfg = (
                Config.from_dict(json.loads(args.config.read_text()))
                if args.config
                else Config()
            )
            istd_ids = ()
            if args.istd_features:
                istd_ids = tuple(int(x.strip()) for x in args.istd_features.split(",") if x.strip())
            wcfg = WorkflowConfig(
                extract_config=ex_cfg,
                align_config=AlignConfig(
                    cohort_mode=args.cohort_mode,
                    rt_correction=args.rt_correction,
                    mz_tol_da=args.align_mz_da,
                    mz_tol_ppm=args.align_mz_ppm,
                    rt_tol_seconds=args.align_rt_tol,
                    min_samples=args.min_samples,
                    min_detection_rate=args.min_detection_rate,
                    keep_ms2_singletons=args.keep_ms2_singletons,
                    min_metadata_confidence=args.min_metadata_confidence,
                    raw_root=args.raw_root,
                    raw_dir=args.raw_dir,
                ),
                gapfill_config=GapFillConfig(
                    workers=args.workers,
                    raw_root=args.raw_root,
                    raw_dir=args.raw_dir,
                ),
                group_config=GroupConfig(
                    quant_field=args.quant_field,
                    raw_root=args.raw_root,
                    raw_dir=args.raw_dir,
                ),
                normalize_config=NormalizeConfig(
                    method=args.norm_method,
                    quant_field=args.quant_field,
                    qc_rlsc=args.qc_rlsc,
                    istd_feature_ids=istd_ids,
                    istd_table=args.istd_table,
                    min_metadata_confidence=args.min_metadata_confidence,
                ),
                annotate_config=AnnotateConfig(
                    entropy_cutoff=args.entropy_cutoff,
                    cosine_cutoff=args.cosine_cutoff,
                    match_logic=args.match_logic,
                    min_matched_peaks=args.min_matched_peaks,
                    raw_root=args.raw_root,
                    raw_dir=args.raw_dir,
                ),
                stats_config=StatsConfig(
                    intensity_field="auto" if args.normalize else args.quant_field,
                    min_metadata_confidence=args.min_metadata_confidence,
                ),
                run_gapfill=args.gapfill,
                run_group=args.group,
                run_normalize=args.normalize,
                run_stats=args.stats,
                workers=args.workers,
                executor=args.executor,
                overwrite_extract=args.overwrite,
                raw_root=args.raw_root,
                raw_dir=args.raw_dir,
            )
            res = run_workflow(
                args.inputs,
                args.output_dir,
                manifest=args.manifest,
                from_extracted=args.from_extracted,
                extract_dir=args.extract_dir,
                sample_table=args.sample_table,
                msms_library=args.msms_library,
                mzrt_library=args.mzrt_library,
                raw_root=args.raw_root,
                config=wcfg,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.command == "lookup-usi":
            from .usi import load_usi_list, lookup_usis, write_usi_lookup

            usis = list(args.usi or [])
            if args.usi_file is not None:
                usis.extend(load_usi_list(args.usi_file))
            if not usis:
                parser.error("Provide at least one --usi or --usi-file")
            res = lookup_usis(
                args.study_dirs,
                usis,
                cohort_id=args.cohort,
                include_quant=args.quant,
                include_missing_samples=args.include_missing,
            )
            if args.output_dir is not None:
                payload = write_usi_lookup(res, args.output_dir, output_format=args.format)
                print(json.dumps(payload, indent=2))
            else:
                print(
                    json.dumps(
                        {
                            "summary": res.summary,
                            "matches": res.match_rows(),
                            **(
                                {"quantification": res.quant_rows()}
                                if res.quantification is not None and len(usis) <= 50
                                else {}
                            ),
                        },
                        indent=2,
                    )
                )
            return 0
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        print(str(error), file=sys.stderr)
        return 1
    except Exception as error:
        if type(error).__name__ in {"ArrowInvalid", "ArrowIOError"}:
            print(str(error), file=sys.stderr)
            return 1
        raise
    return 1


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "warmup":
        from .features import warmup

        warmup()
        print("MassCubeX kernels ready", file=sys.stderr)
        return 0
    if args.command == "defaults":
        print(json.dumps(Config().to_dict(), indent=2))
        return 0
    if args.command in {
        "cohorts",
        "align",
        "gapfill",
        "group",
        "normalize",
        "annotate",
        "stats",
        "lookup-usi",
        "study",
        "workflow",
    }:
        return _run_study_command(args, parser)
    try:
        config = _resolve_config(args)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.command == "adducts":
        from .adducts import catalog_rows

        rows = catalog_rows(config.custom_adducts, config.adduct_ids)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print("id\tname\tpolarity\tcharge\tmolecules\tionic_mass_shift\tkind\tenabled")
            for row in rows:
                print(
                    f"{row['id']}\t{row['name']}\t{row['polarity']}\t{row['charge']}\t{row['molecules']}\t{row['mass_shift']:.9f}\t{row['kind']}\t{str(row['enabled']).lower()}"
                )
        return 0
    if args.print_config:
        print(json.dumps(config.to_dict(), indent=2))
        return 0
    if not args.inputs and not args.manifest and not args.retry_errors:
        parser.error("Provide inputs, --manifest, or --retry-errors")
    if not args.output_dir:
        parser.error("Provide --output-dir")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.worker_recycle_files < 0:
        parser.error("--worker-recycle-files cannot be negative")
    report_root = args.report_dir or Path(args.output_dir) / "reports"
    options = {
        "inputs": args.inputs,
        "manifest": args.manifest,
        "retry_errors": str(args.retry_errors) if args.retry_errors else None,
        "output_dir": str(Path(args.output_dir).absolute()),
        "workers": args.workers,
        "executor": args.executor,
        "worker_recycle_files": args.worker_recycle_files,
        "output_format": args.format,
        "resume": args.resume,
        "overwrite": args.overwrite,
    }
    try:
        with BatchReport(report_root, config, options) as report:
            print(f"Batch report: {report.summary_path}", file=sys.stderr)
            with closing(
                run_batch(
                    iter_inputs(args.inputs, args.manifest, args.retry_errors),
                    args.output_dir,
                    config,
                    workers=args.workers,
                    executor=args.executor,
                    worker_recycle_files=args.worker_recycle_files,
                    output_format=args.format,
                    resume=args.resume,
                    overwrite=args.overwrite,
                )
            ) as results:
                for result in results:
                    report.record(result)
                    print(json.dumps(result), flush=True)
            if report.counts["total"] == 0:
                raise ValueError("No supported input files found")
    except KeyboardInterrupt:
        print(
            "Interrupted; completed outcomes and error reports have been preserved.",
            file=sys.stderr,
        )
        return 130
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        print(str(error), file=sys.stderr)
        return 1
    except Exception as error:
        if type(error).__name__ in {"ArrowInvalid", "ArrowIOError"}:
            print(str(error), file=sys.stderr)
            return 1
        raise
    total, errors = report.counts["total"], report.counts["failed"]
    print(f"{total} outcomes; {errors} errors; summary: {report.summary_path}", file=sys.stderr)
    return 1 if errors else 0
