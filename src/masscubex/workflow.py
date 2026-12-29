"""Two-stage MassCubeX pipeline orchestration: Stage 1 (single-file) & Stage 2 (study).

Stage 1 (``masscubex extract`` / ``process_file`` / ``run_batch``):
    Independent per-file MS1/MS2 feature extraction producing compact Zstd
    Parquet tables + JSON sidecars (including ``peak_area``, ``gaussian_similarity``,
    and purity-weighted ``best_ms2`` by default). Designed to be run once across
    an entire study or public LC-MS repository archive.

Stage 2 (``masscubex study`` / ``run_study``):
    On-demand post-extraction study pipeline operating directly on Stage 1
    feature tables (both standard ``*.features.parquet`` + ``.json`` and
    repository archive ``<prefix>.parquet`` + ``<prefix>.metadata.json`` via
    ``raw_root``):
    1. Pre-alignment cohort partitioning (default: polarity with FPS splitting;
       optional: auto heterogeneous clustering without m/z-range gating)
    2. Per-cohort medoid/QC CV-gated RT correction + m/z-weighted 1-to-1
       alignment with charge-state guard, MS2 isomer disambiguation, and
       fixed-center global reassignment
    3. Streaming C++17 / parallel profile-aware locally-validated EIC gap filling
    4. Post-gapfill cross-sample ion networking (two-tier neutral-mass cliques,
       +1/z & +2/z isotopes, MS2-supported ISFs) + blank fold-change diagnostics
    5. Standard metabolomics normalization: verified QC-RLSC drift/batch
       correction FIRST -> float64 virtual-median PQN (or TIC/median/ISTD/none)
    6. Simple polarity-strict exact-match MS/MS identity annotation (entropy +
       cosine, zero pickle, zero MSI level) and optional m/z-RT matching
    7. Pure NumPy/SciPy SVD PCA and verified-group differential statistics

``run_workflow`` remains available as a convenience wrapper running Stage 1
(when ``from_extracted=False``) followed by Stage 2 (``run_study``).
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
import time
from typing import Any, Iterable

from . import __version__
from .alignment import AlignConfig, align_inputs
from .annotation import AnnotateConfig, annotate_study
from .config import Config
from .ion_network import GroupConfig, group_study
from .normalization import NormalizeConfig, normalize_study
from .reporting import BatchReport
from .stats import StatsConfig, stats_study
from .study_gapfill import GapFillConfig, gapfill_study
from .study_io import STUDY_SCHEMA_VERSION, read_json, write_json_atomic


@dataclass
class StudyConfig:
    """Configuration for Stage 2 on-demand post-extraction study analysis."""

    align_config: AlignConfig = field(default_factory=AlignConfig)
    gapfill_config: GapFillConfig = field(default_factory=GapFillConfig)
    group_config: GroupConfig = field(default_factory=GroupConfig)
    normalize_config: NormalizeConfig = field(default_factory=NormalizeConfig)
    annotate_config: AnnotateConfig = field(default_factory=AnnotateConfig)
    stats_config: StatsConfig = field(default_factory=StatsConfig)
    run_gapfill: bool = True
    run_group: bool = True
    run_normalize: bool = True
    run_stats: bool = True
    workers: int = 1
    raw_root: Path | None = None
    raw_dir: Path | None = None


@dataclass
class WorkflowConfig:
    """Convenience configuration for combined Stage 1 (extract) + Stage 2 (study)."""

    extract_config: Config = field(default_factory=Config)
    align_config: AlignConfig = field(default_factory=AlignConfig)
    gapfill_config: GapFillConfig = field(default_factory=GapFillConfig)
    group_config: GroupConfig = field(default_factory=GroupConfig)
    normalize_config: NormalizeConfig = field(default_factory=NormalizeConfig)
    annotate_config: AnnotateConfig = field(default_factory=AnnotateConfig)
    stats_config: StatsConfig = field(default_factory=StatsConfig)
    run_gapfill: bool = True
    run_group: bool = True
    run_normalize: bool = True
    run_stats: bool = True
    workers: int = 1
    executor: str = "process"
    resume_extract: bool = True
    overwrite_extract: bool = False
    raw_root: Path | None = None
    raw_dir: Path | None = None


def run_study(
    inputs: Iterable[Path | str],
    output_dir: Path | str,
    *,
    manifest: Path | str | None = None,
    sample_table: Path | str | None = None,
    msms_library: Path | str | None = None,
    mzrt_library: Path | str | None = None,
    raw_root: Path | str | None = None,
    config: StudyConfig | None = None,
) -> dict[str, Any]:
    """Run Stage 2 study analysis directly on Stage 1 extracted feature tables."""
    t0 = time.perf_counter()
    cfg = config or StudyConfig()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    input_list = [Path(p) for p in inputs]

    eff_raw_root = Path(raw_root) if raw_root is not None else cfg.raw_root
    eff_raw_dir = cfg.raw_dir or cfg.gapfill_config.raw_dir

    # Step 1: Cohort partitioning + RT correction + alignment
    # Defer cross-sample ion network to dedicated group_study() so GroupConfig
    # (quant_field, MS2-ISF verification, tolerances) is always honored cleanly.
    run_group_stage = cfg.run_group and cfg.align_config.refine_ion_network
    al_cfg = replace(
        cfg.align_config,
        refine_ion_network=False,
        raw_root=cfg.align_config.raw_root or eff_raw_root,
        raw_dir=cfg.align_config.raw_dir or eff_raw_dir,
    )
    align_summary = align_inputs(
        input_list,
        out_root,
        manifest=manifest,
        sample_table=sample_table,
        config=al_cfg,
    )

    # Step 2: Streaming profile-aware locally-validated EIC gap filling
    gapfill_summary = None
    if cfg.run_gapfill:
        gf_workers = (
            cfg.workers
            if (cfg.gapfill_config.workers == 1 and cfg.workers > 1)
            else cfg.gapfill_config.workers
        )
        gf_cfg = replace(
            cfg.gapfill_config,
            workers=gf_workers,
            raw_root=cfg.gapfill_config.raw_root or eff_raw_root,
            raw_dir=cfg.gapfill_config.raw_dir or eff_raw_dir,
        )
        gapfill_summary = gapfill_study(out_root, config=gf_cfg)

    # Step 3: Cross-sample ion network + blank fold-change (post-gapfill when gapfill ran)
    group_summary = None
    if run_group_stage:
        grp_rt = (
            cfg.align_config.group_rt_tol_seconds
            if cfg.group_config.rt_tol_seconds == 3.0
            and cfg.align_config.group_rt_tol_seconds != 3.0
            else cfg.group_config.rt_tol_seconds
        )
        grp_cfg = replace(
            cfg.group_config,
            rt_tol_seconds=grp_rt,
            raw_root=cfg.group_config.raw_root or eff_raw_root,
            raw_dir=cfg.group_config.raw_dir or eff_raw_dir,
        )
        group_summary = group_study(out_root, config=grp_cfg)

    # Step 4: Verified QC-RLSC drift/batch correction -> float64 sample normalization
    norm_summary = None
    if cfg.run_normalize:
        norm_summary = normalize_study(
            out_root,
            config=cfg.normalize_config,
            sample_table=sample_table,
        )

    # Step 5: Exact-match MS/MS identity and/or m/z-RT annotation (if library provided)
    annotate_summary = None
    if msms_library is not None or mzrt_library is not None:
        ann_cfg = replace(
            cfg.annotate_config,
            raw_root=cfg.annotate_config.raw_root or eff_raw_root,
            raw_dir=cfg.annotate_config.raw_dir or eff_raw_dir,
        )
        annotate_summary = annotate_study(
            out_root,
            msms_library=msms_library,
            mzrt_library=mzrt_library,
            config=ann_cfg,
        )

    # Step 6: Pure NumPy/SciPy SVD PCA + optional verified group statistics
    stats_summary = None
    if cfg.run_stats:
        stats_summary = stats_study(
            out_root,
            config=cfg.stats_config,
            sample_table=sample_table,
        )

    elapsed = time.perf_counter() - t0
    study_summary = {
        "study_schema_version": STUDY_SCHEMA_VERSION,
        "software": "masscubex",
        "version": __version__,
        "stage": "study",
        "output_dir": str(out_root),
        "alignment": align_summary,
        "gapfill": gapfill_summary,
        "ion_network": group_summary,
        "normalization": norm_summary,
        "annotation": annotate_summary,
        "statistics": stats_summary,
        "elapsed_seconds": round(elapsed, 4),
    }

    top_meta_path = out_root / "workflow_metadata.json"
    top_meta = read_json(top_meta_path) if top_meta_path.is_file() else {}
    top_meta["study"] = {
        "n_cohorts": align_summary["n_cohorts"],
        "run_gapfill": cfg.run_gapfill,
        "run_group": cfg.run_group,
        "run_normalize": cfg.run_normalize,
        "run_annotate": bool(msms_library or mzrt_library),
        "run_stats": cfg.run_stats,
        "elapsed_seconds": round(elapsed, 4),
    }
    write_json_atomic(top_meta_path, top_meta)
    return study_summary


def run_workflow(
    inputs: Iterable[Path | str],
    output_dir: Path | str,
    *,
    manifest: Path | str | None = None,
    from_extracted: bool = False,
    extract_dir: Path | str | None = None,
    sample_table: Path | str | None = None,
    msms_library: Path | str | None = None,
    mzrt_library: Path | str | None = None,
    raw_root: Path | str | None = None,
    config: WorkflowConfig | None = None,
) -> dict[str, Any]:
    """Run Stage 1 extraction (unless ``from_extracted=True``) followed by Stage 2 ``run_study``."""
    t0 = time.perf_counter()
    cfg = config or WorkflowConfig()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    input_list = [Path(p) for p in inputs]

    extract_summary: dict[str, Any] | None = None
    if not from_extracted:
        from .cli import iter_inputs, run_batch

        ex_dir = Path(extract_dir).resolve() if extract_dir is not None else (out_root / "_extracted")
        ex_dir.mkdir(parents=True, exist_ok=True)
        ex_cfg = replace(
            cfg.extract_config,
            include_peak_area=True,
            include_gaussian_similarity=True,
        )
        t_ex0 = time.perf_counter()
        report_root = ex_dir / "reports"
        options = {
            "inputs": [str(p) for p in input_list],
            "manifest": str(manifest) if manifest else None,
            "output_dir": str(ex_dir),
            "workers": cfg.workers,
            "executor": cfg.executor,
            "output_format": "parquet",
            "resume": cfg.resume_extract and not cfg.overwrite_extract,
            "overwrite": cfg.overwrite_extract,
        }
        extracted_tables: list[Path | str] = []
        with BatchReport(report_root, ex_cfg, options) as report:
            with closing(
                run_batch(
                    iter_inputs([str(p) for p in input_list], str(manifest) if manifest else None),
                    ex_dir,
                    ex_cfg,
                    workers=cfg.workers,
                    executor=cfg.executor,
                    output_format="parquet",
                    resume=cfg.resume_extract and not cfg.overwrite_extract,
                    overwrite=cfg.overwrite_extract,
                )
            ) as results:
                for res in results:
                    report.record(res)
                    out_p = res.get("output") if isinstance(res, dict) else None
                    if out_p and Path(out_p).is_file():
                        extracted_tables.append(Path(out_p))
            if report.counts["total"] == 0:
                raise ValueError("No supported mzML/mzXML input files found")
            extract_summary = {
                "extract_dir": str(ex_dir),
                "counts": dict(report.counts),
                "features_written": report.features_written,
                "report_summary": str(report.summary_path),
                "elapsed_seconds": round(time.perf_counter() - t_ex0, 4),
            }
        study_sources: list[Path | str] = extracted_tables if extracted_tables else [ex_dir]
        study_manifest = None
    else:
        study_sources = list(input_list)
        study_manifest = manifest

    study_cfg = StudyConfig(
        align_config=cfg.align_config,
        gapfill_config=cfg.gapfill_config,
        group_config=cfg.group_config,
        normalize_config=cfg.normalize_config,
        annotate_config=cfg.annotate_config,
        stats_config=cfg.stats_config,
        run_gapfill=cfg.run_gapfill,
        run_group=cfg.run_group,
        run_normalize=cfg.run_normalize,
        run_stats=cfg.run_stats,
        workers=cfg.workers,
        raw_root=Path(raw_root) if raw_root is not None else cfg.raw_root,
        raw_dir=cfg.raw_dir or cfg.gapfill_config.raw_dir,
    )
    study_res = run_study(
        study_sources,
        out_root,
        manifest=study_manifest,
        sample_table=sample_table,
        msms_library=msms_library,
        mzrt_library=mzrt_library,
        raw_root=raw_root,
        config=study_cfg,
    )

    elapsed = time.perf_counter() - t0
    workflow_summary = {
        "study_schema_version": STUDY_SCHEMA_VERSION,
        "software": "masscubex",
        "version": __version__,
        "output_dir": str(out_root),
        "extract": extract_summary,
        "alignment": study_res["alignment"],
        "gapfill": study_res["gapfill"],
        "ion_network": study_res["ion_network"],
        "normalization": study_res["normalization"],
        "annotation": study_res["annotation"],
        "statistics": study_res["statistics"],
        "elapsed_seconds": round(elapsed, 4),
    }

    top_meta_path = out_root / "workflow_metadata.json"
    top_meta = read_json(top_meta_path) if top_meta_path.is_file() else {}
    top_meta["workflow"] = {
        "from_extracted": from_extracted,
        "extract": extract_summary,
        "n_cohorts": study_res["alignment"]["n_cohorts"],
        "run_gapfill": cfg.run_gapfill,
        "run_group": cfg.run_group,
        "run_normalize": cfg.run_normalize,
        "run_annotate": bool(msms_library or mzrt_library),
        "run_stats": cfg.run_stats,
        "elapsed_seconds": round(elapsed, 4),
    }
    write_json_atomic(top_meta_path, top_meta)
    return workflow_summary
