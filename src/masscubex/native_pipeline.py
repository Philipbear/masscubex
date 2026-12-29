"""Optional C++17 native fast path with automatic pure-Python/Numba fallback."""

from dataclasses import dataclass
import csv
import json
import math
import os
import time

from .adducts import catalog, selected_adducts
from .output import (
    BOOLEAN_COLUMNS,
    DECIMAL_PLACES,
    FLOAT_COLUMNS,
    NESTED_COLUMNS,
    ROW_GROUP_SIZE,
    feature_columns,
    parquet_schema,
)
from .pilot_sampling import AcquisitionRange
from .tuning import POLICY_VERSION, Representative, TuningResult, derive_settings

_NATIVE_UNSET = object()
_native_ext_cache = _NATIVE_UNSET


def _is_valid_native_ext(ext) -> bool:
    """Reject PEP 420 namespace packages or partial stubs lacking compiled entry points."""
    return (
        ext is not None
        and callable(getattr(ext, "inspect_acquisition", None))
        and callable(getattr(ext, "read_and_inspect", None))
        and callable(getattr(ext, "extract_and_process", None))
    )


def _get_native():
    global _native_ext_cache
    if _native_ext_cache is _NATIVE_UNSET:
        try:
            from . import _native as ext

            _native_ext_cache = ext if _is_valid_native_ext(ext) else None
        except ImportError:
            _native_ext_cache = None
    return _native_ext_cache


def native_available() -> bool:
    """Return True when the compiled C++17 extension is loaded and enabled."""
    if os.environ.get("MASSCUBEX_PURE_PYTHON", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return False
    return _get_native() is not None


def can_use_native(config) -> bool:
    """Return True when the configuration is supported by the C++17 engine."""
    if not native_available():
        return False
    if config.noise_estimator == "consistency":
        return False
    if config.noise_layout != "bins":
        return False
    if config.tuning_mz_regions is not None:
        return False
    return True


def _decode_threads() -> int:
    raw = os.environ.get("MASSCUBEX_DECODE_THREADS", "").strip()
    if raw:
        try:
            return max(1, min(16, int(raw)))
        except ValueError:
            pass
    # Default: up to 8 parallel threads for single-file runs; multi-worker
    # batch pools pin MASSCUBEX_DECODE_THREADS=1 in worker_runtime.
    return max(1, min(8, os.cpu_count() or 1))


def _acq_from_dict(res):
    from .acquisition import AcquisitionInfo

    return AcquisitionInfo(
        mode=res["mode"],
        confidence=res["confidence"],
        evidence=res["evidence"],
        dia_families=res["dia_families"],
        vendor=res["vendor"],
        instrument_models=res["instrument_models"],
        spectra_inspected=res["spectra_inspected"],
        ms_levels=res["ms_levels"],
        inspection_complete=res["inspection_complete"],
        chromatograms_inspected=res["chromatograms_inspected"],
        non_ms_spectra_inspected=res["non_ms_spectra_inspected"],
    )


def inspect_acquisition_native(path):
    """Run streaming C++ acquisition inspection; return None to fall back to lxml."""
    if not native_available():
        return None
    try:
        res = _get_native().inspect_acquisition(str(path))
    except ValueError as error:
        raise ValueError(f"Acquisition metadata: {path}: {error}") from error
    if res is None:
        return None
    return _acq_from_dict(res)


def _build_read_opts(runtime_config, *, temp_dir):
    spill_bytes = (
        1
        if runtime_config.scan_cache_mb <= 0
        else max(1, int(runtime_config.scan_cache_mb * 1024 * 1024))
    )
    est_map = {"robust": 0, "low_tail": 1, "clipped": 2}
    inline_prof = (
        runtime_config.profile_mode == "centroid"
        and runtime_config.noise_mode != "none"
        and float(runtime_config.min_intensity) == 0.0
    )
    inline_postfilter = (
        inline_prof
        and runtime_config.noise_estimator in est_map
        and runtime_config.noise_layout == "bins"
    )
    return {
        "assume_centroid": bool(runtime_config.assume_centroid),
        "infer_ms1_representation": bool(runtime_config.infer_ms1_representation),
        "include_ms2": bool(runtime_config.associate_ms2),
        "decode_ms2": bool(runtime_config.associate_ms2),
        "sum_ms2": bool(runtime_config.associate_ms2),
        "im_collapse": runtime_config.ion_mobility_policy == "collapse",
        "decode_threads": _decode_threads(),
        "do_preprocess_ms2": bool(runtime_config.associate_ms2),
        "ms2_min_intensity": float(runtime_config.ms2_min_intensity or 0.0),
        "ms2_relative_intensity": float(runtime_config.ms2_relative_intensity),
        "centroid_mz_tolerance_da": float(runtime_config.centroid_mz_tolerance_da),
        "noise_window_da": float(runtime_config.noise_window_da),
        "profile_min_points": int(runtime_config.profile_min_points),
        "profile_gap_factor": float(runtime_config.profile_gap_factor),
        "isf_min_relative_intensity": float(runtime_config.isf_min_relative_intensity),
        "isf_max_peaks": int(runtime_config.isf_max_peaks),
        "retain_ms2_peaks": bool(
            runtime_config.associate_ms2
            and runtime_config.group_ions
            and runtime_config.group_isf
        ),
        "inline_profile_centroid": bool(inline_prof),
        "drop_raw_profile_if_no_ms2": True,
        "inline_profile_postfilter": bool(inline_postfilter),
        "noise_estimator": int(est_map.get(runtime_config.noise_estimator, 0)),
        "noise_fraction": float(runtime_config.noise_fraction),
        "noise_sigma": float(runtime_config.noise_sigma),
        "noise_clip_sigma": float(runtime_config.noise_clip_sigma),
        "noise_iterations": int(runtime_config.noise_iterations),
        "noise_min_neighbors": int(runtime_config.noise_min_neighbors),
        "min_intensity": float(runtime_config.min_intensity),
        "inline_pilot_prep": bool(inline_postfilter and runtime_config.auto_tune),
        "tuning_peak_limit": int(runtime_config.tuning_peak_limit),
        "tuning_search_da": float(runtime_config.tuning_search_da),
        "tuning_search_ppm": float(runtime_config.tuning_search_ppm),
        "tuning_mz_breaks": list(runtime_config.tuning_mz_breaks),
        "ms1_spill_bytes": spill_bytes,
        "temp_dir": str(temp_dir),
    }


def read_and_inspect_native(source, config, *, temp_dir):
    """Fused single-pass acquisition inspection and parallel binary decode.

    Returns ``None`` if the XML requires the Python ``lxml`` fallback, or
    ``(AcquisitionInfo, decoded_cap | None, read_error | None, elapsed_s)``.
    """
    ext = _get_native()
    if ext is None or not native_available():
        return None
    read_opts = _build_read_opts(config, temp_dir=temp_dir)
    started = time.perf_counter()
    try:
        res = ext.read_and_inspect(str(source), read_opts, str(config.dia_policy))
    except ValueError as error:
        raise ValueError(f"Acquisition metadata: {source}: {error}") from error
    elapsed = time.perf_counter() - started
    if res is None:
        return None
    acq_dict, decoded_cap, read_error = res
    return _acq_from_dict(acq_dict), decoded_cap, read_error, elapsed


def release_decoded_native(decoded_cap):
    """Release an owned C++ DecodedFile capsule safely."""
    if decoded_cap is None:
        return
    ext = _get_native()
    if ext is not None:
        ext.release_file(decoded_cap)


def _pol_config_dict(cfg, *, is_tuned: bool) -> dict:
    noise_mode_code = 0 if cfg.noise_mode == "none" else 1
    est_map = {"robust": 0, "low_tail": 1, "clipped": 2}
    regions = [
        (
            float(r.lower),
            None if r.upper is None else float(r.upper),
            float(r.mz_tolerance_da),
            float(r.mz_tolerance_ppm),
            float(r.ms2_mz_tolerance_da),
            float(r.ms2_mz_tolerance_ppm),
            float(r.gapfill_mz_tolerance_da),
            float(r.gapfill_mz_tolerance_ppm),
        )
        for r in cfg.mass_regions
    ]
    return {
        "mz_tolerance_ppm": float(cfg.mz_tolerance_ppm),
        "mz_tolerance_da": float(cfg.mz_tolerance_da),
        "centroid_mz_tolerance_da": float(cfg.centroid_mz_tolerance_da),
        "noise_mode": noise_mode_code,
        "noise_estimator": est_map[cfg.noise_estimator],
        "noise_fraction": float(cfg.noise_fraction),
        "noise_window_da": float(cfg.noise_window_da),
        "noise_sigma": float(cfg.noise_sigma),
        "noise_clip_sigma": float(cfg.noise_clip_sigma),
        "noise_iterations": int(cfg.noise_iterations),
        "noise_min_neighbors": int(cfg.noise_min_neighbors),
        "min_intensity": float(cfg.min_intensity),
        "min_scans": int(cfg.min_scans),
        "max_gap_scans": int(cfg.max_gap_scans),
        "max_gap_seconds": float(cfg.max_gap_seconds),
        "segment": bool(cfg.segment),
        "peak_shape_guard": bool(cfg.peak_shape_guard),
        "peak_noise_score_limit": float(cfg.peak_noise_score_limit),
        "smoothing_sigma": float(cfg.smoothing_sigma),
        "smoothing_seconds": float(cfg.smoothing_seconds),
        "peak_prominence": float(cfg.peak_prominence),
        "peak_distance": int(cfg.peak_distance),
        "peak_distance_seconds": float(cfg.peak_distance_seconds),
        "segmentation_passes": int(cfg.segmentation_passes),
        "profile_centroid": cfg.profile_mode == "centroid",
        "profile_min_points": int(cfg.profile_min_points),
        "profile_gap_factor": float(cfg.profile_gap_factor),
        "quant_peak_area": cfg.quant_method == "peak_area",
        "ms2_mz_tolerance_ppm": float(cfg.ms2_mz_tolerance_ppm),
        "ms2_mz_tolerance_da": float(cfg.ms2_mz_tolerance_da),
        "ms2_rt_tolerance": float(cfg.ms2_rt_tolerance),
        "ms2_max_isolation_width": float(cfg.ms2_max_isolation_width),
        "ms2_gapfill_rt_window": float(cfg.ms2_gapfill_rt_window),
        "ms2_seed_rt_tolerance": float(cfg.ms2_seed_rt_tolerance),
        "gapfill_mz_tolerance_ppm": float(cfg.gapfill_mz_tolerance_ppm),
        "gapfill_mz_tolerance_da": float(cfg.gapfill_mz_tolerance_da),
        "gapfill_noise_fraction": float(cfg.gapfill_noise_fraction),
        "precursor_max_age_seconds": float(cfg.precursor_max_age_seconds),
        "gapfill_max_gap_seconds": float(cfg.gapfill_max_gap_seconds),
        "group_mz_tolerance_ppm": float(cfg.group_mz_tolerance_ppm),
        "group_mz_tolerance_da": float(cfg.group_mz_tolerance_da),
        "group_eic_mz_tolerance_da": float(cfg.group_eic_mz_tolerance_da),
        "group_rt_tolerance": float(cfg.group_rt_tolerance),
        "group_min_correlation": float(cfg.group_min_correlation),
        "is_tuned": bool(is_tuned),
        "regions": regions,
    }


@dataclass(slots=True)
class _CalibMS2:
    polarity: str
    precursor_mz: float
    rt: float
    precursor_count: int = 1
    precursor_mz_source: str = "selected_ion"


class _NativeCalibMS2:
    """Zero-allocation adapter delegating _precursor_errors matching to C++."""

    __slots__ = ("_ext", "_cap")

    def __init__(self, ext, decoded_cap):
        self._ext = ext
        self._cap = decoded_cap

    def _match_precursor_residuals(self, peaks, config, polarity):
        import numpy as np

        if not peaks:
            return []
        mzs = np.fromiter((p.mz for p in peaks), dtype=np.float64, count=len(peaks))
        starts = np.fromiter((p.start for p in peaks), dtype=np.float64, count=len(peaks))
        ends = np.fromiter((p.end for p in peaks), dtype=np.float64, count=len(peaks))
        return self._ext.match_calib_precursors(
            self._cap,
            str(polarity),
            mzs,
            starts,
            ends,
            float(config.tuning_search_da),
            float(config.tuning_search_ppm),
        )


def _reservoir_intervals(all_intervals, polarity: str):
    """Apply exact tuning.py reservoir sampling when MS1 scan count > 4096."""
    import numpy as np

    n = len(all_intervals)
    if n <= 4096:
        return all_intervals
    seed = {"positive": 1, "negative": 2, "unknown": 3}[polarity]
    rng = np.random.default_rng(seed)
    res = all_intervals[:4096].copy()
    for idx in range(4096, n):
        pos = int(rng.integers(idx + 1))
        if pos < 4096:
            res[pos] = all_intervals[idx]
    return res


def calibrate_native(decoded_cap, config) -> TuningResult:
    """Run C++ pilot calibration + Python derive_settings for exact parity."""
    if not config.auto_tune:
        return TuningResult({}, {"enabled": False, "policy_version": POLICY_VERSION})
    started = time.perf_counter()
    breaks = list(config.tuning_mz_breaks)
    ext = _get_native()
    use_native_precursor_match = callable(getattr(ext, "match_calib_precursors", None))
    pilot_cfg = {
        "tuning_max_peaks": int(config.tuning_max_peaks),
        "tuning_min_gaussian_similarity": float(config.tuning_min_gaussian_similarity),
        "tuning_search_ppm": float(config.tuning_search_ppm),
        "tuning_search_da": float(config.tuning_search_da),
        "tuning_peak_limit": int(config.tuning_peak_limit),
        "tuning_block_scans": int(config.tuning_block_scans),
        "tuning_block_seconds": float(config.tuning_block_seconds),
        "centroid_mz_tolerance_da": float(config.centroid_mz_tolerance_da),
        "noise_window_da": float(config.noise_window_da),
        "profile_centroid": config.profile_mode == "centroid",
        "profile_min_points": int(config.profile_min_points),
        "profile_gap_factor": float(config.profile_gap_factor),
        "max_gap_seconds": float(config.max_gap_seconds),
        "mz_breaks": breaks,
        "n_threads": _decode_threads(),
        "skip_ms2_tuples": use_native_precursor_match,
    }
    pol_results, ms2_tuples = ext.run_pilot_calibration(decoded_cap, pilot_cfg)
    ms2_objs = (
        _NativeCalibMS2(ext, decoded_cap)
        if use_native_precursor_match
        else [_CalibMS2(pol, pmz, rt) for pol, pmz, rt in ms2_tuples]
    )
    sampling_edges = [0.0, *breaks, None]
    region_count = len(breaks) + 1

    configs, diagnostics = {}, {}
    for pres in pol_results:
        pol = pres["polarity"]
        mass_range = AcquisitionRange(
            observed_low=math.inf if pres["obs_low"] is None else pres["obs_low"],
            observed_high=-math.inf if pres["obs_high"] is None else pres["obs_high"],
            acquired_low=math.inf if pres["acq_low"] is None else pres["acq_low"],
            acquired_high=-math.inf if pres["acq_high"] is None else pres["acq_high"],
            metadata_scans=pres["metadata_scans"],
            invalid_scans=pres["invalid_scans"],
        )
        retained_per_reg = [0] * region_count
        reps = []
        for tup in pres["candidates"]:
            reps.append(Representative(*tup[:11]))
            retained_per_reg[tup[11]] += 1
        intervals = _reservoir_intervals(pres["all_intervals"], pol)
        configs[pol], info = derive_settings(
            reps, intervals, ms2_objs, config, pol, mass_range=mass_range.bounds
        )
        info.update(
            ms1_scans=pres["ms1_scans"],
            candidates=pres["total_candidates"],
            rejected_candidates=dict(sorted(pres["rejected"].items())),
            **mass_range.diagnostics(),
            retained_candidates=len(reps),
            pilot_sampling_regions=[
                {
                    "lower": low,
                    "upper": high,
                    "selected_centroids": int(pres["selected_centroids"][index]),
                    "qualified_candidates": int(pres["candidate_counts"][index]),
                    "retained_candidates": retained_per_reg[index],
                }
                for index, (low, high) in enumerate(zip(sampling_edges, sampling_edges[1:]))
            ],
        )
        diagnostics[pol] = info

    return TuningResult(
        configs,
        {
            "enabled": True,
            "policy_version": POLICY_VERSION,
            "elapsed_seconds": time.perf_counter() - started,
            "minimum_representatives": config.tuning_min_peaks,
            "peak_sampling": "strongest_per_region",
            "peak_limit_per_region": config.tuning_peak_limit,
            "candidate_limit_per_region": config.tuning_max_peaks * 10,
            "range_discovery_pass": False,
            "mass_regions": region_count,
            "mz_breaks": list(config.tuning_mz_breaks),
            "minimum_gaussian_similarity": config.tuning_min_gaussian_similarity,
            "mass_sigma": config.tuning_mass_sigma,
            "search_da": config.tuning_search_da,
            "search_ppm": config.tuning_search_ppm,
            "polarities": diagnostics,
            "effective_configs": {p: c.to_dict() for p, c in configs.items()},
        },
    )


def _adduct_tuple(ion):
    return (
        int(ion.id),
        str(ion.name),
        int(ion.charge),
        int(ion.molecules),
        float(ion.mass_shift),
        ion.kind == "neutral_loss",
    )


def run_native_pipeline_from_decoded(
    decoded_cap, t_read, temp_table, output_format, runtime_config
):
    """Run C++ calibration -> extract/MS2/group -> table write from an owned handle."""
    ext = _get_native()
    try:
        cache_info = ext.file_cache_info(decoded_cap)
        t_cal_0 = time.perf_counter()
        tuning = calibrate_native(decoded_cap, runtime_config)
        t_cal = time.perf_counter() - t_cal_0

        pol_diag = tuning.diagnostics.get("polarities", {})
        cfg_by_pol = {
            pol: _pol_config_dict(
                cfg, is_tuned=(pol_diag.get(pol, {}).get("status") == "tuned")
            )
            for pol, cfg in tuning.configs.items()
        }
        default_cfg = _pol_config_dict(runtime_config, is_tuned=False)

        rules = selected_adducts(runtime_config.adduct_ids, runtime_config.custom_adducts)
        cat = catalog()
        best_mode_map = {
            "fragment_intensity": 0,
            "precursor_intensity": 1,
            "apex": 2,
            "purity_weighted": 3,
        }
        do_eic_bleed = (
            runtime_config.noise_mode == "adaptive"
            and runtime_config.noise_estimator == "robust"
            and runtime_config.peak_shape_guard
        )
        run_opts = {
            "associate_ms2": bool(runtime_config.associate_ms2),
            "ms2_seeded_features": bool(runtime_config.ms2_seeded_features),
            "group_ions": bool(runtime_config.group_ions),
            "group_isf": bool(runtime_config.group_isf),
            "include_ion_relations": bool(runtime_config.include_ion_relations),
            "quant_peak_area": runtime_config.quant_method == "peak_area",
            "best_ms2_mode": best_mode_map[runtime_config.best_ms2],
            "group_min_correlation": float(runtime_config.group_min_correlation),
            "do_eic_bleed": bool(do_eic_bleed),
            "round_floats": output_format == "parquet",
            "consume_decoded": True,
            "n_threads": _decode_threads(),
            "adducts": [_adduct_tuple(r) for r in rules],
            "default_pos": _adduct_tuple(cat[1]),
            "default_neg": _adduct_tuple(cat[5]),
        }

        cols, stats = ext.extract_and_process(
            decoded_cap, cfg_by_pol, default_cfg, run_opts
        )
    finally:
        ext.release_file(decoded_cap)

    count = int(stats.pop("feature_count"))
    t_extract = float(stats.pop("_t_extract"))
    t_ms2_assoc = float(stats.pop("_t_ms2_assoc"))
    t_ms2_gapfill = float(stats.pop("_t_ms2_gapfill"))
    t_grouping = float(stats.pop("_t_grouping"))

    t_write_0 = time.perf_counter()
    write_native_table(temp_table, cols, count, output_format, runtime_config)
    t_write = time.perf_counter() - t_write_0

    timings = {
        "file_read_decode": t_read,
        "calibration": t_cal,
        "feature_extraction": t_extract,
        "table_write": t_write,
    }
    if runtime_config.associate_ms2:
        timings["ms2_association"] = t_ms2_assoc
        timings["ms2_gapfill"] = t_ms2_gapfill
    if runtime_config.group_ions:
        timings["ion_grouping"] = t_grouping

    scan_cache_stats = {
        "budget_bytes": int(max(0.0, runtime_config.scan_cache_mb) * 1024 * 1024),
        "peak_bytes": int(cache_info["ms1_points"]) * 16 if not cache_info["spilled"] else 0,
        "spilled_mmap": bool(cache_info["spilled"]),
        "reader_passes": 1,
        "replay_passes": 0,
        "native_single_pass": True,
    }
    return count, tuning, stats, timings, scan_cache_stats


def run_native_pipeline(source, temp_table, output_format, runtime_config, *, temp_dir):
    """Execute single-pass C++ read -> calibration -> extract/MS2/group -> table write.

    Returns ``None`` if the XML file requires the full ``lxml`` fallback (e.g.
    custom XML entities, CDATA, or DTD). Otherwise returns ``(count, tuning,
    stats, timings, scan_cache_stats)``.
    """
    read_opts = _build_read_opts(runtime_config, temp_dir=temp_dir)
    ext = _get_native()
    t_read_0 = time.perf_counter()
    try:
        decoded_cap = ext.read_file(str(source), read_opts)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error
    t_read = time.perf_counter() - t_read_0
    if decoded_cap is None:
        return None
    return run_native_pipeline_from_decoded(
        decoded_cap, t_read, temp_table, output_format, runtime_config
    )


def write_native_table(path, cols, count: int, output_format: str, config) -> int:
    """Write columnar native output to Parquet (zero-copy Arrow) or TSV."""
    if output_format == "parquet":
        _write_parquet_columns(path, cols, count, config)
    elif output_format == "tsv":
        _write_tsv_columns(path, cols, count, config)
    else:
        raise ValueError("Output format must be parquet or tsv")
    with open(path, "r+b" if os.name == "nt" else "rb") as stream:
        os.fsync(stream.fileno())
    return count


def _write_parquet_columns(path, cols, count: int, config):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = parquet_schema(config)
    categories = [field.name for field in schema if pa.types.is_string(field.type)]
    with pq.ParquetWriter(
        path, schema, compression="zstd", compression_level=3, use_dictionary=categories
    ) as writer:
        for start in range(0, count, ROW_GROUP_SIZE):
            stop = min(start + ROW_GROUP_SIZE, count)
            arrays = []
            for field in schema:
                name = field.name
                if name == "feature_id":
                    arrays.append(
                        pa.array(np.arange(start + 1, stop + 1, dtype=np.int64), type=pa.int64())
                    )
                else:
                    entry = cols[name]
                    if isinstance(entry, tuple):
                        vals, mask = entry
                        v_slice = vals[start:stop]
                        m_slice = None if mask is None else mask[start:stop]
                        arrays.append(pa.array(v_slice, mask=m_slice, type=field.type))
                    else:
                        arrays.append(pa.array(entry[start:stop], type=field.type))
            writer.write_table(pa.Table.from_arrays(arrays, schema=schema))


def _write_tsv_columns(path, cols, count: int, config):
    columns = feature_columns(config)
    col_specs = []
    for name in columns:
        if name == "feature_id":
            col_specs.append(("id", None, None, None))
        elif name in FLOAT_COLUMNS:
            vals, mask = cols[name]
            col_specs.append(("float", vals, mask, f".{DECIMAL_PLACES[name]}f"))
        elif name in BOOLEAN_COLUMNS:
            vals, mask = cols[name]
            col_specs.append(("bool", vals, mask, None))
        elif name in NESTED_COLUMNS:
            col_specs.append(("nested", cols[name], None, None))
        else:
            entry = cols[name]
            if isinstance(entry, tuple):
                col_specs.append(("int", entry[0], entry[1], None))
            else:
                col_specs.append(("str", entry, None, None))

    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for i in range(count):
            row = []
            for kind, vals, mask, fmt in col_specs:
                if kind == "id":
                    row.append(i + 1)
                elif kind == "float":
                    if mask is not None and mask[i]:
                        row.append("")
                    else:
                        row.append(format(float(vals[i]), fmt))
                elif kind == "int":
                    if mask is not None and mask[i]:
                        row.append("")
                    else:
                        row.append(int(vals[i]))
                elif kind == "bool":
                    if mask is not None and mask[i]:
                        row.append("")
                    else:
                        row.append("true" if vals[i] else "false")
                elif kind == "nested":
                    row.append(json.dumps(vals[i], separators=(",", ":"), allow_nan=False))
                else:
                    v = vals[i]
                    row.append("" if v is None else v)
            writer.writerow(row)
