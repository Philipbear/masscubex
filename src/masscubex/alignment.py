"""Fast O(N log N) polarity-strict feature alignment with RT warping, MS2 isomer
disambiguation, disjoint-cluster consolidation, and cross-sample ion networking.
"""

from __future__ import annotations

from array import array as py_array
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__
from .cohorting import CohortPlan, SliceSummary, discover_feature_tables, partition_cohorts
from .ion_network import compute_blank_fold_changes, refine_cohort_ion_network
from .ms2 import purity_weighted_ms2_scores
from .ms2_io import MS2SpectrumCache, clean_ms2_spectrum, spectral_similarity
from .native_pipeline import _get_native, native_available
from .output import iter_feature_rows
from .rt_correction import compute_cohort_rt_warps
from .study_io import (
    STUDY_SCHEMA_VERSION,
    SampleMetadataRow,
    UNQUANTIFIED_MS1_STATUSES,
    aligned_features_schema,
    aligned_observations_schema,
    arrow_dict_encode_safe,
    load_sample_table,
    make_sample_ids,
    match_sample_metadata,
    ms2_index_schema,
    normalize_polarity_str,
    read_feature_sidecar,
    resolve_raw_file,
    samples_schema,
    study_threads,
    table_from_columns,
    write_json_atomic,
    write_ms2_index_atomic,
    write_parquet_atomic,
)


@dataclass
class AlignConfig:
    cohort_mode: str = "polarity"
    rt_correction: str = "cv_gated"  # cv_gated | lowess | linear | none
    mz_tol_da: float | None = None
    mz_tol_ppm: float | None = None
    rt_tol_seconds: float | None = None
    mz_weight: float = 3.0
    rt_weight: float = 1.0
    compare_charge: bool = True
    min_samples: int = 1
    min_detection_rate: float = 0.0
    keep_ms2_singletons: bool = True
    ms2_isomer_disambiguation: bool = True
    ms2_tol_da: float = 0.02
    ms2_sim_cutoff: float = 0.65
    ms2_sim_margin: float = 0.15
    refine_ion_network: bool = True
    group_rt_tol_seconds: float = 3.0
    min_metadata_confidence: float = 0.8
    raw_root: Path | None = None
    raw_dir: Path | None = None

    def __post_init__(self):
        if self.cohort_mode not in {"auto", "polarity", "none"}:
            raise ValueError("cohort_mode must be 'auto', 'polarity', or 'none'")
        if self.rt_correction not in {"cv_gated", "lowess", "linear", "none"}:
            raise ValueError("rt_correction must be 'cv_gated', 'lowess', 'linear', or 'none'")
        if self.mz_tol_da is not None and self.mz_tol_da <= 0:
            raise ValueError("mz_tol_da must be positive")
        if self.mz_tol_ppm is not None and self.mz_tol_ppm < 0:
            raise ValueError("mz_tol_ppm must be nonnegative")
        if self.rt_tol_seconds is not None and self.rt_tol_seconds <= 0:
            raise ValueError("rt_tol_seconds must be positive")
        if self.mz_weight <= 0 or self.rt_weight <= 0:
            raise ValueError("mz_weight and rt_weight must be positive")
        if self.min_samples is not None and self.min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        if not (0.0 <= self.min_detection_rate <= 1.0):
            raise ValueError("min_detection_rate must be in [0, 1]")


_ALIGN_PARQUET_COLS = (
    "feature_id",
    "polarity",
    "mz",
    "rt_apex_seconds",
    "rt_start_seconds",
    "rt_end_seconds",
    "peak_height",
    "peak_area",
    "fwhm_seconds",
    "feature_origin",
    "ms1_quant_status",
    "ms2_scan_numbers",
    "ms2_spectrum_indices",
    "best_ms2_spectrum_index",
    "best_ms2_scan_number",
    "best_ms2_precursor_mz",
    "best_ms2_peak_count",
    "best_ms2_fragment_intensity",
    "best_ms2_precursor_purity",
    "adduct",
    "charge",
    "group_id",
    "isotope_state",
    "is_in_source_fragment",
    "ion_relations",
)


def _empty_slice_dict() -> dict[str, Any]:
    empty_f = np.empty(0, dtype=np.float64)
    return {
        "n": 0,
        "fid": np.empty(0, dtype=np.int64),
        "mz": empty_f,
        "rt_raw": empty_f,
        "rt_start_raw": empty_f,
        "rt_end_raw": empty_f,
        "h": empty_f,
        "w": empty_f,
        "area": empty_f,
        "fwhm": empty_f,
        "origin": [],
        "quant_status": [],
        "quant_ok": np.empty(0, dtype=np.bool_),
        "ms2_idx": [],
        "ms2_scan": [],
        "ms2_scans_all": [],
        "ms2_spec_idxs_all": [],
        "ms2_fallbacks": {},
        "ms2_pmz": empty_f,
        "ms2_pcnt": [],
        "ms2_fint": empty_f,
        "ms2_pif": empty_f,
        "adduct": [],
        "charge": [],
        "charge_i32": np.empty(0, dtype=np.int32),
        "group_id": [],
        "iso_state": [],
        "is_isf": [],
        "rels": [],
    }


def _load_slice_features(sl: SliceSummary) -> dict[str, Any]:
    """Load all alignment-relevant columns for one (feature_table, polarity) slice."""
    path = sl.feature_table
    pol = normalize_polarity_str(sl.polarity)
    if path.suffix.lower() == ".parquet":
        pf = pq.ParquetFile(path)
        avail = set(pf.schema_arrow.names)
        want = [c for c in _ALIGN_PARQUET_COLS if c in avail]
        tbl = pf.read(columns=want)
        cols = set(tbl.column_names)
        if "polarity" in cols:
            pvals, pidx = arrow_dict_encode_safe(tbl["polarity"])
            match_codes = [c for c, pv in enumerate(pvals) if normalize_polarity_str(pv) == pol]
            has_null = bool(np.any(pidx == -1))
            if pol == "unknown" and has_null:
                match_codes.append(-1)
            if not match_codes:
                return _empty_slice_dict()
            all_codes_cnt = len(pvals) + (1 if has_null else 0)
            if len(match_codes) == all_codes_cnt:
                sub = tbl
            else:
                sub = tbl.filter(pa.array(np.isin(pidx, match_codes)))
        else:
            sub = tbl
        n = sub.num_rows
        if n == 0:
            return _empty_slice_dict()

        def f64(name: str, default: float = np.nan) -> np.ndarray:
            if name not in cols:
                return np.full(n, default, dtype=np.float64)
            col = sub[name]
            if col.null_count == n:
                return np.full(n, default, dtype=np.float64)
            arr = col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            if not math.isnan(default):
                arr = np.where(np.isfinite(arr), arr, default)
            return np.ascontiguousarray(arr, dtype=np.float64)

        def i64_opt(name: str) -> list[int | None]:
            if name not in cols or sub[name].null_count == n:
                return [None] * n
            return sub[name].to_pylist()

        def str_opt(name: str, default: str | None = None) -> list[str | None]:
            if name not in cols or sub[name].null_count == n:
                return [default] * n
            if default is None:
                return sub[name].to_pylist()
            return [default if v is None else str(v) for v in sub[name].to_pylist()]

        mz_raw = f64("mz")
        rt_raw = f64("rt_apex_seconds")
        valid_mr = np.isfinite(mz_raw) & np.isfinite(rt_raw)
        if not np.all(valid_mr):
            sub = sub.filter(pa.array(valid_mr))
            n = sub.num_rows
            if n == 0:
                return _empty_slice_dict()
            mz = np.ascontiguousarray(mz_raw[valid_mr], dtype=np.float64)
            rt = np.ascontiguousarray(rt_raw[valid_mr], dtype=np.float64)
        else:
            mz = mz_raw
            rt = rt_raw

        fid = (
            sub["feature_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            if "feature_id" in cols
            else np.arange(1, n + 1, dtype=np.int64)
        )
        rt_start = f64("rt_start_seconds")
        rt_end = f64("rt_end_seconds")
        rt_start = np.where(np.isfinite(rt_start), rt_start, rt)
        rt_end = np.where(np.isfinite(rt_end), rt_end, rt)
        h = f64("peak_height", 0.0)
        area = f64("peak_area", np.nan)
        # If table used --quant-method peak_area without peak_height
        if "peak_height" not in cols and "peak_area" in cols:
            h = np.where(np.isfinite(area), area, 0.0)
        fwhm = f64("fwhm_seconds", np.nan)
        origin = str_opt("feature_origin", "ms1_detected")
        quant_status = str_opt("ms1_quant_status")
        ms2_idx = i64_opt("best_ms2_spectrum_index")
        ms2_scan = i64_opt("best_ms2_scan_number")
        ms2_scans_all = (
            sub["ms2_scan_numbers"].to_pylist()
            if ("ms2_scan_numbers" in cols and sub["ms2_scan_numbers"].null_count < n)
            else None
        )
        ms2_spec_idxs_all = (
            sub["ms2_spectrum_indices"].to_pylist()
            if ("ms2_spectrum_indices" in cols and sub["ms2_spectrum_indices"].null_count < n)
            else None
        )
        ms2_pmz = f64("best_ms2_precursor_mz", np.nan)
        ms2_pcnt = i64_opt("best_ms2_peak_count")
        ms2_fint = f64("best_ms2_fragment_intensity", np.nan)
        ms2_pif = f64("best_ms2_precursor_purity", np.nan)
        adduct = str_opt("adduct")
        charge = i64_opt("charge")
        if "charge" in cols and sub["charge"].null_count < n:
            ch_np = sub["charge"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            charge_i32 = np.where(np.isfinite(ch_np), np.abs(ch_np), 0.0).astype(np.int32)
        else:
            charge_i32 = np.zeros(n, dtype=np.int32)
        group_id = i64_opt("group_id")
        iso_state = str_opt("isotope_state")
        if "is_in_source_fragment" in cols and sub["is_in_source_fragment"].null_count < n:
            is_isf = [bool(v) if v is not None else False for v in sub["is_in_source_fragment"].to_pylist()]
        else:
            is_isf = [False] * n
        if "ion_relations" in cols and sub["ion_relations"].null_count < n:
            rels = sub["ion_relations"].to_pylist()
        else:
            rels = [None] * n
    else:
        rows = [
            r
            for r in iter_feature_rows(path)
            if normalize_polarity_str(r.get("polarity")) == pol
            and r.get("mz") is not None
            and r.get("rt_apex_seconds") is not None
            and math.isfinite(float(r["mz"]))
            and math.isfinite(float(r["rt_apex_seconds"]))
        ]
        n = len(rows)
        if n == 0:
            return _empty_slice_dict()
        fid = np.array([int(r.get("feature_id", i + 1)) for i, r in enumerate(rows)], dtype=np.int64)
        mz = np.array([float(r["mz"]) for r in rows], dtype=np.float64)
        rt = np.array([float(r["rt_apex_seconds"]) for r in rows], dtype=np.float64)
        rt_start = np.array(
            [float(r.get("rt_start_seconds") if r.get("rt_start_seconds") is not None else r["rt_apex_seconds"]) for r in rows],
            dtype=np.float64,
        )
        rt_end = np.array(
            [float(r.get("rt_end_seconds") if r.get("rt_end_seconds") is not None else r["rt_apex_seconds"]) for r in rows],
            dtype=np.float64,
        )
        h = np.array(
            [
                float(
                    r["peak_height"]
                    if r.get("peak_height") is not None
                    else (r["peak_area"] if r.get("peak_area") is not None else 0.0)
                )
                for r in rows
            ],
            dtype=np.float64,
        )
        h = np.where(np.isfinite(h), h, 0.0)
        area = np.array(
            [np.nan if r.get("peak_area") is None else float(r["peak_area"]) for r in rows],
            dtype=np.float64,
        )
        fwhm = np.array(
            [np.nan if r.get("fwhm_seconds") is None else float(r["fwhm_seconds"]) for r in rows],
            dtype=np.float64,
        )
        origin = [str(r.get("feature_origin") or "ms1_detected") for r in rows]
        quant_status = [
            None if r.get("ms1_quant_status") is None else str(r["ms1_quant_status"])
            for r in rows
        ]
        ms2_idx = [
            None if r.get("best_ms2_spectrum_index") is None else int(r["best_ms2_spectrum_index"])
            for r in rows
        ]
        ms2_scan = [
            None if r.get("best_ms2_scan_number") is None else int(r["best_ms2_scan_number"])
            for r in rows
        ]
        ms2_scans_all = [r.get("ms2_scan_numbers") for r in rows] if any("ms2_scan_numbers" in r for r in rows) else None
        ms2_spec_idxs_all = [r.get("ms2_spectrum_indices") for r in rows] if any("ms2_spectrum_indices" in r for r in rows) else None
        ms2_pmz = np.array(
            [np.nan if r.get("best_ms2_precursor_mz") is None else float(r["best_ms2_precursor_mz"]) for r in rows],
            dtype=np.float64,
        )
        ms2_pcnt = [
            None if r.get("best_ms2_peak_count") is None else int(r["best_ms2_peak_count"])
            for r in rows
        ]
        ms2_fint = np.array(
            [np.nan if r.get("best_ms2_fragment_intensity") is None else float(r["best_ms2_fragment_intensity"]) for r in rows],
            dtype=np.float64,
        )
        ms2_pif = np.array(
            [np.nan if r.get("best_ms2_precursor_purity") is None else float(r["best_ms2_precursor_purity"]) for r in rows],
            dtype=np.float64,
        )
        adduct = [None if r.get("adduct") is None else str(r["adduct"]) for r in rows]
        charge = [None if r.get("charge") is None else int(r["charge"]) for r in rows]
        charge_i32 = np.array(
            [abs(int(c)) if c is not None and int(c) != 0 else 0 for c in charge],
            dtype=np.int32,
        )
        group_id = [None if r.get("group_id") is None else int(r["group_id"]) for r in rows]
        iso_state = [None if r.get("isotope_state") is None else str(r["isotope_state"]) for r in rows]
        is_isf = [bool(r.get("is_in_source_fragment")) for r in rows]
        rels = [r.get("ion_relations") for r in rows]

    ms2_fallbacks: dict[int, dict[int, tuple[int | None, str | None, int | None]]] = {}
    sidecar = read_feature_sidecar(path)
    raw_fbs = sidecar.get("ms2_identifier_fallbacks") if isinstance(sidecar, dict) else None
    if isinstance(raw_fbs, list) and raw_fbs:
        for rec in raw_fbs:
            if not isinstance(rec, dict):
                continue
            rfid = rec.get("feature_id")
            rpos = rec.get("ms2_list_index")
            if rfid is None or rpos is None:
                continue
            ms2_fallbacks.setdefault(int(rfid), {})[int(rpos)] = (
                None if rec.get("scan_number") is None else int(rec["scan_number"]),
                None if rec.get("native_id") is None else str(rec["native_id"]),
                None if rec.get("spectrum_index") is None else int(rec["spectrum_index"]),
            )

    q_bad = np.array(
        [q in UNQUANTIFIED_MS1_STATUSES for q in quant_status], dtype=np.bool_
    )
    quant_ok = (~q_bad) & (h > 0.0)
    h_quant = np.where(quant_ok, h, 0.0)

    return {
        "n": n,
        "fid": fid,
        "mz": mz,
        "rt_raw": rt,
        "rt_start_raw": rt_start,
        "rt_end_raw": rt_end,
        "h": h_quant,
        "w": np.ascontiguousarray(np.sqrt(np.maximum(1.0, h_quant)), dtype=np.float64),
        "area": np.where(quant_ok, area, np.nan),
        "fwhm": fwhm,
        "origin": origin,
        "quant_status": quant_status,
        "quant_ok": quant_ok,
        "ms2_idx": ms2_idx,
        "ms2_scan": ms2_scan,
        "ms2_scans_all": ms2_scans_all,
        "ms2_spec_idxs_all": ms2_spec_idxs_all,
        "ms2_fallbacks": ms2_fallbacks,
        "ms2_pmz": ms2_pmz,
        "ms2_pcnt": ms2_pcnt,
        "ms2_fint": ms2_fint,
        "ms2_pif": ms2_pif,
        "adduct": adduct,
        "charge": charge,
        "charge_i32": charge_i32,
        "group_id": group_id,
        "iso_state": iso_state,
        "is_isf": is_isf,
        "rels": rels,
    }


def _derive_cohort_tolerances(
    slices: list[SliceSummary],
    config: AlignConfig,
) -> tuple[float, float, float | None]:
    """Auto-derive inter-file m/z tolerances from cohort sidecars (user flags override)."""
    tuned_das = [s.tuned_mz_da for s in slices if s.tuned_mz_da is not None and s.tuned_mz_da > 0]
    tuned_ppms = [s.tuned_mz_ppm for s in slices if s.tuned_mz_ppm is not None and s.tuned_mz_ppm > 0]
    tuned_fwhms = [
        s.tuned_fwhm_p50 for s in slices if s.tuned_fwhm_p50 is not None and s.tuned_fwhm_p50 > 0
    ]

    if config.mz_tol_da is not None:
        mz_da = float(config.mz_tol_da)
    elif tuned_das:
        mz_da = max(0.004, min(0.020, 1.5 * float(np.median(tuned_das))))
    else:
        mz_da = 0.005

    if config.mz_tol_ppm is not None:
        mz_ppm = float(config.mz_tol_ppm)
    elif tuned_ppms:
        mz_ppm = max(10.0, min(50.0, 1.5 * float(np.median(tuned_ppms))))
    else:
        mz_ppm = 10.0

    med_fwhm = float(np.median(tuned_fwhms)) if tuned_fwhms else None
    return mz_da, mz_ppm, med_fwhm


def _derive_rt_tolerance(
    config: AlignConfig,
    med_fwhm: float | None,
    post_warp_p90: float | None,
    per_file_fwhm: list[np.ndarray],
) -> float:
    if config.rt_tol_seconds is not None:
        return float(config.rt_tol_seconds)
    if med_fwhm is None:
        vals = [f[np.isfinite(f) & (f > 0)] for f in per_file_fwhm if f.size > 0]
        if vals:
            cat = np.concatenate(vals)
            if cat.size > 0:
                med_fwhm = float(np.median(cat))
    parts = [3.0]
    if med_fwhm is not None and math.isfinite(med_fwhm):
        parts.append(0.75 * med_fwhm)
    if post_warp_p90 is not None and math.isfinite(post_warp_p90):
        parts.append(2.5 * post_warp_p90)
    return min(30.0, max(parts))


def align_cohort(
    cohort: CohortPlan,
    output_dir: Path,
    *,
    config: AlignConfig | None = None,
    sample_lookup: dict[str, SampleMetadataRow] | None = None,
) -> dict[str, Any]:
    """Align one polarity-homogeneous, chromatographically compatible cohort."""
    t0 = time.perf_counter()
    cfg = config or AlignConfig()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    slices = cohort.slices
    n_samples = len(slices)
    if n_samples == 0:
        raise ValueError(f"Cohort {cohort.cohort_id!r} contains no slices")

    raw_resolved = [
        resolve_raw_file(s.source_file, raw_root=cfg.raw_root, raw_dir=cfg.raw_dir)
        for s in slices
    ]
    source_paths = [
        str(rp) if rp is not None else (s.source_file or "")
        for rp, s in zip(raw_resolved, slices)
    ]
    table_paths = [s.feature_table for s in slices]
    sample_ids = make_sample_ids(source_paths, table_paths)

    resolved_meta = [
        s.sample_metadata
        if s.sample_metadata is not None
        else match_sample_metadata(sample_ids[i], s.source_file, str(s.feature_table), sample_lookup)
        for i, s in enumerate(slices)
    ]
    is_qc_flags = [bool(m is not None and m.sample_type == "qc") for m in resolved_meta]
    is_blank_flags = [bool(m is not None and m.sample_type == "blank") for m in resolved_meta]

    # Load all slice feature tables (parallel across files for >= 4 samples)
    n_load_thr = min(study_threads(), n_samples) if n_samples >= 4 else 1
    if n_load_thr > 1:
        with ThreadPoolExecutor(max_workers=n_load_thr) as pool:
            loaded = list(pool.map(_load_slice_features, slices))
    else:
        loaded = [_load_slice_features(s) for s in slices]
    mz_tol_da, mz_tol_ppm, med_fwhm = _derive_cohort_tolerances(slices, cfg)

    # Step 1: RT Correction (CV-gated slope-bounded Huber-LOWESS, medoid/QC seeded)
    # Build RT anchor inputs strictly from quantifiable MS1 features so poor_ms1_peak /
    # persistent_bleed / unquantified ms2_seeded rows never corrupt RT warping.
    t_rt0 = time.perf_counter()
    rt_mzs: list[np.ndarray] = []
    rt_rts: list[np.ndarray] = []
    rt_hs: list[np.ndarray] = []
    for d in loaded:
        if d["n"] == 0:
            rt_mzs.append(d["mz"])
            rt_rts.append(d["rt_raw"])
            rt_hs.append(d["h"])
        else:
            qok = d["quant_ok"]
            if np.any(qok):
                rt_mzs.append(d["mz"][qok])
                rt_rts.append(d["rt_raw"][qok])
                rt_hs.append(d["h"][qok])
            else:
                rt_mzs.append(np.empty(0, dtype=np.float64))
                rt_rts.append(np.empty(0, dtype=np.float64))
                rt_hs.append(np.empty(0, dtype=np.float64))
    warps, rt_diag = compute_cohort_rt_warps(
        sample_ids,
        rt_mzs,
        rt_rts,
        rt_hs,
        mode=cfg.rt_correction,
        mz_tol_da=mz_tol_da,
        mz_tol_ppm=max(mz_tol_ppm, 15.0),
        is_qc=is_qc_flags,
        is_blank=is_blank_flags,
    )
    t_rt = time.perf_counter() - t_rt0

    # Apply forward RT warps to apex & peak boundaries
    for fi, d in enumerate(loaded):
        w = warps[fi]
        d["rt_corr"] = np.asarray(w.forward(d["rt_raw"]), dtype=np.float64)
        d["rt_start_corr"] = np.asarray(w.forward(d["rt_start_raw"]), dtype=np.float64)
        d["rt_end_corr"] = np.asarray(w.forward(d["rt_end_raw"]), dtype=np.float64)

    rt_tol = _derive_rt_tolerance(
        cfg,
        med_fwhm,
        rt_diag.get("post_warp_anchor_p90_abs_error_seconds"),
        [d["fwhm"] for d in loaded],
    )

    # Step 2: Fast O(N log N) Polarity-Strict 1-to-1 Alignment with Charge Guard & MS2 Disambiguation
    t_al0 = time.perf_counter()
    # Process richest non-blank files first for stable initial cluster centers
    file_order = sorted(
        range(n_samples),
        key=lambda i: (1 if is_blank_flags[i] else 0, -loaded[i]["n"], sample_ids[i]),
    )

    c_mz: list[float] = []
    c_rt: list[float] = []
    c_sum_w: list[float] = []
    c_sum_mz: list[float] = []
    c_sum_rt: list[float] = []
    c_rt_vals: list[list[float]] = []
    c_obs: list[dict[int, int]] = []  # cluster_k -> {sample_idx: local_j}
    c_charge: list[int | None] = []   # confirmed charge magnitude (1, 2, 3) when known
    c_charge_i32 = py_array("i")      # synchronized int32 buffer (0 = unknown) for zero-overhead C++ pass
    # Representative MS2 tracker per cluster: (quality_rank, sample_idx, spec_idx, precursor_mz, pif_opt)
    c_rep_ms2: list[tuple[float, int, int, float, float | None] | None] = []

    ms2_cache = MS2SpectrumCache(max_entries=32768)
    ms2_cleaned_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    ms2_file_all_indices: dict[str, set[int]] = defaultdict(set)
    for fi_idx, fd_i in enumerate(loaded):
        rp = source_paths[fi_idx]
        if rp and fd_i["n"] > 0:
            for sidx in fd_i["ms2_idx"]:
                if sidx is not None:
                    ms2_file_all_indices[rp].add(int(sidx))
    ms2_file_loaded: set[str] = set()
    ms2_disambig_checks = 0
    ms2_disambig_switches = 0
    ms2_disambig_vetoes = 0

    def _get_cleaned_ms2(
        raw_path: str, sidx: int, fallback_pmz: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        key = (raw_path, sidx)
        cached = ms2_cleaned_cache.get(key)
        if cached is not None:
            return cached
        spec = ms2_cache.get(raw_path, sidx)
        if spec is None or spec.mz.size == 0:
            return None
        pmz_use = spec.precursor_mz or fallback_pmz
        cleaned = clean_ms2_spectrum(
            spec.mz, spec.intensity, precursor_mz=pmz_use, merge_tol_da=cfg.ms2_tol_da
        )
        if len(ms2_cleaned_cache) < 32768:
            ms2_cleaned_cache[key] = cleaned
        return cleaned

    def _update_rep_ms2(k: int, fi: int, j: int, fd: dict[str, Any]) -> None:
        sidx = fd["ms2_idx"][j]
        if sidx is None or not source_paths[fi]:
            return
        fint = float(fd["ms2_fint"][j]) if math.isfinite(float(fd["ms2_fint"][j])) else 0.0
        pif_raw = float(fd["ms2_pif"][j])
        pif_opt: float | None = max(0.0, min(1.0, pif_raw)) if math.isfinite(pif_raw) else None
        pif_eff = max(0.01, pif_opt) if pif_opt is not None else 0.5
        q_rank = (pif_eff * pif_eff) * math.log1p(max(0.0, pif_eff * fint))
        pmz = float(fd["ms2_pmz"][j]) if math.isfinite(float(fd["ms2_pmz"][j])) else float(fd["mz"][j])
        cur = c_rep_ms2[k]
        if cur is None or q_rank > cur[0]:
            c_rep_ms2[k] = (q_rank, fi, int(sidx), pmz, pif_opt)

    def _is_veto_eligible_ms2(
        mz_arr: np.ndarray, pif_opt: float | None
    ) -> bool:
        # Never split/veto based on sparse (<3 clean fragments) or chimeric (PIF < 0.35) MS2
        if mz_arr.size < 3:
            return False
        if pif_opt is not None and math.isfinite(pif_opt) and pif_opt < 0.35:
            return False
        return True

    def _charge_of_obs(fd: dict[str, Any], j: int) -> int | None:
        ch = fd["charge"][j]
        return abs(int(ch)) if ch is not None and int(ch) != 0 else None

    one_vs_one_rt_guard = max(2.0, 0.40 * rt_tol)
    ext = _get_native() if native_available() else None
    use_native_align = (
        ext is not None
        and callable(getattr(ext, "align_find_candidates", None))
        and callable(getattr(ext, "align_greedy_1to1", None))
        and callable(getattr(ext, "align_merge_pairs", None))
    )

    def _inc(d: dict[Any, int], key: Any) -> None:
        d[key] = d.get(key, 0) + 1

    def _top_key(d: dict[Any, int]) -> Any:
        if not d:
            return None
        if len(d) == 1:
            return next(iter(d))
        return max(d.items(), key=lambda kv: kv[1])[0]

    for fi in file_order:
        fd = loaded[fi]
        n_f = fd["n"]
        if n_f == 0:
            continue
        mz_f = fd["mz"]
        rt_f = fd["rt_corr"]
        w_f = fd["w"]
        ch_f_l = fd["charge_i32"].tolist()
        mz_fl = mz_f.tolist()
        rt_fl = rt_f.tolist()
        w_fl = w_f.tolist()
        ms2_idx_f = fd["ms2_idx"]
        has_any_ms2_f = bool(source_paths[fi]) and any(v is not None for v in ms2_idx_f)

        if not c_mz:
            for j in range(n_f):
                w = w_fl[j]
                mj = mz_fl[j]
                rj = rt_fl[j]
                ch_v = ch_f_l[j]
                c_mz.append(mj)
                c_rt.append(rj)
                c_sum_w.append(w)
                c_sum_mz.append(mj * w)
                c_sum_rt.append(rj * w)
                c_rt_vals.append([rj])
                c_obs.append({fi: j})
                c_charge.append(ch_v if ch_v > 0 else None)
                c_charge_i32.append(ch_v)
                c_rep_ms2.append(None)
                if has_any_ms2_f and ms2_idx_f[j] is not None:
                    _update_rep_ms2(len(c_mz) - 1, fi, j, fd)
            continue

        cmz = np.asarray(c_mz, dtype=np.float64)
        crt = np.asarray(c_rt, dtype=np.float64)
        ord_c = np.argsort(cmz, kind="mergesort")
        smz = cmz[ord_c]

        # Collect candidate matches per local feature j (with MZmine m/z-weighted distance + charge guard)
        has_ms2_file = bool(
            cfg.ms2_isomer_disambiguation and source_paths[fi] and Path(source_paths[fi]).is_file()
        )
        if use_native_align:
            assert ext is not None
            cand_j_arr, cand_k_arr, cand_d_arr, cand_drt_arr = ext.align_find_candidates(
                smz,
                ord_c.astype(np.int32, copy=False),
                cmz,
                crt,
                np.frombuffer(c_charge_i32, dtype=np.int32),
                mz_f,
                rt_f,
                fd["charge_i32"],
                float(mz_tol_da),
                float(mz_tol_ppm),
                float(rt_tol),
                float(cfg.mz_weight),
                float(cfg.rt_weight),
                1 if cfg.compare_charge else 0,
            )
            ms2_bonus: dict[tuple[int, int], float] = {}
            ms2_veto: set[tuple[int, int]] = set()
            if has_ms2_file and cand_j_arr.size > 0:
                ms2_idx_f = fd["ms2_idx"]
                cj_list = cand_j_arr.tolist()
                ck_list = cand_k_arr.tolist()
                cd_list = cand_d_arr.tolist()
                cdrt_list = cand_drt_arr.tolist()
                n_cc = len(cj_list)
                ambig_js: list[tuple[int, int, list[tuple[float, float, int]]]] = []
                prefetch_reqs: dict[str, set[int]] = defaultdict(set)
                pos_c = 0
                while pos_c < n_cc:
                    j = cj_list[pos_c]
                    end_c = pos_c + 1
                    while end_c < n_cc and cj_list[end_c] == j:
                        end_c += 1
                    q_sidx = ms2_idx_f[j]
                    if q_sidx is not None:
                        cnt_j = end_c - pos_c
                        if cnt_j > 1 or cdrt_list[pos_c] > one_vs_one_rt_guard:
                            rivals_with_ms2 = [
                                ck_list[p] for p in range(pos_c, end_c) if c_rep_ms2[ck_list[p]] is not None
                            ]
                            if rivals_with_ms2:
                                opts = [
                                    (cd_list[p], cdrt_list[p], ck_list[p]) for p in range(pos_c, end_c)
                                ]
                                ambig_js.append((j, int(q_sidx), opts))
                                prefetch_reqs[source_paths[fi]].add(int(q_sidx))
                                for k in rivals_with_ms2:
                                    rep = c_rep_ms2[k]
                                    assert rep is not None
                                    rpath = source_paths[rep[1]]
                                    if rpath and Path(rpath).is_file():
                                        prefetch_reqs[rpath].add(rep[2])
                    pos_c = end_c

                if prefetch_reqs:
                    expanded_reqs: dict[str, set[int]] = {}
                    # Cap eager whole-file prefetch strictly inside ms2_cache.max_entries so LRU never thrashes!
                    cache_budget = max(0, ms2_cache.max_entries - len(ms2_cache._cache))
                    req_total = sum(len(s) for s in prefetch_reqs.values())
                    spare_budget = max(0, cache_budget - req_total)
                    if len(ms2_file_all_indices) <= 32 and spare_budget > 0:
                        for rp_all, idxs_all in ms2_file_all_indices.items():
                            if (
                                rp_all not in ms2_file_loaded
                                and len(idxs_all) <= 8192
                                and len(idxs_all) <= spare_budget
                                and Path(rp_all).is_file()
                            ):
                                expanded_reqs[rp_all] = idxs_all | prefetch_reqs.get(rp_all, set())
                                ms2_file_loaded.add(rp_all)
                                spare_budget -= len(idxs_all)
                    for rpath, idxs in prefetch_reqs.items():
                        if rpath in expanded_reqs:
                            continue
                        all_s = ms2_file_all_indices.get(rpath, set())
                        if (
                            rpath not in ms2_file_loaded
                            and 0 < len(all_s) <= 8192
                            and len(all_s) <= spare_budget
                        ):
                            expanded_reqs[rpath] = all_s | idxs
                            ms2_file_loaded.add(rpath)
                            spare_budget -= len(all_s)
                        else:
                            expanded_reqs[rpath] = idxs
                    ms2_cache.prefetch(expanded_reqs)
                    for j, q_sidx, opts in ambig_js:
                        q_clean = _get_cleaned_ms2(source_paths[fi], q_sidx, float(mz_f[j]))
                        if q_clean is None or q_clean[0].size == 0:
                            continue
                        qmz, qint = q_clean
                        q_pif_raw = float(fd["ms2_pif"][j])
                        q_pif: float | None = q_pif_raw if math.isfinite(q_pif_raw) else None
                        q_veto_ok = _is_veto_eligible_ms2(qmz, q_pif)
                        sims: list[tuple[float, float, int, bool]] = []
                        for _, _, k in opts:
                            rep = c_rep_ms2[k]
                            if rep is None:
                                continue
                            r_clean = _get_cleaned_ms2(source_paths[rep[1]], rep[2], rep[3])
                            if r_clean is None or r_clean[0].size == 0:
                                continue
                            rmz, rint = r_clean
                            ent, cos, n_pk = spectral_similarity(
                                qmz, qint, rmz, rint, tol_da=cfg.ms2_tol_da, already_cleaned=True
                            )
                            ms2_disambig_checks += 1
                            raw_sim = max(ent, cos)
                            match_score = raw_sim if n_pk >= 2 else 0.0
                            r_veto_ok = _is_veto_eligible_ms2(rmz, rep[4])
                            sims.append((match_score, raw_sim, k, r_veto_ok))
                        if not sims:
                            continue
                        if len(opts) == 1:
                            _, raw_s, k_only, r_vok = sims[0]
                            if q_veto_ok and r_vok and raw_s < 0.15:
                                ms2_veto.add((j, k_only))
                                ms2_disambig_vetoes += 1
                        else:
                            sims.sort(reverse=True)
                            best_s, _, best_k, _ = sims[0]
                            second_s = sims[1][0] if len(sims) > 1 else 0.0
                            if best_s >= cfg.ms2_sim_cutoff and (best_s - second_s) >= cfg.ms2_sim_margin:
                                nearest_k = min(opts, key=lambda x: x[0])[2]
                                if best_k != nearest_k:
                                    ms2_disambig_switches += 1
                                ms2_bonus[(j, best_k)] = -10.0
                                if q_veto_ok:
                                    for _, raw_s, k_bad, r_vok in sims[1:]:
                                        if r_vok and raw_s < 0.20:
                                            ms2_veto.add((j, k_bad))
                                            ms2_disambig_vetoes += 1
                            elif q_veto_ok and max(x[1] for x in sims) < 0.15:
                                for _, raw_s, k_bad, r_vok in sims:
                                    if r_vok and raw_s < 0.15:
                                        ms2_veto.add((j, k_bad))
                                        ms2_disambig_vetoes += 1

            if cand_j_arr.size > 0:
                if ms2_veto or ms2_bonus:
                    keep_c = np.ones(cand_j_arr.size, dtype=np.bool_)
                    eff_d = cand_d_arr.copy()
                    cj_l = cand_j_arr.tolist()
                    ck_l = cand_k_arr.tolist()
                    for idx_c in range(len(cj_l)):
                        pair_jk = (cj_l[idx_c], ck_l[idx_c])
                        if pair_jk in ms2_veto:
                            keep_c[idx_c] = False
                        elif pair_jk in ms2_bonus:
                            eff_d[idx_c] += ms2_bonus[pair_jk]
                    matched_j_arr, matched_k_arr = ext.align_greedy_1to1(
                        eff_d[keep_c], cand_j_arr[keep_c], cand_k_arr[keep_c], n_f, len(c_mz)
                    )
                else:
                    matched_j_arr, matched_k_arr = ext.align_greedy_1to1(
                        cand_d_arr, cand_j_arr, cand_k_arr, n_f, len(c_mz)
                    )
                matched_pairs = list(zip(matched_j_arr.tolist(), matched_k_arr.tolist()))
            else:
                matched_pairs = []
        else:
            by_j: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
            for j in range(n_f):
                mval = float(mz_f[j])
                rval = float(rt_f[j])
                j_ch = _charge_of_obs(fd, j)
                mtol = max(mz_tol_da, mval * mz_tol_ppm * 1e-6)
                lo = int(np.searchsorted(smz, mval - mtol, side="left"))
                hi = int(np.searchsorted(smz, mval + mtol, side="right"))
                for pos in range(lo, hi):
                    k = int(ord_c[pos])
                    if cfg.compare_charge and j_ch is not None and c_charge[k] is not None and j_ch != c_charge[k]:
                        continue
                    drt = abs(rval - float(crt[k]))
                    if drt <= rt_tol:
                        dmz = abs(mval - float(cmz[k]))
                        dist = cfg.mz_weight * (dmz / mtol) ** 2 + cfg.rt_weight * (drt / rt_tol) ** 2
                        by_j[j].append((dist, drt, k))

            ms2_bonus = {}
            ms2_veto = set()
            if has_ms2_file:
                ambig_js = []
                prefetch_reqs = defaultdict(set)
                for j, opts in by_j.items():
                    q_sidx = fd["ms2_idx"][j]
                    if q_sidx is None:
                        continue
                    rivals_with_ms2 = [k for _, _, k in opts if c_rep_ms2[k] is not None]
                    if not rivals_with_ms2:
                        continue
                    if len(opts) == 1 and opts[0][1] <= one_vs_one_rt_guard:
                        continue
                    ambig_js.append((j, int(q_sidx), opts))
                    prefetch_reqs[source_paths[fi]].add(int(q_sidx))
                    for k in rivals_with_ms2:
                        rep = c_rep_ms2[k]
                        assert rep is not None
                        rpath = source_paths[rep[1]]
                        if rpath and Path(rpath).is_file():
                            prefetch_reqs[rpath].add(rep[2])

                if prefetch_reqs:
                    expanded_reqs = {}
                    cache_budget = max(0, ms2_cache.max_entries - len(ms2_cache._cache))
                    spare_budget = max(0, cache_budget - sum(len(s) for s in prefetch_reqs.values()))
                    for rpath, idxs in prefetch_reqs.items():
                        all_s = ms2_file_all_indices.get(rpath, set())
                        if (
                            rpath not in ms2_file_loaded
                            and 0 < len(all_s) <= 8192
                            and len(all_s) <= spare_budget
                        ):
                            expanded_reqs[rpath] = all_s | idxs
                            ms2_file_loaded.add(rpath)
                            spare_budget -= len(all_s)
                        else:
                            expanded_reqs[rpath] = idxs
                    ms2_cache.prefetch(expanded_reqs)
                    for j, q_sidx, opts in ambig_js:
                        q_clean = _get_cleaned_ms2(source_paths[fi], q_sidx, float(mz_f[j]))
                        if q_clean is None or q_clean[0].size == 0:
                            continue
                        qmz, qint = q_clean
                        q_pif_raw = float(fd["ms2_pif"][j])
                        q_pif = q_pif_raw if math.isfinite(q_pif_raw) else None
                        q_veto_ok = _is_veto_eligible_ms2(qmz, q_pif)
                        sims = []
                        for _, _, k in opts:
                            rep = c_rep_ms2[k]
                            if rep is None:
                                continue
                            r_clean = _get_cleaned_ms2(source_paths[rep[1]], rep[2], rep[3])
                            if r_clean is None or r_clean[0].size == 0:
                                continue
                            rmz, rint = r_clean
                            ent, cos, n_pk = spectral_similarity(
                                qmz, qint, rmz, rint, tol_da=cfg.ms2_tol_da, already_cleaned=True
                            )
                            ms2_disambig_checks += 1
                            raw_sim = max(ent, cos)
                            match_score = raw_sim if n_pk >= 2 else 0.0
                            r_veto_ok = _is_veto_eligible_ms2(rmz, rep[4])
                            sims.append((match_score, raw_sim, k, r_veto_ok))
                        if not sims:
                            continue
                        if len(opts) == 1:
                            _, raw_s, k_only, r_vok = sims[0]
                            if q_veto_ok and r_vok and raw_s < 0.15:
                                ms2_veto.add((j, k_only))
                                ms2_disambig_vetoes += 1
                        else:
                            sims.sort(reverse=True)
                            best_s, _, best_k, _ = sims[0]
                            second_s = sims[1][0] if len(sims) > 1 else 0.0
                            if best_s >= cfg.ms2_sim_cutoff and (best_s - second_s) >= cfg.ms2_sim_margin:
                                nearest_k = min(opts, key=lambda x: x[0])[2]
                                if best_k != nearest_k:
                                    ms2_disambig_switches += 1
                                ms2_bonus[(j, best_k)] = -10.0
                                if q_veto_ok:
                                    for _, raw_s, k_bad, r_vok in sims[1:]:
                                        if r_vok and raw_s < 0.20:
                                            ms2_veto.add((j, k_bad))
                                            ms2_disambig_vetoes += 1
                            elif q_veto_ok and max(x[1] for x in sims) < 0.15:
                                for _, raw_s, k_bad, r_vok in sims:
                                    if r_vok and raw_s < 0.15:
                                        ms2_veto.add((j, k_bad))
                                        ms2_disambig_vetoes += 1

            cands = []
            for j, opts in by_j.items():
                for dist, _, k in opts:
                    if (j, k) in ms2_veto:
                        continue
                    eff_dist = dist + ms2_bonus.get((j, k), 0.0)
                    cands.append((eff_dist, j, k))
            cands.sort(key=lambda x: (x[0], x[1], x[2]))
            used_j_py: set[int] = set()
            used_k_py: set[int] = set()
            matched_pairs = []
            for _, j, k in cands:
                if j in used_j_py or k in used_k_py:
                    continue
                used_j_py.add(j)
                used_k_py.add(k)
                matched_pairs.append((j, k))

        used_j: set[int] = set()
        for j, k in matched_pairs:
            used_j.add(j)
            c_obs[k][fi] = j
            w = w_fl[j]
            mj = mz_fl[j]
            rj = rt_fl[j]
            c_sum_w[k] += w
            c_sum_mz[k] += mj * w
            c_sum_rt[k] += rj * w
            c_mz[k] = c_sum_mz[k] / c_sum_w[k]
            c_rt[k] = c_sum_rt[k] / c_sum_w[k]  # O(1) running center; exact median computed after pass
            c_rt_vals[k].append(rj)
            if c_charge_i32[k] == 0:
                ch_v = ch_f_l[j]
                if ch_v > 0:
                    c_charge[k] = ch_v
                    c_charge_i32[k] = ch_v
            if has_any_ms2_f and ms2_idx_f[j] is not None:
                _update_rep_ms2(k, fi, j, fd)

        for j in range(n_f):
            if j in used_j:
                continue
            w = w_fl[j]
            mj = mz_fl[j]
            rj = rt_fl[j]
            ch_v = ch_f_l[j]
            c_mz.append(mj)
            c_rt.append(rj)
            c_sum_w.append(w)
            c_sum_mz.append(mj * w)
            c_sum_rt.append(rj * w)
            c_rt_vals.append([rj])
            c_obs.append({fi: j})
            c_charge.append(ch_v if ch_v > 0 else None)
            c_charge_i32.append(ch_v)
            c_rep_ms2.append(None)
            if has_any_ms2_f and ms2_idx_f[j] is not None:
                _update_rep_ms2(len(c_mz) - 1, fi, j, fd)

    # Finalize exact median RTs once in O(total_observations) instead of O(F * S^2 log S)
    def _fast_median(vals: list[float]) -> float:
        m = len(vals)
        if m == 1:
            return vals[0]
        if m == 2:
            return 0.5 * (vals[0] + vals[1])
        sv = sorted(vals)
        mid = m >> 1
        return sv[mid] if (m & 1) else 0.5 * (sv[mid - 1] + sv[mid])

    for k in range(len(c_rt)):
        if c_rt_vals[k]:
            c_rt[k] = _fast_median(c_rt_vals[k])

    # Step 2b: Fixed-center global 1-to-1 reassignment pass (removes early-file ordering bias)
    if n_samples >= 3 and len(c_mz) > 1:
        cmz_fix = np.asarray(c_mz, dtype=np.float64)
        crt_fix = np.asarray(c_rt, dtype=np.float64)
        ord_fix = np.argsort(cmz_fix, kind="mergesort")
        smz_fix = cmz_fix[ord_fix]
        n_fix = len(c_mz)
        c_ch_fix_i32 = (
            np.array([0 if ch is None else int(ch) for ch in c_charge], dtype=np.int32)
            if use_native_align
            else None
        )
        ord_fix_i32 = ord_fix.astype(np.int32, copy=False)
        new_obs: list[dict[int, int]] = [{} for _ in range(n_fix)]
        for fi in range(n_samples):
            fd = loaded[fi]
            n_f = fd["n"]
            if n_f == 0:
                continue
            mz_f = fd["mz"]
            rt_f = fd["rt_corr"]
            if use_native_align:
                assert ext is not None and c_ch_fix_i32 is not None
                cj_r, ck_r, cd_r, cdrt_r = ext.align_find_candidates(
                    smz_fix,
                    ord_fix_i32,
                    cmz_fix,
                    crt_fix,
                    c_ch_fix_i32,
                    mz_f,
                    rt_f,
                    fd["charge_i32"],
                    float(mz_tol_da),
                    float(mz_tol_ppm),
                    float(rt_tol),
                    float(cfg.mz_weight),
                    float(cfg.rt_weight),
                    1 if cfg.compare_charge else 0,
                )
                if cj_r.size > 0:
                    if cfg.ms2_isomer_disambiguation and source_paths[fi] and Path(source_paths[fi]).is_file():
                        ms2_idx_f = fd["ms2_idx"]
                        rpath_fi = source_paths[fi]
                        cj_l = cj_r.tolist()
                        ck_l = ck_r.tolist()
                        cdrt_l = cdrt_r.tolist()
                        n_cr = len(cj_l)
                        # Prefetch any uncached MS2 spectra needed in Step 2b (including file 0!)
                        r2b_reqs: dict[str, set[int]] = defaultdict(set)
                        pos_p = 0
                        while pos_p < n_cr:
                            j_p = cj_l[pos_p]
                            end_p = pos_p + 1
                            while end_p < n_cr and cj_l[end_p] == j_p:
                                end_p += 1
                            q_sidx_p = ms2_idx_f[j_p]
                            if q_sidx_p is not None and (
                                (end_p - pos_p) > 1 or cdrt_l[pos_p] > one_vs_one_rt_guard
                            ):
                                has_rep = False
                                for p_r in range(pos_p, end_p):
                                    rep = c_rep_ms2[ck_l[p_r]]
                                    if rep is not None:
                                        rp_r = source_paths[rep[1]]
                                        if rp_r and Path(rp_r).is_file():
                                            has_rep = True
                                            if (rp_r, rep[2]) not in ms2_cleaned_cache:
                                                r2b_reqs[rp_r].add(rep[2])
                                if has_rep and (rpath_fi, int(q_sidx_p)) not in ms2_cleaned_cache:
                                    r2b_reqs[rpath_fi].add(int(q_sidx_p))
                            pos_p = end_p
                        if r2b_reqs:
                            ms2_cache.prefetch(r2b_reqs)
                        keep_r = np.ones(len(cj_l), dtype=np.bool_)
                        eff_r = cd_r.copy()
                        pos_r = 0
                        while pos_r < n_cr:
                            j = cj_l[pos_r]
                            end_r = pos_r + 1
                            while end_r < n_cr and cj_l[end_r] == j:
                                end_r += 1
                            q_sidx = ms2_idx_f[j]
                            cnt_j = end_r - pos_r
                            if q_sidx is not None and (cnt_j > 1 or cdrt_l[pos_r] > one_vs_one_rt_guard):
                                q_clean = _get_cleaned_ms2(rpath_fi, int(q_sidx), float(mz_f[j]))
                            else:
                                q_clean = None
                            if q_clean is not None and q_clean[0].size > 0:
                                q_pif_raw_r = float(fd["ms2_pif"][j])
                                q_pif_r: float | None = q_pif_raw_r if math.isfinite(q_pif_raw_r) else None
                                q_vok_r = _is_veto_eligible_ms2(q_clean[0], q_pif_r)
                                sims_r: list[tuple[float, float, int, bool]] = []
                                for p_r in range(pos_r, end_r):
                                    k = ck_l[p_r]
                                    rep = c_rep_ms2[k]
                                    if rep is None:
                                        continue
                                    rp_r = source_paths[rep[1]]
                                    if not rp_r or not Path(rp_r).is_file():
                                        continue
                                    r_clean = _get_cleaned_ms2(rp_r, rep[2], rep[3])
                                    if r_clean is not None and r_clean[0].size > 0:
                                        ent_r, cos_r, npk_r = spectral_similarity(
                                            q_clean[0], q_clean[1], r_clean[0], r_clean[1],
                                            tol_da=cfg.ms2_tol_da, already_cleaned=True,
                                        )
                                        raw_r = max(ent_r, cos_r)
                                        sc_r = raw_r if npk_r >= 2 else 0.0
                                        sims_r.append((sc_r, raw_r, p_r, _is_veto_eligible_ms2(r_clean[0], rep[4])))
                                if sims_r:
                                    if cnt_j == 1:
                                        _, raw_r, p_only, r_vok = sims_r[0]
                                        if q_vok_r and r_vok and raw_r < 0.15 and cdrt_l[p_only] > one_vs_one_rt_guard:
                                            keep_r[p_only] = False
                                    else:
                                        sims_r.sort(reverse=True)
                                        best_sc, _, best_pr, _ = sims_r[0]
                                        sec_sc = sims_r[1][0] if len(sims_r) > 1 else 0.0
                                        if best_sc >= cfg.ms2_sim_cutoff and (best_sc - sec_sc) >= cfg.ms2_sim_margin:
                                            eff_r[best_pr] -= 10.0 * best_sc
                                            if q_vok_r:
                                                for _, raw_r, p_bad, r_vok in sims_r[1:]:
                                                    if r_vok and raw_r < 0.20:
                                                        keep_r[p_bad] = False
                                        elif q_vok_r and max(x[1] for x in sims_r) < 0.15:
                                            for _, raw_r, p_bad, r_vok in sims_r:
                                                if r_vok and raw_r < 0.15:
                                                    keep_r[p_bad] = False
                            pos_r = end_r
                        mj_r, mk_r = ext.align_greedy_1to1(
                            eff_r[keep_r], cj_r[keep_r], ck_r[keep_r], n_f, n_fix
                        )
                    else:
                        mj_r, mk_r = ext.align_greedy_1to1(cd_r, cj_r, ck_r, n_f, n_fix)
                    used_j_r: set[int] = set()
                    for j, k in zip(mj_r.tolist(), mk_r.tolist()):
                        used_j_r.add(j)
                        new_obs[k][fi] = j
                else:
                    used_j_r = set()
            else:
                # Pure-Python Step 2b matching (identical MS2 prefetch + margin semantics)
                opts_by_j: list[tuple[int, list[tuple[float, float, int]]]] = []
                r2b_reqs_py: dict[str, set[int]] = defaultdict(set)
                rpath_fi_py = source_paths[fi]
                can_ms2_py = bool(cfg.ms2_isomer_disambiguation and rpath_fi_py and Path(rpath_fi_py).is_file())
                for j in range(n_f):
                    mval = float(mz_f[j])
                    rval = float(rt_f[j])
                    j_ch = _charge_of_obs(fd, j)
                    mtol = max(mz_tol_da, mval * mz_tol_ppm * 1e-6)
                    lo = int(np.searchsorted(smz_fix, mval - mtol, side="left"))
                    hi = int(np.searchsorted(smz_fix, mval + mtol, side="right"))
                    opts_j: list[tuple[float, float, int]] = []
                    for pos in range(lo, hi):
                        k = int(ord_fix[pos])
                        if cfg.compare_charge and j_ch is not None and c_charge[k] is not None and j_ch != c_charge[k]:
                            continue
                        drt = abs(rval - float(crt_fix[k]))
                        if drt <= rt_tol:
                            dmz = abs(mval - float(cmz_fix[k]))
                            dist = cfg.mz_weight * (dmz / mtol) ** 2 + cfg.rt_weight * (drt / rt_tol) ** 2
                            opts_j.append((dist, drt, k))
                    if not opts_j:
                        continue
                    opts_by_j.append((j, opts_j))
                    if can_ms2_py:
                        q_sidx = fd["ms2_idx"][j]
                        if q_sidx is not None and (len(opts_j) > 1 or opts_j[0][1] > one_vs_one_rt_guard):
                            has_rep = False
                            for _, _, k in opts_j:
                                rep = c_rep_ms2[k]
                                if rep is not None:
                                    rp_r = source_paths[rep[1]]
                                    if rp_r and Path(rp_r).is_file():
                                        has_rep = True
                                        if (rp_r, rep[2]) not in ms2_cleaned_cache:
                                            r2b_reqs_py[rp_r].add(rep[2])
                            if has_rep and (rpath_fi_py, int(q_sidx)) not in ms2_cleaned_cache:
                                r2b_reqs_py[rpath_fi_py].add(int(q_sidx))
                if r2b_reqs_py:
                    ms2_cache.prefetch(r2b_reqs_py)
                cands_r: list[tuple[float, int, int]] = []
                for j, opts_j in opts_by_j:
                    q_sidx = fd["ms2_idx"][j]
                    if can_ms2_py and q_sidx is not None and (len(opts_j) > 1 or opts_j[0][1] > one_vs_one_rt_guard):
                        q_clean = _get_cleaned_ms2(rpath_fi_py, int(q_sidx), float(mz_f[j]))
                    else:
                        q_clean = None
                    veto_k: set[int] = set()
                    bonus_k: dict[int, float] = {}
                    if q_clean is not None and q_clean[0].size > 0:
                        q_pif_raw_r = float(fd["ms2_pif"][j])
                        q_pif_r = q_pif_raw_r if math.isfinite(q_pif_raw_r) else None
                        q_vok_r = _is_veto_eligible_ms2(q_clean[0], q_pif_r)
                        sims_r_py: list[tuple[float, float, int, float, bool]] = []
                        for _, drt, k in opts_j:
                            rep = c_rep_ms2[k]
                            if rep is None:
                                continue
                            rp_r = source_paths[rep[1]]
                            if not rp_r or not Path(rp_r).is_file():
                                continue
                            r_clean = _get_cleaned_ms2(rp_r, rep[2], rep[3])
                            if r_clean is not None and r_clean[0].size > 0:
                                ent_r, cos_r, npk_r = spectral_similarity(
                                    q_clean[0], q_clean[1], r_clean[0], r_clean[1],
                                    tol_da=cfg.ms2_tol_da, already_cleaned=True
                                )
                                raw_r = max(ent_r, cos_r)
                                sc_r = raw_r if npk_r >= 2 else 0.0
                                sims_r_py.append((sc_r, raw_r, k, drt, _is_veto_eligible_ms2(r_clean[0], rep[4])))
                        if sims_r_py:
                            if len(opts_j) == 1:
                                _, raw_r, k_only, drt_only, r_vok = sims_r_py[0]
                                if q_vok_r and r_vok and raw_r < 0.15 and drt_only > one_vs_one_rt_guard:
                                    veto_k.add(k_only)
                            else:
                                sims_r_py.sort(reverse=True)
                                best_sc, _, best_k, _, _ = sims_r_py[0]
                                sec_sc = sims_r_py[1][0] if len(sims_r_py) > 1 else 0.0
                                if best_sc >= cfg.ms2_sim_cutoff and (best_sc - sec_sc) >= cfg.ms2_sim_margin:
                                    bonus_k[best_k] = -10.0 * best_sc
                                    if q_vok_r:
                                        for _, raw_r, k_bad, _, r_vok in sims_r_py[1:]:
                                            if r_vok and raw_r < 0.20:
                                                veto_k.add(k_bad)
                                elif q_vok_r and max(x[1] for x in sims_r_py) < 0.15:
                                    for _, raw_r, k_bad, _, r_vok in sims_r_py:
                                        if r_vok and raw_r < 0.15:
                                            veto_k.add(k_bad)
                    for dist, _, k in opts_j:
                        if k in veto_k:
                            continue
                        cands_r.append((dist + bonus_k.get(k, 0.0), j, k))
                cands_r.sort(key=lambda x: (x[0], x[1], x[2]))
                used_j_r = set()
                used_k_r: set[int] = set()
                for _, j, k in cands_r:
                    if j in used_j_r or k in used_k_r:
                        continue
                    used_j_r.add(j)
                    used_k_r.add(k)
                    new_obs[k][fi] = j
            # Keep any unassigned feature in its original cluster if unoccupied, else new cluster
            for j in range(n_f):
                if j in used_j_r:
                    continue
                new_obs.append({fi: j})
                c_mz.append(float(mz_f[j]))
                c_rt.append(float(rt_f[j]))
                c_sum_w.append(0.0)
                c_sum_mz.append(0.0)
                c_sum_rt.append(0.0)
                c_rt_vals.append([])
                c_charge.append(_charge_of_obs(fd, j))
                c_rep_ms2.append(None)

        # Recompute cluster summaries cleanly from non-empty reassigned clusters
        c_obs = []
        c_mz = []
        c_rt = []
        c_sum_w = []
        c_sum_mz = []
        c_rt_vals = []
        c_charge = []
        c_rep_ms2 = []
        # Pre-extract per-file Python lists once to avoid repeated NumPy scalar boxing inside inner loop
        ld_w = [d["w"].tolist() if d["n"] > 0 else [] for d in loaded]
        ld_mz = [d["mz"].tolist() if d["n"] > 0 else [] for d in loaded]
        ld_rtc = [d["rt_corr"].tolist() if d["n"] > 0 else [] for d in loaded]
        ld_ch = [d["charge_i32"].tolist() if d["n"] > 0 else [] for d in loaded]
        ld_ms2i = [d["ms2_idx"] if d["n"] > 0 else [] for d in loaded]
        ld_has_ms2 = [
            bool(source_paths[fi_m]) and any(v is not None for v in ld_ms2i[fi_m])
            for fi_m in range(n_samples)
        ]
        for ob in new_obs:
            if not ob:
                continue
            sw = 0.0
            sm = 0.0
            rts_k = []
            ch_votes: dict[int, int] = {}
            k_new = len(c_obs)
            c_obs.append(ob)
            c_rep_ms2.append(None)
            for fi_m, j_m in ob.items():
                w = ld_w[fi_m][j_m]
                sw += w
                sm += ld_mz[fi_m][j_m] * w
                rts_k.append(ld_rtc[fi_m][j_m])
                ch_m = ld_ch[fi_m][j_m]
                if ch_m > 0:
                    ch_votes[ch_m] = ch_votes.get(ch_m, 0) + 1
                if ld_has_ms2[fi_m] and ld_ms2i[fi_m][j_m] is not None:
                    _update_rep_ms2(k_new, fi_m, j_m, loaded[fi_m])
            c_sum_w.append(sw)
            c_sum_mz.append(sm)
            c_mz.append(sm / sw if sw > 0.0 else 0.0)
            c_rt_vals.append(rts_k)
            c_rt.append(_fast_median(rts_k))
            c_charge.append(_top_key(ch_votes))

    # Step 3: Disjoint-cluster merge pass (eliminates order-induced split clusters)
    n_raw_clusters = len(c_mz)
    merged_count = 0
    if n_raw_clusters > 1:
        cmz = np.asarray(c_mz, dtype=np.float64)
        crt = np.asarray(c_rt, dtype=np.float64)
        ord_c = np.argsort(cmz, kind="mergesort")
        smz = cmz[ord_c]
        alive = np.ones(n_raw_clusters, dtype=np.bool_)
        if use_native_align:
            assert ext is not None
            c_ch_m_i32 = np.array([0 if ch is None else int(ch) for ch in c_charge], dtype=np.int32)
            mp_d, mp_k1, mp_k2 = ext.align_merge_pairs(
                smz,
                ord_c.astype(np.int32, copy=False),
                cmz,
                crt,
                c_ch_m_i32,
                float(mz_tol_da),
                float(mz_tol_ppm),
                float(rt_tol),
                float(cfg.mz_weight),
                float(cfg.rt_weight),
                1 if cfg.compare_charge else 0,
            )
            merge_pairs = list(zip(mp_d.tolist(), mp_k1.tolist(), mp_k2.tolist()))
        else:
            merge_pairs = []
            for pos_i in range(n_raw_clusters):
                k1 = int(ord_c[pos_i])
                mtol = max(mz_tol_da, float(cmz[k1]) * mz_tol_ppm * 1e-6)
                pos_j = pos_i + 1
                while pos_j < n_raw_clusters and float(smz[pos_j] - smz[pos_i]) <= mtol:
                    k2 = int(ord_c[pos_j])
                    pos_j += 1
                    if cfg.compare_charge and c_charge[k1] is not None and c_charge[k2] is not None and c_charge[k1] != c_charge[k2]:
                        continue
                    drt = abs(float(crt[k1] - crt[k2]))
                    if drt <= 0.75 * rt_tol:
                        dmz = abs(float(cmz[k1] - cmz[k2]))
                        merge_pairs.append(
                            (cfg.mz_weight * (dmz / mtol) ** 2 + cfg.rt_weight * (drt / rt_tol) ** 2, k1, k2)
                        )
            merge_pairs.sort()
        # Prefetch representative MS2 spectra for candidate disjoint merges when both have MS2
        if cfg.ms2_isomer_disambiguation and merge_pairs:
            merge_reqs: dict[str, set[int]] = defaultdict(set)
            for _, k1, k2 in merge_pairs:
                if not c_obs[k1].keys().isdisjoint(c_obs[k2].keys()):
                    continue
                rep1 = c_rep_ms2[k1]
                rep2 = c_rep_ms2[k2]
                if rep1 is not None and rep2 is not None:
                    p1, p2 = source_paths[rep1[1]], source_paths[rep2[1]]
                    if p1 and p2 and Path(p1).is_file() and Path(p2).is_file():
                        merge_reqs[p1].add(rep1[2])
                        merge_reqs[p2].add(rep2[2])
            if merge_reqs:
                ms2_cache.prefetch(merge_reqs)

        for _, k1, k2 in merge_pairs:
            if not alive[k1] or not alive[k2]:
                continue
            if (
                cfg.compare_charge
                and c_charge[k1] is not None
                and c_charge[k2] is not None
                and c_charge[k1] != c_charge[k2]
            ):
                continue
            if c_obs[k1].keys().isdisjoint(c_obs[k2].keys()):
                # Guard: never merge two disjoint clusters whose rich MS2 spectra contradict each other
                if cfg.ms2_isomer_disambiguation and c_rep_ms2[k1] is not None and c_rep_ms2[k2] is not None:
                    rep1 = c_rep_ms2[k1]
                    rep2 = c_rep_ms2[k2]
                    assert rep1 is not None and rep2 is not None
                    p1, p2 = source_paths[rep1[1]], source_paths[rep2[1]]
                    if p1 and p2 and Path(p1).is_file() and Path(p2).is_file():
                        c1 = _get_cleaned_ms2(p1, rep1[2], rep1[3])
                        c2 = _get_cleaned_ms2(p2, rep2[2], rep2[3])
                        if (
                            c1 is not None
                            and c2 is not None
                            and _is_veto_eligible_ms2(c1[0], rep1[4])
                            and _is_veto_eligible_ms2(c2[0], rep2[4])
                        ):
                            ent_m, cos_m, _ = spectral_similarity(
                                c1[0], c1[1], c2[0], c2[1], tol_da=cfg.ms2_tol_da, already_cleaned=True
                            )
                            ms2_disambig_checks += 1
                            if max(ent_m, cos_m) < 0.15:
                                continue
                # Merge smaller into larger
                if len(c_obs[k2]) > len(c_obs[k1]):
                    k1, k2 = k2, k1
                c_obs[k1].update(c_obs[k2])
                c_sum_w[k1] += c_sum_w[k2]
                c_sum_mz[k1] += c_sum_mz[k2]
                c_mz[k1] = c_sum_mz[k1] / c_sum_w[k1]
                c_rt_vals[k1].extend(c_rt_vals[k2])
                c_rt[k1] = float(np.median(c_rt_vals[k1]))
                if c_charge[k1] is None and c_charge[k2] is not None:
                    c_charge[k1] = c_charge[k2]
                if c_rep_ms2[k2] is not None and (
                    c_rep_ms2[k1] is None or c_rep_ms2[k2][0] > c_rep_ms2[k1][0]
                ):
                    c_rep_ms2[k1] = c_rep_ms2[k2]
                alive[k2] = False
                merged_count += 1
        keep_raw = [k for k in range(n_raw_clusters) if alive[k]]
    else:
        keep_raw = list(range(n_raw_clusters))

    # Step 4: Prevalence filter (min_samples=1 by default; keep_ms2_singletons=True preserves MS2-bearing features even when min_samples >= 2)
    min_samp = int(cfg.min_samples) if cfg.min_samples is not None else 1
    min_req = max(min_samp, int(math.ceil(cfg.min_detection_rate * n_samples)))

    def _cluster_has_ms2(k: int) -> bool:
        if c_rep_ms2[k] is not None:
            return True
        for fi_c, j_c in c_obs[k].items():
            if loaded[fi_c]["ms2_idx"][j_c] is not None or loaded[fi_c]["ms2_scan"][j_c] is not None:
                return True
        return False

    keep_clusters = [
        k
        for k in keep_raw
        if len(c_obs[k]) >= min_req or (cfg.keep_ms2_singletons and _cluster_has_ms2(k))
    ]
    # Deterministic ordering by (consensus mz, consensus rt)
    keep_clusters.sort(key=lambda k: (c_mz[k], c_rt[k]))
    t_al = time.perf_counter() - t_al0

    n_aligned = len(keep_clusters)

    # Build dense height matrix + per-feature consensus stats + sparse observations + single-file relation aggregation
    H = np.zeros((n_aligned, n_samples), dtype=np.float64)
    cons_mz = np.empty(n_aligned, dtype=np.float64)
    cons_rt = np.empty(n_aligned, dtype=np.float64)
    cons_rt_start = np.empty(n_aligned, dtype=np.float64)
    cons_rt_end = np.empty(n_aligned, dtype=np.float64)
    cons_fwhm_arr = np.full(n_aligned, np.nan, dtype=np.float64)
    det_counts_arr = np.empty(n_aligned, dtype=np.int32)
    ms1_det_counts_arr = np.zeros(n_aligned, dtype=np.int32)
    quant_reliable_arr = np.zeros(n_aligned, dtype=np.bool_)
    med_heights_arr = np.full(n_aligned, np.nan, dtype=np.float64)
    max_heights_arr = np.full(n_aligned, np.nan, dtype=np.float64)
    med_areas_arr = np.full(n_aligned, np.nan, dtype=np.float64)
    ms2_scount: list[int] = [0] * n_aligned
    best_ms2_sid: list[str | None] = [None] * n_aligned
    best_ms2_sidx: list[int | None] = [None] * n_aligned
    best_ms2_snum: list[int | None] = [None] * n_aligned
    best_ms2_pmz: list[float | None] = [None] * n_aligned
    best_ms2_pcnt: list[int | None] = [None] * n_aligned
    best_ms2_fint: list[float | None] = [None] * n_aligned
    best_ms2_pif: list[float | None] = [None] * n_aligned
    sf_hints: list[dict[str, Any]] = []
    n_aligned_per_sample = np.zeros(n_samples, dtype=np.int64)

    # Sparse observation pre-allocated NumPy column buffers (zero 800k scalar round()/append())
    total_obs = sum(len(c_obs[k]) for k in keep_clusters)
    obs_afid_arr = np.empty(total_obs, dtype=np.int64)
    obs_sidx_arr = np.empty(total_obs, dtype=np.int32)
    obs_sfid_arr = np.empty(total_obs, dtype=np.int64)
    obs_mz_arr = np.empty(total_obs, dtype=np.float64)
    obs_rt_raw_arr = np.empty(total_obs, dtype=np.float64)
    obs_rt_corr_arr = np.empty(total_obs, dtype=np.float64)
    obs_h_arr = np.empty(total_obs, dtype=np.float64)
    obs_area_arr = np.empty(total_obs, dtype=np.float64)
    obs_ms2_seeded_arr = np.zeros(total_obs, dtype=np.int8)
    obs_qst_list: list[str | None] = [None] * total_obs
    obs_pos = 0

    # Pre-extract per-file Python lists once so the 170k-600k observation loop has zero NumPy scalar boxing!
    f_fid = [d["fid"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_mz = [d["mz"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_rtr = [d["rt_raw"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_rtc = [d["rt_corr"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_rs = [d["rt_start_corr"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_re = [d["rt_end_corr"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_h = [d["h"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_area = [d["area"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_fwhm = [d["fwhm"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_orig = [d["origin"] if d["n"] > 0 else [] for d in loaded]
    f_qst = [d["quant_status"] if d["n"] > 0 else [] for d in loaded]
    f_qok = [d["quant_ok"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_ms2i = [d["ms2_idx"] if d["n"] > 0 else [] for d in loaded]
    f_ms2s = [d["ms2_scan"] if d["n"] > 0 else [] for d in loaded]
    f_ms2s_all = [d["ms2_scans_all"] if d["n"] > 0 else None for d in loaded]
    f_ms2i_all = [d["ms2_spec_idxs_all"] if d["n"] > 0 else None for d in loaded]
    f_ms2_fb = [d["ms2_fallbacks"] if d["n"] > 0 else {} for d in loaded]
    f_ms2pmz = [d["ms2_pmz"].tolist() if d["n"] > 0 else [] for d in loaded]

    ms2_idx_rows: list[tuple[int, int | None, int | None, int, str | None]] = []
    f_ms2pc = [d["ms2_pcnt"] if d["n"] > 0 else [] for d in loaded]
    f_ms2fi = [d["ms2_fint"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_ms2pif = [d["ms2_pif"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_add = [d["adduct"] if d["n"] > 0 else [] for d in loaded]
    f_ch = [d["charge_i32"].tolist() if d["n"] > 0 else [] for d in loaded]
    f_iso = [d["iso_state"] if d["n"] > 0 else [] for d in loaded]
    f_isf = [d["is_isf"] if d["n"] > 0 else [] for d in loaded]

    # Map (sample_idx, local_feature_id) -> aligned_row_idx (0-based) for ion-relation aggregation
    local_fid_to_al: list[dict[int, tuple[int, int]]] = [{} for _ in range(n_samples)]
    need_ion = cfg.refine_ion_network

    for row_i, k in enumerate(keep_clusters):
        afid = row_i + 1
        ob = c_obs[k]
        cons_mz[row_i] = c_mz[k]
        cons_rt[row_i] = c_rt[k]

        starts_k = []
        ends_k = []
        fwhms_k = []
        hs_k = []
        areas_k = []
        adduct_votes: dict[str, int] = {}
        charge_votes: dict[int, int] = {}
        iso_votes: dict[str, int] = {}
        isf_votes = 0
        ms1_det_k = 0
        q_rel_k = False

        ms2_cands: list[tuple[int, int, float | None, float | None, int | None, float]] = []

        for fi in sorted(ob.keys()):
            j = ob[fi]
            n_aligned_per_sample[fi] += 1
            lfid = f_fid[fi][j]
            if need_ion:
                local_fid_to_al[fi][lfid] = (row_i, j)

            hv = f_h[fi][j]
            av = f_area[fi][j]
            fv = f_fwhm[fi][j]
            qst_v = f_qst[fi][j]
            if f_orig[fi][j] != "ms2_seeded":
                ms1_det_k += 1
            if f_qok[fi][j]:
                q_rel_k = True
            H[row_i, fi] = hv if hv > 0.0 else 0.0
            if hv > 0.0 and hv == hv:
                hs_k.append(hv)
            if av >= 0.0 and av == av:
                areas_k.append(av)
            if fv > 0.0 and fv == fv:
                fwhms_k.append(fv)
            if qst_v != "persistent_bleed":
                starts_k.append(f_rs[fi][j])
                ends_k.append(f_re[fi][j])

            ch_v = f_ch[fi][j]
            if ch_v > 0:
                charge_votes[ch_v] = charge_votes.get(ch_v, 0) + 1
            if need_ion:
                add_v = f_add[fi][j]
                if add_v:
                    adduct_votes[add_v] = adduct_votes.get(add_v, 0) + 1
                iso_v = f_iso[fi][j]
                if iso_v and iso_v != "M+0":
                    iso_votes[iso_v] = iso_votes.get(iso_v, 0) + 1
                if f_isf[fi][j]:
                    isf_votes += 1

            if f_ms2i[fi][j] is not None:
                fint_raw = f_ms2fi[fi][j]
                fint_opt = fint_raw if fint_raw == fint_raw else None
                pif_raw = f_ms2pif[fi][j]
                pif_opt = pif_raw if pif_raw == pif_raw else None
                ms2_cands.append((fi, j, pif_opt, fint_opt, f_ms2pc[fi][j], hv))

            # Collect every MS2 scan attached to this observation for compact USI -> feature reverse index
            snums_j = f_ms2s_all[fi][j] if f_ms2s_all[fi] is not None else None
            sidxs_j = f_ms2i_all[fi][j] if f_ms2i_all[fi] is not None else None
            fb_j = f_ms2_fb[fi].get(lfid)
            n_ms2_j = max(
                len(snums_j) if snums_j else 0,
                len(sidxs_j) if sidxs_j else 0,
                (max(fb_j) + 1) if fb_j else 0,
            )
            if n_ms2_j > 0:
                best_si_j = f_ms2i[fi][j]
                best_sn_j = f_ms2s[fi][j]
                for pos_m in range(n_ms2_j):
                    sn_m = snums_j[pos_m] if (snums_j and pos_m < len(snums_j)) else None
                    si_m = sidxs_j[pos_m] if (sidxs_j and pos_m < len(sidxs_j)) else None
                    nid_m = None
                    if fb_j and pos_m in fb_j:
                        fb_sn, fb_nid, fb_si = fb_j[pos_m]
                        if sn_m is None:
                            sn_m = fb_sn
                        if si_m is None:
                            si_m = fb_si
                        nid_m = fb_nid
                    if si_m is None and sn_m is not None and best_sn_j is not None and sn_m == best_sn_j and best_si_j is not None:
                        si_m = best_si_j
                    if si_m is not None or sn_m is not None or nid_m is not None:
                        ms2_idx_rows.append((fi, None if si_m is None else int(si_m), None if sn_m is None else int(sn_m), afid, nid_m))
            elif f_ms2i[fi][j] is not None or f_ms2s[fi][j] is not None:
                ms2_idx_rows.append((
                    fi,
                    None if f_ms2i[fi][j] is None else int(f_ms2i[fi][j]),
                    None if f_ms2s[fi][j] is None else int(f_ms2s[fi][j]),
                    afid,
                    None,
                ))

            obs_afid_arr[obs_pos] = afid
            obs_sidx_arr[obs_pos] = fi
            obs_sfid_arr[obs_pos] = lfid
            obs_mz_arr[obs_pos] = f_mz[fi][j]
            obs_rt_raw_arr[obs_pos] = f_rtr[fi][j]
            obs_rt_corr_arr[obs_pos] = f_rtc[fi][j]
            obs_h_arr[obs_pos] = hv
            obs_area_arr[obs_pos] = av
            if f_orig[fi][j] == "ms2_seeded":
                obs_ms2_seeded_arr[obs_pos] = 1
            obs_qst_list[obs_pos] = qst_v
            obs_pos += 1

        if ms2_cands:
            ms2_scount[row_i] = len(ms2_cands)
            pw_scores, has_pw = purity_weighted_ms2_scores(
                [c[2] for c in ms2_cands],
                [None] * len(ms2_cands),
                [None] * len(ms2_cands),
                [c[3] for c in ms2_cands],
                [c[4] for c in ms2_cands],
            )
            best_pos = max(
                range(len(ms2_cands)),
                key=lambda idx_c: (
                    pw_scores[idx_c] if has_pw else 0.0,
                    ms2_cands[idx_c][3] or 0.0,
                    ms2_cands[idx_c][5],
                    -ms2_cands[idx_c][0],
                ),
            )
            b_fi, b_j, b_pif, b_fint, b_pcnt, _ = ms2_cands[best_pos]
            best_ms2_sid[row_i] = sample_ids[b_fi]
            best_ms2_sidx[row_i] = int(f_ms2i[b_fi][b_j])
            best_ms2_snum[row_i] = f_ms2s[b_fi][b_j]
            pmz_v = f_ms2pmz[b_fi][b_j]
            best_ms2_pmz[row_i] = round(pmz_v, 5) if pmz_v == pmz_v else None
            best_ms2_pcnt[row_i] = b_pcnt
            best_ms2_fint[row_i] = round(b_fint, 4) if b_fint is not None else None
            best_ms2_pif[row_i] = round(b_pif, 4) if b_pif is not None else None

        cons_rt_start[row_i] = _fast_median(starts_k) if starts_k else max(0.0, cons_rt[row_i] - 5.0)
        cons_rt_end[row_i] = _fast_median(ends_k) if ends_k else (cons_rt[row_i] + 5.0)
        if fwhms_k:
            cons_fwhm_arr[row_i] = _fast_median(fwhms_k)
        det_counts_arr[row_i] = len(ob)
        ms1_det_counts_arr[row_i] = ms1_det_k
        quant_reliable_arr[row_i] = q_rel_k
        if hs_k:
            med_heights_arr[row_i] = _fast_median(hs_k)
            max_heights_arr[row_i] = max(hs_k)
        if areas_k:
            med_areas_arr[row_i] = _fast_median(areas_k)
        sf_hints.append(
            {
                "adduct": _top_key(adduct_votes) if need_ion else None,
                "charge": _top_key(charge_votes),
                "isotope_state": _top_key(iso_votes) if need_ion else None,
                "is_isf_rate": (isf_votes / float(max(1, len(ob)))) if need_ion else 0.0,
            }
        )

    cons_mz = np.round(cons_mz, 5)
    cons_rt = np.round(cons_rt, 2)
    cons_rt_start = np.round(cons_rt_start, 2)
    cons_rt_end = np.round(cons_rt_end, 2)
    det_rates_arr = np.round(det_counts_arr / float(n_samples), 6)

    # Step 5: Aggregate single-file ion_relations + group_id pairs across cohort & refine ion network
    t_ion0 = time.perf_counter()
    sf_relations: dict[tuple[int, int], Counter] = defaultdict(Counter)
    if cfg.refine_ion_network and n_aligned > 0:
        for fi in range(n_samples):
            fd = loaded[fi]
            fmap = local_fid_to_al[fi]
            has_any_rel = False
            by_gid: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for local_fid, (u, ju) in fmap.items():
                gid = fd["group_id"][ju]
                if gid is not None and gid > 0:
                    by_gid[int(gid)].append((u, ju))
                rel_list = fd["rels"][ju]
                if not rel_list:
                    continue
                has_any_rel = True
                for rel in rel_list:
                    if not isinstance(rel, dict):
                        continue
                    pfid = rel.get("partner_feature_id")
                    if pfid is None:
                        continue
                    hit = fmap.get(int(pfid))
                    if hit is None:
                        continue
                    v, _ = hit
                    if u < v:
                        rtype = str(rel.get("relation") or "")
                        if rtype == "isotope":
                            istate = str(rel.get("isotope_state") or "M+1")
                            sf_relations[(u, v)][f"isotope:{istate}"] += 1
                        elif rtype in {"adduct", "neutral_loss"}:
                            sf_relations[(u, v)][rtype] += 1
                        elif rtype == "in_source_fragment" and rel.get("ms2_supported") is not False:
                            sf_relations[(u, v)][rtype] += 1
            # Fallback when single-file extract ran with default include_ion_relations=False:
            # reconstruct isotope / ISF / co-group edges directly from default group_id + isotope_state + is_in_source_fragment!
            if not has_any_rel and by_gid:
                for members in by_gid.values():
                    if len(members) < 2:
                        continue
                    # Pick monoisotopic non-ISF base anchor in this single-file group ("M+0" is monoisotopic!)
                    roots = [
                        (u, ju)
                        for u, ju in members
                        if (not fd["iso_state"][ju] or fd["iso_state"][ju] == "M+0")
                        and not fd["is_isf"][ju]
                    ]
                    if not roots:
                        continue
                    for u, ju in members:
                        istate = fd["iso_state"][ju]
                        if istate and istate != "M+0":
                            # Link isotope to nearest lower-m/z non-isotope member in same group
                            cands_p = [
                                (abs(float(fd["mz"][ju]) - float(fd["mz"][jp])), p)
                                for p, jp in roots
                                if float(fd["mz"][jp]) < float(fd["mz"][ju])
                            ]
                            if cands_p:
                                _, p = min(cands_p)
                                pair = (p, u) if p < u else (u, p)
                                sf_relations[pair][f"isotope:{istate}"] += 1
                        elif fd["is_isf"][ju]:
                            cands_p = [
                                (-float(fd["h"][jp]), p)
                                for p, jp in roots
                                if float(fd["mz"][jp]) > float(fd["mz"][ju])
                            ]
                            if cands_p:
                                _, p = min(cands_p)
                                pair = (p, u) if p < u else (u, p)
                                sf_relations[pair]["in_source_fragment"] += 1
                    # Also record co-grouped non-isotope non-ISF pairs as single-file adduct/shape hints
                    if len(roots) >= 2:
                        for i_r in range(len(roots)):
                            for j_r in range(i_r + 1, len(roots)):
                                u_r, v_r = roots[i_r][0], roots[j_r][0]
                                pair = (u_r, v_r) if u_r < v_r else (v_r, u_r)
                                sf_relations[pair]["adduct"] += 1

        ion_cols, ion_diag = refine_cohort_ion_network(
            polarity=cohort.polarity,
            mz=cons_mz,
            rt=cons_rt,
            height_matrix=H,
            sf_relations=sf_relations,
            sf_feature_hints=sf_hints,
            mz_tol_da=mz_tol_da,
            mz_tol_ppm=mz_tol_ppm,
            rt_tol_seconds=cfg.group_rt_tol_seconds,
        )
    else:
        ion_cols = {
            "ion_group_id": [None] * n_aligned,
            "adduct": [None] * n_aligned,
            "adduct_evidence": [None] * n_aligned,
            "charge": [h.get("charge") for h in sf_hints],
            "neutral_mass": [None] * n_aligned,
            "is_isotope": [False] * n_aligned,
            "isotope_state": [None] * n_aligned,
            "is_in_source_fragment": [False] * n_aligned,
            "parent_aligned_feature_id": [None] * n_aligned,
            "ion_relation": [None] * n_aligned,
            "ion_group_confidence": [None] * n_aligned,
        }
        ion_diag = {"ion_groups": 0, "skipped": True}
    t_ion = time.perf_counter() - t_ion0

    blank_fc = compute_blank_fold_changes(H, is_blank_flags)

    # Step 6: Write compact Zstd Parquet tables + pure JSON workflow_metadata.json
    samples_cols: dict[str, list[Any]] = {
        "sample_id": sample_ids,
        "sample_index": list(range(n_samples)),
        "source_file": [sp or None for sp in source_paths],
        "feature_table": [str(s.feature_table) for s in slices],
        "polarity": [s.polarity for s in slices],
        "cohort_id": [cohort.cohort_id] * n_samples,
        "vendor": [s.vendor for s in slices],
        "instrument_model": [s.instrument_model or None for s in slices],
        "acquisition_mode": [s.acquisition_mode for s in slices],
        "n_input_features": [s.n_features for s in slices],
        "n_aligned_features": [int(n_aligned_per_sample[i]) for i in range(n_samples)],
        "rt_min_seconds": [round(s.rt_min, 2) for s in slices],
        "rt_max_seconds": [round(s.rt_max, 2) for s in slices],
        "mz_min": [round(s.mz_min, 5) for s in slices],
        "mz_max": [round(s.mz_max, 5) for s in slices],
        "rt_warp_applied": [w.applied for w in warps],
        "rt_warp_anchors": [w.n_anchors for w in warps],
        "rt_warp_mae_before": [
            None if w.cv_mae_before is None else round(w.cv_mae_before, 4) for w in warps
        ],
        "rt_warp_mae_after": [
            None if w.cv_mae_after is None else round(w.cv_mae_after, 4) for w in warps
        ],
        "sample_type": [
            m.sample_type if m is not None else None for m in resolved_meta
        ],
        "group": [
            m.group if m is not None else None for m in resolved_meta
        ],
        "batch": [
            m.batch if m is not None else None for m in resolved_meta
        ],
        "injection_order": [
            m.injection_order if m is not None else None for m in resolved_meta
        ],
        "metadata_confidence": [
            m.confidence if m is not None else None for m in resolved_meta
        ],
        "metadata_evidence": [
            m.evidence if m is not None else None for m in resolved_meta
        ],
    }

    features_cols: dict[str, Any] = {
        "aligned_feature_id": pa.array(np.arange(1, n_aligned + 1, dtype=np.int64), type=pa.int64()),
        "polarity": pa.array([cohort.polarity] * n_aligned, type=pa.string()),
        "mz": pa.array(cons_mz, type=pa.float64()),
        "rt_seconds": pa.array(cons_rt, type=pa.float64()),
        "rt_start_seconds": pa.array(cons_rt_start, type=pa.float64()),
        "rt_end_seconds": pa.array(cons_rt_end, type=pa.float64()),
        "fwhm_seconds": pa.array(
            np.round(cons_fwhm_arr, 2), mask=~np.isfinite(cons_fwhm_arr), type=pa.float64()
        ),
        "detected_count": pa.array(det_counts_arr, type=pa.int32()),
        "detected_rate": pa.array(det_rates_arr, type=pa.float64()),
        "ms1_detected_count": pa.array(ms1_det_counts_arr, type=pa.int32()),
        "quant_reliable": pa.array(quant_reliable_arr, type=pa.bool_()),
        "gapfilled_count": pa.array(np.zeros(n_aligned, dtype=np.int32), type=pa.int32()),
        "median_peak_height": pa.array(
            np.round(med_heights_arr, 4), mask=~np.isfinite(med_heights_arr), type=pa.float64()
        ),
        "max_peak_height": pa.array(
            np.round(max_heights_arr, 4), mask=~np.isfinite(max_heights_arr), type=pa.float64()
        ),
        "median_peak_area": pa.array(
            np.round(med_areas_arr, 4), mask=~np.isfinite(med_areas_arr), type=pa.float64()
        ),
        "ms2_sample_count": ms2_scount,
        "best_ms2_sample_id": best_ms2_sid,
        "best_ms2_spectrum_index": best_ms2_sidx,
        "best_ms2_scan_number": best_ms2_snum,
        "best_ms2_precursor_mz": best_ms2_pmz,
        "best_ms2_peak_count": best_ms2_pcnt,
        "best_ms2_fragment_intensity": best_ms2_fint,
        "best_ms2_precursor_purity": best_ms2_pif,
        "blank_fold_change": blank_fc,
        **ion_cols,
    }

    area_valid = np.isfinite(obs_area_arr)
    obs_cols: dict[str, Any] = {
        "aligned_feature_id": pa.array(obs_afid_arr, type=pa.int64()),
        "sample_index": pa.array(obs_sidx_arr, type=pa.int32()),
        "sample_id": pa.DictionaryArray.from_arrays(
            pa.array(obs_sidx_arr, type=pa.int32()), pa.array(sample_ids, type=pa.string())
        ).cast(pa.string()),
        "source_feature_id": pa.array(obs_sfid_arr, type=pa.int64()),
        "mz": pa.array(np.round(obs_mz_arr, 5), type=pa.float64()),
        "rt_raw_seconds": pa.array(np.round(obs_rt_raw_arr, 2), type=pa.float64()),
        "rt_corrected_seconds": pa.array(np.round(obs_rt_corr_arr, 2), type=pa.float64()),
        "peak_height": pa.array(np.round(obs_h_arr, 4), type=pa.float64()),
        "peak_area": pa.array(np.round(obs_area_arr, 4), mask=~area_valid, type=pa.float64()),
        "status": pa.DictionaryArray.from_arrays(
            pa.array(obs_ms2_seeded_arr, type=pa.int8()),
            pa.array(["ms1_detected", "ms2_seeded"], type=pa.string()),
        ).cast(pa.string()),
        "ms1_quant_status": pa.array(obs_qst_list, type=pa.string()),
    }

    write_parquet_atomic(
        output_dir / "samples.parquet", table_from_columns(samples_cols, samples_schema())
    )
    write_parquet_atomic(
        output_dir / "aligned_features.parquet",
        table_from_columns(features_cols, aligned_features_schema()),
    )
    write_parquet_atomic(
        output_dir / "aligned_observations.parquet",
        table_from_columns(obs_cols, aligned_observations_schema()),
    )

    ms2_idx_path = output_dir / "ms2_index.parquet"
    n_ms2_index_rows = len(ms2_idx_rows)
    if n_ms2_index_rows > 0:
        ms2_idx_rows.sort(
            key=lambda r: (
                r[0],
                -1 if r[1] is None else r[1],
                -1 if r[2] is None else r[2],
                r[3],
            )
        )
        has_native_id = any(r[4] is not None for r in ms2_idx_rows)
        ms2_cols: dict[str, Any] = {
            "sample_index": pa.array([r[0] for r in ms2_idx_rows], type=pa.int32()),
            "spectrum_index": pa.array([r[1] for r in ms2_idx_rows], type=pa.int32()),
            "scan_number": pa.array([r[2] for r in ms2_idx_rows], type=pa.int64()),
            "aligned_feature_id": pa.array([r[3] for r in ms2_idx_rows], type=pa.int64()),
        }
        if has_native_id:
            ms2_cols["native_id"] = pa.array([r[4] for r in ms2_idx_rows], type=pa.string())
        write_ms2_index_atomic(
            ms2_idx_path,
            table_from_columns(ms2_cols, ms2_index_schema(include_native_id=has_native_id)),
        )
    else:
        ms2_idx_path.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    metadata = {
        "study_schema_version": STUDY_SCHEMA_VERSION,
        "software": "masscubex",
        "version": __version__,
        "cohort": cohort.to_summary_dict("."),
        "alignment": {
            "n_samples": n_samples,
            "n_raw_clusters": n_raw_clusters,
            "clusters_merged": merged_count,
            "n_aligned_features": n_aligned,
            "n_observations": total_obs,
            "n_ms2_index_rows": n_ms2_index_rows,
            "mz_tol_da": round(mz_tol_da, 6),
            "mz_tol_ppm": round(mz_tol_ppm, 3),
            "rt_tol_seconds": round(rt_tol, 3),
            "min_samples_applied": min_req,
            "keep_ms2_singletons": bool(cfg.keep_ms2_singletons),
            "ms2_isomer_disambiguation_checks": ms2_disambig_checks,
            "ms2_isomer_disambiguation_switches": ms2_disambig_switches,
            "ms2_isomer_disambiguation_vetoes": ms2_disambig_vetoes,
            "rt_correction": rt_diag,
            "ion_network": ion_diag,
            "timings_seconds": {
                "rt_correction": round(t_rt, 4),
                "matching": round(t_al, 4),
                "ion_network": round(t_ion, 4),
                "total": round(elapsed, 4),
            },
        },
        "rt_warp_models": {w.sample_id: w.to_dict() for w in warps},
    }
    write_json_atomic(output_dir / "workflow_metadata.json", metadata)
    return {
        "cohort_id": cohort.cohort_id,
        "output_dir": str(output_dir),
        "polarity": cohort.polarity,
        "n_samples": n_samples,
        "n_aligned_features": n_aligned,
        "n_observations": total_obs,
        "files_warped": rt_diag.get("files_warped", 0),
        "ion_groups": ion_diag.get("ion_groups", 0),
        "elapsed_seconds": round(elapsed, 4),
    }


def align_inputs(
    inputs: Iterable[Path | str],
    output_dir: Path | str,
    *,
    manifest: Path | str | None = None,
    sample_table: Path | str | None = None,
    config: AlignConfig | None = None,
) -> dict[str, Any]:
    """Discover extracted feature tables, partition cohorts, and align each cohort cleanly."""
    t0 = time.perf_counter()
    cfg = config or AlignConfig()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    sample_lookup = (
        load_sample_table(sample_table, min_confidence=cfg.min_metadata_confidence)
        if sample_table is not None
        else None
    )
    tables = discover_feature_tables(inputs, manifest=manifest)
    if not tables:
        raise ValueError("No feature tables (.parquet/.tsv) found in inputs")

    discovery = partition_cohorts(
        tables,
        cohort_mode=cfg.cohort_mode,
        sample_lookup=sample_lookup,
        raw_root=cfg.raw_root or cfg.raw_dir,
    )
    if not discovery.cohorts:
        raise ValueError(
            f"No usable non-empty feature tables found (excluded={len(discovery.excluded)})"
        )

    cohort_results = []
    if len(discovery.cohorts) == 1:
        # Clean flat layout directly in output_dir for single-cohort studies
        c = discovery.cohorts[0]
        res = align_cohort(c, out_root, config=cfg, sample_lookup=sample_lookup)
        cohort_results.append({**c.to_summary_dict("."), **res})
        write_json_atomic(
            out_root / "cohorts.json",
            {
                "study_schema_version": STUDY_SCHEMA_VERSION,
                "cohort_mode": cfg.cohort_mode,
                "n_cohorts": 1,
                "excluded_inputs": discovery.excluded,
                "cohorts": [c.to_summary_dict(".")],
            },
        )
    else:
        manifest_entries = []
        for c in discovery.cohorts:
            rel = f"cohorts/{c.cohort_id}"
            cdir = out_root / rel
            res = align_cohort(c, cdir, config=cfg, sample_lookup=sample_lookup)
            entry = c.to_summary_dict(rel)
            entry["n_aligned_features"] = res["n_aligned_features"]
            entry["files_warped"] = res["files_warped"]
            manifest_entries.append(entry)
            cohort_results.append({**entry, **res})
        write_json_atomic(
            out_root / "cohorts.json",
            {
                "study_schema_version": STUDY_SCHEMA_VERSION,
                "cohort_mode": cfg.cohort_mode,
                "n_cohorts": len(manifest_entries),
                "excluded_inputs": discovery.excluded,
                "cohorts": manifest_entries,
            },
        )
        write_json_atomic(
            out_root / "workflow_metadata.json",
            {
                "study_schema_version": STUDY_SCHEMA_VERSION,
                "software": "masscubex",
                "version": __version__,
                "multi_cohort": True,
                "cohort_mode": cfg.cohort_mode,
                "n_cohorts": len(manifest_entries),
                "excluded_inputs": discovery.excluded,
                "cohorts": manifest_entries,
                "elapsed_seconds": round(time.perf_counter() - t0, 4),
            },
        )

    return {
        "output_dir": str(out_root),
        "n_cohorts": len(cohort_results),
        "excluded_count": len(discovery.excluded),
        "cohorts": cohort_results,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }
