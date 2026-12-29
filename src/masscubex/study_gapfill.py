"""Streaming C++17 / parallel cross-sample targeted EIC gap filling.

For each missing (aligned_feature_id, sample_index) pair in a cohort, transforms
the consensus RT window back into the sample's native raw RT coordinates using
the exact inverse RT warp model, then streams the raw mzML/mzXML MS1 scans once
to re-integrate both ``peak_height`` and ``peak_area`` (intensity * second) plus
local 100-Da-bin noise and SNR.

Uses the C++17 ``_native.extract_targeted_eics`` fast path (bounded streaming
RSS) with an exact pure-Python fallback when native code is unavailable or
``MASSCUBEX_PURE_PYTHON=1``. Never exports ``.msp`` files.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .centroid import centroid_profile
from .native_pipeline import _get_native, native_available
from .noise_regions import profile_baseline_bins
from .readers import iter_ms1
from .rt_correction import RTWarpModel
from .study_io import (
    UNQUANTIFIED_MS1_STATUSES,
    aligned_features_schema,
    aligned_observations_schema,
    arrow_dict_encode_safe,
    discover_cohort_dirs,
    read_json,
    resolve_raw_file,
    table_from_columns,
    update_parquet_columns,
    write_json_atomic,
    write_parquet_atomic,
)


@dataclass
class GapFillConfig:
    mz_tol_da: float | None = None
    mz_tol_ppm: float | None = None
    rt_margin_seconds: float = 1.5
    min_half_window_seconds: float = 2.5
    max_half_window_seconds: float = 8.0
    min_peak_height: float = 0.0
    min_scans: int = 2
    min_snr: float = 2.0
    reject_edge_clipped: bool = True
    include_not_found: bool = False  # Sparse by default: store only validated gap_filled hits
    workers: int = 1
    scan_cache_mb: float = 32.0
    raw_root: Path | None = None
    raw_dir: Path | None = None

    def __post_init__(self):
        if self.mz_tol_da is not None and self.mz_tol_da <= 0:
            raise ValueError("mz_tol_da must be positive")
        if self.mz_tol_ppm is not None and self.mz_tol_ppm < 0:
            raise ValueError("mz_tol_ppm must be nonnegative")
        if self.rt_margin_seconds < 0:
            raise ValueError("rt_margin_seconds must be nonnegative")
        if self.min_half_window_seconds <= 0 or self.max_half_window_seconds < self.min_half_window_seconds:
            raise ValueError("Invalid gapfill RT half-window bounds")
        if self.min_scans < 1:
            raise ValueError("min_scans must be >= 1")
        if self.min_snr < 0:
            raise ValueError("min_snr must be nonnegative")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")


def _integrate_targeted_scans_python(
    scans_iter,
    polarity: str,
    target_mz: np.ndarray,
    target_rad: np.ndarray,
    rt_start: np.ndarray,
    rt_end: np.ndarray,
    *,
    check_order: bool = True,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass sweep-line targeted EIC integration matching C++ extract_targeted_eics."""
    T = int(target_mz.size)
    out_h = np.zeros(T, dtype=np.float64)
    out_a = np.zeros(T, dtype=np.float64)
    out_rt = np.full(T, np.nan, dtype=np.float64)
    out_sc = np.zeros(T, dtype=np.int32)
    out_ws = np.zeros(T, dtype=np.int32)
    out_ns = np.zeros(T, dtype=np.float64)
    out_edge = np.zeros(T, dtype=np.bool_)
    if T == 0:
        return True, out_h, out_a, out_rt, out_sc, out_ws, out_ns, out_edge

    valid_mask = (
        np.isfinite(target_mz)
        & np.isfinite(target_rad)
        & (target_rad >= 0.0)
        & np.isfinite(rt_start)
        & np.isfinite(rt_end)
        & (rt_end >= rt_start)
    )
    valid_idx = np.flatnonzero(valid_mask)
    if valid_idx.size == 0:
        return True, out_h, out_a, out_rt, out_sc, out_ws, out_ns, out_edge
    t_order = valid_idx[np.argsort(rt_start[valid_idx], kind="mergesort")]
    TV = int(t_order.size)

    eic_rts: list[list[float]] = [[] for _ in range(T)]
    eic_vals: list[list[float]] = [[] for _ in range(T)]
    noise_samples: list[list[float]] = [[] for _ in range(T)]
    active: list[int] = []
    next_t = 0
    last_scan_rt = -math.inf

    def _finalize_target(idx: int) -> None:
        nv = noise_samples[idx]
        if nv:
            out_ns[idx] = float(np.median(nv))
            nv.clear()
        rts = eic_rts[idx]
        vals = eic_vals[idx]
        m = len(vals)
        out_ws[idx] = m
        if m > 0:
            best_k = 0
            apex_h = vals[0]
            for k in range(1, m):
                if vals[k] > apex_h:
                    apex_h = vals[k]
                    best_k = k
            if apex_h > 0.0:
                out_h[idx] = apex_h
                out_rt[idx] = rts[best_k]
                edge = False
                if m >= 3:
                    if best_k == 0 and rts[0] > 1.0 and vals[0] > vals[1] and vals[1] > 0.0:
                        edge = True
                    elif best_k == m - 1 and vals[m - 1] > vals[m - 2] and vals[m - 2] > 0.0:
                        edge = True
                out_edge[idx] = edge
                L = best_k
                while L > 0 and vals[L - 1] > 0.0:
                    if vals[L] < 0.5 * apex_h and vals[L - 1] > vals[L] * 1.1:
                        break
                    L -= 1
                R = best_k
                while R + 1 < m and vals[R + 1] > 0.0:
                    if vals[R] < 0.5 * apex_h and vals[R + 1] > vals[R] * 1.1:
                        break
                    R += 1
                out_sc[idx] = R - L + 1
                trap_L = (L - 1) if (L > 0 and vals[L - 1] == 0.0) else L
                trap_R = (R + 1) if (R + 1 < m and vals[R + 1] == 0.0) else R
                area = 0.0
                for k in range(trap_L + 1, trap_R + 1):
                    dt = rts[k] - rts[k - 1]
                    if dt > 0.0:
                        area += 0.5 * (vals[k - 1] + vals[k]) * dt
                out_a[idx] = area
        rts.clear()
        vals.clear()

    for scan in scans_iter:
        if scan.polarity != polarity or not math.isfinite(scan.rt):
            continue
        rt = float(scan.rt)
        if check_order and rt < last_scan_rt:
            return False, out_h, out_a, out_rt, out_sc, out_ws, out_ns, out_edge
        last_scan_rt = rt

        # Retire finished targets
        still_active = []
        for t in active:
            if rt_end[t] >= rt:
                still_active.append(t)
            else:
                _finalize_target(t)
        active = still_active

        # Activate newly eligible targets
        while next_t < TV and rt_start[t_order[next_t]] <= rt:
            t = int(t_order[next_t])
            next_t += 1
            if rt_end[t] >= rt:
                active.append(t)
        if not active:
            continue

        if scan.centroided:
            smz = np.asarray(scan.mz, dtype=np.float64)
            sy = np.asarray(scan.intensity, dtype=np.float64)
        else:
            raw_mz = np.asarray(scan.mz, dtype=np.float64)
            raw_y = np.asarray(scan.intensity, dtype=np.float64)
            base_raw = profile_baseline_bins(raw_mz, raw_y, 100.0)
            smz, sy, _ = centroid_profile(raw_mz, raw_y, base_raw, base_raw, 3, 4.0)
        sn = smz.size

        # Per-100-Da-bin 20th percentile positive noise (matches C++ exactly)
        bin_noise: dict[int, float] = {}
        if sn > 0:
            bins = np.floor(smz / 100.0).astype(np.int64)
            pos = 0
            while pos < sn:
                b = int(bins[pos])
                end = pos + 1
                while end < sn and int(bins[end]) == b:
                    end += 1
                vals = sy[pos:end]
                vals = vals[np.isfinite(vals) & (vals > 0.0)]
                if vals.size > 0:
                    q = int(0.20 * float(vals.size - 1))
                    bin_noise[b] = float(np.partition(vals, q)[q])
                pos = end

        for t in active:
            val = 0.0
            if sn > 0:
                lo = int(np.searchsorted(smz, target_mz[t] - target_rad[t], side="left"))
                hi = int(np.searchsorted(smz, target_mz[t] + target_rad[t], side="right"))
                if hi > lo:
                    win_y = sy[lo:hi]
                    fin_y = win_y[np.isfinite(win_y)]
                    if fin_y.size > 0:
                        val = float(np.max(fin_y))
                        if val < 0.0:
                            val = 0.0
            eic_rts[t].append(rt)
            eic_vals[t].append(val)
            if len(noise_samples[t]) < 32:
                bn = bin_noise.get(int(math.floor(target_mz[t] / 100.0)), 0.0)
                if bn > 0.0:
                    noise_samples[t].append(bn)

    for t in active:
        _finalize_target(t)
    return True, out_h, out_a, out_rt, out_sc, out_ws, out_ns, out_edge


def _extract_targeted_eics_python(
    raw_path: str,
    polarity: str,
    target_mz: np.ndarray,
    target_rad: np.ndarray,
    rt_start: np.ndarray,
    rt_end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python/NumPy exact reference implementation matching C++ extract_targeted_eics.

    Streams in O(1) scan memory for RT-sorted files, centroids profile MS1 scans
    identically to single-file extraction, and transparently re-reads in stable
    RT-sorted order if an input file has non-monotone MS1 retention times.
    """
    with closing(
        iter_ms1(
            raw_path,
            assume_centroid=False,
            infer_ms1_representation=True,
        )
    ) as scans:
        ok, h, a, rt, sc, ws, ns, edge = _integrate_targeted_scans_python(
            scans, polarity, target_mz, target_rad, rt_start, rt_end, check_order=True
        )
    if ok:
        return h, a, rt, sc, ws, ns, edge

    # Rare out-of-order MS1 RTs: load matching polarity scans and stable-sort by RT (matches C++)
    with closing(
        iter_ms1(
            raw_path,
            assume_centroid=False,
            infer_ms1_representation=True,
        )
    ) as scans:
        buffered = [
            s for s in scans if s.polarity == polarity and math.isfinite(s.rt)
        ]
    buffered.sort(key=lambda s: float(s.rt))
    _, h, a, rt, sc, ws, ns, edge = _integrate_targeted_scans_python(
        buffered, polarity, target_mz, target_rad, rt_start, rt_end, check_order=False
    )
    return h, a, rt, sc, ws, ns, edge


def extract_targeted_eics(
    raw_path: Path | str,
    polarity: str,
    target_mz: np.ndarray,
    target_rad: np.ndarray,
    rt_start: np.ndarray,
    rt_end: np.ndarray,
    *,
    decode_threads: int = 1,
    scan_cache_mb: float = 32.0,
    temp_dir: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream raw MS1 scans to integrate targeted EICs (C++17 fast path + Python fallback)."""
    tmz = np.ascontiguousarray(target_mz, dtype=np.float64)
    trad = np.ascontiguousarray(target_rad, dtype=np.float64)
    tr0 = np.ascontiguousarray(rt_start, dtype=np.float64)
    tr1 = np.ascontiguousarray(rt_end, dtype=np.float64)

    if native_available():
        ext = _get_native()
        if ext is not None and callable(getattr(ext, "extract_targeted_eics", None)):
            res = ext.extract_targeted_eics(
                str(raw_path),
                str(polarity),
                tmz,
                trad,
                tr0,
                tr1,
                {
                    "decode_threads": max(1, int(decode_threads)),
                    "ms1_spill_bytes": max(1, int(scan_cache_mb * 1024 * 1024)),
                    "temp_dir": str(temp_dir),
                    "im_collapse": True,
                },
            )
            if res is not None:
                return res

    return _extract_targeted_eics_python(str(raw_path), str(polarity), tmz, trad, tr0, tr1)


def _gapfill_worker(task: tuple[Any, ...]) -> tuple[int, str, str | None, dict[str, Any]]:
    (
        sample_index,
        sample_id,
        raw_path,
        polarity,
        missing_afids,
        tmz,
        trad,
        tr0,
        tr1,
        warp_dict,
        min_height,
        min_scans,
        min_snr,
        reject_edge_clipped,
        include_not_found,
        decode_threads,
        scan_cache_mb,
        temp_dir,
    ) = task
    try:
        h, area, apex_rt, sc, ws, noise, edge_clipped = extract_targeted_eics(
            raw_path,
            polarity,
            tmz,
            trad,
            tr0,
            tr1,
            decode_threads=decode_threads,
            scan_cache_mb=scan_cache_mb,
            temp_dir=temp_dir,
        )
    except Exception as exc:
        return sample_index, sample_id, f"{type(exc).__name__}: {exc}", {}

    warp = RTWarpModel.from_dict(warp_dict)
    n_targets = int(len(missing_afids))
    if n_targets == 0:
        return (
            sample_index,
            sample_id,
            None,
            {
                "n_targets": 0,
                "n_filled": 0,
                "n_rejected_scans": 0,
                "n_rejected_snr": 0,
                "n_rejected_edge": 0,
                "n_rows": 0,
            },
        )

    h = np.asarray(h, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    apex_rt = np.asarray(apex_rt, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.int32)
    ws = np.asarray(ws, dtype=np.int32)
    noise = np.asarray(noise, dtype=np.float64)
    edge_clipped = np.asarray(edge_clipped, dtype=np.bool_)

    # Vectorized exact parity with scalar if/elif rejection logic
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_snr = np.where(noise > 0.0, h / noise, np.nan)
    snr_finite = (noise > 0.0) & np.isfinite(raw_snr)
    snr_val = np.where(snr_finite, raw_snr, np.nan)

    req_scans = np.where(ws <= 4, min(min_scans, 2), min_scans)
    valid_h = np.isfinite(h) & (h > min_height)
    rej_scans_mask = valid_h & (sc < req_scans)
    rem1 = valid_h & ~rej_scans_mask
    if reject_edge_clipped:
        rej_edge_mask = rem1 & edge_clipped
    else:
        rej_edge_mask = np.zeros(n_targets, dtype=np.bool_)
    rem2 = rem1 & ~rej_edge_mask
    if min_snr > 0.0:
        rej_snr_mask = rem2 & snr_finite & (snr_val < min_snr)
    else:
        rej_snr_mask = np.zeros(n_targets, dtype=np.bool_)
    passed_mask = rem2 & ~rej_snr_mask

    n_filled = int(np.count_nonzero(passed_mask))
    n_rej_scans = int(np.count_nonzero(rej_scans_mask))
    n_rej_edge = int(np.count_nonzero(rej_edge_mask))
    n_rej_snr = int(np.count_nonzero(rej_snr_mask))

    if not include_not_found:
        sel = np.flatnonzero(passed_mask)
        n_rows = int(sel.size)
        if n_rows == 0:
            return (
                sample_index,
                sample_id,
                None,
                {
                    "n_targets": n_targets,
                    "n_filled": 0,
                    "n_rejected_scans": n_rej_scans,
                    "n_rejected_snr": n_rej_snr,
                    "n_rejected_edge": n_rej_edge,
                    "n_rows": 0,
                },
            )
        rt_mid = 0.5 * (tr0[sel] + tr1[sel])
        rt_raw = np.where(np.isfinite(apex_rt[sel]), apex_rt[sel], rt_mid)
        rt_corr = np.asarray(warp.forward(rt_raw), dtype=np.float64)
        area_sel = np.where(np.isfinite(area[sel]), area[sel], 0.0)
        snr_sel = snr_val[sel]
        snr_ok = snr_finite[sel]
        return (
            sample_index,
            sample_id,
            None,
            {
                "n_targets": n_targets,
                "n_filled": n_filled,
                "n_rejected_scans": n_rej_scans,
                "n_rejected_snr": n_rej_snr,
                "n_rejected_edge": n_rej_edge,
                "n_rows": n_rows,
                "all_gap_filled": True,
                "aligned_feature_id": missing_afids[sel].astype(np.int64, copy=False),
                "mz": np.round(tmz[sel], 5),
                "rt_raw_seconds": np.round(rt_raw, 2),
                "rt_corrected_seconds": np.round(rt_corr, 2),
                "peak_height": np.round(h[sel], 4),
                "peak_area": np.round(area_sel, 4),
                "gapfill_snr": np.round(snr_sel, 4),
                "gapfill_snr_valid": snr_ok,
            },
        )

    # include_not_found=True: emit all n_targets rows in original target order
    rt_mid = 0.5 * (tr0 + tr1)
    rt_raw = np.where(passed_mask & np.isfinite(apex_rt), apex_rt, rt_mid)
    rt_corr = np.asarray(warp.forward(rt_raw), dtype=np.float64)
    out_h = np.where(passed_mask, np.round(h, 4), 0.0)
    out_area = np.where(passed_mask & np.isfinite(area), np.round(area, 4), 0.0)
    snr_ok = passed_mask & snr_finite
    out_snr = np.where(snr_ok, np.round(snr_val, 4), np.nan)
    return (
        sample_index,
        sample_id,
        None,
        {
            "n_targets": n_targets,
            "n_filled": n_filled,
            "n_rejected_scans": n_rej_scans,
            "n_rejected_snr": n_rej_snr,
            "n_rejected_edge": n_rej_edge,
            "n_rows": n_targets,
            "all_gap_filled": False,
            "passed_mask": passed_mask,
            "aligned_feature_id": missing_afids.astype(np.int64, copy=False),
            "mz": np.round(tmz, 5),
            "rt_raw_seconds": np.round(rt_raw, 2),
            "rt_corrected_seconds": np.round(rt_corr, 2),
            "peak_height": out_h,
            "peak_area": out_area,
            "gapfill_snr": out_snr,
            "gapfill_snr_valid": snr_ok,
        },
    )


def _resolve_raw_path(
    source_file: str | None,
    raw_dir: Path | None,
    raw_root: Path | None = None,
) -> Path | None:
    return resolve_raw_file(source_file, raw_root=raw_root, raw_dir=raw_dir)


def gapfill_cohort(
    cohort_dir: Path | str,
    *,
    config: GapFillConfig | None = None,
) -> dict[str, Any]:
    """Stream raw mzML/mzXML files to gap-fill missing entries in one aligned cohort."""
    t0 = time.perf_counter()
    cfg = config or GapFillConfig()
    cdir = Path(cohort_dir).resolve()

    samples_tbl = pq.read_table(cdir / "samples.parquet")
    features_tbl = pq.read_table(cdir / "aligned_features.parquet")
    obs_tbl = pq.read_table(cdir / "aligned_observations.parquet")
    meta = read_json(cdir / "workflow_metadata.json")

    n_samples = samples_tbl.num_rows
    n_features = features_tbl.num_rows
    if n_samples == 0 or n_features == 0:
        return {
            "cohort_dir": str(cdir),
            "n_samples": n_samples,
            "n_features": n_features,
            "targets_queried": 0,
            "entries_gapfilled": 0,
            "missing_raw_files": 0,
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    # Resolve m/z tolerances (default: reuse alignment tolerances from metadata)
    al_meta = meta.get("alignment") or {}
    mz_da = float(cfg.mz_tol_da if cfg.mz_tol_da is not None else al_meta.get("mz_tol_da", 0.005))
    mz_ppm = float(
        cfg.mz_tol_ppm if cfg.mz_tol_ppm is not None else al_meta.get("mz_tol_ppm", 10.0)
    )

    sample_ids = samples_tbl["sample_id"].to_pylist()
    sample_indices = samples_tbl["sample_index"].to_pylist()
    source_files = samples_tbl["source_file"].to_pylist()
    polarities = samples_tbl["polarity"].to_pylist()

    afids = features_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    feat_mz = features_tbl["mz"].to_numpy(zero_copy_only=False).astype(np.float64)
    feat_rt = features_tbl["rt_seconds"].to_numpy(zero_copy_only=False).astype(np.float64)
    feat_r0 = features_tbl["rt_start_seconds"].to_numpy(zero_copy_only=False).astype(np.float64)
    feat_r1 = features_tbl["rt_end_seconds"].to_numpy(zero_copy_only=False).astype(np.float64)
    feat_rad = np.maximum(mz_da, feat_mz * mz_ppm * 1e-6)

    # Compute bounded consensus RT windows around each feature apex
    half_lo = np.clip(
        (feat_rt - feat_r0) + cfg.rt_margin_seconds,
        cfg.min_half_window_seconds,
        cfg.max_half_window_seconds,
    )
    half_hi = np.clip(
        (feat_r1 - feat_rt) + cfg.rt_margin_seconds,
        cfg.min_half_window_seconds,
        cfg.max_half_window_seconds,
    )
    cons_win_lo = np.maximum(0.0, feat_rt - half_lo)
    cons_win_hi = feat_rt + half_hi

    # Keep ONLY real detections (ms1_detected / ms2_seeded) so re-running gapfill is idempotent
    st_vals, st_idx = arrow_dict_encode_safe(obs_tbl["status"])
    keep_codes = [c for c, s in enumerate(st_vals) if s in {"ms1_detected", "ms2_seeded"}]
    has_null_st = bool(np.any(st_idx == -1))
    if len(keep_codes) == len(st_vals) and not has_null_st:
        base_obs = obs_tbl
    else:
        keep_mask = np.isin(st_idx, keep_codes)
        base_obs = obs_tbl.filter(pa.array(keep_mask))

    # Build detected mask (F x S) cleanly without Python zip loop
    contiguous_1based = bool(
        n_features > 0 and afids[0] == 1 and afids[-1] == n_features and np.all(np.diff(afids) == 1)
    )
    afid_to_row = None if contiguous_1based else {int(fid): row for row, fid in enumerate(afids)}
    detected = np.zeros((n_features, n_samples), dtype=np.bool_)
    bleed_only = np.zeros(n_features, dtype=np.bool_)
    if base_obs.num_rows > 0:
        b_fids = base_obs["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        b_sidx = base_obs["sample_index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if contiguous_1based:
            b_rows = b_fids - 1
        else:
            assert afid_to_row is not None
            b_rows = np.fromiter(
                (afid_to_row.get(int(f), -1) for f in b_fids), dtype=np.int64, count=b_fids.size
            )
        valid_det = (b_rows >= 0) & (b_rows < n_features) & (b_sidx >= 0) & (b_sidx < n_samples)
        detected[b_rows[valid_det], b_sidx[valid_det]] = True
        if "ms1_quant_status" in base_obs.column_names:
            q_list = base_obs["ms1_quant_status"].to_pylist()
            has_bleed = np.zeros(n_features, dtype=np.bool_)
            has_non_bleed = np.zeros(n_features, dtype=np.bool_)
            for r_v, ok_v, qs in zip(b_rows.tolist(), valid_det.tolist(), q_list):
                if not ok_v:
                    continue
                if qs == "persistent_bleed":
                    has_bleed[r_v] = True
                else:
                    has_non_bleed[r_v] = True
            bleed_only = has_bleed & (~has_non_bleed)
            if np.any(bleed_only):
                # Skip cross-sample EIC gapfill for pure persistent_bleed qualitative rows
                detected[bleed_only, :] = True

    warp_dicts = meta.get("rt_warp_models") or {}
    temp_dir = os.environ.get("MASSCUBEX_TMPDIR", "").strip() or os.environ.get("TMPDIR", "").strip()
    decode_threads = 1 if cfg.workers > 1 else max(1, min(4, os.cpu_count() or 1))

    tasks = []
    missing_raw = 0
    for pos, sidx in enumerate(sample_indices):
        sid = sample_ids[pos]
        raw_path = _resolve_raw_path(source_files[pos], cfg.raw_dir, cfg.raw_root)
        if raw_path is None:
            missing_raw += 1
            continue
        miss_rows = np.flatnonzero(~detected[:, int(sidx)])
        if miss_rows.size == 0:
            continue
        wdict = warp_dicts.get(sid) or {
            "sample_id": sid,
            "method": "none",
            "applied": False,
            "n_anchors": 0,
        }
        warp = RTWarpModel.from_dict(wdict)
        raw_r0 = np.maximum(0.0, np.asarray(warp.inverse(cons_win_lo[miss_rows]), dtype=np.float64))
        raw_r1 = np.asarray(warp.inverse(cons_win_hi[miss_rows]), dtype=np.float64)
        # Ensure raw_r1 >= raw_r0 even in degenerate edge cases
        raw_r1 = np.maximum(raw_r0 + 0.1, raw_r1)
        tasks.append(
            (
                int(sidx),
                sid,
                str(raw_path),
                str(polarities[pos]),
                afids[miss_rows],
                feat_mz[miss_rows],
                feat_rad[miss_rows],
                raw_r0,
                raw_r1,
                wdict,
                float(cfg.min_peak_height),
                int(cfg.min_scans),
                float(cfg.min_snr),
                bool(cfg.reject_edge_clipped),
                bool(cfg.include_not_found),
                decode_threads,
                float(cfg.scan_cache_mb),
                temp_dir,
            )
        )

    results = []
    errors = []
    if cfg.workers == 1 or len(tasks) <= 1:
        for task in tasks:
            results.append(_gapfill_worker(task))
    elif native_available():
        # C++17 extract_targeted_eics releases the GIL: threads eliminate ~4s spawn/IPC overhead!
        with ThreadPoolExecutor(max_workers=min(cfg.workers, len(tasks))) as pool:
            for res in pool.map(_gapfill_worker, tasks):
                results.append(res)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(cfg.workers, len(tasks)), mp_context=ctx) as pool:
            for res in pool.map(_gapfill_worker, tasks):
                results.append(res)

    # Assemble base detections + gap-filled observations via fast flat NumPy concat + lexsort
    obs_schema = aligned_observations_schema()

    total_targets = 0
    total_filled = 0
    total_rej_scans = 0
    total_rej_snr = 0
    total_rej_edge = 0
    gf_counts = np.zeros(n_features, dtype=np.int32)

    gf_afid_chunks: list[np.ndarray] = []
    gf_sidx_chunks: list[np.ndarray] = []
    gf_mz_chunks: list[np.ndarray] = []
    gf_rtr_chunks: list[np.ndarray] = []
    gf_rtc_chunks: list[np.ndarray] = []
    gf_h_chunks: list[np.ndarray] = []
    gf_a_chunks: list[np.ndarray] = []
    gf_st_chunks: list[np.ndarray] = []  # 0=ms1_detected, 1=ms2_seeded, 2=gap_filled, 3=not_found
    gf_snr_chunks: list[np.ndarray] = []
    gf_snrok_chunks: list[np.ndarray] = []

    for sidx, sid, err, payload in results:
        if err is not None:
            errors.append({"sample_id": sid, "error": err})
            continue
        total_targets += int(payload.get("n_targets", 0))
        total_filled += int(payload.get("n_filled", 0))
        total_rej_scans += int(payload.get("n_rejected_scans", 0))
        total_rej_snr += int(payload.get("n_rejected_snr", 0))
        total_rej_edge += int(payload.get("n_rejected_edge", 0))
        n_rows = int(payload.get("n_rows", 0))
        if n_rows == 0:
            continue

        afid_arr = payload["aligned_feature_id"]
        if payload["all_gap_filled"]:
            st_codes_loc = np.full(n_rows, 2, dtype=np.int8)
            gf_fids = afid_arr
        else:
            pm = payload["passed_mask"]
            st_codes_loc = np.where(pm, 2, 3).astype(np.int8)
            gf_fids = afid_arr[pm]

        if gf_fids.size > 0:
            if contiguous_1based:
                gf_rows = gf_fids - 1
                valid_g = (gf_rows >= 0) & (gf_rows < n_features)
                np.add.at(gf_counts, gf_rows[valid_g], 1)
            else:
                assert afid_to_row is not None
                for fid_v in gf_fids:
                    r = afid_to_row.get(int(fid_v))
                    if r is not None:
                        gf_counts[r] += 1

        gf_afid_chunks.append(afid_arr)
        gf_sidx_chunks.append(np.full(n_rows, int(sidx), dtype=np.int32))
        gf_mz_chunks.append(payload["mz"])
        gf_rtr_chunks.append(payload["rt_raw_seconds"])
        gf_rtc_chunks.append(payload["rt_corrected_seconds"])
        gf_h_chunks.append(payload["peak_height"])
        gf_a_chunks.append(payload["peak_area"])
        gf_st_chunks.append(st_codes_loc)
        gf_snr_chunks.append(payload["gapfill_snr"])
        gf_snrok_chunks.append(payload["gapfill_snr_valid"])

    # Build sample_index -> sample_id lookup for zero-copy dictionary string materialization
    max_sidx = max((int(s) for s in sample_indices), default=0)
    sid_lut = [""] * (max_sidx + 1)
    for pos_s, sidx_v in enumerate(sample_indices):
        if int(sidx_v) >= 0:
            sid_lut[int(sidx_v)] = str(sample_ids[pos_s])

    if gf_afid_chunks:
        n_base = base_obs.num_rows
        gf_afid_all = np.concatenate(gf_afid_chunks)
        n_gf = int(gf_afid_all.size)
        gf_sidx_all = np.concatenate(gf_sidx_chunks)
        gf_mz_all = np.concatenate(gf_mz_chunks)
        gf_rtr_all = np.concatenate(gf_rtr_chunks)
        gf_rtc_all = np.concatenate(gf_rtc_chunks)
        gf_h_all = np.concatenate(gf_h_chunks)
        gf_a_all = np.concatenate(gf_a_chunks)
        gf_st_all = np.concatenate(gf_st_chunks)
        gf_snr_all = np.concatenate(gf_snr_chunks)
        gf_snrok_all = np.concatenate(gf_snrok_chunks)

        if n_base > 0:
            b_afid = base_obs["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            b_sidx = base_obs["sample_index"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
            sf_c = base_obs["source_feature_id"]
            if sf_c.null_count == 0:
                b_sfid = sf_c.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                b_sfok = np.ones(n_base, dtype=np.bool_)
            else:
                b_sfok = sf_c.is_valid().to_numpy(zero_copy_only=False)
                b_sfid = np.zeros(n_base, dtype=np.int64)
                if np.any(b_sfok):
                    b_sfid[b_sfok] = sf_c.filter(pa.array(b_sfok)).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            b_mz = base_obs["mz"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            b_rtr = base_obs["rt_raw_seconds"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            b_rtc = base_obs["rt_corrected_seconds"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            b_h = base_obs["peak_height"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            ba_c = base_obs["peak_area"]
            b_a = ba_c.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            b_aok = np.isfinite(b_a) if ba_c.null_count > 0 else np.ones(n_base, dtype=np.bool_)
            bst_vals, bst_idx = arrow_dict_encode_safe(base_obs["status"])
            bst_lut = np.array(
                [1 if s == "ms2_seeded" else 0 for s in bst_vals] + [0], dtype=np.int8
            )
            b_st = bst_lut[bst_idx]
            b_qst = (
                base_obs["ms1_quant_status"].to_pylist()
                if "ms1_quant_status" in base_obs.column_names
                else [None] * n_base
            )

            all_afid = np.concatenate([b_afid, gf_afid_all])
            all_sidx = np.concatenate([b_sidx, gf_sidx_all])
            all_sfid = np.concatenate([b_sfid, np.zeros(n_gf, dtype=np.int64)])
            all_sfok = np.concatenate([b_sfok, np.zeros(n_gf, dtype=np.bool_)])
            all_mz = np.concatenate([b_mz, gf_mz_all])
            all_rtr = np.concatenate([b_rtr, gf_rtr_all])
            all_rtc = np.concatenate([b_rtc, gf_rtc_all])
            all_h = np.concatenate([b_h, gf_h_all])
            all_a = np.concatenate([b_a, gf_a_all])
            all_aok = np.concatenate([b_aok, np.ones(n_gf, dtype=np.bool_)])
            all_st = np.concatenate([b_st, gf_st_all])
            all_qst: list[str | None] = b_qst + ([None] * n_gf)
            all_snr = np.concatenate([np.full(n_base, np.nan, dtype=np.float64), gf_snr_all])
            all_snrok = np.concatenate([np.zeros(n_base, dtype=np.bool_), gf_snrok_all])
        else:
            all_afid = gf_afid_all
            all_sidx = gf_sidx_all
            all_sfid = np.zeros(n_gf, dtype=np.int64)
            all_sfok = np.zeros(n_gf, dtype=np.bool_)
            all_mz = gf_mz_all
            all_rtr = gf_rtr_all
            all_rtc = gf_rtc_all
            all_h = gf_h_all
            all_a = gf_a_all
            all_aok = np.ones(n_gf, dtype=np.bool_)
            all_st = gf_st_all
            all_qst = [None] * n_gf
            all_snr = gf_snr_all
            all_snrok = gf_snrok_all

        if all_afid.size > 1:
            order = np.lexsort((all_sidx, all_afid))
            all_afid = all_afid[order]
            all_sidx = all_sidx[order]
            all_sfid = all_sfid[order]
            all_sfok = all_sfok[order]
            all_mz = all_mz[order]
            all_rtr = all_rtr[order]
            all_rtc = all_rtc[order]
            all_h = all_h[order]
            all_a = all_a[order]
            all_aok = all_aok[order]
            all_st = all_st[order]
            all_qst = [all_qst[i] for i in order.tolist()]
            all_snr = all_snr[order]
            all_snrok = all_snrok[order]

        merged_tbl = table_from_columns(
            {
                "aligned_feature_id": pa.array(all_afid, type=pa.int64()),
                "sample_index": pa.array(all_sidx, type=pa.int32()),
                "sample_id": pa.DictionaryArray.from_arrays(
                    pa.array(all_sidx, type=pa.int32()), pa.array(sid_lut, type=pa.string())
                ).cast(pa.string()),
                "source_feature_id": pa.array(all_sfid, mask=~all_sfok, type=pa.int64()),
                "mz": pa.array(all_mz, type=pa.float64()),
                "rt_raw_seconds": pa.array(all_rtr, type=pa.float64()),
                "rt_corrected_seconds": pa.array(all_rtc, type=pa.float64()),
                "peak_height": pa.array(all_h, type=pa.float64()),
                "peak_area": pa.array(all_a, mask=~all_aok, type=pa.float64()),
                "status": pa.DictionaryArray.from_arrays(
                    pa.array(all_st, type=pa.int8()),
                    pa.array(["ms1_detected", "ms2_seeded", "gap_filled", "not_found"], type=pa.string()),
                ).cast(pa.string()),
                "ms1_quant_status": pa.array(all_qst, type=pa.string()),
                "gapfill_snr": pa.array(all_snr, mask=~all_snrok, type=pa.float64()),
                "norm_intensity": pa.nulls(all_afid.size, type=pa.float64()),
            },
            obs_schema,
        )
    else:
        merged_tbl = pa.Table.from_arrays(
            [
                pa.nulls(base_obs.num_rows, type=field.type)
                if field.name == "norm_intensity" or field.name not in base_obs.column_names
                else base_obs[field.name].cast(field.type)
                for field in obs_schema
            ],
            schema=obs_schema,
        )
        if merged_tbl.num_rows > 1:
            merged_tbl = merged_tbl.sort_by(
                [("aligned_feature_id", "ascending"), ("sample_index", "ascending")]
            )
    write_parquet_atomic(cdir / "aligned_observations.parquet", merged_tbl)
    feat_updates: dict[str, Any] = {"gapfilled_count": pa.array(gf_counts, type=pa.int32())}
    if "quant_reliable" in features_tbl.column_names:
        # Idempotently recompute quant_reliable from base_obs + new gf_counts so re-running
        # gapfill with stricter thresholds never leaves stale True values latched.
        base_has_quant = np.zeros(n_features, dtype=np.bool_)
        if base_obs.num_rows > 0:
            bo_afids = base_obs["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(
                np.int64, copy=False
            )
            if "ms1_quant_status" in base_obs.column_names:
                bq_vals, bq_idx = arrow_dict_encode_safe(base_obs["ms1_quant_status"])
                bq_ok_lut = np.array(
                    [str(v or "") not in UNQUANTIFIED_MS1_STATUSES for v in bq_vals] + [True],
                    dtype=np.bool_,
                )
                bo_ok = bq_ok_lut[bq_idx]
            else:
                bo_ok = np.ones(base_obs.num_rows, dtype=np.bool_)
            for fid_v in bo_afids[bo_ok].tolist():
                fi_v = (int(fid_v) - 1) if contiguous_1based else (
                    afid_to_row.get(int(fid_v)) if afid_to_row is not None else None
                )
                if fi_v is not None and 0 <= fi_v < n_features:
                    base_has_quant[fi_v] = True
        qr_new = [
            bool(base_has_quant[i] or (gf_counts[i] > 0 and not bleed_only[i]))
            for i in range(n_features)
        ]
        feat_updates["quant_reliable"] = pa.array(qr_new, type=pa.bool_())
    update_parquet_columns(
        cdir / "aligned_features.parquet",
        feat_updates,
        aligned_features_schema(),
        table=features_tbl,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "cohort_dir": str(cdir),
        "n_samples": n_samples,
        "n_features": n_features,
        "mz_tol_da": round(mz_da, 6),
        "mz_tol_ppm": round(mz_ppm, 3),
        "targets_queried": total_targets,
        "entries_gapfilled": total_filled,
        "rejected_min_scans": total_rej_scans,
        "rejected_min_snr": total_rej_snr,
        "rejected_edge_clipped": total_rej_edge,
        "fill_rate": round(total_filled / float(max(1, total_targets)), 6),
        "missing_raw_files": missing_raw,
        "errors": errors,
        "elapsed_seconds": round(elapsed, 4),
    }
    meta["gapfill"] = summary
    write_json_atomic(cdir / "workflow_metadata.json", meta)
    return summary


def gapfill_study(
    study_dir: Path | str,
    *,
    cohort_id: str | None = None,
    config: GapFillConfig | None = None,
) -> dict[str, Any]:
    """Run streaming gap-filling across one or all cohorts in a study directory."""
    dirs = discover_cohort_dirs(Path(study_dir), cohort_id=cohort_id)
    results = [gapfill_cohort(d, config=config) for d in dirs]
    return {
        "study_dir": str(Path(study_dir).resolve()),
        "cohorts_processed": len(results),
        "results": results,
    }
