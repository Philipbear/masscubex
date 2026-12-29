"""Float64 sample normalization (virtual-median PQN, TIC, median, ISTD, none)
and QC-RLSC drift/batch correction with strict QC-RSD guard.

Strictly label-free by default: NEVER guesses qc/blank/group from filenames.
Verified blanks are excluded from reference spectra only when explicitly tagged
in ``sample_table``. QC-RLSC runs ONLY when verified QC samples and numeric
``injection_order`` are supplied in ``sample_table``.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .native_pipeline import _get_native, native_available
from .study_io import (
    UNQUANTIFIED_MS1_STATUSES,
    aligned_features_schema,
    aligned_observations_schema,
    discover_cohort_dirs,
    load_sample_table,
    match_sample_metadata,
    observations_to_dense_matrix,
    read_json,
    samples_schema,
    study_threads,
    update_parquet_columns,
    write_json_atomic,
)


@dataclass
class NormalizeConfig:
    method: str = "pqn"  # pqn | tic | median | istd | none
    quant_field: str = "peak_height"  # peak_height | peak_area
    qc_rlsc: bool = True  # Runs automatically ONLY if verified QC + injection_order exist
    qc_min_points_per_batch: int = 4
    istd_feature_ids: tuple[int, ...] = ()
    istd_table: Path | None = None
    istd_mz_tol_da: float = 0.01
    istd_rt_tol_seconds: float = 15.0
    min_metadata_confidence: float = 0.8

    def __post_init__(self):
        if self.method not in {"pqn", "tic", "median", "istd", "none"}:
            raise ValueError("method must be 'pqn', 'tic', 'median', 'istd', or 'none'")
        if self.quant_field not in {"peak_height", "peak_area"}:
            raise ValueError("quant_field must be 'peak_height' or 'peak_area'")
        if self.qc_min_points_per_batch < 3:
            raise ValueError("qc_min_points_per_batch must be >= 3")


def _apply_sample_table_updates(
    cdir: Path,
    sample_table: Path | str | None,
    min_confidence: float,
) -> tuple[Any, bool]:
    """Refresh sample metadata columns in samples.parquet if an explicit sample_table is given."""
    samples_tbl = pq.read_table(cdir / "samples.parquet")
    if sample_table is None:
        return samples_tbl, False
    lookup = load_sample_table(sample_table, min_confidence=min_confidence)
    sids = samples_tbl["sample_id"].to_pylist()
    srcs = samples_tbl["source_file"].to_pylist()
    ftbls = samples_tbl["feature_table"].to_pylist()

    stypes, groups, batches, orders, confs, evids = [], [], [], [], [], []
    matched = 0
    for sid, src, ft in zip(sids, srcs, ftbls):
        row = match_sample_metadata(sid, src, ft, lookup)
        if row is not None:
            matched += 1
            stypes.append(row.sample_type)
            groups.append(row.group)
            batches.append(row.batch)
            orders.append(row.injection_order)
            confs.append(row.confidence)
            evids.append(row.evidence)
        else:
            stypes.append(None)
            groups.append(None)
            batches.append(None)
            orders.append(None)
            confs.append(None)
            evids.append(None)

    updated = update_parquet_columns(
        cdir / "samples.parquet",
        {
            "sample_type": stypes,
            "group": groups,
            "batch": batches,
            "injection_order": orders,
            "metadata_confidence": confs,
            "metadata_evidence": evids,
        },
        samples_schema(),
    )
    return updated, matched > 0


def _resolve_istd_rows(
    features_tbl: Any,
    cfg: NormalizeConfig,
) -> list[int]:
    afids = features_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False)
    afid_to_row = {int(fid): r for r, fid in enumerate(afids)}
    rows: set[int] = set()
    for fid in cfg.istd_feature_ids:
        r = afid_to_row.get(int(fid))
        if r is not None:
            rows.add(r)
    if cfg.istd_table is not None:
        p = Path(cfg.istd_table)
        delim = "\t" if p.suffix.lower() in {".tsv", ".txt"} else ","
        fmz = features_tbl["mz"].to_numpy(zero_copy_only=False).astype(np.float64)
        frt = features_tbl["rt_seconds"].to_numpy(zero_copy_only=False).astype(np.float64)
        with p.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=delim)
            for rec in reader:
                low = {str(k).strip().lower(): v for k, v in rec.items() if k is not None}
                mz_str = low.get("mz") or low.get("m/z")
                if not mz_str:
                    continue
                target_mz = float(mz_str)
                if low.get("rt_seconds"):
                    target_rt = float(low["rt_seconds"])
                elif low.get("rt_minutes"):
                    target_rt = float(low["rt_minutes"]) * 60.0
                elif low.get("rt"):
                    target_rt = float(low["rt"])
                else:
                    target_rt = None
                mask = np.abs(fmz - target_mz) <= cfg.istd_mz_tol_da
                if target_rt is not None:
                    mask &= np.abs(frt - target_rt) <= cfg.istd_rt_tol_seconds
                hits = np.flatnonzero(mask)
                if hits.size > 0:
                    # Pick closest in (m/z, RT)
                    best = int(
                        min(
                            hits,
                            key=lambda i: abs(fmz[i] - target_mz)
                            + (0.0 if target_rt is None else abs(frt[i] - target_rt) * 1e-4),
                        )
                    )
                    rows.add(best)
    return sorted(rows)


def compute_sample_normalization_factors(
    matrix: np.ndarray,
    *,
    method: str = "pqn",
    is_blank: np.ndarray | None = None,
    istd_rows: list[int] | None = None,
    detected_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Compute float64 sample normalization factors (divide raw intensity by factor).

    When ``detected_mask`` (true MS1/MS2 detections, excluding gap-filled entries) is
    provided, PQN selects its prevalent reference features and quotients primarily from
    real detections so gap-filled low-level signals never distort sample dilution factors.
    """
    n_feat, n_samples = matrix.shape
    factors = np.ones(n_samples, dtype=np.float64)
    statuses = ["ok"] * n_samples
    if n_samples == 0 or n_feat == 0 or method == "none":
        return factors, ["identity" if method == "none" else "empty"] * n_samples

    blank_mask = (
        np.asarray(is_blank, dtype=np.bool_)
        if is_blank is not None
        else np.zeros(n_samples, dtype=np.bool_)
    )
    nonblank = np.flatnonzero(~blank_mask)
    if nonblank.size == 0:
        return factors, ["blank_unmodified"] * n_samples

    if method == "pqn":
        sub = matrix[:, nonblank]
        if detected_mask is not None:
            det_nb = np.asarray(detected_mask, dtype=np.bool_)[:, nonblank] & (sub > 0.0)
            pos_counts = np.count_nonzero(det_nb, axis=1)
        else:
            det_nb = sub > 0.0
            pos_counts = np.count_nonzero(det_nb, axis=1)
        # Prefer features reliably detected in >= 50% of non-blank samples; relax gracefully
        ref_rows = np.flatnonzero(pos_counts >= max(2, int(math.ceil(0.50 * nonblank.size))))
        if ref_rows.size < 20:
            ref_rows = np.flatnonzero(pos_counts >= max(2, int(math.ceil(0.20 * nonblank.size))))
        if ref_rows.size < 5:
            ref_rows = np.flatnonzero(pos_counts >= 2)
        if ref_rows.size == 0:
            # Fall back to all positive entries if no feature has >=2 real detections
            pos_all = np.count_nonzero(sub > 0.0, axis=1)
            ref_rows = np.flatnonzero(pos_all >= 1)
            det_nb = sub > 0.0

        # Virtual median reference spectrum across non-blank samples (vectorized nanmedian)
        ref = np.zeros(ref_rows.size, dtype=np.float64)
        if ref_rows.size > 0:
            sub_ref = sub[ref_rows]
            det_ref = det_nb[ref_rows]
            has_det = np.any(det_ref, axis=1)
            if np.any(has_det):
                masked_det = np.where(det_ref[has_det], sub_ref[has_det], np.nan)
                ref[has_det] = np.nanmedian(masked_det, axis=1)
            if not np.all(has_det):
                rem = ~has_det
                pos_rem = sub_ref[rem] > 0.0
                has_pos_rem = np.any(pos_rem, axis=1)
                if np.any(has_pos_rem):
                    rem_idx = np.flatnonzero(rem)[has_pos_rem]
                    ref[rem_idx] = np.nanmedian(
                        np.where(sub_ref[rem_idx] > 0.0, sub_ref[rem_idx], np.nan), axis=1
                    )

        det_full = (
            np.asarray(detected_mask, dtype=np.bool_) & (matrix > 0.0)
            if detected_mask is not None
            else (matrix > 0.0)
        )
        for j in range(n_samples):
            if blank_mask[j]:
                factors[j] = 1.0
                statuses[j] = "blank_excluded"
                continue
            col = matrix[ref_rows, j]
            common = det_full[ref_rows, j] & (ref > 0.0)
            if int(np.count_nonzero(common)) < 5:
                common = (col > 0.0) & (ref > 0.0)
            if int(np.count_nonzero(common)) >= 1:
                fac = float(np.median(col[common] / ref[common]))
                if math.isfinite(fac) and fac > 0.0:
                    factors[j] = fac
                    statuses[j] = "ok"
                else:
                    factors[j] = 1.0
                    statuses[j] = "fallback_unity"
            else:
                factors[j] = 1.0
                statuses[j] = "fallback_unity"

    elif method == "tic":
        sums = np.sum(np.where(matrix > 0.0, matrix, 0.0), axis=0)
        pos_nb = sums[nonblank]
        pos_nb = pos_nb[pos_nb > 0.0]
        med_sum = float(np.median(pos_nb)) if pos_nb.size > 0 else 1.0
        for j in range(n_samples):
            if blank_mask[j]:
                factors[j] = 1.0
                statuses[j] = "blank_excluded"
            elif sums[j] > 0.0 and med_sum > 0.0:
                factors[j] = float(sums[j] / med_sum)
            else:
                factors[j] = 1.0
                statuses[j] = "fallback_unity"

    elif method == "median":
        meds = np.zeros(n_samples, dtype=np.float64)
        for j in range(n_samples):
            col = matrix[:, j]
            pos = col[col > 0.0]
            meds[j] = float(np.median(pos)) if pos.size > 0 else 0.0
        pos_nb = meds[nonblank]
        pos_nb = pos_nb[pos_nb > 0.0]
        global_med = float(np.median(pos_nb)) if pos_nb.size > 0 else 1.0
        for j in range(n_samples):
            if blank_mask[j]:
                factors[j] = 1.0
                statuses[j] = "blank_excluded"
            elif meds[j] > 0.0 and global_med > 0.0:
                factors[j] = float(meds[j] / global_med)
            else:
                factors[j] = 1.0
                statuses[j] = "fallback_unity"

    elif method == "istd":
        if not istd_rows:
            raise ValueError(
                "ISTD normalization requires --istd-features or --istd-table matching >= 1 feature"
            )
        idx = np.asarray(istd_rows, dtype=np.int64)
        sub = matrix[np.ix_(idx, nonblank)]
        ref = np.zeros(idx.size, dtype=np.float64)
        for k in range(idx.size):
            pos = sub[k][sub[k] > 0.0]
            if pos.size > 0:
                ref[k] = float(np.median(pos))
        for j in range(n_samples):
            if blank_mask[j]:
                factors[j] = 1.0
                statuses[j] = "blank_excluded"
                continue
            col = matrix[idx, j]
            common = (col > 0.0) & (ref > 0.0)
            if np.any(common):
                fac = float(np.median(col[common] / ref[common]))
                factors[j] = fac if (math.isfinite(fac) and fac > 0.0) else 1.0
                statuses[j] = "ok" if (math.isfinite(fac) and fac > 0.0) else "fallback_unity"
            else:
                factors[j] = 1.0
                statuses[j] = "fallback_unity"

    return factors, statuses


def _lowess_1d_eval(x: np.ndarray, y: np.ndarray, x_eval: np.ndarray, span: float) -> np.ndarray:
    """Tricube-weighted robust linear LOWESS with boundary clamping (no wild extrapolation)."""
    n = x.size
    if n == 0:
        return np.zeros_like(x_eval, dtype=np.float64)
    if n == 1:
        return np.full_like(x_eval, float(y[0]), dtype=np.float64)

    # Clamp evaluation domain strictly inside [min(x), max(x)] to avoid edge blow-up
    x_clamped = np.clip(x_eval, float(np.min(x)), float(np.max(x)))
    k = max(min(4, n), min(n, int(math.ceil(span * n))))

    def _bandwidth(d: np.ndarray) -> float:
        d_kth = float(np.partition(d, k - 1)[k - 1])
        if k < n:
            d_next = float(np.partition(d, k)[k])
            return max(d_next, d_kth * 1.15, 1e-9)
        return max(d_kth * 1.25, 1e-9)

    # Two-pass robust bisquare weights
    rob_w = np.ones(n, dtype=np.float64)
    for _pass in range(2):
        fit_self = np.empty(n, dtype=np.float64)
        for i in range(n):
            d = np.abs(x - x[i])
            h = _bandwidth(d)
            u = np.clip(d / h, 0.0, 1.0)
            w = ((1.0 - u**3) ** 3) * rob_w
            sw = float(w.sum())
            if sw <= 1e-12:
                fit_self[i] = float(np.median(y))
                continue
            mx = float((w * x).sum() / sw)
            my = float((w * y).sum() / sw)
            dx = x - mx
            denom = float((w * dx * dx).sum())
            slope = float((w * dx * (y - my)).sum() / denom) if denom > 1e-12 else 0.0
            fit_self[i] = my + slope * (x[i] - mx)
        res = np.abs(y - fit_self)
        s = float(np.median(res))
        if s <= 1e-12:
            break
        u_r = np.clip(res / (6.0 * s), 0.0, 1.0)
        rob_w = (1.0 - u_r**2) ** 2

    out = np.empty(x_clamped.size, dtype=np.float64)
    for gi, x0 in enumerate(x_clamped):
        d = np.abs(x - x0)
        h = _bandwidth(d)
        u = np.clip(d / h, 0.0, 1.0)
        w = ((1.0 - u**3) ** 3) * rob_w
        sw = float(w.sum())
        if sw <= 1e-12:
            out[gi] = float(np.median(y))
            continue
        mx = float((w * x).sum() / sw)
        my = float((w * y).sum() / sw)
        dx = x - mx
        denom = float((w * dx * dx).sum())
        slope = float((w * dx * (y - my)).sum() / denom) if denom > 1e-12 else 0.0
        out[gi] = my + slope * (x0 - mx)
    return out


def _select_span_loocv(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Choose LOWESS span in {0.5, 0.75, 1.0} via LOO-CV and return (best_span, loo_preds)."""
    n = x.size
    spans = (1.00,) if n <= 4 else (0.50, 0.75, 1.00)
    best_span = spans[-1]
    best_err = float("inf")
    best_preds = np.full(n, float(np.median(y)), dtype=np.float64)
    for span in spans:
        preds = np.empty(n, dtype=np.float64)
        for i in range(n):
            mask = np.ones(n, dtype=np.bool_)
            mask[i] = False
            preds[i] = float(_lowess_1d_eval(x[mask], y[mask], np.array([x[i]]), span)[0])
        sq_err = float(np.sum((preds - y) ** 2))
        if sq_err < best_err:
            best_err = sq_err
            best_span = span
            best_preds = preds
    return best_span, best_preds


def _rsd(values: np.ndarray) -> float | None:
    pos = values[np.isfinite(values) & (values > 0.0)]
    if pos.size < 2:
        return None
    mean = float(np.mean(pos))
    if mean <= 0.0:
        return None
    return float(np.std(pos, ddof=1) / mean)


def apply_qc_rlsc(
    matrix: np.ndarray,
    *,
    sample_types: list[str | None],
    injection_orders: list[int | None],
    batches: list[str | None],
    min_points_per_batch: int = 4,
    reliable_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, list[Any]], dict[str, Any]]:
    """Apply QC-RLSC drift & inter-batch correction in log2 space with strict LOO-CV RSD guard."""
    n_feat, n_samples = matrix.shape
    qc_mask = np.array(
        [
            (st == "qc" and ord_v is not None)
            for st, ord_v in zip(sample_types, injection_orders)
        ],
        dtype=np.bool_,
    )
    blank_mask = np.array([(st == "blank") for st in sample_types], dtype=np.bool_)
    n_qc_total = int(np.count_nonzero(qc_mask))
    rel_mat = (
        np.asarray(reliable_mask, dtype=np.bool_)
        if reliable_mask is not None
        else (matrix > 0.0)
    )

    if n_qc_total < min_points_per_batch:
        return (
            matrix.copy(),
            {
                "qc_n": [None] * n_feat,
                "qc_rsd_before": [None] * n_feat,
                "qc_rsd_after": [None] * n_feat,
                "rlsc_applied": [None] * n_feat,
            },
            {
                "ran": False,
                "reason": f"insufficient_verified_qc({n_qc_total}<{min_points_per_batch})",
                "n_qc_samples": n_qc_total,
            },
        )

    # Group sample indices by batch (default single batch "__all__" if batch column is null)
    batch_labels = [b if b is not None else "__all__" for b in batches]
    unique_batches = sorted(set(batch_labels))
    orders_arr = np.array(
        [float(v) if v is not None else np.nan for v in injection_orders], dtype=np.float64
    )

    # Fast parallel C++17 QC-RLSC kernel (exact match to pure-Python LOWESS + LOO-CV below)
    if native_available():
        ext = _get_native()
        if ext is not None and callable(getattr(ext, "qc_rlsc_batch", None)):
            batch_idx_map = {b: i for i, b in enumerate(unique_batches)}
            batch_ids_arr = np.array([batch_idx_map[bl] for bl in batch_labels], dtype=np.int32)
            corr, qn_arr, r0_arr, r1_arr, app_arr, n_applied, n_reverted = ext.qc_rlsc_batch(
                np.ascontiguousarray(matrix, dtype=np.float64),
                np.ascontiguousarray(rel_mat, dtype=np.uint8),
                np.ascontiguousarray(qc_mask, dtype=np.uint8),
                np.ascontiguousarray(blank_mask, dtype=np.uint8),
                np.ascontiguousarray(orders_arr, dtype=np.float64),
                batch_ids_arr,
                int(len(unique_batches)),
                int(min_points_per_batch),
                int(study_threads()),
            )
            r0_fin = np.isfinite(r0_arr)
            r1_fin = np.isfinite(r1_arr)
            med_before = round(float(np.median(r0_arr[r0_fin])), 6) if np.any(r0_fin) else None
            med_after = round(float(np.median(r1_arr[r1_fin])), 6) if np.any(r1_fin) else None
            return (
                corr,
                {
                    "qc_n": qn_arr.tolist(),
                    "qc_rsd_before": pa.array(np.round(r0_arr, 6), mask=~r0_fin, type=pa.float64()).to_pylist(),
                    "qc_rsd_after": pa.array(np.round(r1_arr, 6), mask=~r1_fin, type=pa.float64()).to_pylist(),
                    "rlsc_applied": app_arr.tolist(),
                },
                {
                    "ran": True,
                    "n_qc_samples": n_qc_total,
                    "n_batches": len(unique_batches),
                    "features_corrected": int(n_applied),
                    "features_reverted_by_rsd_guard": int(n_reverted),
                    "median_qc_rsd_before": med_before,
                    "median_qc_rsd_after": med_after,
                },
            )

    batch_to_cols: dict[str, np.ndarray] = {
        b: np.array([j for j, bl in enumerate(batch_labels) if bl == b], dtype=np.int64)
        for b in unique_batches
    }

    corrected = matrix.copy()
    qc_n_out: list[int | None] = [None] * n_feat
    rsd_before_out: list[float | None] = [None] * n_feat
    rsd_after_out: list[float | None] = [None] * n_feat
    applied_out: list[bool | None] = [False] * n_feat

    n_applied = 0
    n_reverted = 0
    for i in range(n_feat):
        row = matrix[i]
        rel_row = rel_mat[i] & (row > 0.0)
        qc_fit_mask = qc_mask & rel_row
        qc_vals = row[qc_fit_mask]
        qc_pos = qc_vals[qc_vals > 0.0]
        qc_n_out[i] = int(qc_pos.size)
        rsd0 = _rsd(qc_vals)
        rsd_before_out[i] = round(rsd0, 6) if rsd0 is not None else None
        if rsd0 is None or qc_pos.size < min_points_per_batch:
            rsd_after_out[i] = rsd_before_out[i]
            applied_out[i] = False
            continue

        target_log2 = float(np.median(np.log2(qc_pos)))
        cand_row = row.copy()
        loo_qc_row = row.copy()
        any_batch_fit = False

        for b in unique_batches:
            cols = batch_to_cols[b]
            b_qc_cols = cols[qc_fit_mask[cols]]
            if b_qc_cols.size < 2:
                continue
            bx = orders_arr[b_qc_cols]
            by = np.log2(row[b_qc_cols])
            # Evaluate on all non-blank positive samples with valid injection_order in this batch
            eval_cols = cols[(~blank_mask[cols]) & (row[cols] > 0.0) & np.isfinite(orders_arr[cols])]
            if eval_cols.size == 0:
                continue
            if b_qc_cols.size >= min_points_per_batch:
                span, loo_fits = _select_span_loocv(bx, by)
                fit = _lowess_1d_eval(bx, by, orders_arr[eval_cols], span)
                any_batch_fit = True
            elif len(unique_batches) > 1:
                # Inter-batch median alignment when a batch has 2..3 QCs
                fit = np.full(eval_cols.size, float(np.median(by)), dtype=np.float64)
                loo_fits = np.array(
                    [float(np.median(np.delete(by, idx))) for idx in range(by.size)],
                    dtype=np.float64,
                )
                any_batch_fit = True
            else:
                continue
            scale = np.power(2.0, np.clip(target_log2 - fit, -10.0, 10.0))
            cand_row[eval_cols] = row[eval_cols] * scale
            loo_scale = np.power(2.0, np.clip(target_log2 - loo_fits, -10.0, 10.0))
            loo_qc_row[b_qc_cols] = row[b_qc_cols] * loo_scale

        if not any_batch_fit:
            rsd_after_out[i] = rsd_before_out[i]
            applied_out[i] = False
            continue

        rsd1 = _rsd(cand_row[qc_fit_mask])
        cv_rsd = _rsd(loo_qc_row[qc_fit_mask])
        if (
            rsd1 is not None
            and cv_rsd is not None
            and cv_rsd < 0.95 * rsd0
            and rsd1 < rsd0
        ):
            corrected[i] = cand_row
            rsd_after_out[i] = round(rsd1, 6)
            applied_out[i] = True
            n_applied += 1
        else:
            rsd_after_out[i] = rsd_before_out[i]
            applied_out[i] = False
            n_reverted += 1

    before_vals = [x for x in rsd_before_out if x is not None]
    after_vals = [x for x in rsd_after_out if x is not None]
    return (
        corrected,
        {
            "qc_n": qc_n_out,
            "qc_rsd_before": rsd_before_out,
            "qc_rsd_after": rsd_after_out,
            "rlsc_applied": applied_out,
        },
        {
            "ran": True,
            "n_qc_samples": n_qc_total,
            "n_batches": len(unique_batches),
            "features_corrected": n_applied,
            "features_reverted_by_rsd_guard": n_reverted,
            "median_qc_rsd_before": round(float(np.median(before_vals)), 6) if before_vals else None,
            "median_qc_rsd_after": round(float(np.median(after_vals)), 6) if after_vals else None,
        },
    )


def normalize_cohort(
    cohort_dir: Path | str,
    *,
    config: NormalizeConfig | None = None,
    sample_table: Path | str | None = None,
) -> dict[str, Any]:
    """Normalize one aligned cohort (float64 PQN/TIC/median/ISTD/none + optional verified QC-RLSC)."""
    t0 = time.perf_counter()
    cfg = config or NormalizeConfig()
    cdir = Path(cohort_dir).resolve()

    samples_tbl, _ = _apply_sample_table_updates(cdir, sample_table, cfg.min_metadata_confidence)
    features_tbl = pq.read_table(cdir / "aligned_features.parquet")
    obs_tbl = pq.read_table(cdir / "aligned_observations.parquet")
    meta = read_json(cdir / "workflow_metadata.json")

    n_samples = samples_tbl.num_rows
    n_features = features_tbl.num_rows
    if n_samples == 0 or n_features == 0:
        return {"cohort_dir": str(cdir), "n_samples": n_samples, "n_features": n_features}

    afids = features_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    is_contig = (afids.size == n_features) and bool(np.array_equal(afids, np.arange(1, n_features + 1, dtype=np.int64)))
    afid_to_row = None if is_contig else {int(fid): r for r, fid in enumerate(afids)}
    mat, st_mat = observations_to_dense_matrix(
        obs_tbl,
        n_features,
        n_samples,
        value_col=cfg.quant_field,
        feature_id_to_row=afid_to_row,
        feature_ids=afids,
    )
    detected_mask = ((st_mat == 1) | (st_mat == 2)) & (mat > 0.0)
    obs_afids = obs_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    obs_sidxs = obs_tbl["sample_index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if is_contig:
        obs_rows = obs_afids - 1
    else:
        assert afid_to_row is not None
        obs_rows = np.fromiter(
            (afid_to_row.get(int(f), -1) for f in obs_afids), dtype=np.int64, count=obs_afids.size
        )
    obs_valid = (obs_rows >= 0) & (obs_rows < n_features) & (obs_sidxs >= 0) & (obs_sidxs < n_samples)

    # Exclude non-quantifiable ms2_seeded observations (poor_ms1_peak, persistent_bleed,
    # imputed_noise, no_ms1_signal, etc.) from PQN reference selection and QC-RLSC fitting.
    if "ms1_quant_status" in obs_tbl.column_names and obs_tbl.num_rows > 0:
        qcol = obs_tbl["ms1_quant_status"]
        if qcol.null_count < obs_tbl.num_rows:
            q_is_bad = np.array(
                [v in UNQUANTIFIED_MS1_STATUSES for v in qcol.to_pylist()], dtype=np.bool_
            )
            bad_obs = obs_valid & q_is_bad
            if np.any(bad_obs):
                br = obs_rows[bad_obs]
                bc = obs_sidxs[bad_obs]
                mat[br, bc] = 0.0
                detected_mask[br, bc] = False

    # Build high-confidence QC mask (real MS1/clean-gapfill detections + validated high-SNR gapfill >= 3.0)
    qc_reliable_mask = detected_mask.copy()

    if "gapfill_snr" in obs_tbl.column_names and obs_tbl.num_rows > 0:
        gf_snrs = obs_tbl["gapfill_snr"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        hi_snr = obs_valid & np.isfinite(gf_snrs) & (gf_snrs >= 3.0)
        if np.any(hi_snr):
            hr = obs_rows[hi_snr]
            hc = obs_sidxs[hi_snr]
            is_gf = st_mat[hr, hc] == 3
            if np.any(is_gf):
                qc_reliable_mask[hr[is_gf], hc[is_gf]] = True

    sample_types = samples_tbl["sample_type"].to_pylist()
    injection_orders = samples_tbl["injection_order"].to_pylist()
    batches = samples_tbl["batch"].to_pylist()
    is_blank = np.array([(st == "blank") for st in sample_types], dtype=np.bool_)

    # Standard metabolomics order:
    # 1. QC-RLSC first (correct instrument/batch drift on constant-concentration pooled QCs)
    if cfg.qc_rlsc:
        drift_mat, qc_cols, rlsc_diag = apply_qc_rlsc(
            mat,
            sample_types=sample_types,
            injection_orders=injection_orders,
            batches=batches,
            min_points_per_batch=cfg.qc_min_points_per_batch,
            reliable_mask=qc_reliable_mask,
        )
    else:
        drift_mat = mat
        qc_cols = {
            "qc_n": [None] * n_features,
            "qc_rsd_before": [None] * n_features,
            "qc_rsd_after": [None] * n_features,
            "rlsc_applied": [None] * n_features,
        }
        rlsc_diag = {"ran": False, "reason": "disabled"}

    # 2. Sample dilution normalization second (PQN/TIC/median/ISTD/none; preserves PQN invariant)
    istd_rows = _resolve_istd_rows(features_tbl, cfg) if cfg.method == "istd" else None
    factors, statuses = compute_sample_normalization_factors(
        drift_mat,
        method=cfg.method,
        is_blank=is_blank,
        istd_rows=istd_rows,
        detected_mask=detected_mask,
    )
    norm_mat = drift_mat / factors[np.newaxis, :]

    # Map normalized float64 values back onto every sparse observation row (vectorized; raw columns untouched!)
    norm_vals = np.full(obs_rows.size, np.nan, dtype=np.float64)
    if np.any(obs_valid):
        raw_v = norm_mat[obs_rows[obs_valid], obs_sidxs[obs_valid]]
        fin = np.isfinite(raw_v)
        rounded = np.full(raw_v.size, np.nan, dtype=np.float64)
        big = fin & ((np.abs(raw_v) >= 1.0) | (raw_v == 0.0))
        sml = fin & (~big)
        if np.any(big):
            rounded[big] = np.round(raw_v[big], 4)
        if np.any(sml):
            rounded[sml] = np.round(raw_v[sml], 8)
        norm_vals[obs_valid] = rounded
    norm_col = pa.array(norm_vals, mask=~np.isfinite(norm_vals), type=pa.float64())

    update_parquet_columns(
        cdir / "aligned_observations.parquet",
        {"norm_intensity": norm_col},
        aligned_observations_schema(),
        table=obs_tbl,
    )
    update_parquet_columns(
        cdir / "samples.parquet",
        {
            "norm_method": [cfg.method] * n_samples,
            "norm_factor": [round(float(f), 6) for f in factors],
            "norm_status": statuses,
        },
        samples_schema(),
        table=samples_tbl,
    )
    update_parquet_columns(
        cdir / "aligned_features.parquet",
        qc_cols,
        aligned_features_schema(),
        table=features_tbl,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "cohort_dir": str(cdir),
        "method": cfg.method,
        "quant_field": cfg.quant_field,
        "n_samples": n_samples,
        "n_blanks_excluded": int(np.count_nonzero(is_blank)),
        "factor_min": round(float(np.min(factors)), 6),
        "factor_median": round(float(np.median(factors)), 6),
        "factor_max": round(float(np.max(factors)), 6),
        "qc_rlsc": rlsc_diag,
        "elapsed_seconds": round(elapsed, 4),
    }
    meta["normalization"] = summary
    write_json_atomic(cdir / "workflow_metadata.json", meta)
    return summary


def normalize_study(
    study_dir: Path | str,
    *,
    cohort_id: str | None = None,
    config: NormalizeConfig | None = None,
    sample_table: Path | str | None = None,
) -> dict[str, Any]:
    """Normalize one or all cohorts under a study directory."""
    dirs = discover_cohort_dirs(Path(study_dir), cohort_id=cohort_id)
    results = [
        normalize_cohort(d, config=config, sample_table=sample_table) for d in dirs
    ]
    return {
        "study_dir": str(Path(study_dir).resolve()),
        "cohorts_processed": len(results),
        "results": results,
    }
