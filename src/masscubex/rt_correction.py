"""Cross-sample retention-time correction via CV-gated slope-bounded Huber-LOWESS.

Empirical benchmarks across Q-TOF C18, Orbitrap C18 Pos/Neg, and HILIC cohorts
show that anchor order inversions occur on every real LC-MS dataset and strict
monotone PCHIP frequently hurts holdout accuracy. Slope-bounded Huber-LOWESS
(0.5 <= df/dt <= 2.0 via exact PAVA projection) gated by deterministic 4-fold
inner cross-validation improves drifted runs while leaving already-aligned runs
untouched.

All warp models are pure JSON-serializable piecewise-linear bijections (zero
pickle) supporting both exact forward (raw -> aligned) and exact inverse
(aligned -> raw, for streaming gap filling) transforms.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RTWarpModel:
    sample_id: str
    method: str
    applied: bool
    n_anchors: int
    cv_mae_before: float | None
    cv_mae_after: float | None
    grid_raw_rt: tuple[float, ...] = ()
    grid_corrected_rt: tuple[float, ...] = ()
    min_slope: float = 0.5
    max_slope: float = 2.0
    reason: str = ""

    def forward(self, raw_rt: np.ndarray | float) -> np.ndarray | float:
        """Transform raw RT (seconds) -> consensus aligned RT (seconds)."""
        scalar = np.isscalar(raw_rt)
        arr = np.asarray(raw_rt, dtype=np.float64)
        if not self.applied or len(self.grid_raw_rt) < 2:
            return float(arr) if scalar else arr.copy()
        gx = np.asarray(self.grid_raw_rt, dtype=np.float64)
        gy = np.asarray(self.grid_corrected_rt, dtype=np.float64)
        out = np.interp(arr, gx, gy)
        left_shift = float(gy[0] - gx[0])
        right_shift = float(gy[-1] - gx[-1])
        out = np.where(arr < gx[0], arr + left_shift, out)
        out = np.where(arr > gx[-1], arr + right_shift, out)
        return float(out) if scalar else out

    def inverse(self, corrected_rt: np.ndarray | float) -> np.ndarray | float:
        """Exact inverse transform: consensus aligned RT -> native raw RT (seconds)."""
        scalar = np.isscalar(corrected_rt)
        arr = np.asarray(corrected_rt, dtype=np.float64)
        if not self.applied or len(self.grid_raw_rt) < 2:
            return float(arr) if scalar else arr.copy()
        gx = np.asarray(self.grid_raw_rt, dtype=np.float64)
        gy = np.asarray(self.grid_corrected_rt, dtype=np.float64)
        out = np.interp(arr, gy, gx)
        left_shift = float(gx[0] - gy[0])
        right_shift = float(gx[-1] - gy[-1])
        out = np.where(arr < gy[0], arr + left_shift, out)
        out = np.where(arr > gy[-1], arr + right_shift, out)
        return float(out) if scalar else out

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "method": self.method,
            "applied": self.applied,
            "n_anchors": self.n_anchors,
            "cv_mae_before_seconds": None
            if self.cv_mae_before is None
            else round(float(self.cv_mae_before), 4),
            "cv_mae_after_seconds": None
            if self.cv_mae_after is None
            else round(float(self.cv_mae_after), 4),
            "grid_raw_rt": [round(float(x), 4) for x in self.grid_raw_rt],
            "grid_corrected_rt": [round(float(y), 4) for y in self.grid_corrected_rt],
            "slope_bounds": [float(self.min_slope), float(self.max_slope)],
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RTWarpModel:
        bounds = data.get("slope_bounds") or [0.5, 2.0]
        return cls(
            sample_id=str(data["sample_id"]),
            method=str(data.get("method", "identity")),
            applied=bool(data.get("applied", False)),
            n_anchors=int(data.get("n_anchors", 0)),
            cv_mae_before=data.get("cv_mae_before_seconds"),
            cv_mae_after=data.get("cv_mae_after_seconds"),
            grid_raw_rt=tuple(float(x) for x in data.get("grid_raw_rt", ())),
            grid_corrected_rt=tuple(float(y) for y in data.get("grid_corrected_rt", ())),
            min_slope=float(bounds[0]),
            max_slope=float(bounds[1]),
            reason=str(data.get("reason", "")),
        )


def _huber_linear(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """IRLS Huber linear regression y ~ a + b*x, clamped to safe slope [0.5, 2.0]."""
    if len(x) < 3:
        return (float(np.median(y - x)) if len(x) else 0.0), 1.0
    a, b = float(np.median(y - x)), 1.0
    for _ in range(15):
        r = y - (a + b * x)
        scale = max(0.5, 1.4826 * float(np.median(np.abs(r))))
        delta = 1.345 * scale
        w = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-12))
        sw = float(w.sum())
        if sw <= 0.0:
            break
        mx = float((w * x).sum() / sw)
        my = float((w * y).sum() / sw)
        dx = x - mx
        denom = float((w * dx * dx).sum())
        if denom <= 1e-12:
            break
        b = max(0.5, min(2.0, float((w * dx * (y - my)).sum() / denom)))
        a = my - b * mx
    return a, b


def _pava_nondecreasing(z: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm (isotonic non-decreasing L2 projection)."""
    n = len(z)
    if n <= 1:
        return z.copy()
    blocks: list[list[float | int]] = [[float(z[i]), 1] for i in range(n)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            tot_w = int(blocks[i][1]) + int(blocks[i + 1][1])
            blocks[i][0] = (
                float(blocks[i][0]) * int(blocks[i][1])
                + float(blocks[i + 1][0]) * int(blocks[i + 1][1])
            ) / tot_w
            blocks[i][1] = tot_w
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for val, cnt in blocks:
        c = int(cnt)
        out[pos : pos + c] = float(val)
        pos += c
    return out


def _pava_monotone_bounded(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    *,
    min_slope: float = 0.5,
    max_slope: float = 2.0,
) -> np.ndarray:
    """Project (x_grid, y_grid) onto strictly invertible min_slope <= dy/dx <= max_slope."""
    # Step 1: lower bound dy/dx >= min_slope via isotonic projection of (y - min_slope * x)
    z1 = y_grid - min_slope * x_grid
    y1 = _pava_nondecreasing(z1) + min_slope * x_grid
    # Step 2: upper bound dy/dx <= max_slope via isotonic projection of (max_slope * x - y1)
    # Averaging blocks of slope >= min_slope preserves slope >= min_slope everywhere.
    z2 = max_slope * x_grid - y1
    y2 = max_slope * x_grid - _pava_nondecreasing(z2)
    return y2


def _fit_lowess_grid(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    span: float = 0.40,
    n_grid: int = 40,
    min_slope: float = 0.5,
    max_slope: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit slope-bounded Huber-LOWESS on shift (y - x) over a uniform RT grid."""
    x_min, x_max = float(x_tr.min()), float(x_tr.max())
    if x_max - x_min < 1.0 or len(x_tr) < 5:
        a, b = _huber_linear(x_tr, y_tr)
        if x_max - x_min < 1e-6:
            gx = np.array([x_min, x_min + 1.0], dtype=np.float64)
        else:
            gx = np.array([x_min, x_max], dtype=np.float64)
        gy = a + b * gx
        return gx, gy

    n = len(x_tr)
    grid = np.linspace(x_min, x_max, n_grid, dtype=np.float64)
    k = max(5, int(math.ceil(span * n)))
    shifts = y_tr - x_tr

    a0, b0 = _huber_linear(x_tr, y_tr)
    res0 = y_tr - (a0 + b0 * x_tr)
    sc = max(0.5, 1.4826 * float(np.median(np.abs(res0))))
    rob_w = np.where(
        np.abs(res0) <= 2.5 * sc,
        1.0,
        (2.5 * sc / np.maximum(np.abs(res0), 1e-12)) ** 2,
    )

    # Vectorized over all n_grid evaluation points at once (tiny n_grid x n matrix)
    D = np.abs(x_tr[np.newaxis, :] - grid[:, np.newaxis])
    kth = min(k - 1, n - 1)
    if k < n:
        part = np.partition(D, (kth, k), axis=1)
        d_kth = part[:, kth]
        d_next = part[:, k]
        h = np.maximum(np.maximum(d_next, d_kth * 1.05), 1e-6)
    else:
        d_kth = np.partition(D, kth, axis=1)[:, kth]
        h = np.maximum(d_kth * 1.15, 1e-6)
    U = np.clip(D / h[:, np.newaxis], 0.0, 1.0)
    W = ((1.0 - U**3) ** 3) * rob_w[np.newaxis, :]
    sw = np.sum(W, axis=1)
    safe_sw = np.where(sw > 1e-12, sw, 1.0)
    mx = np.sum(W * x_tr[np.newaxis, :], axis=1) / safe_sw
    my = np.sum(W * shifts[np.newaxis, :], axis=1) / safe_sw
    dx = x_tr[np.newaxis, :] - mx[:, np.newaxis]
    denom = np.sum(W * dx * dx, axis=1)
    num = np.sum(W * dx * (shifts[np.newaxis, :] - my[:, np.newaxis]), axis=1)
    slope = np.where(denom > 1e-9, num / np.where(denom > 1e-9, denom, 1.0), 0.0)
    slope = np.clip(slope, min_slope - 1.0, max_slope - 1.0)
    med_shift = float(np.median(shifts))
    g_y = np.where(sw > 1e-12, grid + my + slope * (grid - mx), grid + med_shift)

    g_y = _pava_monotone_bounded(grid, g_y, min_slope=min_slope, max_slope=max_slope)
    return grid, g_y


def _eval_grid(gx: np.ndarray, gy: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    out = np.interp(x_eval, gx, gy)
    out = np.where(x_eval < gx[0], x_eval + (gy[0] - gx[0]), out)
    out = np.where(x_eval > gx[-1], x_eval + (gy[-1] - gx[-1]), out)
    return out


def fit_rt_warp_from_anchors(
    sample_id: str,
    obs_rt: np.ndarray,
    ref_rt: np.ndarray,
    *,
    mode: str = "cv_gated",
    span: float = 0.40,
    min_anchors: int = 12,
    min_mae_seconds: float = 0.75,
    cv_improvement_ratio: float = 0.85,
    min_slope: float = 0.5,
    max_slope: float = 2.0,
) -> RTWarpModel:
    """Fit an invertible RT warp model mapping ``obs_rt -> ref_rt``."""
    x = np.asarray(obs_rt, dtype=np.float64)
    y = np.asarray(ref_rt, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = len(x)

    if mode == "none":
        return RTWarpModel(
            sample_id=sample_id,
            method="none",
            applied=False,
            n_anchors=n,
            cv_mae_before=None,
            cv_mae_after=None,
            reason="disabled",
        )
    if n < min_anchors:
        mae_id = float(np.mean(np.abs(x - y))) if n > 0 else None
        return RTWarpModel(
            sample_id=sample_id,
            method=mode,
            applied=False,
            n_anchors=n,
            cv_mae_before=mae_id,
            cv_mae_after=mae_id,
            reason=f"insufficient_anchors({n}<{min_anchors})",
        )

    # Sort deterministically by ref_rt for stratified 4-fold CV across the full gradient
    ord_y = np.argsort(y, kind="mergesort")
    x, y = x[ord_y], y[ord_y]

    # Compute 4-fold cross-validated MAE for identity, Huber-linear, and bounded Huber-LOWESS
    n_folds = max(2, min(4, n // 3)) if n >= 2 else 1
    if n < 2:
        mae_id = float(np.mean(np.abs(x - y))) if n > 0 else None
        return RTWarpModel(
            sample_id=sample_id,
            method=mode,
            applied=False,
            n_anchors=n,
            cv_mae_before=mae_id,
            cv_mae_after=mae_id,
            reason=f"insufficient_anchors({n}<2)",
        )
    id_errs = []
    lin_errs = []
    low_errs = []
    for fold in range(n_folds):
        te = np.zeros(n, dtype=np.bool_)
        te[fold::n_folds] = True
        tr = ~te
        x_tr, y_tr = x[tr], y[tr]
        x_te, y_te = x[te], y[te]
        id_errs.append(np.abs(x_te - y_te))
        a, b = _huber_linear(x_tr, y_tr)
        lin_errs.append(np.abs((a + b * x_te) - y_te))
        gx, gy = _fit_lowess_grid(
            x_tr, y_tr, span=span, min_slope=min_slope, max_slope=max_slope
        )
        low_errs.append(np.abs(_eval_grid(gx, gy, x_te) - y_te))

    mae_id = float(np.mean(np.concatenate(id_errs)))
    mae_lin = float(np.mean(np.concatenate(lin_errs)))
    mae_low = float(np.mean(np.concatenate(low_errs)))

    if mode == "linear":
        a, b = _huber_linear(x, y)
        gx = np.array([float(x.min()), float(x.max())], dtype=np.float64)
        if gx[1] - gx[0] < 1e-6:
            gx[1] = gx[0] + 1.0
        gy = a + b * gx
        return RTWarpModel(
            sample_id=sample_id,
            method="huber_linear",
            applied=True,
            n_anchors=n,
            cv_mae_before=mae_id,
            cv_mae_after=mae_lin,
            grid_raw_rt=tuple(float(v) for v in gx),
            grid_corrected_rt=tuple(float(v) for v in gy),
            min_slope=min_slope,
            max_slope=max_slope,
            reason="forced_linear",
        )

    if mode == "lowess":
        gx, gy = _fit_lowess_grid(x, y, span=span, min_slope=min_slope, max_slope=max_slope)
        return RTWarpModel(
            sample_id=sample_id,
            method="lowess_bounded",
            applied=True,
            n_anchors=n,
            cv_mae_before=mae_id,
            cv_mae_after=mae_low,
            grid_raw_rt=tuple(float(v) for v in gx),
            grid_corrected_rt=tuple(float(v) for v in gy),
            min_slope=min_slope,
            max_slope=max_slope,
            reason="forced_lowess",
        )

    # Default: cv_gated — pick best candidate (lowess vs linear) and apply ONLY if
    # drift exceeds min_mae_seconds AND CV MAE improves by at least (1 - cv_improvement_ratio).
    use_lowess = mae_low <= mae_lin + 0.02
    best_mae = mae_low if use_lowess else mae_lin
    if mae_id > min_mae_seconds and best_mae <= cv_improvement_ratio * mae_id:
        if use_lowess:
            gx, gy = _fit_lowess_grid(
                x, y, span=span, min_slope=min_slope, max_slope=max_slope
            )
            chosen = "cv_gated_lowess"
        else:
            a, b = _huber_linear(x, y)
            gx = np.array([float(x.min()), float(x.max())], dtype=np.float64)
            if gx[1] - gx[0] < 1e-6:
                gx[1] = gx[0] + 1.0
            gy = a + b * gx
            chosen = "cv_gated_linear"
        return RTWarpModel(
            sample_id=sample_id,
            method=chosen,
            applied=True,
            n_anchors=n,
            cv_mae_before=mae_id,
            cv_mae_after=best_mae,
            grid_raw_rt=tuple(float(v) for v in gx),
            grid_corrected_rt=tuple(float(v) for v in gy),
            min_slope=min_slope,
            max_slope=max_slope,
            reason="cv_improved",
        )

    return RTWarpModel(
        sample_id=sample_id,
        method="cv_gated",
        applied=False,
        n_anchors=n,
        cv_mae_before=mae_id,
        cv_mae_after=mae_id,
        min_slope=min_slope,
        max_slope=max_slope,
        reason="below_drift_threshold" if mae_id <= min_mae_seconds else "no_cv_gain",
    )


def _modal_rt_shift(diffs: np.ndarray, window: float = 15.0) -> float:
    """Find the mode of RT differences via a sliding window of width ``window``."""
    if diffs.size == 0:
        return 0.0
    if diffs.size <= 3:
        return float(np.median(diffs))
    s = np.sort(diffs)
    best_count = 0
    best_lo = 0
    best_hi = 0
    right = 0
    n = s.size
    for left in range(n):
        limit = s[left] + window
        while right < n and s[right] <= limit:
            right += 1
        cnt = right - left
        if cnt > best_count:
            best_count = cnt
            best_lo = left
            best_hi = right
    return float(np.median(s[best_lo:best_hi]))


def _extract_isolated_seed_anchors(
    mz: np.ndarray,
    rt: np.ndarray,
    height: np.ndarray,
    *,
    iso_mz_da: float = 0.02,
    iso_rt_sec: float = 25.0,
    max_candidates: int = 800,
) -> tuple[np.ndarray, np.ndarray]:
    """Select strong, isolated (m/z-unique in local RT window) seed anchors."""
    n = mz.size
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ord_m = np.argsort(mz, kind="mergesort")
    smz = mz[ord_m]
    srt = rt[ord_m]
    sh = height[ord_m]

    # Flag isolated features (no neighbor within iso_mz_da and iso_rt_sec)
    isolated = np.ones(n, dtype=np.bool_)
    for i in range(n):
        j = i + 1
        while j < n and smz[j] - smz[i] <= iso_mz_da:
            if abs(srt[j] - srt[i]) <= iso_rt_sec:
                isolated[i] = False
                isolated[j] = False
            j += 1

    keep = np.flatnonzero(isolated & np.isfinite(sh) & (sh > 0.0))
    if keep.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # RT-stratified strongest selection across 20 RT bins
    kmz = smz[keep]
    krt = srt[keep]
    kh = sh[keep]
    if keep.size <= max_candidates:
        return kmz, krt

    n_bins = 20
    per_bin = max(1, max_candidates // n_bins)
    edges = np.quantile(krt, np.linspace(0.0, 1.0, n_bins + 1))
    picked = []
    for b in range(n_bins):
        if b < n_bins - 1:
            in_b = np.flatnonzero((krt >= edges[b]) & (krt < edges[b + 1]))
        else:
            in_b = np.flatnonzero((krt >= edges[b]) & (krt <= edges[b + 1]))
        if in_b.size == 0:
            continue
        top = in_b[np.argsort(-kh[in_b], kind="mergesort")[:per_bin]]
        picked.append(top)
    idx = np.concatenate(picked) if picked else np.empty(0, dtype=np.int64)
    return kmz[idx], krt[idx]


def _match_anchors_to_file(
    anchor_mz: np.ndarray,
    anchor_rt: np.ndarray,
    file_mz: np.ndarray,
    file_rt: np.ndarray,
    file_h: np.ndarray,
    *,
    mz_tol_da: float,
    mz_tol_ppm: float,
    coarse_rt_window: float,
    fine_rt_window: float,
) -> np.ndarray:
    """Shift-aware unambiguous 1-to-1 anchor matching against one file."""
    n_a = anchor_mz.size
    matched_rt = np.full(n_a, np.nan, dtype=np.float64)
    if n_a == 0 or file_mz.size == 0:
        return matched_rt

    ord_m = np.argsort(file_mz, kind="mergesort")
    smz = file_mz[ord_m]
    srt = file_rt[ord_m]
    sh = file_h[ord_m]

    # Pass 1: estimate global modal RT shift + coarse Huber-linear stretch from unique matches
    tols = np.maximum(mz_tol_da, anchor_mz * mz_tol_ppm * 1e-6)
    lo_arr = np.searchsorted(smz, anchor_mz - tols, side="left")
    hi_arr = np.searchsorted(smz, anchor_mz + tols, side="right")
    coarse_x: list[float] = []
    coarse_y: list[float] = []
    coarse_diffs: list[float] = []
    for a in range(n_a):
        lo = int(lo_arr[a])
        hi = int(hi_arr[a])
        if hi <= lo:
            continue
        art = float(anchor_rt[a])
        hit_rt = 0.0
        hit_d = 0.0
        n_hits = 0
        for pos in range(lo, hi):
            rpos = float(srt[pos])
            d = rpos - art
            if -coarse_rt_window <= d <= coarse_rt_window:
                hit_rt = rpos
                hit_d = d
                n_hits += 1
                if n_hits > 1:
                    break
        if n_hits == 1:
            coarse_x.append(art)
            coarse_y.append(hit_rt)
            coarse_diffs.append(hit_d)

    shift0 = _modal_rt_shift(np.asarray(coarse_diffs, dtype=np.float64), window=15.0)
    a0, b0 = shift0, 1.0
    if len(coarse_x) >= 12:
        cx = np.asarray(coarse_x, dtype=np.float64)
        cy = np.asarray(coarse_y, dtype=np.float64)
        in_coarse = np.abs((cy - cx) - shift0) <= max(25.0, 0.5 * coarse_rt_window)
        if int(np.count_nonzero(in_coarse)) >= 10:
            ca, cb = _huber_linear(cx[in_coarse], cy[in_coarse])
            if 0.70 <= cb <= 1.40:
                a0, b0 = ca, cb

    # Pass 2: unambiguous match within fine_rt_window around coarse linear prediction (a0 + b0 * anchor_rt)
    used_pos: set[int] = set()
    cands = []
    sep_min = max(5.0, 0.5 * fine_rt_window)
    for a in range(n_a):
        lo = int(lo_arr[a])
        hi = int(hi_arr[a])
        if hi <= lo:
            continue
        target_rt = a0 + b0 * float(anchor_rt[a])
        local = []
        for pos in range(lo, hi):
            drt = abs(float(srt[pos]) - target_rt)
            if drt <= fine_rt_window:
                local.append((drt, pos))
        if len(local) == 1:
            drt, pos = local[0]
            cands.append((drt, -float(sh[pos]), a, pos))
        elif len(local) > 1:
            # Accept only if clearest peak is well separated from runner-up
            local.sort()
            if local[1][0] - local[0][0] >= sep_min:
                drt, pos = local[0]
                cands.append((drt, -float(sh[pos]), a, pos))

    cands.sort()
    for _, _, a, pos in cands:
        if pos in used_pos or np.isfinite(matched_rt[a]):
            continue
        used_pos.add(pos)
        matched_rt[a] = float(srt[pos])
    return matched_rt


def _select_medoid_seed_index(
    per_file_mz: list[np.ndarray],
    per_file_rt: list[np.ndarray],
    per_file_h: list[np.ndarray],
    counts: list[int],
    *,
    is_qc: list[bool] | None,
    is_blank: list[bool] | None,
    mz_tol_da: float,
    mz_tol_ppm: float,
    med_span: float,
    coarse_win: float,
    fine_win: float,
) -> int:
    """Pick the best anchor seeder (preferring verified QCs or cohort medoid, never an outlier)."""
    n_files = len(counts)
    nonblank = [i for i in range(n_files) if not (is_blank and is_blank[i]) and counts[i] > 0]
    pool = nonblank if nonblank else list(range(n_files))
    if len(pool) <= 2:
        return max(pool, key=lambda i: (counts[i], -i))

    # Prefer verified non-empty QCs when available
    if is_qc is not None:
        qc_pool = [i for i in pool if is_qc[i] and counts[i] >= 30]
        if qc_pool:
            qc_pool.sort(key=lambda i: (-counts[i], i))
            return qc_pool[len(qc_pool) // 2]

    # Pick top-5 quantile-balanced rich candidates (not just max outlier!) and score against up to 12 probes
    by_cnt = sorted(pool, key=lambda i: (counts[i], -i))
    upper_half = by_cnt[len(by_cnt) // 2 :]
    cands = (
        [upper_half[int(p)] for p in np.linspace(0, len(upper_half) - 1, min(5, len(upper_half)), dtype=np.int64)]
        if upper_half
        else by_cnt[-min(5, len(by_cnt)) :]
    )
    cands = list(dict.fromkeys(cands))
    if len(cands) == 1:
        return cands[0]

    probes = (
        [pool[int(p)] for p in np.linspace(0, len(pool) - 1, min(12, len(pool)), dtype=np.int64)]
    )
    iso_mz = max(0.02, 2.5 * mz_tol_da)
    iso_rt = min(30.0, max(10.0, 0.03 * med_span))
    best_idx = cands[0]
    best_score = (-1.0, -1)
    for ci in cands:
        smz, srt = _extract_isolated_seed_anchors(
            per_file_mz[ci],
            per_file_rt[ci],
            per_file_h[ci],
            iso_mz_da=iso_mz,
            iso_rt_sec=iso_rt,
            max_candidates=250,
        )
        if smz.size == 0:
            continue
        hit_counts = []
        for pj in probes:
            if pj == ci:
                continue
            m_rt = _match_anchors_to_file(
                smz,
                srt,
                per_file_mz[pj],
                per_file_rt[pj],
                per_file_h[pj],
                mz_tol_da=mz_tol_da,
                mz_tol_ppm=mz_tol_ppm,
                coarse_rt_window=coarse_win,
                fine_rt_window=fine_win,
            )
            hit_counts.append(int(np.count_nonzero(np.isfinite(m_rt))))
        med_hits = float(np.median(hit_counts)) if hit_counts else 0.0
        sc = (med_hits, counts[ci])
        if sc > best_score:
            best_score = sc
            best_idx = ci
    return best_idx


def compute_cohort_rt_warps(
    sample_ids: list[str],
    per_file_mz: list[np.ndarray],
    per_file_rt: list[np.ndarray],
    per_file_h: list[np.ndarray],
    *,
    mode: str = "cv_gated",
    mz_tol_da: float = 0.005,
    mz_tol_ppm: float = 15.0,
    max_anchors: int = 200,
    min_anchors: int = 12,
    min_mae_seconds: float = 0.75,
    span: float = 0.40,
    is_qc: list[bool] | None = None,
    is_blank: list[bool] | None = None,
) -> tuple[list[RTWarpModel], dict[str, Any]]:
    """Discover consensus anchors across a cohort and fit invertible RT warps per file."""
    n_files = len(sample_ids)
    if mode == "none" or n_files < 2:
        models = [
            RTWarpModel(
                sample_id=sid,
                method="none" if mode == "none" else mode,
                applied=False,
                n_anchors=0,
                cv_mae_before=None,
                cv_mae_after=None,
                reason="disabled" if mode == "none" else "single_sample",
            )
            for sid in sample_ids
        ]
        return models, {
            "mode": mode,
            "consensus_anchors": 0,
            "files_warped": 0,
            "post_warp_anchor_p90_abs_error_seconds": None,
        }

    # Estimate cohort RT span from median file span
    spans = []
    counts = []
    for fi, rt_arr in enumerate(per_file_rt):
        counts.append(rt_arr.size)
        if rt_arr.size >= 2 and not (is_blank and is_blank[fi]):
            spans.append(float(np.max(rt_arr) - np.min(rt_arr)))
    if not spans:
        for rt_arr in per_file_rt:
            if rt_arr.size >= 2:
                spans.append(float(np.max(rt_arr) - np.min(rt_arr)))
    med_span = float(np.median(spans)) if spans else 600.0
    coarse_win = min(120.0, max(30.0, 0.15 * med_span))
    fine_win = min(30.0, max(12.0, 0.04 * med_span))

    # Pick verified QC or cohort medoid as anchor seeder (resistant to dirty outliers)
    seed_idx = _select_medoid_seed_index(
        per_file_mz,
        per_file_rt,
        per_file_h,
        counts,
        is_qc=is_qc,
        is_blank=is_blank,
        mz_tol_da=mz_tol_da,
        mz_tol_ppm=mz_tol_ppm,
        med_span=med_span,
        coarse_win=coarse_win,
        fine_win=fine_win,
    )
    seed_mz, seed_rt = _extract_isolated_seed_anchors(
        per_file_mz[seed_idx],
        per_file_rt[seed_idx],
        per_file_h[seed_idx],
        iso_mz_da=max(0.02, 2.5 * mz_tol_da),
        iso_rt_sec=min(30.0, max(10.0, 0.03 * med_span)),
        max_candidates=800,
    )

    if seed_mz.size < min_anchors:
        models = [
            RTWarpModel(
                sample_id=sid,
                method=mode,
                applied=False,
                n_anchors=int(seed_mz.size),
                cv_mae_before=None,
                cv_mae_after=None,
                reason="too_few_isolated_seed_anchors",
            )
            for sid in sample_ids
        ]
        return models, {
            "mode": mode,
            "consensus_anchors": int(seed_mz.size),
            "files_warped": 0,
            "post_warp_anchor_p90_abs_error_seconds": None,
        }

    # Match seed anchors across all files (parallel across files for >= 6 files)
    obs_matrix = np.full((seed_mz.size, n_files), np.nan, dtype=np.float64)
    obs_matrix[:, seed_idx] = seed_rt
    other_fis = [fi for fi in range(n_files) if fi != seed_idx]
    n_rt_thr = min(8, os.cpu_count() or 1, len(other_fis)) if len(other_fis) >= 6 else 1
    if n_rt_thr > 1:
        def _match_one(fi: int) -> tuple[int, np.ndarray]:
            return fi, _match_anchors_to_file(
                seed_mz,
                seed_rt,
                per_file_mz[fi],
                per_file_rt[fi],
                per_file_h[fi],
                mz_tol_da=mz_tol_da,
                mz_tol_ppm=mz_tol_ppm,
                coarse_rt_window=coarse_win,
                fine_rt_window=fine_win,
            )

        with ThreadPoolExecutor(max_workers=n_rt_thr) as pool:
            for fi, col_rt in pool.map(_match_one, other_fis):
                obs_matrix[:, fi] = col_rt
    else:
        for fi in other_fis:
            obs_matrix[:, fi] = _match_anchors_to_file(
                seed_mz,
                seed_rt,
                per_file_mz[fi],
                per_file_rt[fi],
                per_file_h[fi],
                mz_tol_da=mz_tol_da,
                mz_tol_ppm=mz_tol_ppm,
                coarse_rt_window=coarse_win,
                fine_rt_window=fine_win,
            )

    # Keep anchors prevalent across non-blank/non-sparse biological files
    med_cnt = float(np.median([c for c in counts if c > 0])) if any(counts) else 0.0
    sparse_cut = max(30, int(0.15 * med_cnt)) if med_cnt >= 100 else 0
    rich_cols = np.array(
        [
            i
            for i in range(n_files)
            if not (is_blank and is_blank[i]) and counts[i] >= sparse_cut
        ],
        dtype=np.int64,
    )
    if rich_cols.size < 2:
        rich_cols = np.arange(n_files, dtype=np.int64)
    n_rich = int(rich_cols.size)
    min_req_files = 2 if n_rich <= 4 else max(3, int(math.ceil(0.50 * n_rich)))
    det_cnt = np.sum(np.isfinite(obs_matrix[:, rich_cols]), axis=1)
    keep = np.flatnonzero(det_cnt >= min_req_files)
    if keep.size < min_anchors and n_rich > 4:
        keep = np.flatnonzero(det_cnt >= max(2, int(math.ceil(0.30 * n_rich))))
    used_all_cols_fallback = False
    if keep.size < min_anchors:
        keep = np.flatnonzero(np.sum(np.isfinite(obs_matrix), axis=1) >= 2)
        used_all_cols_fallback = True

    if keep.size < min_anchors:
        models = [
            RTWarpModel(
                sample_id=sid,
                method=mode,
                applied=False,
                n_anchors=int(keep.size),
                cv_mae_before=None,
                cv_mae_after=None,
                reason=f"too_few_consensus_anchors({keep.size}<{min_anchors})",
            )
            for sid in sample_ids
        ]
        return models, {
            "mode": mode,
            "consensus_anchors": int(keep.size),
            "files_warped": 0,
            "post_warp_anchor_p90_abs_error_seconds": None,
        }

    # Consensus reference RT = nanmedian across rich non-blank cohort files
    # (or across all files when fallback anchors were drawn from all files)
    ref_cols = np.arange(n_files, dtype=np.int64) if used_all_cols_fallback else rich_cols
    ref_rt = np.nanmedian(obs_matrix[np.ix_(keep, ref_cols)], axis=1)
    fin_ref = np.isfinite(ref_rt)
    if not np.all(fin_ref):
        keep = keep[fin_ref]
        ref_rt = ref_rt[fin_ref]
    ord_r = np.argsort(ref_rt, kind="mergesort")
    keep = keep[ord_r]
    ref_rt = ref_rt[ord_r]
    if keep.size > max_anchors:
        pick = np.linspace(0, keep.size - 1, max_anchors, dtype=np.int64)
        keep = keep[pick]
        ref_rt = ref_rt[pick]
    anchor_obs = obs_matrix[keep]

    def _fit_one(fi: int) -> tuple[RTWarpModel, np.ndarray | None]:
        sid = sample_ids[fi]
        col = anchor_obs[:, fi]
        valid = np.isfinite(col) & np.isfinite(ref_rt)
        model = fit_rt_warp_from_anchors(
            sid,
            col[valid],
            ref_rt[valid],
            mode=mode,
            span=span,
            min_anchors=min_anchors,
            min_mae_seconds=min_mae_seconds,
        )
        err_arr = (
            np.abs(np.asarray(model.forward(col[valid]), dtype=np.float64) - ref_rt[valid])
            if np.any(valid)
            else None
        )
        return model, err_arr

    if n_rt_thr > 1:
        with ThreadPoolExecutor(max_workers=n_rt_thr) as pool:
            fit_res = list(pool.map(_fit_one, range(n_files)))
    else:
        fit_res = [_fit_one(fi) for fi in range(n_files)]

    models: list[RTWarpModel] = []
    post_errs = []
    files_warped = 0
    for model, err_arr in fit_res:
        models.append(model)
        if model.applied:
            files_warped += 1
        if err_arr is not None:
            post_errs.append(err_arr)

    p90_err = (
        float(np.quantile(np.concatenate(post_errs), 0.90))
        if post_errs
        else None
    )
    diagnostics = {
        "mode": mode,
        "consensus_anchors": int(len(ref_rt)),
        "files_warped": int(files_warped),
        "total_files": int(n_files),
        "post_warp_anchor_p90_abs_error_seconds": None
        if p90_err is None
        else round(p90_err, 4),
        "seed_sample_id": sample_ids[seed_idx],
    }
    return models, diagnostics
