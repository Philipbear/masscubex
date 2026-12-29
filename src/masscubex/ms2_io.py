"""On-demand MS2 spectrum reading and exact float64 spectral similarity metrics.

Provides:
- Fast on-demand MS2 extraction by ``spectrum_index`` via C++17
  ``_native.read_ms2_by_indices`` (skipping all MS1 binary decoding) with a
  pure-Python ``lxml`` fallback.
- Exact float64 spectrum cleaning (precursor removal, noise threshold, peak
  merging, L1 normalization).
- Exact Li et al. (2021) weighted spectral entropy similarity AND sqrt-weighted
  cosine similarity (GNPS/metabolomics standard), for both identity and hybrid
  (neutral-loss shifted) 1-to-1 peak matching.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import Config
from .native_pipeline import _get_native, native_available
from .readers import MS2Scan, iter_scans
from .upstream_adapter import preprocess_ms2

_LN4 = math.log(4.0)


@dataclass(frozen=True, slots=True)
class MS2Spectrum:
    precursor_mz: float | None
    polarity: str
    rt_seconds: float | None
    mz: np.ndarray
    intensity: np.ndarray


def read_ms2_spectra_by_index(
    raw_path: Path | str,
    spectrum_indices: Iterable[int],
    *,
    decode_threads: int = 1,
) -> dict[int, MS2Spectrum]:
    """Read specific MS2 spectra by ``spectrum_index`` from an mzML/mzXML file.

    Uses the C++17 fast path skipping MS1 and unselected MS2 binary payloads
    when available, with automatic pure-Python ``lxml`` fallback.
    """
    wanted = sorted({int(i) for i in spectrum_indices if i is not None and int(i) >= 0})
    if not wanted:
        return {}
    path = Path(raw_path)
    if not path.is_file():
        return {}

    if native_available():
        ext = _get_native()
        if ext is not None and callable(getattr(ext, "read_ms2_by_indices", None)):
            res = ext.read_ms2_by_indices(
                str(path),
                wanted,
                {"decode_threads": max(1, int(decode_threads))},
            )
            if res is not None:
                out: dict[int, MS2Spectrum] = {}
                for sidx, tup in res.items():
                    pmz, pol, rt, arr_mz, arr_y = tup
                    out[int(sidx)] = MS2Spectrum(
                        precursor_mz=float(pmz) if pmz is not None else None,
                        polarity=str(pol),
                        rt_seconds=float(rt) if rt is not None else None,
                        mz=np.asarray(arr_mz, dtype=np.float64),
                        intensity=np.asarray(arr_y, dtype=np.float64),
                    )
                return out

    # Pure-Python fallback
    wanted_set = set(wanted)
    max_idx = wanted[-1]
    cfg = Config(ms2_min_intensity=0.0, ms2_relative_intensity=0.0)
    out = {}
    with closing(
        iter_scans(
            path,
            include_ms2=True,
            decode_ms2=True,
            sum_ms2=True,
            assume_centroid=True,
            infer_ms1_representation=False,
        )
    ) as scans:
        for scan in scans:
            if isinstance(scan, MS2Scan):
                if scan.spectrum_index in wanted_set:
                    preprocess_ms2(scan, cfg)
                    mz = (
                        np.asarray(scan.mz, dtype=np.float64)
                        if scan.mz is not None
                        else np.empty(0, dtype=np.float64)
                    )
                    inten = (
                        np.asarray(scan.intensity, dtype=np.float64)
                        if scan.intensity is not None
                        else np.empty(0, dtype=np.float64)
                    )
                    out[int(scan.spectrum_index)] = MS2Spectrum(
                        precursor_mz=float(scan.precursor_mz)
                        if scan.precursor_mz is not None
                        else None,
                        polarity=str(scan.polarity),
                        rt_seconds=float(scan.rt) if scan.rt is not None else None,
                        mz=mz,
                        intensity=inten,
                    )
                    if len(out) == len(wanted_set):
                        break
            if scan.spectrum_index > max_idx:
                break
    return out


class MS2SpectrumCache:
    """Bounded LRU cache for on-demand cleaned MS2 spectra across files."""

    def __init__(self, max_entries: int = 8192):
        self.max_entries = max(64, int(max_entries))
        self._cache: OrderedDict[tuple[str, int], MS2Spectrum | None] = OrderedDict()

    def prefetch(self, requests: dict[str, set[int]], *, decode_threads: int = 1) -> None:
        """Batch-load missing ``(raw_path, spectrum_index)`` spectra in parallel across files."""
        pending: list[tuple[str, list[int]]] = []
        for raw_path, indices in requests.items():
            missing = [idx for idx in indices if (raw_path, idx) not in self._cache]
            if missing:
                pending.append((raw_path, missing))
        if not pending:
            return
        if native_available():
            budget = max(1, min(8, os.cpu_count() or 1))
            if len(pending) == 1:
                rp, missing = pending[0]
                loaded = read_ms2_spectra_by_index(
                    rp, missing, decode_threads=max(decode_threads, budget)
                )
                for idx in missing:
                    self._put((rp, idx), loaded.get(idx))
                return
            max_w = min(len(pending), budget)
            per_file_thr = max(1, budget // max_w)
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futs = [
                    (rp, miss, pool.submit(read_ms2_spectra_by_index, rp, miss, decode_threads=per_file_thr))
                    for rp, miss in pending
                ]
                for rp, miss, fut in futs:
                    loaded = fut.result()
                    for idx in miss:
                        self._put((rp, idx), loaded.get(idx))
            return
        for raw_path, missing in pending:
            loaded = read_ms2_spectra_by_index(
                raw_path, missing, decode_threads=decode_threads
            )
            for idx in missing:
                self._put((raw_path, idx), loaded.get(idx))

    def get(self, raw_path: str | None, spectrum_index: int | None) -> MS2Spectrum | None:
        if not raw_path or spectrum_index is None:
            return None
        key = (raw_path, int(spectrum_index))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        loaded = read_ms2_spectra_by_index(raw_path, [int(spectrum_index)])
        spec = loaded.get(int(spectrum_index))
        self._put(key, spec)
        return spec

    def _put(self, key: tuple[str, int], value: MS2Spectrum | None) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)


def clean_ms2_spectrum(
    mz: np.ndarray,
    intensity: np.ndarray,
    *,
    precursor_mz: float | None = None,
    precursor_removal_da: float = 1.6,
    noise_relative: float = 0.01,
    merge_tol_da: float = 0.02,
    max_peaks: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean and L1-normalize an MS/MS spectrum in float64.

    1. Drop non-finite, non-positive, or above-precursor peaks.
    2. Merge centroid peaks within ``merge_tol_da`` (strongest-first greedy merge).
    3. Filter peaks below ``noise_relative * max_intensity``.
    4. Retain up to ``max_peaks`` strongest peaks, sorted ascending by m/z.
    5. Normalize intensities to sum to 1.0.
    """
    mz_arr = np.asarray(mz, dtype=np.float64)
    int_arr = np.asarray(intensity, dtype=np.float64)
    if mz_arr.size == 0 or int_arr.size == 0 or mz_arr.size != int_arr.size:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    if native_available():
        ext = _get_native()
        if ext is not None and callable(getattr(ext, "clean_ms2", None)):
            pmz_val = float(precursor_mz) if (precursor_mz is not None and math.isfinite(precursor_mz)) else math.nan
            return ext.clean_ms2(
                np.ascontiguousarray(mz_arr, dtype=np.float64),
                np.ascontiguousarray(int_arr, dtype=np.float64),
                pmz_val,
                float(precursor_removal_da),
                float(noise_relative),
                float(merge_tol_da),
                int(max_peaks),
            )

    mask = np.isfinite(mz_arr) & np.isfinite(int_arr) & (mz_arr > 0.0) & (int_arr > 0.0)
    if precursor_mz is not None and math.isfinite(precursor_mz) and precursor_removal_da >= 0.0:
        mask &= mz_arr < (precursor_mz - precursor_removal_da)
    if not np.any(mask):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    mz_f = mz_arr[mask]
    int_f = int_arr[mask]

    # Sort by m/z ascending
    order = np.argsort(mz_f, kind="mergesort")
    mz_f = mz_f[order]
    int_f = int_f[order]

    # Merge peaks within merge_tol_da, strongest-first (standard spectral entropy clean)
    if merge_tol_da > 0.0 and mz_f.size > 1:
        n = mz_f.size
        used = np.zeros(n, dtype=np.bool_)
        by_int = np.argsort(-int_f, kind="mergesort")
        m_list = []
        i_list = []
        for idx in by_int:
            if used[idx]:
                continue
            center = mz_f[idx]
            lo = int(np.searchsorted(mz_f, center - merge_tol_da, side="left"))
            hi = int(np.searchsorted(mz_f, center + merge_tol_da, side="right"))
            sum_i = 0.0
            sum_mi = 0.0
            for j in range(lo, hi):
                if not used[j]:
                    used[j] = True
                    v = float(int_f[j])
                    sum_i += v
                    sum_mi += float(mz_f[j]) * v
            if sum_i > 0.0:
                m_list.append(sum_mi / sum_i)
                i_list.append(sum_i)
        mz_f = np.asarray(m_list, dtype=np.float64)
        int_f = np.asarray(i_list, dtype=np.float64)
        order = np.argsort(mz_f, kind="mergesort")
        mz_f = mz_f[order]
        int_f = int_f[order]

    if noise_relative > 0.0 and int_f.size > 0:
        cutoff = float(int_f.max()) * noise_relative
        keep = int_f >= cutoff
        mz_f = mz_f[keep]
        int_f = int_f[keep]

    if max_peaks > 0 and mz_f.size > max_peaks:
        top = np.argsort(-int_f, kind="mergesort")[:max_peaks]
        top.sort()
        mz_f = mz_f[top]
        int_f = int_f[top]

    total = float(int_f.sum())
    if total <= 0.0 or not math.isfinite(total):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.ascontiguousarray(mz_f), np.ascontiguousarray(int_f / total)


def entropy_weight_intensities(probs: np.ndarray) -> np.ndarray:
    """Apply Li et al. (2021) spectral-entropy intensity weighting when S < 3."""
    if probs.size == 0:
        return probs
    p = probs[probs > 0.0]
    if p.size != probs.size:
        probs = np.where(probs > 0.0, probs, 0.0)
        s = float(probs.sum())
        if s <= 0.0:
            return np.empty(0, dtype=np.float64)
        probs = probs / s
        p = probs[probs > 0.0]
    entropy = float(-np.sum(p * np.log(p)))
    if entropy >= 3.0:
        return probs
    weight = 0.25 + 0.25 * entropy
    weighted = np.power(probs, weight)
    total = float(weighted.sum())
    if total <= 0.0:
        return probs
    return weighted / total


def _match_peaks_1to1(
    mz_a: np.ndarray,
    w_a: np.ndarray,
    mz_b: np.ndarray,
    w_b: np.ndarray,
    *,
    tol_da: float = 0.02,
    tol_ppm: float = 0.0,
    precursor_shift: float | None = None,
) -> list[tuple[int, int]]:
    """Greedy 1-to-1 fragment peak matching (identity, or identity + shifted hybrid)."""
    na = mz_a.size
    nb = mz_b.size
    if na == 0 or nb == 0:
        return []

    def _tol(m: float) -> float:
        return max(tol_da, m * tol_ppm * 1e-6) if tol_ppm > 0.0 else tol_da

    # Collect candidate pairs (score, -dmz, i, j)
    edges: dict[tuple[int, int], tuple[float, float]] = {}

    def _add_shift(shift: float) -> None:
        for i in range(na):
            target = float(mz_a[i]) - shift
            t = _tol(float(mz_a[i]))
            lo = int(np.searchsorted(mz_b, target - t, side="left"))
            hi = int(np.searchsorted(mz_b, target + t, side="right"))
            for j in range(lo, hi):
                dmz = abs(float(mz_b[j]) - target)
                if dmz <= t:
                    score = float(w_a[i] * w_b[j])
                    key = (i, j)
                    prev = edges.get(key)
                    if prev is None or (score, -dmz) > prev:
                        edges[key] = (score, -dmz)

    _add_shift(0.0)
    if precursor_shift is not None and abs(precursor_shift) > 1e-6:
        _add_shift(float(precursor_shift))

    if not edges:
        return []

    ranked = sorted(edges.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0][0], kv[0][1]))
    used_a = np.zeros(na, dtype=np.bool_)
    used_b = np.zeros(nb, dtype=np.bool_)
    matched: list[tuple[int, int]] = []
    for (i, j), _ in ranked:
        if not used_a[i] and not used_b[j]:
            used_a[i] = True
            used_b[j] = True
            matched.append((i, j))
    return matched


def spectral_similarity(
    mz_a: np.ndarray,
    int_a: np.ndarray,
    mz_b: np.ndarray,
    int_b: np.ndarray,
    *,
    tol_da: float = 0.02,
    tol_ppm: float = 0.0,
    precursor_shift: float | None = None,
    already_cleaned: bool = True,
    precursor_a: float | None = None,
    precursor_b: float | None = None,
    precursor_removal_da: float = 1.6,
) -> tuple[float, float, int]:
    """Compute ``(entropy_similarity, cosine_similarity, matched_peaks)`` in float64.

    - ``entropy_similarity`` uses Li et al. (2021) weighted spectral entropy.
    - ``cosine_similarity`` uses sqrt-weighted intensity cosine (GNPS standard,
      unit-L2 normalized ``sqrt(p)``).
    - When ``precursor_shift`` is provided (``precursor_a - precursor_b``),
      performs hybrid/modified 1-to-1 matching allowing both direct fragment
      matches and ``precursor_shift`` neutral-loss matches without double counting.
    """
    if not already_cleaned:
        mz_a, int_a = clean_ms2_spectrum(
            mz_a,
            int_a,
            precursor_mz=precursor_a,
            precursor_removal_da=precursor_removal_da,
            merge_tol_da=tol_da,
        )
        mz_b, int_b = clean_ms2_spectrum(
            mz_b,
            int_b,
            precursor_mz=precursor_b,
            precursor_removal_da=precursor_removal_da,
            merge_tol_da=tol_da,
        )
    if mz_a.size == 0 or mz_b.size == 0:
        return 0.0, 0.0, 0

    if native_available():
        ext = _get_native()
        if ext is not None and callable(getattr(ext, "spectral_similarity", None)):
            has_sh = precursor_shift is not None and math.isfinite(precursor_shift) and abs(precursor_shift) > 1e-6
            return ext.spectral_similarity(
                np.ascontiguousarray(mz_a, dtype=np.float64),
                np.ascontiguousarray(int_a, dtype=np.float64),
                np.ascontiguousarray(mz_b, dtype=np.float64),
                np.ascontiguousarray(int_b, dtype=np.float64),
                float(tol_da),
                float(tol_ppm),
                1 if has_sh else 0,
                float(precursor_shift) if has_sh else 0.0,
            )

    # Ensure finite non-negative L1-normalized probabilities for cosine (sqrt(p) has unit L2 norm!)
    ia_pos = np.where(np.isfinite(int_a) & (int_a > 0.0), int_a, 0.0)
    ib_pos = np.where(np.isfinite(int_b) & (int_b > 0.0), int_b, 0.0)
    sa = float(ia_pos.sum())
    sb = float(ib_pos.sum())
    if not math.isfinite(sa) or sa <= 0.0 or not math.isfinite(sb) or sb <= 0.0:
        return 0.0, 0.0, 0
    pa = ia_pos / sa if abs(sa - 1.0) > 1e-12 else ia_pos
    pb = ib_pos / sb if abs(sb - 1.0) > 1e-12 else ib_pos

    # Weighted probabilities for Li et al. (2021) spectral entropy
    wa = entropy_weight_intensities(pa)
    wb = entropy_weight_intensities(pb)
    # Unit-L2 sqrt weights for GNPS cosine similarity
    ca = np.sqrt(np.maximum(pa, 0.0))
    cb = np.sqrt(np.maximum(pb, 0.0))

    matches = _match_peaks_1to1(
        mz_a,
        wa,
        mz_b,
        wb,
        tol_da=tol_da,
        tol_ppm=tol_ppm,
        precursor_shift=precursor_shift,
    )
    if not matches:
        return 0.0, 0.0, 0

    ent_sum = 0.0
    cos_sum = 0.0
    for i, j in matches:
        p = float(wa[i])
        q = float(wb[j])
        if p > 0.0 and q > 0.0:
            pq = p + q
            ent_sum += pq * math.log(pq) - p * math.log(p) - q * math.log(q)
        cos_sum += float(ca[i] * cb[j])

    entropy_sim = max(0.0, min(1.0, ent_sum / _LN4))
    cosine_sim = max(0.0, min(1.0, cos_sum))
    return entropy_sim, cosine_sim, len(matches)
