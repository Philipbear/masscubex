"""MS1/MS2 float64 preprocessing, profile centroiding and bounded centroid merging."""

from dataclasses import replace

import numpy as np
from numba import njit

from .centroid import centroid_profile
from .noise import estimate_noise
from .noise_regions import profile_baseline_bins


def resolve_ms2_filter(source, config):
    """Resolve instrument-agnostic MS2 minimum intensity (no vendor-header heuristic)."""
    if config.ms2_min_intensity is not None:
        return config
    return replace(config, ms2_min_intensity=0.0)


@njit(cache=True, nogil=True)
def _merge_centroids_f64(mz, intensity, threshold, tolerance):
    """Diameter-bounded float64 centroid merging without single-linkage chaining."""
    n = len(mz)
    out_mz = np.empty(n, dtype=np.float64)
    out_y = np.empty(n, dtype=np.float64)
    out_t = np.empty(n, dtype=np.float64)
    count = 0
    i = 0
    while i < n:
        anchor = mz[i]
        total_y = intensity[i]
        weighted_mz = mz[i] * intensity[i]
        max_t = threshold[i]
        j = i + 1
        while j < n and mz[j] - anchor < tolerance:
            y_j = intensity[j]
            total_y += y_j
            weighted_mz += mz[j] * y_j
            if threshold[j] > max_t:
                max_t = threshold[j]
            j += 1
        out_mz[count] = weighted_mz / total_y if total_y > 0.0 else anchor
        out_y[count] = total_y
        out_t[count] = max_t
        count += 1
        i = j
    return out_mz[:count], out_y[:count], out_t[:count]


def merge_centroids(mz, intensity, threshold, tolerance):
    """Float64 diameter-bounded adjacent-centroid merging."""
    mz = np.ascontiguousarray(mz, dtype=np.float64)
    intensity = np.ascontiguousarray(intensity, dtype=np.float64)
    threshold = np.ascontiguousarray(threshold, dtype=np.float64)
    if tolerance <= 0 or len(mz) <= 1:
        return mz, intensity, threshold
    if np.any(mz[1:] < mz[:-1]):
        order = np.argsort(mz, kind="stable")
        mz, intensity, threshold = mz[order], intensity[order], threshold[order]
    if not np.any(np.diff(mz) < tolerance):
        return mz, intensity, threshold
    return _merge_centroids_f64(mz, intensity, threshold, float(tolerance))


def preprocess_ms1(scan, config):
    """Float64 MS1 preprocessing: centroid profile first, then apply adaptive noise."""
    mz = np.ascontiguousarray(scan.mz, dtype=np.float64)
    intensity = np.ascontiguousarray(scan.intensity, dtype=np.float64)
    if scan.centroided:
        _, _, threshold = estimate_noise(mz, intensity, config)
        keep = (intensity > threshold) & (mz > 0) & (mz < 100000)
        mz, intensity, threshold = mz[keep], intensity[keep], threshold[keep]
    else:
        if config.profile_mode != "centroid":
            raise ValueError(
                f"Profile MS1 spectrum {scan.native_id}; set --profile-mode centroid to process it"
            )
        if config.noise_mode == "none":
            zeros = np.zeros(len(mz), dtype=np.float64)
            floor = np.full(len(mz), float(config.min_intensity), dtype=np.float64)
            mz, intensity, threshold = centroid_profile(
                mz, intensity, zeros, floor, config.profile_min_points, config.profile_gap_factor
            )
        else:
            # Estimate continuous non-zero baseline per bin (0 for zero-padded profiles)
            # to reject single-bin spikes and keep moments pedestal-free, then apply the
            # unified adaptive noise estimator to the resulting centroid heights.
            base_raw = profile_baseline_bins(mz, intensity, float(config.noise_window_da))
            support = np.maximum(base_raw, float(config.min_intensity))
            cmz, cy, base_at_apex = centroid_profile(
                mz,
                intensity,
                base_raw,
                support,
                config.profile_min_points,
                config.profile_gap_factor,
            )
            _, _, thr = estimate_noise(cmz, cy, config)
            threshold = np.maximum(thr, base_at_apex)
            keep = (cy > threshold) & (cmz > 0) & (cmz < 100000)
            mz, intensity, threshold = cmz[keep], cy[keep], threshold[keep]
    return merge_centroids(mz, intensity, threshold, config.centroid_mz_tolerance_da)


def preprocess_ms2(scan, config):
    """Float64 MS2 centroiding (for profile MS2), intensity filtering and centroid merging."""
    if scan.mz is None:
        return
    mz = np.ascontiguousarray(scan.mz, dtype=np.float64)
    intensity = np.ascontiguousarray(scan.intensity, dtype=np.float64)
    if scan.centroided is False and len(mz) >= config.profile_min_points:
        base_raw = profile_baseline_bins(mz, intensity, float(config.noise_window_da))
        mz, intensity, _ = centroid_profile(
            mz,
            intensity,
            base_raw,
            base_raw,
            config.profile_min_points,
            config.profile_gap_factor,
        )
    absolute = 0.0 if config.ms2_min_intensity is None else float(config.ms2_min_intensity)
    cutoff = max(absolute, float(intensity.max(initial=0.0)) * float(config.ms2_relative_intensity))
    keep = (mz > 0) & (mz < 100000) & (intensity > cutoff)
    mz, intensity = mz[keep], intensity[keep]
    scan.mz, scan.intensity, _ = merge_centroids(
        mz, intensity, np.zeros(len(mz), dtype=np.float64), config.centroid_mz_tolerance_da
    )
    scan.fragment_intensity = float(np.sum(scan.intensity, dtype=np.float64))
    scan.peak_count = int(len(scan.mz))
