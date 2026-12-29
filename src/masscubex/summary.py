"""Float64 chromatographic trace segmentation and feature summarization.

Improvements over legacy MassCube 1.2.22 summarization:
- Full float64 m/z, height and trapezoidal area (no float32 or int() truncation).
- Intensity-weighted central m/z over scans >= 50% of apex height.
- Non-overlapping half-open valley splits (eliminates valley double-counting).
- Valley depth guard preventing over-splitting on shallow baseline ripples.
- 3-of-4 scan continuity core (when min_scans >= 3) rejecting scattered shot noise.
- Sawtooth / flat-bleed discard when peak_shape_guard=True, noise_score > limit
  and gaussian_similarity < 0.50 (preserves high-Gaussian tailing metabolites).
"""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

try:
    from scipy.ndimage import _filters, _nd_image
except ImportError:  # Future SciPy versions may reorganize private helpers.
    _filters = _nd_image = None

from .chromatograms import select_peaks
from .measurements import (
    gaussian_similarity_and_fwhm,
    integrated_area_seconds,
    noise_score_at_apex,
)


@lru_cache(maxsize=128)
def gaussian_weights(sigma):
    """Order-zero Gaussian kernel matching scipy.ndimage.gaussian_filter1d."""
    radius = int(4.0 * sigma + 0.5)
    weights = np.ascontiguousarray(_filters._gaussian_kernel1d(sigma, 0, radius)[::-1])
    weights.flags.writeable = False
    return weights


def smooth_padded(values, weights):
    """Apply cached 1-D correlation on zero-padded float64 signal."""
    signal = np.empty(len(values) + 2, dtype=np.float64)
    signal[0] = signal[-1] = 0.0
    signal[1:-1] = values
    result = np.empty(len(signal), dtype=np.float64)
    _nd_image.correlate1d(signal, weights, 0, result, 2, 0.0, 0)
    return result


@njit(cache=True, nogil=True)
def _select_raw_peaks(values, smooth, distance, prominence):
    """Select smoothed peaks and apply the raw-intensity median gate."""
    peaks, ambiguous = select_peaks(smooth, distance, smooth.max() * prominence)
    if ambiguous or not len(peaks):
        return peaks, ambiguous
    if np.isnan(values).any():
        return np.empty(0, dtype=np.int64), False
    middle = len(values) // 2
    partitioned = np.partition(values, middle)
    median = float(partitioned[middle])
    if len(values) % 2 == 0:
        lower = float(partitioned[:middle].max())
        median = (lower + median) * 0.5
    selected = np.empty(len(peaks), dtype=np.int64)
    count = 0
    for peak in peaks:
        raw_peak = peak - 1
        if values[raw_peak] > median:
            selected[count] = raw_peak
            count += 1
    return selected[:count], False


def _scipy_maxima(values, sigma, prominence, distance):
    smooth = gaussian_filter1d(np.r_[0.0, values.astype(np.float64), 0.0], sigma)
    peaks, _ = find_peaks(smooth, prominence=smooth.max() * prominence, distance=distance)
    if not len(peaks) or np.isnan(values).any():
        return np.empty(0, dtype=np.int64)
    median = float(np.median(values))
    raw_peaks = peaks - 1
    return raw_peaks[values[raw_peaks] > median].astype(np.int64)


def maxima(values, config, times=None):
    sigma = float(config.smoothing_sigma)
    distance = int(config.peak_distance)
    if times is not None and len(times) > 1 and (
        config.smoothing_seconds > 0 or config.peak_distance_seconds > 0
    ):
        dt = float(np.median(np.diff(times)))
        if dt > 0:
            if config.smoothing_seconds > 0:
                sigma = max(1e-6, config.smoothing_seconds / dt)
            if config.peak_distance_seconds > 0:
                distance = max(1, int(np.ceil(config.peak_distance_seconds / dt)))
    if distance > np.iinfo(np.int64).max:
        return _scipy_maxima(values, sigma, config.peak_prominence, distance)
    try:
        smooth = smooth_padded(values, gaussian_weights(sigma))
    except (AttributeError, TypeError):
        smooth = gaussian_filter1d(np.r_[0.0, values.astype(np.float64), 0.0], sigma)
    peaks, ambiguous = _select_raw_peaks(values, smooth, distance, config.peak_prominence)
    if ambiguous:
        return _scipy_maxima(values, sigma, config.peak_prominence, distance)
    return peaks


@njit(cache=True, nogil=True)
def _span_state(y, left, right):
    """Trim zeros, count observations and select the first maximum in one pass."""
    while left < right and y[left] == 0:
        left += 1
    while right > left and y[right - 1] == 0:
        right -= 1
    apex, count = left, 0
    if left < right:
        height = y[left]
        for i in range(left, right):
            value = y[i]
            if value > 0:
                count += 1
            if value > height or (np.isnan(value) and not np.isnan(height)):
                apex, height = i, value
    return left, right, count, apex


@njit(cache=True, nogil=True)
def _has_continuity_core(y, min_scans):
    """Require >=3 positive scans within some 4-scan window when min_scans >= 3."""
    if min_scans < 3:
        return True
    n = len(y)
    if n < 3:
        return False
    window = 0
    for i in range(n):
        if y[i] > 0.0:
            window += 1
        if i >= 4 and y[i - 4] > 0.0:
            window -= 1
        if window >= 3:
            return True
    return False


@njit(cache=True, nogil=True)
def _core3_level(y):
    """Highest intensity threshold L for which y >= L contains a 3-of-4 scan core."""
    n = len(y)
    if n < 3:
        return 0.0
    if n == 3:
        return min(y[0], min(y[1], y[2]))
    best = 0.0
    for i in range(n - 3):
        a, b, c, d = y[i], y[i + 1], y[i + 2], y[i + 3]
        # 3rd largest of 4 values = 2nd smallest of 4 values.
        if a > b:
            a, b = b, a
        if c > d:
            c, d = d, c
        if a > c:
            a, c = c, a
        if b > d:
            b, d = d, b
        second_min = b if b < c else c
        if second_min > best:
            best = second_min
    return best


def _filter_shallow_valleys(values, peaks, valley_ratio=0.80):
    """Merge adjacent peak candidates whose intervening valley is too shallow."""
    if len(peaks) < 2:
        return peaks
    kept = [int(peaks[0])]
    for pk in peaks[1:]:
        pk = int(pk)
        prev = kept[-1]
        valley = float(np.min(values[prev : pk + 1]))
        if valley <= valley_ratio * min(float(values[prev]), float(values[pk])):
            kept.append(pk)
        elif values[pk] > values[prev]:
            kept[-1] = pk
    return np.asarray(kept, dtype=np.int64)


def _smooth3(values):
    """Lightweight 3-point binomial filter [0.25, 0.5, 0.25] for jitter separation."""
    if len(values) < 3:
        return values
    out = np.empty_like(values, dtype=np.float64)
    out[1:-1] = 0.25 * values[:-2] + 0.5 * values[1:-1] + 0.25 * values[2:]
    out[0] = 0.5 * values[0] + 0.25 * values[1]
    out[-1] = 0.25 * values[-2] + 0.5 * values[-1]
    return out


def _is_noisy_guard(values, apex_rel, noise, noise_limit):
    """Distinguish noisy/bleed/sawtooth traces from smooth multi-isomer EICs."""
    if noise <= noise_limit:
        return False
    if len(values) < 20:
        return True
    peak = float(values[apex_rel])
    if peak <= 0.0:
        return True
    if float(np.median(values)) >= 0.25 * peak:
        return True
    sm = _smooth3(values)
    nsc_sm = noise_score_at_apex(sm, int(np.argmax(sm)))
    return max(0.0, noise - nsc_sm) >= 1.0


def _weighted_central_mz(mz_slice, values, apex_rel):
    """Intensity-weighted m/z over scans at or above 50% of apex height."""
    height = float(values[apex_rel])
    if height <= 0.0 or not np.isfinite(height):
        return float(mz_slice[apex_rel])
    mask = values >= 0.5 * height
    if np.any(mask):
        weights = values[mask] / height
        total = float(np.sum(weights))
        if total > 0.0 and np.isfinite(total):
            return float(np.sum(mz_slice[mask] * weights) / total)
    return float(mz_slice[apex_rel])


def summarize_intervals(
    trace, config, polarity, feature_type, status, scan_indices=None, discarded_spans=None
):
    mz_arr = np.asarray(trace[:, 0], dtype=np.float64)
    y = np.asarray(trace[:, 1], dtype=np.float64)
    seconds = np.asarray(trace[:, 2], dtype=np.float64)
    thresholds = np.asarray(trace[:, 3], dtype=np.float64)
    left, right, count, apex = _span_state(y, 0, len(y))
    if left == right:
        return
    if count < config.min_scans:
        return
    parent_mass = _weighted_central_mz(mz_arr[left:right], y[left:right], apex - left)
    # (left, right, was_split, terminal, cached_noise, count, first_apex)
    intervals = [(left, right, False, False, None, count, apex)]
    noise_limit = config.peak_noise_score_limit if config.peak_shape_guard else np.inf
    if config.segment:
        for _ in range(config.segmentation_passes):
            following = []
            for left, right, split, terminal, noise, count, apex in intervals:
                if terminal:
                    following.append((left, right, split, terminal, noise, count, apex))
                    continue
                values = y[left:right]
                noise = noise_score_at_apex(values, apex - left)
                if count < 5 or _is_noisy_guard(values, apex - left, noise, noise_limit):
                    following.append((left, right, split, True, noise, count, apex))
                    continue
                peaks = maxima(values, config, seconds[left:right])
                peaks = _filter_shallow_valleys(values, peaks)
                if len(peaks) < 2:
                    following.append((left, right, split, True, noise, count, apex))
                    continue
                valleys = [left]
                for a, b in zip(peaks[:-1], peaks[1:]):
                    if b - a >= 2:
                        valleys.append(left + int(a + 1 + np.argmin(values[a + 1 : b])))
                    else:
                        valleys.append(left + int(b))
                valleys.append(right)
                # Half-open non-overlapping intervals [a, b) avoid valley double-counting.
                for a, b in zip(valleys[:-1], valleys[1:]):
                    aa, bb, observed, top = _span_state(y, a, b)
                    if aa < bb:
                        following.append((aa, bb, True, False, None, observed, top))
            intervals = following
            if all(item[3] for item in intervals):
                break

    keep_trace = config.group_ions or config.associate_ms2
    for left, right, split, _, noise, count, apex in intervals:
        values = y[left:right]
        if count < config.min_scans:
            continue
        if not _has_continuity_core(values, config.min_scans):
            continue
        apex_rel = apex - left
        if noise is None:
            noise = noise_score_at_apex(values, apex_rel)
        times = seconds[left:right]
        gsim, fwhm = gaussian_similarity_and_fwhm(times, values, apex_rel)
        guarded = config.peak_shape_guard and _is_noisy_guard(values, apex_rel, noise, noise_limit)
        # Discard non-chromatographic sawtooth/flat-bleed noise while keeping
        # genuinely bell-shaped broad/tailing metabolites and smooth multi-isomer EICs.
        if guarded and (gsim < 0.50 or noise > 6.0):
            if discarded_spans is not None:
                # Continuous rejected traces spanning >=120s (>=30 scans) are persistent
                # column/solvent bleed; shorter poor-shape traces stay per-peak poor_ms1_peak.
                is_long_bleed = (float(times[-1] - times[0]) >= 120.0) and (int(count) >= 30)
                discarded_spans.append(
                    (
                        _weighted_central_mz(mz_arr[left:right], values, apex_rel),
                        float(times[0]),
                        float(times[-1]),
                        polarity,
                        is_long_bleed,
                    )
                )
            continue
        height = float(y[apex])
        area = integrated_area_seconds(times, values)
        threshold = float(thresholds[apex])
        if (
            config.noise_mode == "adaptive"
            and config.noise_estimator == "robust"
            and config.peak_shape_guard
            and config.min_scans >= 5
            and threshold > config.min_intensity
        ):
            # Reject low/moderate-SNR flat boxcars and broken edge stubs lacking
            # bell shape (preserving detector-saturated high-SNR peaks and noiseless
            # synthetic fixtures), and apply apex-SNR hysteresis (keeping gentle
            # scan-level flanks while requiring apex significance >= 2.5x noise
            # threshold, relaxed to >= 1.8x for clean bell-shaped peaks gsim >= 0.80).
            snr = height / threshold
            if snr < 2.5 and not (snr >= 1.8 and gsim >= 0.80):
                continue
            if snr < 10.0 and gsim < 0.35:
                span = max(1e-6, float(times[-1] - times[0]))
                flat = area / (height * span) if height > 0.0 else 0.0
                is_edge = apex_rel == 0 or apex_rel == len(values) - 1
                if is_edge or flat > 0.78:
                    continue
        mass = _weighted_central_mz(mz_arr[left:right], values, apex_rel)
        apex_scan_idx = (
            int(scan_indices[apex])
            if scan_indices is not None and scan_indices[apex] >= 0
            else None
        )
        yield feature_type(
            mz=mass,
            rt_apex_seconds=float(seconds[apex]),
            rt_start_seconds=float(times[0]),
            rt_end_seconds=float(times[-1]),
            peak_height=height,
            peak_area=area,
            scan_count=int(count),
            fwhm_seconds=float(fwhm),
            noise_score=float(noise),
            apex_scan_index=apex_scan_idx,
            apex_noise_threshold=threshold,
            apex_threshold_ratio=height / threshold if threshold > 0 else None,
            polarity=polarity,
            intensity=height if config.quant_method == "peak_height" else area,
            quant_method=config.quant_method,
            gaussian_similarity=float(gsim),
            segmentation_status=status(config.segment, split, guarded),
            trace=np.column_stack((values, times)) if keep_trace else None,
            _parent_mz=parent_mass,
        )
