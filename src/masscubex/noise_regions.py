"""One stable MS1 noise estimate per fixed m/z region, including empty queries."""

import numpy as np
from numba import njit


@njit(cache=True)
def _moments(values, sigma=3.0):
    # Center before summation: a large baseline must not erase a small spread.
    origin = values[0]
    shifted = values - origin
    center = np.mean(shifted)
    variance = np.mean((shifted - center) ** 2)
    mean, std = origin + center, np.sqrt(variance)
    if not np.isfinite(mean + sigma * std):
        raise ValueError("MS1 intensity range overflows noise-estimation moments")
    return mean, std


@njit(cache=True)
def _region_moments(intensity, fraction, minimum, clipped, iterations, clip_sigma, sigma=3.0):
    values = intensity[intensity > 0]
    if len(values) < minimum:
        return 0.0, 0.0, False
    if not clipped:
        count = max(minimum, int(np.ceil(fraction * len(values))))
        selected = np.partition(values, count - 1)[:count]
        mean, std = _moments(selected, sigma)
    else:
        for _ in range(iterations):
            mean, std = _moments(values, sigma)
            values = values[values <= mean + clip_sigma * std]
            if len(values) < minimum:
                return 0.0, 0.0, False
        mean, std = _moments(values, sigma)
    return mean, std, True


@njit(cache=True)
def _robust_region(intensity, width, fraction, minimum, floor, sigma, dense_scan):
    """Scale-invariant robust background estimator for one m/z bin.

    - Dense shot-noise carpets (identified at scan level or via extreme bin
      density / floor ties) use upper-semi-MAD in log-intensity on the lower
      background fraction, with iterative 3-sigma linear clipping when floor
      ties collapse log-MAD.
    - Sparse vendor-thresholded spectra (e.g. Orbitrap FTMS) use gentle
      low-tail moments so real co-eluting biological ions are preserved.
    """
    pos = intensity[intensity > 0]
    m = len(pos)
    if m < minimum:
        return 0.0, 0.0, floor, False
    min_v = pos[0]
    for i in range(1, m):
        if pos[i] < min_v:
            min_v = pos[i]
    ties = 0
    for i in range(m):
        if pos[i] == min_v:
            ties += 1
    tie_frac = ties / m
    scale_bins = width / 100.0
    use_full_bg = (
        (dense_scan and m >= 25)
        or (m >= 600.0 * scale_bins)
        or (m >= 40 and tie_frac >= 0.25)
    )
    if use_full_bg:
        k0_sig = max(10, int(np.round(50.0 * scale_bins)))
        f_bg = 1.0 - k0_sig / m
        if f_bg < 0.50:
            f_bg = 0.50
        elif f_bg > 0.92:
            f_bg = 0.92
        nbg = max(12, int(np.ceil(f_bg * m)))
        if nbg > m:
            nbg = m
        bg = np.partition(pos, nbg - 1)[:nbg]
        lv = np.log(bg)
        med = float(np.median(lv))
        upper_count = 0
        for i in range(nbg):
            if lv[i] >= med:
                upper_count += 1
        sig = 0.0
        if upper_count > 0:
            upper = np.empty(upper_count, dtype=np.float64)
            u = 0
            for i in range(nbg):
                if lv[i] >= med:
                    upper[u] = lv[i] - med
                    u += 1
            sig = 1.4826 * float(np.median(upper))
        if sig <= 1e-6:
            cur = bg
            for _ in range(3):
                mu, sd = _moments(cur, sigma)
                if sd <= 0.0 or len(cur) < 10:
                    break
                nxt = cur[cur <= mu + 3.0 * sd]
                if len(nxt) < 10 or len(nxt) == len(cur):
                    break
                cur = nxt
            mu, sd = _moments(cur, sigma)
            thr = mu + sigma * sd
            if not np.isfinite(thr):
                raise ValueError("MS1 intensity range overflows noise-estimation moments")
            return mu, sd, max(floor, thr), True
        sig_cap = 1.40 if m >= 1000 else 1.15
        if sig > sig_cap:
            sig = sig_cap
        base_val = np.exp(med)
        thr_val = np.exp(med + sigma * sig)
        if not np.isfinite(thr_val):
            raise ValueError("MS1 intensity range overflows noise-estimation moments")
        sd_val = (thr_val - base_val) / sigma if sigma > 0.0 else 0.0
        return base_val, sd_val, max(floor, thr_val), True

    sparse_sigma = sigma if sigma < 3.0 else 3.0
    count = max(minimum, int(np.ceil(fraction * m)))
    if count > m:
        count = m
    selected = np.partition(pos, count - 1)[:count]
    mu, sd = _moments(selected, sparse_sigma)
    return mu, sd, max(floor, mu + sparse_sigma * sd), True


@njit(cache=True, nogil=True)
def _scan_is_dense(mz, intensity, width):
    """Identify spectra carpeted with shot noise across the acquired m/z range."""
    n = len(mz)
    if n < 25:
        return False
    total_pos = 0
    n_bins = 0
    start = 0
    # Upper bound on number of bins is n.
    counts = np.empty(n, dtype=np.float64)
    while start < n:
        key = np.floor(mz[start] / width)
        end = start + 1
        while end < n and np.floor(mz[end] / width) == key:
            end += 1
        c = 0
        for i in range(start, end):
            if intensity[i] > 0.0:
                c += 1
        if c > 0:
            counts[n_bins] = float(c)
            n_bins += 1
            total_pos += c
        start = end
    if n_bins == 0:
        return False
    span = mz[n - 1] - mz[0]
    if span < width:
        span = width
    pts_per_100da = total_pos * (100.0 / span)
    med_bin_100da = float(np.median(counts[:n_bins])) * (100.0 / width)
    return (pts_per_100da >= 200.0) or (med_bin_100da >= 150.0)


@njit(cache=True, nogil=True)
def estimate_robust_bins(mz, intensity, width, fraction, minimum, floor, sigma):
    """Scan-density-aware robust noise estimation in fixed half-open m/z bins."""
    n = len(mz)
    mean = np.zeros(n, dtype=np.float64)
    std = np.zeros(n, dtype=np.float64)
    threshold = np.full(n, floor, dtype=np.float64)
    if n == 0:
        return mean, std, threshold
    dense_scan = _scan_is_dense(mz, intensity, width)
    start = 0
    while start < n:
        key = np.floor(mz[start] / width)
        end = start + 1
        while end < n and np.floor(mz[end] / width) == key:
            end += 1
        mu, sd, thr, supported = _robust_region(
            intensity[start:end], width, fraction, minimum, floor, sigma, dense_scan
        )
        if supported:
            mean[start:end] = mu
            std[start:end] = sd
            threshold[start:end] = thr
        start = end
    return mean, std, threshold


@njit(cache=True, nogil=True)
def profile_baseline_bins(mz, intensity, width):
    """Estimate continuous non-zero profile baseline per bin (0 for zero-padded profiles).

    Prevents single-bin electronic spikes sitting on a constant positive offset
    from passing ``centroid_profile`` while keeping centroid moments pedestal-free.
    """
    n = len(mz)
    baseline = np.zeros(n, dtype=np.float64)
    start = 0
    while start < n:
        key = np.floor(mz[start] / width)
        end = start + 1
        while end < n and np.floor(mz[end] / width) == key:
            end += 1
        length = end - start
        if length >= 20:
            zeros = 0
            for i in range(start, end):
                if intensity[i] <= 0.0:
                    zeros += 1
            if zeros / length < 0.05:
                vals = intensity[start:end]
                k = max(0, int(0.25 * (length - 1)))
                q25 = float(np.partition(vals, k)[k])
                if q25 > 0.0:
                    baseline[start:end] = q25
        start = end
    return baseline


@njit(cache=True, nogil=True)
def estimate_bins(
    mz, intensity, width, fraction, minimum, floor, clipped, iterations, clip_sigma, sigma=3.0
):
    """Half-open bins [k*width, (k+1)*width), anchored at m/z zero.

    All points in a bin share an estimate, including its low-tail points. There
    is no per-candidate exclusion. Zero padding is never a background sample.
    """
    mean, std = np.zeros(len(mz)), np.zeros(len(mz))
    threshold = np.full(len(mz), floor)
    start = 0
    while start < len(mz):
        key = np.floor(mz[start] / width)
        end = start + 1
        while end < len(mz) and np.floor(mz[end] / width) == key:
            end += 1
        mu, sd, supported = _region_moments(
            intensity[start:end], fraction, minimum, clipped, iterations, clip_sigma, sigma
        )
        if supported:
            mean[start:end], std[start:end] = mu, sd
            threshold[start:end] = max(floor, mu + sigma * sd)
        start = end
    return mean, std, threshold


@njit(cache=True, nogil=True)
def _query_thresholds(
    mz,
    intensity,
    targets,
    width,
    fraction,
    minimum,
    floor,
    bins,
    mode,
    iterations,
    clip_sigma,
    sigma,
):
    # mode: 0 = low_tail, 1 = clipped, 2 = robust
    result = np.full(len(targets), floor)
    dense_scan = _scan_is_dense(mz, intensity, width) if mode == 2 else False
    previous_key, previous_value = np.nan, floor
    # Reuse a bin's estimate when several simultaneous MS2 targets share it.
    for i in np.argsort(targets):
        target = targets[i]
        key = np.floor(target / width) if bins else target
        if key == previous_key:
            result[i] = previous_value
            continue
        lower = key * width if bins else target - width / 2
        upper = (key + 1) * width if bins else target + width / 2
        start = np.searchsorted(mz, lower)
        end = np.searchsorted(mz, upper) if bins else np.searchsorted(mz, upper, side="right")
        if mode == 2:
            _, _, thr, supported = _robust_region(
                intensity[start:end], width, fraction, minimum, floor, sigma, dense_scan
            )
            if supported:
                result[i] = thr
        else:
            mu, sd, supported = _region_moments(
                intensity[start:end],
                fraction,
                minimum,
                mode == 1,
                iterations,
                clip_sigma,
                sigma,
            )
            if supported:
                result[i] = max(floor, mu + sigma * sd)
        previous_key, previous_value = key, result[i]
    return result


def regional_thresholds(mz, intensity, targets, config):
    """Evaluate noise where an MS2 target has no centroid, without adding fake peaks.

    Inputs are already normalized raw MS1 arrays. Profile inputs remain profile
    samples when evaluated directly for gap-fill imputation.
    """
    if config.noise_mode == "none":
        return np.full(len(targets), config.min_intensity)
    mode = (
        2
        if config.noise_estimator == "robust"
        else 1
        if config.noise_estimator == "clipped"
        else 0
    )
    return _query_thresholds(
        mz,
        intensity,
        targets,
        float(config.noise_window_da),
        float(config.noise_fraction),
        config.noise_min_neighbors,
        float(config.min_intensity),
        config.noise_layout == "bins",
        mode,
        config.noise_iterations,
        float(config.noise_clip_sigma),
        float(config.noise_sigma),
    )
