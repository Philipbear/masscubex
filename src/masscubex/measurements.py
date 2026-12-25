"""Float64 chromatographic peak measurements and correlation primitives."""

# Covariance/correlation arithmetic adapted from NumPy 1.26 (BSD-3-Clause).
# Copyright (c) 2005-2023, NumPy Developers. See licenses/NUMPY-BSD-3-Clause.txt.

import numpy as np


def integrated_area(minutes, values):
    """Float64 trapezoidal peak area (intensity * seconds) from RT in minutes."""
    if len(values) < 2:
        return 0.0
    differences = np.diff(np.asarray(minutes, dtype=np.float64))
    y = np.asarray(values, dtype=np.float64)
    total = float(np.sum(differences * (y[1:] + y[:-1]) * 0.5))
    return total * 60.0


def integrated_area_seconds(seconds, values):
    """Float64 trapezoidal peak area (intensity * seconds) from RT in seconds."""
    if len(values) < 2:
        return 0.0
    differences = np.diff(np.asarray(seconds, dtype=np.float64))
    y = np.asarray(values, dtype=np.float64)
    return float(np.sum(differences * (y[1:] + y[:-1]) * 0.5))


def noise_score_at_apex(values, apex):
    """Total-variation trace-noise score (0 for unimodal peaks; >3 for sawtooth/bleed)."""
    if len(values) < 5:
        return 0.0
    maximum = float(values[apex])
    if maximum <= 0.0:
        return 0.0
    y = np.asarray(values, dtype=np.float64).copy()
    y[y < 0.05 * maximum] = 0.0
    variation = float(np.abs(np.diff(y)).sum())
    variation += float(y[0] + y[-1])
    return max(0.0, variation / (2.0 * maximum) - 1.0)


def gaussian_similarity_and_fwhm(times, values, apex):
    """Compute Gaussian Pearson similarity in [0, 1] and FWHM in time units."""
    x = np.asarray(times, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if len(x) < 2:
        return 0.0, 0.0
    amplitude = float(y[apex])
    if amplitude <= 0.0:
        return 0.0, 0.0
    center = x[apex]
    half = amplitude * 0.5
    right = np.where(y[apex:] < half)[0]
    left = np.where(y[:apex] < half)[0]
    right_width = float(x[right[0] + apex] - center) if len(right) else float(x[-1] - center)
    left_width = float(center - x[left[-1]]) if len(left) else float(center - x[0])
    fwhm = max(0.0, right_width + left_width)
    if len(x) < 5:
        return 0.0, fwhm
    width = fwhm / 2.355 if fwhm > 0.0 else 1e-6
    fitted = amplitude * np.exp(-0.5 * ((x - center) / width) ** 2)
    observed = y - y.mean()
    fitted = fitted - fitted.mean()
    denom = float(np.linalg.norm(observed) * np.linalg.norm(fitted)) + 1e-12
    similarity = float(np.dot(observed, fitted)) / denom
    return max(0.0, min(1.0, similarity)), fwhm


def gaussian_similarity(times, values, apex):
    """Gaussian Pearson similarity with the already known apex."""
    similarity, _ = gaussian_similarity_and_fwhm(times, values, apex)
    return similarity


def pearson_correlation(x, y):
    """np.corrcoef(x, y)[0, 1] for two real vectors with at least three values."""
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        return np.corrcoef(x, y)[0, 1]
    samples = np.empty((2, len(x)), dtype=np.result_type(x, y, np.float64))
    samples[0], samples[1] = x, y
    samples -= samples.mean(axis=1)[:, None]
    covariance = np.dot(samples, samples.T.conj())
    covariance *= np.true_divide(1, len(x) - 1)
    deviation = np.sqrt(np.diag(covariance).real)
    covariance /= deviation[:, None]
    covariance /= deviation[None, :]
    np.clip(covariance.real, -1, 1, out=covariance.real)
    return covariance[0, 1]
