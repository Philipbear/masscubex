"""Specialized measurements must retain unrounded reference results."""

import numpy as np
import pytest

from masscubex import upstream
from masscubex.measurements import (
    gaussian_similarity, integrated_area, noise_score_at_apex, pearson_correlation,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_area_uses_float64_trapezoidal_integration_without_truncation(dtype):
    rng = np.random.default_rng(651)
    for length in [1, 2, 3, 4, 5, 7, 8, 63, 128, 129, 1024]:
        for _ in range(50):
            values = rng.lognormal(0, 5, length).astype(dtype)
            minutes = (np.cumsum(rng.uniform(0.01, 2, length)) / 60).tolist()
            expected = float(np.trapezoid(values.astype(np.float64), np.asarray(minutes, dtype=np.float64)) * 60.0) if hasattr(np, "trapezoid") else float(np.trapz(values.astype(np.float64), np.asarray(minutes, dtype=np.float64)) * 60.0)
            assert integrated_area(minutes, values) == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_trace_noise_is_float64_and_preserves_input(dtype):
    rng = np.random.default_rng(230)
    for length in [1, 2, 4, 5, 6, 63, 128, 129, 1024]:
        for case in range(50):
            values = rng.lognormal(4, 6, length).astype(dtype)
            if case % 7 == 0:
                values[:] = values[0]
            if case % 11 == 0:
                values[rng.random(length) > 0.5] = 0
            before = values.copy()
            actual = float(noise_score_at_apex(values, int(np.argmax(values))))
            assert np.isfinite(actual) and actual >= 0.0
            np.testing.assert_array_equal(values, before)
    # Unimodal Gaussian has noise_score == 0.0; alternating sawtooth has high noise_score.
    x = np.linspace(-3, 3, 41)
    gauss = np.exp(-0.5 * x * x)
    assert noise_score_at_apex(gauss, 20) == pytest.approx(0.0, abs=1e-12)
    saw = np.tile([100.0, 10.0], 10)
    assert noise_score_at_apex(saw, 0) > 3.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gaussian_similarity_matches_upstream_bits(dtype):
    rng = np.random.default_rng(931)
    for length in [1, 2, 4, 5, 6, 15, 64, 129, 1024]:
        for case in range(80):
            times = np.cumsum(rng.uniform(0.001, 0.01, length)).tolist()
            values = rng.lognormal(5, 3, length).astype(dtype)
            if case % 7 == 0:
                values[:] = values[0]
            if case % 11 == 0:
                values[rng.random(length) > 0.5] = 0
            expected = float(upstream.calculate_gaussian_similarity(times, values))
            actual = float(gaussian_similarity(times, values, int(np.argmax(values))))
            assert actual.hex() == expected.hex()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pearson_matches_numpy_bits_including_constant_vectors(dtype):
    rng = np.random.default_rng(32)
    for length in [3, 4, 5, 12, 63, 128, 1024]:
        for case in range(100):
            x = rng.lognormal(0, 5, length).astype(dtype)
            y = rng.lognormal(0, 5, length).astype(dtype)
            if case % 7 == 0:
                x[:] = x[0]
            if case % 11 == 0:
                y[:] = y[0]
            with np.errstate(invalid="ignore", divide="ignore"):
                expected = float(np.corrcoef(x, y)[0, 1])
                actual = float(pearson_correlation(x, y))
            assert (np.isnan(actual) and np.isnan(expected)) or actual.hex() == expected.hex()
