"""Float64 trace summarization invariants without mutating input traces."""

import numpy as np
import pytest

from masscubex import Config
from masscubex.features import summarize_trace
from masscubex.measurements import gaussian_similarity_and_fwhm, integrated_area_seconds


@pytest.mark.parametrize(
    "config",
    [
        Config(min_scans=1, peak_shape_guard=False),
        Config(min_scans=1, segment=False, peak_shape_guard=False),
        Config(min_scans=1, segmentation_passes=3, peak_shape_guard=False),
        Config(
            min_scans=1,
            smoothing_sigma=1.2,
            peak_distance=5,
            peak_prominence=0.02,
            peak_shape_guard=False,
        ),
        Config(min_scans=1, group_ions=False, quant_method="peak_area", peak_shape_guard=False),
    ],
)
def test_summarization_invariants_and_no_mutation(config):
    rng = np.random.default_rng(841)
    for n in [1, 2, 4, 5, 8, 20, 100, 500]:
        for shape in range(3):
            times = np.cumsum(rng.uniform(0.1, 2, n))
            if shape < 2:
                x = np.arange(n)
                intensity = 1e5 * np.exp(-0.5 * ((x - n * 0.35) / max(n * 0.12, 1.0)) ** 2)
                intensity += 1e4 * np.exp(-0.5 * ((x - n * 0.65) / max(n * 0.08, 1.0)) ** 2)
                if shape == 1 and n > 5:
                    intensity[:2] = intensity[-2:] = 0
            else:
                intensity = rng.lognormal(4, 3, n)
                intensity[rng.random(n) < 0.2] = 0
                intensity[n // 2] = max(intensity.max(), 1)
            trace = np.column_stack(
                (100 + rng.uniform(-0.003, 0.003, n), intensity, times, rng.uniform(1, 5, n))
            )
            saved = trace.copy()
            actual = list(summarize_trace(trace, config, "positive"))
            assert len(actual) >= 1
            for prev, nxt in zip(actual, actual[1:]):
                assert prev.rt_end_seconds < nxt.rt_start_seconds
            assert sum(f.scan_count for f in actual) == int(np.count_nonzero(intensity))
            for feature in actual:
                assert feature.rt_start_seconds <= feature.rt_apex_seconds <= feature.rt_end_seconds
                assert feature.peak_height > 0 and np.isfinite(feature.peak_area)
                assert feature.fwhm_seconds >= 0 and feature.noise_score >= 0
                assert 0.0 <= feature.gaussian_similarity <= 1.0
                if config.group_ions or config.associate_ms2:
                    assert feature.trace is not None and len(feature.trace) >= 1
                    assert feature.peak_area == pytest.approx(
                        integrated_area_seconds(feature.trace[:, 1], feature.trace[:, 0]),
                        rel=1e-12,
                    )
                    gsim, fwhm = gaussian_similarity_and_fwhm(
                        feature.trace[:, 1],
                        feature.trace[:, 0],
                        int(np.argmax(feature.trace[:, 0])),
                    )
                    assert feature.gaussian_similarity == pytest.approx(gsim, abs=1e-12)
                    assert feature.fwhm_seconds == pytest.approx(fwhm, abs=1e-12)
                else:
                    assert feature.trace is None
            np.testing.assert_array_equal(trace, saved)


@pytest.mark.parametrize("length", [1, 2, 4])
def test_short_span_float64_precision_no_truncation(length):
    times = np.arange(length, dtype=np.float64) * 0.5 + 120.07814
    intensity = np.full(length, 1e-4, dtype=np.float64)
    masses = np.full(length, 100.00001234, dtype=np.float64)
    trace = np.column_stack((masses, intensity, times, np.zeros(length)))
    (feature,) = summarize_trace(trace, Config(min_scans=1, segment=False))
    assert feature.mz == pytest.approx(100.00001234, abs=1e-12)
    assert feature.peak_height == pytest.approx(1e-4, rel=1e-12)
    expected_area = 0.0 if length == 1 else 1e-4 * (times[-1] - times[0])
    assert feature.peak_area == pytest.approx(expected_area, rel=1e-12)
    assert feature.rt_start_seconds == times[0]
    assert feature.rt_end_seconds == times[-1]


def test_continuity_core_rejects_scattered_isolated_spikes():
    y = np.zeros(21, dtype=np.float64)
    y[::4] = 100.0
    trace = np.column_stack((np.full(21, 200.0), y, np.arange(21, dtype=np.float64), np.zeros(21)))
    assert list(summarize_trace(trace, Config(min_scans=5, segment=False))) == []
    y2 = np.zeros(21, dtype=np.float64)
    y2[[0, 4, 8, 9, 10]] = 100.0
    trace2 = np.column_stack(
        (np.full(21, 200.0), y2, np.arange(21, dtype=np.float64), np.zeros(21))
    )
    assert (
        len(list(summarize_trace(trace2, Config(min_scans=5, segment=False, peak_shape_guard=False))))
        == 1
    )
