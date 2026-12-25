"""Default MassCubeX v0.18+ behavior, MS2 MAP tie-breaking, and extensions."""

import json
from pathlib import Path

import numpy as np
import pytest

from masscubex import Config, iter_feature_rows, process_file
from masscubex.features import Feature
from masscubex.ms2 import associate_ms2
from masscubex.pipeline import extract_features
from masscubex.readers import Scan
from conftest import mzml_spectrum, write_mzml
from test_ms2 import ms2, precursor_mzml


def minimal_config(**kwargs):
    """Disable optional stages to isolate base extraction."""
    return Config(
        min_scans=1, auto_tune=False, profile_mode="reject", ms2_seeded_features=False, **kwargs
    )


def test_default_observation_cutoff_and_explicit_short_trace_option():
    cfg = Config(noise_mode="none")
    assert cfg.min_scans == 5 and cfg.max_gap_scans == 3 and cfg.max_gap_seconds == 0
    assert cfg.noise_estimator == "robust" and cfg.noise_sigma == 3.5
    assert cfg.mz_tolerance_da == 0.01 and cfg.mz_tolerance_ppm == 0
    assert cfg.auto_tune and cfg.ms2_seeded_features and cfg.profile_mode == "centroid"
    assert cfg.infer_ms1_representation is True
    scans = [Scan(i * 100.0, np.array([100.0]), np.array([10.0]), "positive") for i in range(5)]
    assert not list(extract_features(scans[:4], cfg))
    (feature,) = extract_features(scans, cfg)
    assert feature.scan_count == 5
    (single,) = extract_features(scans[:1], Config(noise_mode="none", min_scans=1))
    assert single.scan_count == 1 and single.peak_area == 0.0


def test_ms2_map_prefers_mass_close_target_over_distant_strong_neighbor():
    # Feature 0 is right at precursor m/z 100.001 (height 50); feature 1 is 49 mDa away (height 100).
    # MAP scoring (instantaneous MS1 * Gaussian mass likelihood) assigns to the accurate mass target.
    peaks = [
        Feature(mass, 5, 0, 10, height, 0, 1, 0, None, "positive")
        for mass, height in [(100.0, 50.0), (100.05, 100.0)]
    ]
    records = [
        ms2(1, rt=8, mz=100.001, fragment_intensity=100),
        ms2(2, rt=5, mz=100.001, fragment_intensity=100),
    ]
    for record in records:
        record.precursor_count = 1
    stats = {}
    associate_ms2(peaks, records, minimal_config(ms2_mz_tolerance_da=0.06), stats)
    assert peaks[0].ms2_count == 2 and peaks[1].ms2_count == 0
    # Equal fragment_intensity ties break by closest RT to apex (rt=5 beats rt=8).
    assert peaks[0].best_ms2_scan_number == 2


def test_extensions_are_enabled_by_default_and_tables_agree(tmp_path):
    scans = [mzml_spectrum(i, i, [100], [v]) for i, v in enumerate([1, 5, 10, 5, 1])]
    scans.append(mzml_spectrum(99, 4.1, [70], [1000], level=2, precursor=precursor_mzml(200)))
    source = write_mzml(tmp_path / "extensions.mzML", scans)
    a, b = tmp_path / "minimal.tsv", tmp_path / "default.parquet"
    process_file(source, a, config=minimal_config())
    process_file(source, b)
    baseline, extended = list(iter_feature_rows(a)), list(iter_feature_rows(b))
    assert len(baseline) == 1 and len(extended) == 2
    assert extended[-1]["feature_origin"] == "ms2_seeded"
    meta = json.loads(Path(str(b) + ".json").read_text())
    assert meta["parameter_tuning"]["enabled"]
    assert meta["ms2_unassigned"] == 0
    paired = tmp_path / "default.tsv"
    process_file(source, paired)
    assert extended == list(iter_feature_rows(paired))
    baseline_meta = json.loads(Path(str(a) + ".json").read_text())
    assert not baseline_meta["parameter_tuning"]["enabled"]
    assert baseline_meta["ms2_unassigned"] == 1


def test_profile_centroiding_is_enabled_by_default_and_can_be_disabled(tmp_path):
    mz = np.linspace(99.99, 100.01, 101)
    intensity = 1000 * np.exp(-0.5 * ((mz - 100) / 0.002) ** 2)
    source = write_mzml(
        tmp_path / "profile.mzML",
        [mzml_spectrum(i, i, mz, intensity, mode="profile") for i in range(1, 6)],
    )
    with pytest.raises(ValueError, match="Profile MS1"):
        process_file(source, tmp_path / "rejected.parquet", config=Config(profile_mode="reject"))
    result = process_file(source, tmp_path / "profile.parquet")
    assert result.features > 0
