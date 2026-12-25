"""Comprehensive unit & regression tests for MassCubeX v0.18.0 upgrades."""

from pathlib import Path
import base64
import json
import struct

import numpy as np
import pytest

from masscubex import Config, iter_feature_rows, process_file
from masscubex.acquisition import inspect_acquisition
from masscubex.adducts import catalog
from masscubex.features import Feature, summarize_trace
from masscubex.formats import file_format
from masscubex.grouping import group_ions
from masscubex.grouping_spectra import GroupingSpectra
from masscubex.ms2 import associate_ms2
from masscubex.noise import estimate_noise
from masscubex.readers import (
    Scan,
    _base64,
    _decode_numpress,
    iter_scans,
)
from masscubex.scan_cache import _retained_size
from masscubex.upstream_adapter import preprocess_ms1
from conftest import mzml_spectrum, mzxml_scan, write_mzml, write_mzxml
from test_ms2 import ms2, precursor_mzml


def _make_feature(mz, y, times=None, *, polarity="positive"):
    y = np.asarray(y, dtype=np.float64)
    times = np.arange(len(y), dtype=np.float64) if times is None else np.asarray(times, dtype=np.float64)
    return Feature(
        mz=float(mz),
        rt_apex_seconds=float(times[int(np.argmax(y))]),
        rt_start_seconds=float(times[0]),
        rt_end_seconds=float(times[-1]),
        peak_height=float(y.max()),
        peak_area=float(np.sum(np.diff(times) * (y[1:] + y[:-1]) * 0.5)),
        scan_count=int(np.count_nonzero(y)),
        apex_noise_threshold=0.0,
        apex_threshold_ratio=None,
        polarity=polarity,
        trace=np.column_stack((y, times)),
    )


def _group(features, records=(), config=None):
    config = config or Config()
    stats = {}
    scans = {}
    for f in features:
        for val, t in f.trace:
            m = scans.setdefault((f.polarity, float(t)), {})
            m[f.mz] = max(m.get(f.mz, 0.0), float(val))
    with GroupingSpectra(dtype="float64") as spectra:
        for (pol, t), m in sorted(scans.items()):
            pts = np.array(sorted(m.items()), dtype=np.float64)
            spectra.append(t, pol, pts[:, 0], pts[:, 1])
        group_ions(features, records, config, stats, spectra=spectra)
    return stats


# ---------------------------------------------------------------------------
# 1. Robust Noise Estimator & Float64 Profile Centroiding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_robust_noise_scale_invariance_and_dense_qtof_rejection(scale):
    rng = np.random.default_rng(101)
    mz = np.linspace(100.0, 500.0, 4000)  # 1000 pts / 100 Da -> dense Q-TOF shot noise
    y = rng.lognormal(3.0, 0.3, len(mz)) * scale
    true_idx = [500, 1500, 2500, 3500]
    y[true_idx] = 2000.0 * scale
    _, _, thr = estimate_noise(mz, y, Config())
    passed = np.flatnonzero(y > thr)
    for idx in true_idx:
        assert idx in passed
    # Nearly all shot noise must be rejected (< 1% false-positive rate).
    assert len(passed) < 40


def test_robust_noise_handles_floor_tied_qtof_spectra():
    rng = np.random.default_rng(202)
    mz = np.linspace(100.0, 300.0, 2000)
    y = rng.exponential(20.0, len(mz))
    y[y < 15.0] = 15.0  # > 50% exact floor ties (like Bruker Q-TOF zero-cutoff blanks)
    y[1000] = 5000.0
    _, _, low_thr = estimate_noise(mz, y, Config(noise_estimator="low_tail", noise_sigma=3.0))
    assert np.count_nonzero(y > low_thr) > 800  # low_tail collapses to floor 15.0
    _, _, thr = estimate_noise(mz, y, Config())
    assert y[1000] > thr[1000]
    assert np.median(thr) > 35.0
    assert np.count_nonzero(y > thr) < 300  # Rejects >85% per scan (exponential tail >41)


def test_robust_noise_preserves_sparse_orbitrap_biological_sensitivity():
    rng = np.random.default_rng(303)
    # 60 real peaks per 100 Da bin with heavy biological Pareto dynamic range
    mz = np.sort(rng.uniform(100.0, 500.0, 240))
    y = 10.0 ** rng.uniform(3.0, 7.0, len(mz))
    _, _, thr = estimate_noise(mz, y, Config())
    # Sparse Orbitrap mode must keep >75% of real ions (not collapse like dense log-uMAD).
    assert np.count_nonzero(y > thr) > 0.75 * len(mz)


def test_float64_profile_centroiding_preserves_high_mz_sub_mda_grid():
    # At m/z 1500, float32 ULP is 0.122 mDa, which collapses a 0.08 mDa profile grid!
    center = 1500.123456
    mz = center + np.arange(-15, 16, dtype=np.float64) * 0.00008
    y = 10000.0 * np.exp(-0.5 * ((mz - center) / 0.00025) ** 2)
    scan = Scan(10.0, mz, y, "positive", centroided=False)
    cmz, cint, _ = preprocess_ms1(scan, Config(noise_mode="none"))
    assert len(cmz) == 1
    assert cmz[0] == pytest.approx(center, abs=1e-6)
    assert cint[0] == pytest.approx(10000.0, rel=1e-6)


def test_profile_continuous_baseline_rejects_single_bin_spike():
    mz = np.linspace(100.0, 102.0, 2001)
    y = np.full_like(mz, 50.0)
    y[1000] = 500.0  # 1-point electrical spike on a continuous 50.0 baseline
    scan = Scan(1.0, mz, y, "positive", centroided=False)
    cmz, _, _ = preprocess_ms1(scan, Config())
    assert len(cmz) == 0


# ---------------------------------------------------------------------------
# 2. Sub-Unit Float64 Intensities, Physical Smoothing, Schema v14 Parity
# ---------------------------------------------------------------------------


def test_sub_unit_normalized_intensities_preserved_in_parquet_and_tsv(tmp_path):
    profile = [0.002, 0.008, 0.025, 0.050, 0.025, 0.008, 0.002]
    scans = [mzml_spectrum(i + 1, float(i), [250.12345], [v]) for i, v in enumerate(profile)]
    source = write_mzml(tmp_path / "norm.mzML", scans)
    cfg = Config(auto_tune=False, noise_mode="none", include_peak_area=True)
    pq_path, tsv_path = tmp_path / "out.parquet", tmp_path / "out.tsv"
    process_file(source, pq_path, config=cfg)
    process_file(source, tsv_path, config=cfg)
    pq_rows = list(iter_feature_rows(pq_path))
    tsv_rows = list(iter_feature_rows(tsv_path))
    assert pq_rows == tsv_rows and len(pq_rows) == 1
    row = pq_rows[0]
    assert row["peak_height"] == pytest.approx(0.05, abs=1e-4)
    assert row["peak_area"] == pytest.approx(0.118, abs=1e-4)
    assert row["scan_count"] == 7
    assert row["apex_scan_index"] == 3
    assert row["fwhm_seconds"] > 0
    assert row["noise_score"] == 0.0


def test_physical_smoothing_and_distance_seconds():
    times = np.arange(0, 60, 0.5, dtype=np.float64)
    y = 100 * np.exp(-0.5 * ((times - 15) / 2.0) ** 2) + 80 * np.exp(
        -0.5 * ((times - 40) / 2.0) ** 2
    )
    tr = np.column_stack((np.full(len(times), 300.0), y, times, np.zeros(len(times))))
    fs = list(summarize_trace(tr, Config(smoothing_seconds=1.0, peak_distance_seconds=5.0)))
    assert len(fs) == 2
    np.testing.assert_allclose([f.rt_apex_seconds for f in fs], [15.0, 40.0], atol=0.5)


# ---------------------------------------------------------------------------
# 3. Dual-Step (+1/z, +2/z) DAG Isotope Grouping & Neutral Loss Parity
# ---------------------------------------------------------------------------


def test_dag_halogenated_br2_missing_m1_and_intense_m2_m4():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    # 3,5-Dibromotyrosine [M+H]+ pattern: M+2 is 2x M+0, M+4 ~= M+0, M+1 is absent!
    m0 = 337.9022
    m2 = m0 + 1.99795
    m4 = m0 + 2 * 1.99795
    feats = [
        _make_feature(m0, y * 500),
        _make_feature(m2, y * 980),
        _make_feature(m4, y * 490),
    ]
    stats = _group(feats, config=Config(adduct_ids=(1, 2)))
    assert len({f.group_id for f in feats}) == 1
    assert [f.isotope_state for f in feats] == ["M+0", "M+2", "M+4"]
    assert [f.charge for f in feats] == [1, 1, 1]
    assert stats["isotope_relations"] == 2


def test_dag_h2_plus_2_01565_is_never_grouped_as_isotope():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    m0 = 301.1410
    feats = [_make_feature(m0, y * 1000), _make_feature(m0 + 2.01565, y * 500)]
    stats = _group(feats, config=Config(adduct_ids=(1,)))
    assert stats["isotope_relations"] == 0
    assert feats[0].group_id != feats[1].group_id
    assert [f.isotope_state for f in feats] == ["M+0", "M+0"]


def test_dag_multicharge_z2_and_z3_without_z1_collision_or_dimer_mislabel():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    # Real z=2 ion (e.g. Ketoconazole [M+2H]2+ at 266.0817) plus its z=1 [M+H]+ at 531.1561.
    z2_root = 266.0817
    z1_root = 531.1561
    feats = [
        _make_feature(z2_root, y * 5000),  # Stronger than z=1!
        _make_feature(z2_root + 0.50168, y * 1500),
        _make_feature(z2_root + 0.99852, y * 3200),
        _make_feature(z1_root, y * 1000),
        _make_feature(z1_root + 1.00335, y * 300),
    ]
    stats = _group(feats, config=Config(adduct_ids=(1, 12)))
    assert [f.charge for f in feats[:3]] == [2, 2, 2]
    assert [f.isotope_state for f in feats[:3]] == ["M+0", "M+1", "M+2"]
    assert feats[0].adduct == "[M+2H]2+"
    # z=1 [M+H]+ must NOT be claimed as [2M+H]+ of the z=2 anchor!
    assert feats[3].charge == 1 and feats[3].adduct == "[M+H]+"
    assert feats[4].charge == 1 and feats[4].isotope_state == "M+1"
    assert feats[3].group_id == feats[4].group_id != feats[0].group_id
    assert stats["adduct_relations"] == 0


def test_dag_z2_step2_cannot_collide_with_z1_c13():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    # Only +1.00335 Da (z=1 13C) is present — NO +0.5017 Da peak! Must stay z=1.
    feats = [_make_feature(400.2000, y * 1000), _make_feature(401.20335, y * 250)]
    _group(feats, config=Config(adduct_ids=(1,)))
    assert [f.charge for f in feats] == [1, 1]
    assert [f.isotope_state for f in feats] == ["M+0", "M+1"]


def test_neutral_loss_relation_and_parquet_tsv_parity(tmp_path):
    ions = catalog()
    y = [1, 4, 12, 20, 12, 4, 1]
    m_h = ions[1].mz(300.0)
    m_nl = ions[22].mz(300.0)
    source = write_mzml(
        tmp_path / "nl.mzML",
        [mzml_spectrum(i + 1, float(i), [m_nl, m_h], [2 * v, 10 * v]) for i, v in enumerate(y)],
    )
    cfg = Config(auto_tune=False, noise_mode="none", adduct_ids=(1, 22), include_ion_relations=True)
    pq_out, tsv_out = tmp_path / "nl.parquet", tmp_path / "nl.tsv"
    process_file(source, pq_out, config=cfg)
    process_file(source, tsv_out, config=cfg)
    pq_rows, tsv_rows = list(iter_feature_rows(pq_out)), list(iter_feature_rows(tsv_out))
    assert pq_rows == tsv_rows
    meta = json.loads(Path(str(pq_out) + ".json").read_text())
    assert meta["neutral_loss_relations"] == 1
    assert any(r["relation"] == "neutral_loss" for row in pq_rows for r in row["ion_relations"])


# ---------------------------------------------------------------------------
# 4. Profile MS2 Centroiding & MAP Instantaneous Intensity Association
# ---------------------------------------------------------------------------


def test_profile_ms2_is_centroided_and_populates_lightweight_scalars(tmp_path):
    mz_prof = np.linspace(149.98, 150.02, 41)
    y_prof = 5000.0 * np.exp(-0.5 * ((mz_prof - 150.0) / 0.003) ** 2)
    spectra = [mzml_spectrum(i + 1, float(i), [300.0], [100 * v]) for i, v in enumerate([1, 4, 10, 4, 1])]
    spectra.append(
        mzml_spectrum(
            20, 2.0, mz_prof, y_prof, level=2, mode="profile", precursor=precursor_mzml(300.0, width=1.5)
        )
    )
    source = write_mzml(tmp_path / "prof_ms2.mzML", spectra)
    out = tmp_path / "out.parquet"
    process_file(source, out, config=Config(auto_tune=False, noise_mode="none"))
    (row,) = iter_feature_rows(out)
    assert row["best_ms2_scan_number"] == 20
    assert row["best_ms2_spectrum_index"] == 5
    assert row["best_ms2_precursor_mz"] == 300.0
    assert row["best_ms2_isolation_width"] == 1.5
    assert row["best_ms2_peak_count"] == 1
    assert row["best_ms2_fragment_intensity"] > 0
    assert "best_ms2_mz" not in row and "best_ms2_intensity" not in row


def test_ms2_map_uses_instantaneous_ms1_intensity():
    # Two co-mass features overlapping slightly in RT:
    # Feature A peaks at RT=2 (height 100); Feature B peaks at RT=8 (height 1000) and is ~0 at RT=2.
    t_a = np.arange(0.0, 6.0)
    y_a = np.array([10.0, 50.0, 100.0, 50.0, 10.0, 1.0])
    t_b = np.arange(2.0, 11.0)
    y_b = np.array([1.0, 5.0, 20.0, 100.0, 400.0, 800.0, 1000.0, 500.0, 100.0])
    fa = _make_feature(200.0, y_a, t_a)
    fb = _make_feature(200.0, y_b, t_b)
    rec = ms2(10, rt=2.0, mz=200.0, fragment_intensity=500.0)
    associate_ms2([fa, fb], [rec], Config(ms2_mz_tolerance_da=0.01), {})
    assert fa.best_ms2_scan_number == 10 and fb.best_ms2_scan_number is None


# ---------------------------------------------------------------------------
# 5. Readers, Pure-Numba MS-Numpress, IM, Acquisition & ScanCache
# ---------------------------------------------------------------------------


def test_numpress_linear_single_peak_and_corrupt_inputs():
    # Valid 1-peak linear payload: 8-byte big-endian double scale + 4-byte uint32 = 12 bytes.
    scale = 10000.0
    val = 311.0814
    fixed = int(round(val * scale))
    payload = struct.pack(">d", scale) + struct.pack("<I", fixed)
    out = _decode_numpress("linear", payload, 1)
    assert len(out) == 1 and out[0] == pytest.approx(val, abs=1e-4)
    # 0-peak payload (just 8-byte scale) -> empty array.
    empty = _decode_numpress("linear", struct.pack(">d", scale), 0)
    assert len(empty) == 0
    # Truncated linear (< 8 bytes) raises clean ValueError (never segfaults/aborts).
    with pytest.raises(ValueError):
        _decode_numpress("linear", b"\x00\x01\x02", None)
    # Truncated slof raises clean ValueError.
    with pytest.raises(ValueError):
        _decode_numpress("slof", b"\x00" * 5, None)
    # Valid slof round-trip.
    fp = 1000.0
    v_slof = 250.0
    enc = int(round(np.log(v_slof + 1.0) * fp))
    raw_slof = struct.pack(">d", fp) + struct.pack("<H", enc)
    dec_slof = _decode_numpress("slof", raw_slof, 1)
    assert len(dec_slof) == 1 and dec_slof[0] == pytest.approx(v_slof, rel=1e-2)
    # Valid pic (empty -> empty, corrupt nibble -> clean ValueError).
    assert len(_decode_numpress("pic", b"", 0)) == 0
    with pytest.raises(ValueError):
        _decode_numpress("pic", b"\x08", None)


def test_base64_excess_padding_and_negative_ms2_sentinels(tmp_path):
    raw = b"\x01\x02\x03\x04"
    b64 = base64.b64encode(raw).decode()
    assert _base64(b64 + "===") == raw
    with pytest.raises(ValueError):
        _base64("!!!not_base64!!!")
    # Negative sentinel MS:1000042=-1.0 and MS:1000829=-146.938 must parse as None, not crash.
    prec = (
        '<precursorList count="1"><precursor>'
        '<isolationWindow>'
        '<cvParam accession="MS:1000827" value="300.0"/>'
        '<cvParam accession="MS:1000828" value="1.0"/>'
        '<cvParam accession="MS:1000829" value="-146.938"/>'
        '</isolationWindow>'
        '<selectedIonList count="1"><selectedIon>'
        '<cvParam accession="MS:1000744" value="300.0"/>'
        '<cvParam accession="MS:1000042" value="-1.0"/>'
        '</selectedIon></selectedIonList>'
        '</precursor></precursorList>'
    )
    path = write_mzml(tmp_path / "neg_meta.mzML", [mzml_spectrum(1, 1.0, [50.0], [10.0], level=2, precursor=prec)])
    (rec,) = iter_scans(path, decode_ms2=True)
    assert rec.precursor_mz == 300.0
    assert rec.precursor_intensity is None
    assert rec.isolation_width is None


def test_misnamed_mzxml_containing_mzml_and_empty_mslevel(tmp_path):
    spectra = [mzml_spectrum(i + 1, float(i), [150.0], [100 * v]) for i, v in enumerate([1, 3, 9, 3, 1])]
    real_mzml = write_mzml(tmp_path / "real.mzML", spectra)
    misnamed = tmp_path / "wrong_ext.mzXML"
    misnamed.write_bytes(real_mzml.read_bytes())
    assert file_format(misnamed, sniff=True) == "mzml"
    assert file_format(misnamed, sniff=False) == "mzxml"
    res = process_file(misnamed, tmp_path / "misnamed.parquet", config=Config(auto_tune=False, noise_mode="none"))
    assert res.features == 1

    # mzXML with empty msLevel="" optical/DAD scan must be skipped cleanly.
    dad = '<scan num="1" msLevel="" peaksCount="0" retentionTime="PT0.5S"><peaks precision="32" byteOrder="network" pairOrder="m/z-int"></peaks></scan>'
    ms1s = [mzxml_scan(i + 2, float(i), [200.0], [100 * v]) for i, v in enumerate([1, 3, 9, 3, 1])]
    mzxml_path = write_mzxml(tmp_path / "dad.mzXML", [dad, *ms1s])
    info = inspect_acquisition(mzxml_path)
    assert info.non_ms_spectra_inspected == 1 and info.ms_levels == {"1": 5}
    res2 = process_file(mzxml_path, tmp_path / "dad.parquet", config=Config(auto_tune=False, noise_mode="none"))
    assert res2.features == 1


def test_file_level_infer_ms1_representation_profile_and_centroid(tmp_path):
    # Unlabelled profile MS1 (mode=None) -> inferred as profile and centroided!
    mz_p = np.linspace(199.98, 200.02, 41)
    y_p = 5000.0 * np.exp(-0.5 * ((mz_p - 200.0) / 0.003) ** 2)
    prof_path = write_mzml(
        tmp_path / "unlab_prof.mzML",
        [mzml_spectrum(i + 1, float(i), mz_p, y_p * v, mode=None) for i, v in enumerate([0.2, 0.6, 1.0, 0.6, 0.2])],
    )
    out_p = tmp_path / "unlab_prof.parquet"
    res_p = process_file(prof_path, out_p, config=Config(auto_tune=False, noise_mode="none"))
    meta_p = json.loads(Path(str(out_p) + ".json").read_text())
    assert res_p.features == 1 and meta_p["inferred_profile_scans"] == 5

    # Unlabelled centroid MS1 (mode=None) -> inferred as centroid!
    cent_path = write_mzml(
        tmp_path / "unlab_cent.mzML",
        [
            mzml_spectrum(i + 1, float(i), [100.0, 150.5, 220.2, 310.7, 450.1], [100 * v] * 5, mode=None)
            for i, v in enumerate([1, 3, 8, 3, 1])
        ],
    )
    out_c = tmp_path / "unlab_cent.parquet"
    res_c = process_file(cent_path, out_c, config=Config(auto_tune=False, noise_mode="none"))
    meta_c = json.loads(Path(str(out_c) + ".json").read_text())
    assert res_c.features == 5 and meta_c["inferred_centroid_scans"] == 5


def test_non_chromatographic_maldi_and_direct_infusion_rejected(tmp_path):
    # Constant RT across >=5 non-IM MS1 scans -> non_chromatographic!
    di_path = write_mzml(
        tmp_path / "di.mzML",
        [mzml_spectrum(i + 1, 0.0, [200.0], [1000.0]) for i in range(6)],
    )
    info = inspect_acquisition(di_path)
    assert info.mode == "non_chromatographic"
    with pytest.raises(ValueError, match="Non-chromatographic"):
        process_file(di_path, tmp_path / "di.parquet")


def test_scan_cache_retained_size_does_not_double_count_owned_arrays():
    mz = np.arange(10000, dtype=np.float64)
    inten = np.ones(10000, dtype=np.float64)
    scan = Scan(1.0, mz, inten, "positive")
    sz = _retained_size(scan)
    raw_bytes = mz.nbytes + inten.nbytes
    # Should be close to 1x raw_bytes (+ small dataclass overhead), NOT 2x raw_bytes!
    assert raw_bytes <= sz < raw_bytes * 1.15


def test_variable_upper_limit_aif_ims_ms2_detected_as_dia(tmp_path):
    # Agilent 6560 IMS-AIF exports per-drift-bin isolation windows whose upper limit
    # tracks highest observed m/z (1195, 1115, 1138) while still covering >=90% of MS1.
    ms1 = (
        '<spectrum index="0" id="scanId=0" defaultArrayLength="2">'
        '<cvParam accession="MS:1000511" value="1"/>'
        '<cvParam accession="MS:1000130" value=""/>'
        '<cvParam accession="MS:1000127" value=""/>'
        '<scanList count="1"><scan>'
        '<cvParam accession="MS:1000016" value="1.0" unitAccession="UO:0000010"/>'
        '<scanWindowList count="1"><scanWindow>'
        '<cvParam accession="MS:1000501" value="50.0"/>'
        '<cvParam accession="MS:1000500" value="1200.0"/>'
        '</scanWindow></scanWindowList>'
        '</scan></scanList></spectrum>'
    )
    ms2s = []
    for i, upper in enumerate([1195.31, 1115.13, 1137.76], 1):
        target = (50.0 + upper) / 2.0
        half = (upper - 50.0) / 2.0
        prec = (
            '<precursorList count="1"><precursor><isolationWindow>'
            f'<cvParam accession="MS:1000827" value="{target}"/>'
            f'<cvParam accession="MS:1000828" value="{half}"/>'
            f'<cvParam accession="MS:1000829" value="{half}"/>'
            '</isolationWindow></precursor></precursorList>'
        )
        ms2s.append(mzml_spectrum(i, 1.0 + 0.01 * i, [100.0], [50.0], level=2, precursor=prec))
    path = write_mzml(tmp_path / "ims_aif.mzML", [ms1, *ms2s])
    info = inspect_acquisition(path)
    assert info.mode == "dia" and info.is_dia and "all_ion" in info.dia_families


def test_empty_ms2_spectrum_does_not_fabricate_seeded_feature(tmp_path):
    spectra = [
        mzml_spectrum(i + 1, float(i), [150.0], [100 * v]) for i, v in enumerate([1, 4, 10, 4, 1])
    ]
    # Unmatched MS2 at m/z 300 with zero fragment peaks -> must NOT fabricate an ms2_seeded feature.
    spectra.append(
        mzml_spectrum(20, 2.0, [], [], level=2, precursor=precursor_mzml(300.0))
    )
    source = write_mzml(tmp_path / "empty_ms2.mzML", spectra)
    out = tmp_path / "out.parquet"
    res = process_file(source, out, config=Config(auto_tune=False, noise_mode="none"))
    assert res.features == 1
    meta = json.loads(Path(str(out) + ".json").read_text())
    assert meta["ms2_seeded_features"] == 0
    assert meta["ms2_unassigned_reasons"].get("empty_ms2_spectrum") == 1
