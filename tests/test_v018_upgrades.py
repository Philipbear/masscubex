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


# ---------------------------------------------------------------------------
# 6. Adversarial Regression Suite (Review Round Fixes)
# ---------------------------------------------------------------------------


def test_grouping_snapshot_queries_with_filtered_isf_and_multicharge_no_index_error(monkeypatch):
    import masscubex.grouping as grp
    from masscubex.readers import MS2Scan

    monkeypatch.setattr(
        grp,
        "static_query_index",
        lambda *a, **kw: (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)),
    )
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    # Case 1: z=1 anchor with MS2 containing unfragmented precursor (>= max_frag_mz) before fragment.
    f0 = _make_feature(300.0, y * 100)
    f1 = _make_feature(150.0, y * 50)
    rec = MS2Scan(
        3.0,
        "scan=1",
        0,
        1,
        "positive",
        precursor_mz=300.0,
        precursor_count=1,
        mz=np.array([300.0, 150.0]),
        intensity=np.array([100.0, 80.0]),
    )
    f0._ms2_records = (0,)
    f0.best_ms2_spectrum_index = 0
    stats = _group([f0, f1], [rec], config=Config(adduct_ids=(1, 2)))
    assert stats["isf_relations"] == 1
    assert f1.is_in_source_fragment is True and f1.group_id == f0.group_id

    # Case 2: confirmed z=2 anchor with ISF when static_query_index overflows.
    g0 = _make_feature(266.0817, y * 500)
    g1 = _make_feature(266.0817 + 0.50168, y * 150)
    g2 = _make_feature(150.0, y * 80)
    rec2 = MS2Scan(
        3.0,
        "scan=2",
        0,
        2,
        "positive",
        precursor_mz=266.0817,
        precursor_count=1,
        mz=np.array([266.0817, 150.0]),
        intensity=np.array([100.0, 80.0]),
    )
    g0._ms2_records = (0,)
    g0.best_ms2_spectrum_index = 0
    stats2 = _group([g0, g1, g2], [rec2], config=Config(adduct_ids=(1, 2)))
    assert stats2["isf_relations"] == 1
    assert g2.is_in_source_fragment is True and g2.charge == 1 and g2.adduct == "[M+H]+"


def test_grouping_z1_isf_never_steals_confirmed_z2_envelope():
    from masscubex.readers import MS2Scan

    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    fa = _make_feature(531.1561, y * 5000)
    fb = _make_feature(266.0817, y * 1000)
    fb1 = _make_feature(266.0817 + 0.50168, y * 300)
    rec = MS2Scan(
        3.0,
        "scan=1",
        0,
        1,
        "positive",
        precursor_mz=531.1561,
        precursor_count=1,
        mz=np.array([266.0817]),
        intensity=np.array([100.0]),
    )
    fa._ms2_records = (0,)
    fa.best_ms2_spectrum_index = 0
    stats = _group([fa, fb, fb1], [rec], config=Config(adduct_ids=(1,)))
    assert stats["isf_relations"] == 0
    assert fb.charge == 2 and fb.adduct == "[M+2H]2+" and fb.is_in_source_fragment is False
    assert fb1.charge == 2 and fb1.adduct == "[M+2H]2+" and fb1.group_id == fb.group_id != fa.group_id


def test_dag_h2_rejected_even_under_wide_qtof_tolerance():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    f_unsat = _make_feature(758.5694, y * 1000)
    f_unsat_m1 = _make_feature(758.5694 + 1.003355, y * 450)
    f_sat = _make_feature(758.5694 + 2.01565, y * 1200)
    cfg = Config(
        adduct_ids=(1,),
        mz_tolerance_ppm=15.0,
        mz_tolerance_da=0.005,
        group_mz_tolerance_ppm=15.0,
        group_mz_tolerance_da=0.005,
    )
    stats = {}
    with GroupingSpectra(dtype="float64") as sp:
        for i in range(len(y)):
            sp.append(
                float(i),
                "positive",
                np.array([f_unsat.mz, f_unsat_m1.mz, f_sat.mz]),
                np.array([1000 * y[i], 450 * y[i], 1200 * y[i]]),
            )
        group_ions(
            [f_unsat, f_unsat_m1, f_sat], [], cfg, stats, configs={"positive": cfg}, spectra=sp
        )
    # Neither direct +2 nor chained M+0 -> M+1 -> (+H2) may misgroup PC 34:1 as M+2 of PC 34:2!
    assert stats["isotope_relations"] == 1
    assert f_unsat.group_id == f_unsat_m1.group_id != f_sat.group_id
    assert [f_unsat.isotope_state, f_unsat_m1.isotope_state, f_sat.isotope_state] == [
        "M+0",
        "M+1",
        "M+0",
    ]


def test_dag_topological_step_dp_blocks_orphan_children_from_losing_node():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    y_noisy = np.array([1, 2, 14, 19, 10, 6, 1], dtype=np.float64)
    m0 = 300.0
    m1 = m0 + 1.003355
    m2_bad = m0 + 1.9950
    m2_good = m0 + 2.006710
    # Reachable ONLY via +1 from m2_bad (+0.9965); unreachable from m1 (+1.9881) or m2_good (+0.9848).
    m3_from_bad = m2_bad + 0.9965
    feats = [
        _make_feature(m0, y * 1000),
        _make_feature(m1, y * 400),
        _make_feature(m2_bad, y_noisy * 50),
        _make_feature(m2_good, y * 150),
        _make_feature(m3_from_bad, y_noisy * 20),
    ]
    cfg = Config(
        adduct_ids=(1,),
        mz_tolerance_da=0.004,
        group_mz_tolerance_da=0.004,
        group_eic_mz_tolerance_da=0.004,
    )
    _group(feats, config=cfg)
    assert feats[0].isotope_state == "M+0"
    assert feats[1].isotope_state == "M+1" and feats[1].group_id == feats[0].group_id
    assert feats[3].isotope_state == "M+2" and feats[3].group_id == feats[0].group_id
    # Losing M+2 candidate and its child MUST NOT leak into group 1.
    assert feats[2].group_id != feats[0].group_id
    assert feats[4].group_id != feats[0].group_id


def test_robust_noise_no_orbitrap_cliff_rejects_medium_noise_and_honors_sigma():
    rng = np.random.default_rng(42)
    # 1. Rich Orbitrap scans at 140..220 pts/100Da stay consistently in sparse mode (no cliff).
    med_thrs = []
    for density in (100, 140, 160, 200, 220):
        mz = np.sort(rng.uniform(100.0, 900.0, density * 8))
        y = 10.0 ** rng.uniform(3.5, 7.5, len(mz))
        _, _, thr = estimate_noise(mz, y, Config())
        assert np.mean(y > thr) > 0.80
        med_thrs.append(float(np.median(thr)))
    assert max(med_thrs) / min(med_thrs) < 3.0

    # 2. Medium-density pure shot-noise carpet (130 pts/100Da) is strongly rejected.
    mz_n = np.sort(rng.uniform(100.0, 900.0, 1040))
    y_n = rng.lognormal(3.5, 0.4, len(mz_n))
    _, _, thr_n = estimate_noise(mz_n, y_n, Config())
    assert np.mean(y_n > thr_n) < 0.15

    # 3. User-configured noise_sigma > 3.0 is honored on sparse scans.
    mz_s = np.sort(rng.uniform(100.0, 900.0, 800))
    y_s = 10.0 ** rng.uniform(3.5, 7.5, len(mz_s))
    _, _, t3 = estimate_noise(mz_s, y_s, Config(noise_sigma=3.0))
    _, _, t8 = estimate_noise(mz_s, y_s, Config(noise_sigma=8.0))
    assert float(np.median(t8)) > float(np.median(t3)) * 1.4


def test_profile_baseline_rejects_single_bin_spike_with_edge_zeros():
    mz = np.linspace(100.0, 200.0, 2000)
    y = np.full_like(mz, 50.0)
    y[:120] = 0.0  # 6% edge zero padding
    y[1000] = 500.0  # single-bin electronic spike
    scan = Scan(1.0, mz, y, "positive", centroided=False)
    cmz, _, _ = preprocess_ms1(scan, Config())
    assert len(cmz) == 0


def test_slow_scan_cycle_tuning_never_caps_max_gap_seconds_below_scan_interval():
    from masscubex.tuning import Representative, derive_settings

    reps = [
        Representative(200.0 + i * 10, 100.0 + i * 20, 80.0 + i * 20, 120.0 + i * 20, 1e5, 30.0, 40.0, 0.0005, 2.0, 5, 0.95)
        for i in range(25)
    ]
    tuned_cfg, info = derive_settings(reps, [12.0] * 100, [], Config(), "positive")
    assert info["status"] == "tuned"
    assert tuned_cfg.max_gap_seconds >= 12.0 * 2.0


def test_merge_refined_deduplicates_non_peak_bounds_ms2_seeds(tmp_path):
    spectra = []
    idx = 1
    peak_mzs = [150.0 + 15.0 * k for k in range(25)]
    for s in range(30):
        rt = float(s)
        mzs, ys = [], []
        for k, pm in enumerate(peak_mzs):
            val = 10000.0 * np.exp(-0.5 * ((rt - (5.0 + 0.7 * k)) / 1.5) ** 2)
            if val > 50.0:
                mzs.append(pm)
                ys.append(val)
        spectra.append(mzml_spectrum(idx, rt, mzs, ys))
        idx += 1
    for j in range(10):
        spectra.append(
            mzml_spectrum(
                idx,
                10.0 + 0.05 * j,
                [200.0, 300.0],
                [500.0, 400.0],
                level=2,
                precursor=precursor_mzml(777.777, width=1.0),
            )
        )
        idx += 1
    src = write_mzml(tmp_path / "pasef_dup.mzML", spectra)
    out = tmp_path / "out.parquet"
    process_file(src, out, config=Config(auto_tune=True, noise_mode="none"))
    meta = json.loads(Path(str(out) + ".json").read_text())
    assert meta["parameter_tuning"]["polarities"]["positive"]["status"] == "tuned"
    assert meta["ms2_seeded_features"] == 1
    assert meta["ms2_seeded_scans"] == 10


def test_im_frame_buffer_and_profile_detector_survive_interleaved_ms2_and_empty_delay(tmp_path):
    # 1. IM frame with 100ms drift span and interleaved MS2 at +80ms stays 1 collapsed frame.
    def im_ms1(scan_num, rt_s, drift_ms, mzs, ys):
        m_b64 = base64.b64encode(np.asarray(mzs, dtype="<f8").tobytes()).decode()
        y_b64 = base64.b64encode(np.asarray(ys, dtype="<f8").tobytes()).decode()
        return (
            f'<spectrum index="{scan_num-1}" id="scan={scan_num}" defaultArrayLength="{len(mzs)}">'
            '<cvParam accession="MS:1000511" value="1"/>'
            '<cvParam accession="MS:1000130" value=""/>'
            '<cvParam accession="MS:1000127" value=""/>'
            '<scanList count="1"><scan>'
            f'<cvParam accession="MS:1000016" value="{rt_s}" unitAccession="UO:0000010"/>'
            f'<cvParam accession="MS:1002476" value="{drift_ms}" unitAccession="UO:0000028"/>'
            '</scan></scanList>'
            '<binaryDataArrayList count="2">'
            f'<binaryDataArray encodedLength="{len(m_b64)}"><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><cvParam accession="MS:1000514"/><binary>{m_b64}</binary></binaryDataArray>'
            f'<binaryDataArray encodedLength="{len(y_b64)}"><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><cvParam accession="MS:1000515"/><binary>{y_b64}</binary></binaryDataArray>'
            '</binaryDataArrayList></spectrum>'
        )

    im_specs = [
        im_ms1(1, 10.010, 10.0, [200.0], [100.0]),
        im_ms1(2, 10.050, 50.0, [200.0], [200.0]),
        mzml_spectrum(3, 10.080, [100.0], [50.0], level=2, precursor=precursor_mzml(200.0, ref="")),
        im_ms1(4, 10.100, 100.0, [200.0], [300.0]),
    ]
    im_src = write_mzml(tmp_path / "im_drift_ms2.mzML", im_specs)
    ms1_out = [s for s in iter_scans(im_src, include_ms2=True) if isinstance(s, Scan)]
    assert len(ms1_out) == 1 and ms1_out[0].ion_mobility_scans == 3

    # 2. Unlabelled profile file with 130 leading empty solvent-delay scans infers profile.
    mz_p = np.linspace(199.98, 200.02, 41)
    y_p = 5000.0 * np.exp(-0.5 * ((mz_p - 200.0) / 0.003) ** 2)
    specs = [mzml_spectrum(i + 1, float(i), [], [], mode=None) for i in range(130)]
    specs += [
        mzml_spectrum(131 + i, float(130 + i), mz_p, y_p * v, mode=None)
        for i, v in enumerate([0.2, 0.6, 1.0, 0.6, 0.2])
    ]
    src2 = write_mzml(tmp_path / "empty_then_prof.mzML", specs)
    out2 = tmp_path / "etp.parquet"
    res2 = process_file(src2, out2, config=Config(auto_tune=False, noise_mode="none"))
    meta2 = json.loads(Path(str(out2) + ".json").read_text())
    assert res2.features == 1 and meta2["inferred_profile_scans"] >= 5


def test_window_cycles_fast_guard_detects_dia_after_saturation():
    from masscubex.acquisition import _WindowCycles

    cycles = _WindowCycles()
    # Feed 2,000 non-repeating DDA windows to saturate history, then 3 tiled DIA cycles of 6 windows.
    for i in range(2000):
        assert not cycles.add((100.0 + (i % 97) * 3.13, 101.5 + (i % 97) * 3.13))
    dia_cycle = [(100.0 + 25.0 * k, 125.0 + 25.0 * k) for k in range(6)]
    detected = False
    for _ in range(4):
        for w in dia_cycle:
            if cycles.add(w):
                detected = True
                break
        if detected:
            break
    assert detected


def test_valley_split_keeps_dipped_peak_inside_its_own_interval():
    t = np.arange(16, dtype=np.float64)
    y = np.array([1, 5, 100, 10, 100, 15, 20, 30, 80, 120, 80, 30, 10, 5, 2, 1], dtype=np.float64)
    tr = np.column_stack((np.full(len(t), 200.0), y, t, np.zeros(len(t))))
    fs = list(summarize_trace(tr, Config(min_scans=3, peak_shape_guard=False)))
    assert len(fs) == 2
    assert fs[0].rt_end_seconds < fs[1].rt_start_seconds
    assert fs[0].rt_apex_seconds <= fs[0].rt_end_seconds
    assert fs[1].rt_start_seconds <= fs[1].rt_apex_seconds


# ---------------------------------------------------------------------------
# 7. MS1-Fallback MS2 Tuning, Weak ms2_seeded Leaf Isotopes, Fast XML & Cache
# ---------------------------------------------------------------------------


def test_untuned_ms2_scales_from_tuned_ms1_and_respects_overrides():
    from masscubex.tuning import Representative, derive_settings

    # Tight high-res MS1 (~3 ppm) with 0 MS2 representatives -> bounded MS1 fallback (0.01 Da, 10 ppm)
    tight = [
        Representative(150.0 + 25.0 * i, 20.0 + 3.0 * i, 17.0 + 3.0 * i, 23.0 + 3.0 * i, 1e5, 6.0, 12.0, (150.0 + 25.0 * i) * 3e-6, 3.0, 12, 0.96)
        for i in range(25)
    ]
    cfg_t, info_t = derive_settings(tight, [0.5] * 100, [], Config(), "positive")
    assert info_t["status"] == "tuned" and info_t["ms2_status"] == "ms1_fallback"
    assert cfg_t.ms2_mz_tolerance_da == pytest.approx(0.01)
    assert cfg_t.ms2_mz_tolerance_ppm == pytest.approx(10.0)
    assert all(r.ms2_mz_tolerance_da <= 0.025 for r in cfg_t.mass_regions)

    # Wide Q-TOF MS1 (~22 ppm, high-mass Da=0.018) -> capped at pilot search (0.025 Da, 50 ppm)
    wide = [
        Representative(700.0 + 10.0 * i, 20.0 + 3.0 * i, 17.0 + 3.0 * i, 23.0 + 3.0 * i, 1e5, 6.0, 12.0, (700.0 + 10.0 * i) * 22e-6, 22.0, 12, 0.96)
        for i in range(25)
    ]
    cfg_w, info_w = derive_settings(wide, [0.5] * 100, [], Config(), "positive")
    assert info_w["ms2_status"] == "ms1_fallback"
    assert cfg_w.ms2_mz_tolerance_da <= 0.025
    assert cfg_w.ms2_mz_tolerance_ppm == pytest.approx(50.0)
    assert cfg_w.mass_regions[-1].ms2_mz_tolerance_da == pytest.approx(0.025)

    # Untuned MS1 (<20 peaks) keeps 0.1 Da default; explicit override stays protected.
    cfg_u, info_u = derive_settings(tight[:10], [0.5] * 100, [], Config(), "positive")
    assert info_u["status"] == "insufficient_representatives"
    assert info_u["ms2_status"] == "insufficient_representatives"
    assert cfg_u.ms2_mz_tolerance_da == 0.1
    cfg_lock, _ = derive_settings(tight, [0.5] * 100, [], Config(ms2_mz_tolerance_da=0.04), "positive")
    assert cfg_lock.ms2_mz_tolerance_da == 0.04


def test_weak_ms2_seeded_leaf_isotope_absorption_and_boundaries():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    m0 = 311.0814
    f_m0 = _make_feature(m0, y * 1000.0)

    # 1. scan_count == 0 (no raw MS1) ms2_seeded M+1 -> absorbed as leaf M+1, corr=None, JSON-safe!
    f_seed0 = Feature(
        mz=m0 + 1.003355,
        rt_apex_seconds=3.0,
        rt_start_seconds=0.0,
        rt_end_seconds=6.0,
        peak_height=10.0,
        peak_area=None,
        scan_count=0,
        apex_noise_threshold=100.0,
        apex_threshold_ratio=None,
        polarity="positive",
        feature_origin="ms2_seeded",
        ms1_quant_status="imputed_noise",
        trace=np.empty((0, 2)),
    )
    # 2. scan_count == 1 ms2_seeded M+2 (34S) -> absorbed as leaf M+2, shared_scans=1
    f_seed1 = Feature(
        mz=m0 + 1.9958,
        rt_apex_seconds=3.0,
        rt_start_seconds=2.5,
        rt_end_seconds=3.5,
        peak_height=50.0,
        peak_area=0.0,
        scan_count=1,
        apex_noise_threshold=None,
        apex_threshold_ratio=None,
        polarity="positive",
        feature_origin="ms2_seeded",
        ms1_quant_status="gap_filled",
        trace=np.array([[50.0, 3.0]], dtype=np.float64),
    )
    # 3. scan_count == 0 ms2_seeded at +H2 (+2.01565 Da) -> MUST NOT be absorbed!
    f_h2 = Feature(
        mz=m0 + 2.01565,
        rt_apex_seconds=3.0,
        rt_start_seconds=0.0,
        rt_end_seconds=6.0,
        peak_height=10.0,
        peak_area=None,
        scan_count=0,
        apex_noise_threshold=100.0,
        apex_threshold_ratio=None,
        polarity="positive",
        feature_origin="ms2_seeded",
        ms1_quant_status="imputed_noise",
        trace=np.empty((0, 2)),
    )
    # 4. Second ms2_seeded leaf at M+3 chained only off f_seed1 (scan_count=1) -> MUST NOT chain!
    f_chain = Feature(
        mz=m0 + 1.9958 + 1.003355,
        rt_apex_seconds=3.0,
        rt_start_seconds=0.0,
        rt_end_seconds=6.0,
        peak_height=5.0,
        peak_area=None,
        scan_count=0,
        apex_noise_threshold=100.0,
        apex_threshold_ratio=None,
        polarity="positive",
        feature_origin="ms2_seeded",
        ms1_quant_status="imputed_noise",
        trace=np.empty((0, 2)),
    )
    feats = [f_m0, f_seed0, f_seed1, f_h2, f_chain]
    stats = {}
    with GroupingSpectra(dtype="float64") as sp:
        # Put ONLY f_m0 in noise-filtered GroupingSpectra (simulating below-noise seeded peaks).
        for val, t in f_m0.trace:
            sp.append(float(t), "positive", np.array([f_m0.mz]), np.array([val]))
        group_ions(feats, [], Config(adduct_ids=(1,)), stats, spectra=sp)

    assert f_m0.isotope_state == "M+0" and f_m0.is_isotope is False
    assert f_seed0.is_isotope is True and f_seed0.isotope_state == "M+1"
    assert f_seed0.group_id == f_m0.group_id
    assert f_seed1.is_isotope is True and f_seed1.isotope_state == "M+2"
    assert f_seed1.group_id == f_m0.group_id
    # +H2 and chained-off-leaf remain independent M+0!
    assert f_h2.is_isotope is False and f_h2.isotope_state == "M+0" and f_h2.group_id != f_m0.group_id
    assert f_chain.is_isotope is False and f_chain.isotope_state == "M+0" and f_chain.group_id != f_m0.group_id
    assert stats["isotope_relations"] == 2
    # All ion_relations must serialize strictly with allow_nan=False (correlation=None for leaves).
    encoded = json.dumps([list(f.ion_relations) for f in feats], allow_nan=False)
    assert '"correlation": null' in encoded
    seed1_rel = f_seed1.ion_relations[0]
    assert seed1_rel["shared_scans"] == 1


def test_below_noise_ms2_seeded_ge3_scans_correlates_via_raw_trace():
    # ms2_seeded M+1 with 7 raw MS1 scans is absent from noise-filtered GroupingSpectra
    # yet still correlates with M+0 via direct trace alignment!
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    m0 = 300.1234
    f_m0 = _make_feature(m0, y * 1000.0)
    f_m1 = _make_feature(m0 + 1.003355, y * 40.0)
    f_m1.feature_origin = "ms2_seeded"
    f_m1.ms1_quant_status = "gap_filled"
    stats = {}
    with GroupingSpectra(dtype="float64") as sp:
        # Deliberately omit f_m1 from GroupingSpectra (below MS1 noise threshold).
        for val, t in f_m0.trace:
            sp.append(float(t), "positive", np.array([f_m0.mz]), np.array([val]))
        group_ions([f_m0, f_m1], [], Config(adduct_ids=(1,)), stats, spectra=sp)
    assert f_m1.is_isotope is True and f_m1.isotope_state == "M+1"
    assert f_m1.group_id == f_m0.group_id
    assert stats["isotope_relations"] == 1


def test_fast_local_tag_and_scan_cache_ms1_retention_on_ms2_overflow(tmp_path):
    from lxml import etree
    from masscubex.readers import _local
    from masscubex.scan_cache import ScanSource

    assert _local(etree.Element("{http://psi.hupo.org/ms/mzml}cvParam")) == "cvParam"
    assert _local(etree.Element("scan")) == "scan"
    assert _local(etree.Comment("note")) == ""

    # High-MS2 file where MS1+MS2 overflows budget but MS1 alone fits: ms1() replays without re-reading!
    spectra = []
    for i in range(5):
        spectra.append(mzml_spectrum(i * 10 + 1, float(i), [100.0, 200.0], [50.0, 80.0]))
        for j in range(15):
            spectra.append(
                mzml_spectrum(
                    i * 10 + 2 + j,
                    float(i) + 0.02 * (j + 1),
                    np.linspace(50.0, 400.0, 80),
                    np.full(80, 10.0),
                    level=2,
                    precursor=precursor_mzml(200.0),
                )
            )
    path = write_mzml(tmp_path / "hi_ms2.mzML", spectra)
    # 0.02 MB = 20 KB: MS1 (~2 KB) fits, MS1+MS2 (~120 KB) overflows!
    src = ScanSource(path, Config(scan_cache_mb=0.02))
    _ = list(src.scans(ms2_metadata_only_on_overflow=True))
    assert not src._complete and src._ms1_complete
    assert src.stats["reader_passes"] == 1
    ms1_again = list(src.ms1())
    assert len(ms1_again) == 5
    assert src.stats["reader_passes"] == 1 and src.stats["replay_passes"] == 1
    assert src.stats["peak_bytes"] <= src.budget


def test_discarded_ms1_poor_shape_span_retains_ms2_as_poor_ms1_peak(tmp_path):
    # Sawtooth background at m/z 529.46 across 25 scans is rejected by peak_shape_guard
    # in MS1 (not persistent column bleed); under Scheme 1 its non-empty MS2 triggers are
    # retained for qualitative ID with ms1_quant_status="poor_ms1_peak", while a genuine
    # weak small-molecule ion at m/z 300.10 gets ms1_quant_status="gap_filled".
    spectra = []
    idx = 1
    bleed_y = [5000.0 if i % 2 == 0 else 1500.0 for i in range(25)]
    weak_y = [0.0] * 10 + [20.0, 50.0, 100.0, 50.0, 20.0] + [0.0] * 10
    for i in range(25):
        mzs = [529.46]
        ys = [bleed_y[i]]
        if weak_y[i] > 0:
            mzs.insert(0, 300.10)
            ys.insert(0, weak_y[i])
        spectra.append(mzml_spectrum(idx, float(i), mzs, ys))
        idx += 1
    for rt in (2.0, 7.0, 12.0, 17.0, 22.0):
        spectra.append(
            mzml_spectrum(
                idx, rt + 0.1, [100.0], [50.0], level=2, precursor=precursor_mzml(529.46)
            )
        )
        idx += 1
    # Genuine 1-peak MS2 on the weak below-floor ion at m/z 300.10
    spectra.append(
        mzml_spectrum(idx, 12.1, [150.0], [30.0], level=2, precursor=precursor_mzml(300.10))
    )
    src = write_mzml(tmp_path / "bleed_ms2.mzML", spectra)
    out = tmp_path / "out.parquet"
    res = process_file(src, out, config=Config(auto_tune=False, noise_mode="none", min_intensity=200.0))
    meta = json.loads(Path(str(out) + ".json").read_text())
    rows = list(iter_feature_rows(out))
    assert meta["discarded_ms1_noise_spans"] == 1
    assert meta["ms2_assigned"] == 6 and meta["ms2_unassigned"] == 0
    assert res.features == len(rows) and len(rows) >= 2
    weak_rows = [r for r in rows if abs(r["mz"] - 300.10) < 1e-3]
    poor_rows = [r for r in rows if abs(r["mz"] - 529.46) < 1e-3]
    assert len(weak_rows) == 1
    assert weak_rows[0]["feature_origin"] == "ms2_seeded"
    assert weak_rows[0]["ms1_quant_status"] == "gap_filled"
    assert len(poor_rows) >= 1
    assert all(r["feature_origin"] == "ms2_seeded" for r in poor_rows)
    assert all(r["ms1_quant_status"] == "poor_ms1_peak" for r in poor_rows)
    assert sum(len(r["ms2_scan_numbers"] or []) for r in poor_rows) == 5


def test_noisy_sawtooth_ms2_gapfill_tagged_poor_while_clean_weak_peak_gapfilled(tmp_path):
    spectra = []
    idx = 1
    saw_y = [80.0 if i % 2 == 0 else 10.0 for i in range(15)]
    bell_y = [0.0, 0.0, 0.0, 0.0, 10.0, 30.0, 70.0, 100.0, 70.0, 30.0, 10.0, 0.0, 0.0, 0.0, 0.0]
    for i in range(15):
        mzs = [400.0]
        ys = [saw_y[i]]
        if bell_y[i] > 0:
            mzs.insert(0, 250.0)
            ys.insert(0, bell_y[i])
        spectra.append(mzml_spectrum(idx, float(i), mzs, ys))
        idx += 1
    # 1-peak MS2 on both ions (both below min_intensity=200)
    spectra.append(mzml_spectrum(idx, 7.1, [120.0], [50.0], level=2, precursor=precursor_mzml(400.0)))
    idx += 1
    spectra.append(mzml_spectrum(idx, 7.2, [120.0], [50.0], level=2, precursor=precursor_mzml(250.0)))
    src = write_mzml(tmp_path / "saw_gapfill.mzML", spectra)
    out = tmp_path / "out.parquet"
    res = process_file(src, out, config=Config(auto_tune=False, noise_mode="none", min_intensity=200.0))
    meta = json.loads(Path(str(out) + ".json").read_text())
    rows = list(iter_feature_rows(out))
    assert res.features == 2 and len(rows) == 2
    assert meta["ms2_assigned"] == 2 and meta["ms2_unassigned"] == 0
    by_mz = {round(r["mz"]): r for r in rows}
    assert by_mz[250]["ms1_quant_status"] == "gap_filled"
    assert by_mz[400]["ms1_quant_status"] == "poor_ms1_peak"


def test_dense_carpet_sub_noise_shot_noise_seed_tagged_poor_while_clean_weak_peak_gapfilled(tmp_path):
    rng = np.random.default_rng(777)
    spectra = []
    idx = 1
    # 15 scans with dense Q-TOF shot-noise carpet (~450 pts/100Da, median ~20, robust thr ~70)
    bell = [0.0, 0.0, 0.0, 0.0, 15.0, 30.0, 50.0, 60.0, 50.0, 30.0, 15.0, 0.0, 0.0, 0.0, 0.0]
    base_mz = np.linspace(100.0, 500.0, 1800)
    # Keep tiny holes around 250.5 and 350.5 so only our controlled test signals appear there.
    keep = (np.abs(base_mz - 250.5) > 0.05) & (np.abs(base_mz - 350.5) > 0.05)
    bg_mz = base_mz[keep]
    for i in range(15):
        bg_y = rng.lognormal(3.0, 0.25, len(bg_mz))  # ~20, robust thr ~60-75
        mzs = [bg_mz]
        ys = [bg_y]
        if i == 7:
            # Isolated 1-scan sub-noise shot-noise blip at 250.5 (height=35 <= thr)
            mzs.append(np.array([250.5]))
            ys.append(np.array([35.0]))
        if bell[i] > 0:
            # Clean weak sub-noise bell peak at 350.5 (height=60 <= thr, 7-scan Gaussian)
            mzs.append(np.array([350.5]))
            ys.append(np.array([bell[i]]))
        all_mz = np.concatenate(mzs)
        all_y = np.concatenate(ys)
        order = np.argsort(all_mz)
        spectra.append(mzml_spectrum(idx, float(i), all_mz[order], all_y[order]))
        idx += 1
    # 1-peak MS2 on the random shot-noise blip and on the genuine weak bell peak
    spectra.append(mzml_spectrum(idx, 7.1, [110.0], [20.0], level=2, precursor=precursor_mzml(250.5)))
    idx += 1
    spectra.append(mzml_spectrum(idx, 7.2, [110.0], [20.0], level=2, precursor=precursor_mzml(350.5)))
    src = write_mzml(tmp_path / "dense_seed.mzML", spectra)
    out = tmp_path / "out.parquet"
    process_file(src, out, config=Config(auto_tune=False))
    meta = json.loads(Path(str(out) + ".json").read_text())
    rows = list(iter_feature_rows(out))
    seeded = [r for r in rows if r["feature_origin"] == "ms2_seeded"]
    assert len(seeded) == 2
    assert meta["ms2_assigned"] == 2 and meta["ms2_unassigned"] == 0
    r250 = [r for r in seeded if abs(r["mz"] - 250.5) < 1e-3][0]
    r350 = [r for r in seeded if abs(r["mz"] - 350.5) < 1e-3][0]
    assert r250["ms1_quant_status"] == "poor_ms1_peak"
    assert r350["ms1_quant_status"] == "gap_filled"


# ---------------------------------------------------------------------------
# 8. Hardening Review Regression Tests (Parity, Peeling, +H/+H2, Regional, Noise)
# ---------------------------------------------------------------------------


def test_weak_ms2_seeded_leaf_isotope_parquet_tsv_parity(tmp_path):
    y = [100, 400, 1200, 2000, 1200, 400, 100]
    m0 = 311.0814
    specs = [mzml_spectrum(i + 1, float(i), [m0], [float(v)]) for i, v in enumerate(y)]
    # Weak ms2_seeded M+1 with no MS1 signal -> absorbed in Stage 1b with correlation=None.
    specs.append(
        mzml_spectrum(20, 3.1, [150.0], [50.0], level=2, precursor=precursor_mzml(m0 + 1.003355))
    )
    src = write_mzml(tmp_path / "leaf_parity.mzML", specs)
    cfg = Config(auto_tune=False, noise_mode="none", include_ion_relations=True, adduct_ids=(1,))
    pq, tsv = tmp_path / "out.parquet", tmp_path / "out.tsv"
    process_file(src, pq, config=cfg)
    process_file(src, tsv, config=cfg)
    pq_rows = list(iter_feature_rows(pq))
    tsv_rows = list(iter_feature_rows(tsv))
    assert pq_rows == tsv_rows and len(pq_rows) == 2
    assert pq_rows[1]["isotope_state"] == "M+1"
    assert pq_rows[1]["ion_relations"][0]["correlation"] is None


def test_stage1_dag_peels_closely_eluting_isomer_envelopes():
    t = np.arange(5.0, 18.0, 0.5, dtype=np.float64)
    ya = 1000.0 * np.exp(-0.5 * ((t - 10.0) / 0.8) ** 2)
    yb = 1000.0 * np.exp(-0.5 * ((t - 11.8) / 0.8) ** 2)
    ma = (t >= 7.5) & (t <= 10.5)
    mb = (t >= 11.0) & (t <= 14.5)
    fa0 = _make_feature(200.1000, (ya + yb)[ma], t[ma])
    fa1 = _make_feature(201.103355, (0.3 * (ya + yb))[ma], t[ma])
    fb0 = _make_feature(200.10001, (ya + yb)[mb], t[mb])
    fb1 = _make_feature(201.103365, (0.3 * (ya + yb))[mb], t[mb])
    stats = {}
    with GroupingSpectra(dtype="float64") as sp:
        for ti, y0, y1 in zip(t, ya + yb, 0.3 * (ya + yb)):
            sp.append(float(ti), "positive", np.array([200.1000, 201.103355]), np.array([y0, y1]))
        group_ions([fa0, fa1, fb0, fb1], [], Config(adduct_ids=(1,)), stats, spectra=sp)
    assert fa1.is_isotope is True and fa1.group_id == fa0.group_id
    assert fb1.is_isotope is True and fb1.group_id == fb0.group_id
    assert fa0.group_id != fb0.group_id
    assert stats["isotope_relations"] == 2


def test_dag_universal_h2_guard_blocks_m1_to_m3_and_m2_to_m4_leaks():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    m0 = 758.5694
    f0 = _make_feature(m0, y * 1000)
    f1 = _make_feature(m0 + 1.003355, y * 450)
    f2 = _make_feature(m0 + 2.0105, y * 200)  # <= 2.0110
    f3 = _make_feature(m0 + 1.003355 + 2.01565, y * 150)  # M+1 + H2 -> MUST be rejected!
    cfg = Config(
        adduct_ids=(1,),
        mz_tolerance_ppm=15.0,
        mz_tolerance_da=0.005,
        group_mz_tolerance_ppm=15.0,
        group_mz_tolerance_da=0.005,
    )
    stats = {}
    with GroupingSpectra(dtype="float64") as sp:
        for i in range(len(y)):
            sp.append(
                float(i),
                "positive",
                np.array([f0.mz, f1.mz, f2.mz, f3.mz]),
                np.array([1000 * y[i], 450 * y[i], 200 * y[i], 150 * y[i]]),
            )
        group_ions([f0, f1, f2, f3], [], cfg, stats, configs={"positive": cfg}, spectra=sp)
    assert f3.is_isotope is False and f3.isotope_state == "M+0" and f3.group_id != f0.group_id


def test_stage1b_rejects_plus_h_and_duplicate_step_collisions():
    y = np.array([1, 4, 12, 20, 12, 4, 1], dtype=np.float64)
    m0 = 300.1234
    cfg_orb = Config(
        adduct_ids=(1,),
        mz_tolerance_da=0.0015,
        mz_tolerance_ppm=5.0,
        ms2_mz_tolerance_da=0.01,
        ms2_mz_tolerance_ppm=10.0,
    )
    # 1. +H (+1.007825) must never be absorbed as an uncorrelated M+1 leaf.
    f0 = _make_feature(m0, y * 1000)
    f_plus_h = Feature(
        mz=m0 + 1.007825,
        rt_apex_seconds=3.0,
        rt_start_seconds=0.0,
        rt_end_seconds=6.0,
        peak_height=10.0,
        peak_area=None,
        scan_count=0,
        apex_noise_threshold=100.0,
        apex_threshold_ratio=None,
        polarity="positive",
        feature_origin="ms2_seeded",
        ms1_quant_status="imputed_noise",
        trace=np.empty((0, 2)),
    )
    with GroupingSpectra(dtype="float64") as sp:
        for val, ti in f0.trace:
            sp.append(float(ti), "positive", np.array([f0.mz]), np.array([val]))
        group_ions([f0, f_plus_h], [], cfg_orb, {}, configs={"positive": cfg_orb}, spectra=sp)
    assert f_plus_h.is_isotope is False and f_plus_h.group_id != f0.group_id

    # 2. Existing MS1 M+1 blocks a second weak ms2_seeded leaf from duplicating M+1.
    g0 = _make_feature(m0, y * 1000)
    g1 = _make_feature(m0 + 1.003355, y * 200)
    g_dup = Feature(
        mz=m0 + 1.0045,
        rt_apex_seconds=3.0,
        rt_start_seconds=0.0,
        rt_end_seconds=6.0,
        peak_height=10.0,
        peak_area=None,
        scan_count=0,
        apex_noise_threshold=100.0,
        apex_threshold_ratio=None,
        polarity="positive",
        feature_origin="ms2_seeded",
        ms1_quant_status="imputed_noise",
        trace=np.empty((0, 2)),
    )
    with GroupingSpectra(dtype="float64") as sp:
        for i in range(len(y)):
            sp.append(float(i), "positive", np.array([g0.mz, g1.mz]), np.array([1000 * y[i], 200 * y[i]]))
        group_ions([g0, g1, g_dup], [], cfg_orb, {}, configs={"positive": cfg_orb}, spectra=sp)
    assert g1.is_isotope is True and g1.group_id == g0.group_id
    assert g_dup.is_isotope is False and g_dup.group_id != g0.group_id


def test_regional_ms1_fallback_does_not_inflate_tight_low_mass_region():
    from masscubex.tuning import Representative, derive_settings

    anchors = [
        Representative(120.0 + i * 2, 20.0 + i * 2, 17.0 + i * 2, 23.0 + i * 2, 1e5, 6.0, 12.0, (120.0 + i * 2) * 3e-6, 3.0, 12, 0.96)
        for i in range(25)
    ] + [
        Representative(800.0 + i * 5, 20.0 + i * 2, 17.0 + i * 2, 23.0 + i * 2, 1e5, 6.0, 12.0, (800.0 + i * 5) * 20e-6, 20.0, 12, 0.96)
        for i in range(25)
    ]
    cfg, info = derive_settings(anchors, [0.5] * 100, [], Config(), "positive")
    assert info["ms2_status"] == "ms1_fallback"
    assert cfg.mass_regions[0].ms2_mz_tolerance_ppm == pytest.approx(10.0)
    assert cfg.mass_regions[1].ms2_mz_tolerance_ppm == pytest.approx(50.0)
    assert cfg.mass_regions[2].ms2_mz_tolerance_ppm == pytest.approx(40.0)


def test_fixed_window_preserves_smooth_multi_isomer_and_prunes_dense_zero_ms1_phantom(tmp_path):
    # 1. Smooth 5-isomer EIC in fixed_window must NOT be killed by noisy_ms1_gapfill.
    t = np.arange(0.0, 35.0, 0.25)
    y = sum(100.0 * np.exp(-0.5 * ((t - c) / 0.7) ** 2) for c in (5, 10, 15, 20, 25))
    spectra = [
        mzml_spectrum(i + 1, float(ti), [250.1], [float(yi)]) for i, (ti, yi) in enumerate(zip(t, y))
    ]
    spectra.append(
        mzml_spectrum(500, 15.1, [120.0], [50.0], level=2, precursor=precursor_mzml(250.1))
    )
    src = write_mzml(tmp_path / "iso.mzML", spectra)
    out = tmp_path / "iso.parquet"
    res = process_file(
        src,
        out,
        config=Config(auto_tune=False, noise_mode="none", min_intensity=200.0, ms2_gapfill_rt_window=15.0),
    )
    assert res.features == 1

    # 2. Dense noise carpet zero-MS1 trigger (scan_count==0) is retained qualitatively
    # under Scheme 1 and explicitly tagged ms1_quant_status="poor_ms1_peak".
    rng = np.random.default_rng(778)
    base_mz = np.linspace(100.0, 500.0, 1800)
    bg_mz = base_mz[np.abs(base_mz - 275.5) > 0.05]
    d_specs = [
        mzml_spectrum(i + 1, float(i), bg_mz, rng.lognormal(3.0, 0.25, len(bg_mz)))
        for i in range(15)
    ]
    d_specs.append(
        mzml_spectrum(100, 7.1, [110.0], [20.0], level=2, precursor=precursor_mzml(275.5))
    )
    src_d = write_mzml(tmp_path / "dense_zero.mzML", d_specs)
    out_d = tmp_path / "dense_zero.parquet"
    process_file(src_d, out_d, config=Config(auto_tune=False))
    meta_d = json.loads(Path(str(out_d) + ".json").read_text())
    rows_d = list(iter_feature_rows(out_d))
    seeded_d = [r for r in rows_d if r["feature_origin"] == "ms2_seeded"]
    assert meta_d["ms2_seeded_features"] == 1
    assert meta_d["ms2_assigned"] == 1 and meta_d["ms2_unassigned"] == 0
    assert len(seeded_d) == 1 and seeded_d[0]["ms1_quant_status"] == "imputed_noise"


def test_robust_noise_rejects_partial_range_dense_shot_noise_bin():
    rng = np.random.default_rng(123)
    # 500 shot-noise pts/100Da in [100, 300] diluted by 20 stray peaks across [300, 2000].
    mz = np.sort(np.concatenate([rng.uniform(100.0, 300.0, 1000), rng.uniform(300.0, 2000.0, 20)]))
    y = rng.lognormal(3.5, 0.35, len(mz))
    _, _, thr = estimate_noise(mz, y, Config())
    assert int(np.count_nonzero(y > thr)) < 40
