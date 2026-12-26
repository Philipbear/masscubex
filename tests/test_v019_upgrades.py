"""Comprehensive unit, regression & C++/Python parity tests for MassCubeX v0.19.0."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from masscubex import Config, iter_feature_rows, process_file
from masscubex.acquisition import inspect_acquisition
from masscubex.features import summarize_trace
from masscubex.native_pipeline import native_available
from masscubex.noise import estimate_noise
from conftest import encode, mzml_spectrum, mzxml_scan, write_mzml, write_mzxml
from test_ms2 import precursor_mzml


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_profile_peak(center, height, sigma=0.0015, step=0.0005, half_width=0.006):
    grid = center + np.arange(-half_width, half_width + 0.5 * step, step, dtype=np.float64)
    vals = height * np.exp(-0.5 * ((grid - center) / sigma) ** 2)
    return grid, vals


def _run_parity(src: Path, tmp_path: Path, config: Config, *, output_format="parquet", monkeypatch):
    """Run process_file in native C++ and pure-Python modes and assert 0-diff parity."""
    out_nat = tmp_path / f"nat.{output_format}"
    out_py = tmp_path / f"py.{output_format}"

    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    assert native_available(), "Native C++17 extension must be built for parity test"
    res_nat = process_file(src, out_nat, config=config, output_format=output_format, overwrite=True)

    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    assert not native_available()
    res_py = process_file(src, out_py, config=config, output_format=output_format, overwrite=True)
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)

    assert res_nat.status == res_py.status
    assert res_nat.features == res_py.features
    assert res_nat.ms1_scans == res_py.ms1_scans
    assert res_nat.skip_reason == res_py.skip_reason
    assert res_nat.acquisition == res_py.acquisition

    if res_nat.status == "ok":
        meta_nat = json.loads(Path(str(out_nat) + ".json").read_text())
        meta_py = json.loads(Path(str(out_py) + ".json").read_text())
        assert meta_nat["input_points"] == meta_py["input_points"]
        assert meta_nat["ms1_scans"] == meta_py["ms1_scans"]
        assert meta_nat["profile_scans"] == meta_py["profile_scans"]
        assert meta_nat["acquisition"] == meta_py["acquisition"]
        if output_format == "parquet":
            rows_nat = pq.read_table(out_nat).to_pylist()
            rows_py = pq.read_table(out_py).to_pylist()
        else:
            rows_nat = list(iter_feature_rows(out_nat))
            rows_py = list(iter_feature_rows(out_py))
        assert rows_nat == rows_py
        return rows_nat, meta_nat
    return [], None


# ---------------------------------------------------------------------------
# 1. Cliff-free Orbitrap m >= 600 noise stability
# ---------------------------------------------------------------------------


def test_robust_noise_orbitrap_m650_no_dense_cliff():
    rng = np.random.default_rng(1901)
    # Full 100..900 Da Orbitrap scan with 650 wide-dynamic-range biological peaks
    # in the 200..300 Da bin (full_sig > 0.85) and sparse other bins (pts/100Da < 350).
    mz_sparse = np.concatenate(
        [np.sort(rng.uniform(lo, lo + 99.0, 40)) for lo in (100.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0)]
    )
    y_sparse = 10.0 ** rng.uniform(3.0, 7.0, len(mz_sparse))
    mz_200 = np.sort(rng.uniform(200.0, 299.9, 650))
    y_200 = 10.0 ** rng.uniform(3.0, 7.0, 650)
    mz = np.concatenate([mz_sparse, mz_200])
    y = np.concatenate([y_sparse, y_200])
    order = np.argsort(mz)
    mz, y = mz[order], y[order]
    _, _, thr = estimate_noise(mz, y, Config())
    in_200 = (mz >= 200.0) & (mz < 300.0)
    # Must stay in low-tail sparse mode (keep > 75% of real biological ions in 200..300 bin).
    assert np.count_nonzero(y[in_200] > thr[in_200]) > 0.75 * 650

    # Contrast: 650 narrow-spread dense shot-noise peaks (full_sig <= 0.85) DO enter dense mode.
    y_noise = rng.lognormal(4.0, 0.35, 650)
    y_noise[325] = 50000.0
    _, _, thr_noise = estimate_noise(mz_200, y_noise, Config())
    assert y_noise[325] > thr_noise[325]
    assert np.count_nonzero(y_noise > thr_noise) < 15


# ---------------------------------------------------------------------------
# 2. 2D EIC Persistent Background Bleed Filter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_ions", [True, False])
def test_eic_bleed_filter_suppresses_column_bleed_and_preserves_peaks_and_isomers(
    tmp_path, group_ions
):
    rng = np.random.default_rng(1902)
    spectra = []
    n_scans = 100  # 0..198 s (span >= 60s, >= 40 scans)
    for s in range(n_scans):
        rt = float(s * 2.0)
        # Sparse low-level background across 100..500 Da so adaptive noise threshold ~ 100
        bg_mz = np.linspace(110.0, 490.0, 40)
        bg_y = rng.uniform(80.0, 120.0, 40)
        mzs = list(bg_mz)
        ys = list(bg_y)

        # (a) Persistent column bleed at m/z 300.1000 with gentle 1.4x ripples (must be dropped)
        mzs.append(300.1000)
        ys.append(800.0 + 300.0 * np.sin(s * 0.25) ** 2)

        # (b) Real chromatographic peak riding ON TOP of persistent bleed at m/z 350.1000 (must keep!)
        bleed_350 = 600.0 + 60.0 * np.cos(s * 0.2)
        peak_350 = 5000.0 * np.exp(-0.5 * ((rt - 90.0) / 5.0) ** 2)
        mzs.append(350.1000)
        ys.append(bleed_350 + peak_350)

        # (c) Closely-eluting real isomer pair at m/z 410.2000 (both must be kept!)
        iso1 = 4000.0 * np.exp(-0.5 * ((rt - 50.0) / 3.5) ** 2)
        iso2 = 3500.0 * np.exp(-0.5 * ((rt - 76.0) / 3.5) ** 2)
        if iso1 + iso2 > 200.0:
            mzs.append(410.2000)
            ys.append(iso1 + iso2)

        order = np.argsort(mzs)
        spectra.append(mzml_spectrum(s + 1, rt, np.array(mzs)[order], np.array(ys)[order]))

    src = write_mzml(tmp_path / "bleed.mzML", spectra)
    out = tmp_path / "bleed.parquet"
    cfg = Config(auto_tune=False, group_ions=group_ions, associate_ms2=False)
    process_file(src, out, config=cfg, overwrite=True)
    rows = pq.read_table(out).to_pylist()
    mzs_out = [r["mz"] for r in rows]

    # Persistent bleed at 300.1000 must be gone
    assert not any(abs(m - 300.1) < 0.02 for m in mzs_out)
    # Peak riding on bleed at 350.1000 must survive
    hits_350 = [r for r in rows if abs(r["mz"] - 350.1) < 0.02]
    assert len(hits_350) == 1 and abs(hits_350[0]["rt_apex_seconds"] - 90.0) < 5.0
    # Both isomers at 410.2000 must survive
    hits_410 = sorted(
        [r["rt_apex_seconds"] for r in rows if abs(r["mz"] - 410.2) < 0.02]
    )
    assert len(hits_410) == 2
    assert abs(hits_410[0] - 50.0) < 5.0 and abs(hits_410[1] - 76.0) < 5.0


# ---------------------------------------------------------------------------
# 3. Apex-SNR Hysteresis & Saturated-Peak Protection
# ---------------------------------------------------------------------------


def test_apex_snr_hysteresis_and_saturated_peak_guard():
    cfg = Config(auto_tune=False, segment=False)
    t = np.arange(15, dtype=np.float64) * 2.0
    mz = np.full(15, 250.1234, dtype=np.float64)
    thr = np.full(15, 100.0, dtype=np.float64)

    # (a) Weak noisy bump (SNR=2.0, poor Gaussian shape) -> rejected
    y_noisy_low = np.array(
        [180, 120, 200, 110, 195, 115, 190, 130, 175, 120, 160, 115, 150, 125, 140],
        dtype=np.float64,
    )
    assert list(summarize_trace(np.column_stack((mz, y_noisy_low, t, thr)), cfg, "positive")) == []

    # (b) Weak clean Gaussian peak (SNR=2.0, gsim >= 0.80) -> preserved via hysteresis
    y_clean_low = 200.0 * np.exp(-0.5 * ((t - 14.0) / 4.0) ** 2)
    feats_low = list(summarize_trace(np.column_stack((mz, y_clean_low, t, thr)), cfg, "positive"))
    assert len(feats_low) == 1
    assert feats_low[0].gaussian_similarity >= 0.80

    # (c) Flat-topped saturated high-SNR peak (SNR=50.0, flat > 0.85) -> preserved!
    y_sat = np.array(
        [100, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 100],
        dtype=np.float64,
    )
    feats_sat = list(summarize_trace(np.column_stack((mz, y_sat, t, thr)), cfg, "positive"))
    assert len(feats_sat) == 1

    # (d) Noiseless fixture (threshold == 0.0) -> unaffected
    feats_zero = list(
        summarize_trace(np.column_stack((mz, y_noisy_low, t, np.zeros_like(thr))), cfg, "positive")
    )
    assert len(feats_zero) == 1


# ---------------------------------------------------------------------------
# 4. Dense-Carpet core3_level MS2 Seed Pruning
# ---------------------------------------------------------------------------


def test_dense_carpet_ms2_seed_prunes_one_scan_spike_and_keeps_bell(tmp_path, monkeypatch):
    rng = np.random.default_rng(1904)
    spectra = []
    scan_id = 1
    # 30 dense Q-TOF-like MS1 scans (400 pts / 100 Da -> dense_scan=True, thr ~ 60)
    for s in range(30):
        rt = float(s * 2.0)
        bg_mz = np.linspace(150.0, 250.0, 400)
        bg_y = rng.lognormal(3.5, 0.3, 400)
        mzs = list(bg_mz)
        ys = list(bg_y)
        # (a) 1-scan shot-noise spike (~1.8x thr, core3_level == 0) -> must be pruned
        if s == 10:
            mzs.append(200.5000)
            ys.append(110.0)
        # (b) Real weak 4-scan bell peak (~2.2x thr, strong core3_level) -> must be preserved!
        if 19 <= s <= 22:
            bell = {19: 85.0, 20: 135.0, 21: 130.0, 22: 80.0}[s]
            mzs.append(220.5000)
            ys.append(bell)
        order = np.argsort(mzs)
        spectra.append(mzml_spectrum(scan_id, rt, np.array(mzs)[order], np.array(ys)[order]))
        scan_id += 1
        if s == 10:
            spectra.append(
                mzml_spectrum(
                    scan_id,
                    rt + 0.2,
                    [80.0, 120.0],
                    [500.0, 300.0],
                    level=2,
                    precursor=precursor_mzml(200.5000, width=1.0),
                )
            )
            scan_id += 1
        if s == 20:
            spectra.append(
                mzml_spectrum(
                    scan_id,
                    rt + 0.2,
                    [90.0, 140.0],
                    [700.0, 400.0],
                    level=2,
                    precursor=precursor_mzml(220.5000, width=1.0),
                )
            )
            scan_id += 1

    src = write_mzml(tmp_path / "dense_seed.mzML", spectra)
    cfg = Config(auto_tune=False, group_ions=False)
    if native_available():
        rows, _ = _run_parity(src, tmp_path / "dense_seed", cfg, monkeypatch=monkeypatch)
    else:
        out = tmp_path / "dense_seed.parquet"
        process_file(src, out, config=cfg, overwrite=True)
        rows = pq.read_table(out).to_pylist()
    # 1-scan spike at 200.5 must be pruned; real 4-scan bell at 220.5 must survive!
    assert not any(abs(r["mz"] - 200.5) < 0.02 for r in rows)
    hits_220 = [r for r in rows if abs(r["mz"] - 220.5) < 0.02]
    assert len(hits_220) == 1 and hits_220[0]["feature_origin"] == "ms2_seeded"
    assert hits_220[0]["noise_score"] is not None
    assert hits_220[0]["fwhm_seconds"] is not None


# ---------------------------------------------------------------------------
# 5. Strict C++17 Native vs Pure-Python/Numba Bit-for-Bit Parity Suite
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
@pytest.mark.parametrize("output_format", ["parquet", "tsv"])
def test_native_vs_python_exact_parity_dda_isotope_adduct_isf(tmp_path, monkeypatch, output_format):
    rng = np.random.default_rng(1905)
    spectra = []
    sid = 1
    for s in range(45):
        rt = float(s * 2.0)
        bg_mz = np.linspace(120.0, 480.0, 36)
        bg_y = rng.uniform(50.0, 90.0, 36)
        mzs = list(bg_mz)
        ys = list(bg_y)
        env = np.exp(-0.5 * ((rt - 40.0) / 5.0) ** 2)
        if env > 0.05:
            # M+0, M+2 (Br-like), [M+Na]+ adduct, and an in-source fragment at 180.05
            mzs.extend([300.1000, 302.0980, 322.0819, 180.0500])
            ys.extend([10000.0 * env, 9700.0 * env, 3000.0 * env, 1500.0 * env])
        # Second weak 4-scan feature for MS2 seeding
        if 25 <= s <= 28:
            mzs.append(415.2000)
            ys.append({25: 150.0, 26: 450.0, 27: 420.0, 28: 160.0}[s])
        order = np.argsort(mzs)
        spectra.append(mzml_spectrum(sid, rt, np.array(mzs)[order], np.array(ys)[order]))
        sid += 1
        if s == 20:
            spectra.append(
                mzml_spectrum(
                    sid,
                    rt + 0.1,
                    [180.0500, 250.0000],
                    [2000.0, 1000.0],
                    level=2,
                    precursor=precursor_mzml(300.1000, width=1.0),
                )
            )
            sid += 1
        if s == 26:
            spectra.append(
                mzml_spectrum(
                    sid,
                    rt + 0.1,
                    [120.0000, 210.0000],
                    [800.0, 600.0],
                    level=2,
                    precursor=precursor_mzml(415.2000, width=1.0),
                )
            )
            sid += 1

    src = write_mzml(tmp_path / "dda_full.mzML", spectra, indexed=True)
    cfg = Config(
        auto_tune=False,
        include_peak_area=True,
        include_ion_relations=True,
        include_apex_noise_threshold=True,
        include_gaussian_similarity=True,
    )
    rows, _ = _run_parity(src, tmp_path, cfg, output_format=output_format, monkeypatch=monkeypatch)
    assert len(rows) >= 4


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
def test_native_vs_python_exact_parity_profile_inline_and_lying_filecontent(tmp_path, monkeypatch):
    # Case A: genuine MS1-only profile mzML with <fileContent> MS:1000579 (inline drop raw)
    # Case B: malformed <fileContent> declaring ONLY MS:1000579 yet containing an MS2 scan later!
    ms1_spectra = []
    for s in range(25):
        rt = float(s * 2.0)
        amp1 = 8000.0 * np.exp(-0.5 * ((rt - 24.0) / 4.0) ** 2)
        amp2 = 5000.0 * np.exp(-0.5 * ((rt - 30.0) / 4.0) ** 2)
        m1, y1 = _make_profile_peak(250.1000, max(50.0, amp1))
        m2, y2 = _make_profile_peak(350.2000, max(50.0, amp2))
        mz = np.concatenate([m1, m2])
        y = np.concatenate([y1, y2])
        ms1_spectra.append(mzml_spectrum(s + 1, rt, mz, y, mode="profile"))

    fc_ms1_only = (
        '<fileDescription><fileContent>'
        '<cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>'
        '<cvParam cvRef="MS" accession="MS:1000128" name="profile spectrum" value=""/>'
        '</fileContent></fileDescription>'
    )
    # Case A: MS1-only profile (exercises speculative inline profile centroid + 0-spill raw drop)
    src_a = tmp_path / "prof_ms1_only.mzML"
    src_a.write_text(
        '<mzML xmlns="http://psi.hupo.org/ms/mzml">'
        + fc_ms1_only
        + "<run><spectrumList>"
        + "".join(ms1_spectra)
        + "</spectrumList></run></mzML>"
    )
    rows_a, meta_a = _run_parity(src_a, tmp_path / "case_a", Config(auto_tune=False), monkeypatch=monkeypatch)
    assert len(rows_a) == 2
    assert meta_a["profile_scans"] == 25
    assert not meta_a["scan_cache"]["spilled_mmap"]

    # Case B: MS1-only <fileContent> LIE — appends an MS2 scan at the end (must trigger safety re-read!)
    lying_spectra = list(ms1_spectra)
    lying_spectra.append(
        mzml_spectrum(
            26,
            24.5,
            [110.0, 150.0],
            [900.0, 600.0],
            level=2,
            mode="centroid",
            precursor=precursor_mzml(250.1000, width=1.0),
        )
    )
    src_b = tmp_path / "prof_lying_fc.mzML"
    src_b.write_text(
        '<mzML xmlns="http://psi.hupo.org/ms/mzml">'
        + fc_ms1_only
        + "<run><spectrumList>"
        + "".join(lying_spectra)
        + "</spectrumList></run></mzML>"
    )
    rows_b, _ = _run_parity(src_b, tmp_path / "case_b", Config(auto_tune=False), monkeypatch=monkeypatch)
    assert len(rows_b) >= 2
    assert any(r["best_ms2_scan_number"] == 26 for r in rows_b)


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
def test_native_vs_python_exact_parity_mzxml_gzip_im_and_polarity_switch(tmp_path, monkeypatch):
    # (1) mzXML 32-bit big-endian zlib with polarity switching + nested MS2
    scans_xml = []
    sid = 1
    for s in range(24):
        rt = float(s * 2.0)
        pol = "+" if (s % 2 == 0) else "-"
        amp = 6000.0 * np.exp(-0.5 * ((rt - 22.0) / 4.0) ** 2)
        mz = np.array([200.1, 300.2] if pol == "+" else [201.1, 301.2], dtype=np.float64)
        y = np.array([max(40.0, amp), 100.0], dtype=np.float64)
        nested = ""
        if s == 10:
            nested = mzxml_scan(
                sid + 1,
                rt + 0.1,
                [100.0, 150.0],
                [500.0, 400.0],
                level=2,
                polarity="+",
                precision=32,
                precursor='<precursorMz precursorIntensity="5000" windowWideness="1.0">200.1</precursorMz>',
            )
            scans_xml.append(
                mzxml_scan(sid, rt, mz, y, level=1, polarity=pol, precision=32, nested=nested)
            )
            sid += 2
        else:
            scans_xml.append(mzxml_scan(sid, rt, mz, y, level=1, polarity=pol, precision=32))
            sid += 1
    src_xml = write_mzxml(tmp_path / "polswitch.mzXML.gz", scans_xml)
    rows_xml, _ = _run_parity(src_xml, tmp_path / "xml", Config(auto_tune=False), monkeypatch=monkeypatch)
    assert {r["polarity"] for r in rows_xml} == {"positive", "negative"}

    # (2) Ion-mobility drift-time frame collapsing in .mzML.gz
    im_spectra = []
    sid = 1
    for frame in range(12):
        rt = float(frame * 2.0)
        amp = 4000.0 * np.exp(-0.5 * ((rt - 10.0) / 3.0) ** 2)
        for drift_i, drift_ms in enumerate([10.0, 20.0]):
            arrays = ""
            for key, vals in [("MS:1000514", [280.15]), ("MS:1000515", [max(20.0, amp * (0.4 + 0.2 * drift_i))])]:
                arrays += (
                    f'<binaryDataArray><cvParam accession="{key}" value=""/>'
                    f'<cvParam accession="MS:1000523" value=""/>'
                    f'<cvParam accession="MS:1000574" value=""/>'
                    f'<binary>{encode(vals, 64, compress=True)}</binary></binaryDataArray>'
                )
            im_spectra.append(
                f'<spectrum id="scan={sid}" defaultArrayLength="1">'
                f'<cvParam accession="MS:1000511" value="1"/>'
                f'<cvParam accession="MS:1000127" value=""/>'
                f'<cvParam accession="MS:1000130" value=""/>'
                f'<scanList><scan>'
                f'<cvParam accession="MS:1000016" value="{rt}" unitAccession="UO:0000010"/>'
                f'<cvParam accession="MS:1002476" value="{drift_ms}" unitAccession="UO:0000028"/>'
                f'</scan></scanList>'
                f'<binaryDataArrayList>{arrays}</binaryDataArrayList></spectrum>'
            )
            sid += 1
    src_im = write_mzml(tmp_path / "im.mzML.gz", im_spectra)
    rows_im, meta_im = _run_parity(src_im, tmp_path / "im", Config(auto_tune=False), monkeypatch=monkeypatch)
    assert len(rows_im) == 1
    assert meta_im["ion_mobility_ms1_frames"] == 12


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
def test_native_all_ion_filter_zero_regex_and_dia_policies(tmp_path, monkeypatch):
    def make_file(name, filter_str):
        spectra = []
        sid = 1
        for s in range(12):
            rt = float(s * 2.0)
            amp = 5000.0 * np.exp(-0.5 * ((rt - 10.0) / 3.0) ** 2)
            spectra.append(mzml_spectrum(sid, rt, [250.1], [max(50.0, amp)]))
            sid += 1
            if s == 3:
                sp = mzml_spectrum(
                    sid, rt + 0.1, [120.0], [800.0], level=2, precursor=precursor_mzml(250.1, width=1.0)
                ).replace(
                    "<scan>",
                    f'<scan><cvParam accession="MS:1000512" name="filter string" value="{filter_str}"/>',
                )
                spectra.append(sp)
                sid += 1
        return write_mzml(tmp_path / name, spectra)

    # All-ion filter -> DIA detected
    src_aif = make_file("aif.mzML", "FTMS + p NSI Full ms2 0.00@hcd30.00 [50.00-1000.00]")
    acq_aif = inspect_acquisition(src_aif)
    assert acq_aif.is_dia and "all_ion" in acq_aif.dia_families
    rows_aif, _ = _run_parity(
        src_aif, tmp_path / "aif_proc", Config(auto_tune=False, dia_policy="process"), monkeypatch=monkeypatch
    )
    assert len(rows_aif) == 1 and rows_aif[0]["best_ms2_scan_number"] is None
    _run_parity(
        src_aif, tmp_path / "aif_skip", Config(auto_tune=False, dia_policy="skip"), monkeypatch=monkeypatch
    )
    with pytest.raises(ValueError, match="DIA acquisition"):
        process_file(src_aif, tmp_path / "aif_err.parquet", config=Config(dia_policy="error"))

    # Normal DDA filter -> NOT DIA
    src_dda = make_file("dda_flt.mzML", "FTMS + p NSI Full ms2 311.08@hcd30.00 [50.00-1000.00]")
    assert not inspect_acquisition(src_dda).is_dia


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
def test_fused_read_and_inspect_error_precedence_and_thread_determinism(tmp_path, monkeypatch):
    # (1) Truncated gzip raises EOFError
    raw_src = write_mzml(
        tmp_path / "good.mzML.gz",
        [mzml_spectrum(i + 1, float(i * 2), [200.1], [1000.0]) for i in range(10)],
    )
    trunc = tmp_path / "trunc.mzML.gz"
    data = raw_src.read_bytes()
    trunc.write_bytes(data[: max(16, len(data) - 24)])
    with pytest.raises(EOFError):
        process_file(trunc, tmp_path / "trunc.parquet", config=Config(auto_tune=False))

    # (2) non_chromatographic (MS1 without RT) raises Non-chromatographic, NOT missing scan start time
    no_rt_sp = (
        '<spectrum id="scan=1" defaultArrayLength="1">'
        '<cvParam accession="MS:1000511" value="1"/>'
        '<cvParam accession="MS:1000127" value=""/>'
        '<cvParam accession="MS:1000130" value=""/>'
        '<binaryDataArrayList>'
        '<binaryDataArray><cvParam accession="MS:1000514" value=""/>'
        '<cvParam accession="MS:1000523" value=""/><cvParam accession="MS:1000576" value=""/>'
        f'<binary>{encode([200.1], 64, compress=False)}</binary></binaryDataArray>'
        '<binaryDataArray><cvParam accession="MS:1000515" value=""/>'
        '<cvParam accession="MS:1000523" value=""/><cvParam accession="MS:1000576" value=""/>'
        f'<binary>{encode([1000.0], 64, compress=False)}</binary></binaryDataArray>'
        '</binaryDataArrayList></spectrum>'
    )
    src_nort = write_mzml(tmp_path / "nort.mzML", [no_rt_sp])
    with pytest.raises(ValueError, match="Non-chromatographic"):
        process_file(src_nort, tmp_path / "nort.parquet", config=Config(auto_tune=False))

    # (3) DOCTYPE XML transparently falls back to lxml
    src_dtd = tmp_path / "with_dtd.mzML"
    body = "".join(mzml_spectrum(i + 1, float(i * 2), [250.1], [1000.0]) for i in range(10))
    src_dtd.write_text(
        '<?xml version="1.0"?><!DOCTYPE mzML><mzML xmlns="http://psi.hupo.org/ms/mzml">'
        f"<run><spectrumList>{body}</spectrumList></run></mzML>"
    )
    res_dtd = process_file(src_dtd, tmp_path / "dtd.parquet", config=Config(auto_tune=False))
    assert res_dtd.status == "ok" and res_dtd.features == 1

    # (4) Thread-count determinism: 1 thread vs 4 threads -> 0 diff
    src_det = write_mzml(
        tmp_path / "det.mzML",
        [
            mzml_spectrum(
                i + 1,
                float(i * 2),
                [200.1, 300.2, 400.3],
                [
                    1000.0 * np.exp(-0.5 * ((i - 10) / 3.0) ** 2) + 20.0,
                    2000.0 * np.exp(-0.5 * ((i - 15) / 3.0) ** 2) + 20.0,
                    3000.0 * np.exp(-0.5 * ((i - 20) / 3.0) ** 2) + 20.0,
                ],
            )
            for i in range(35)
        ],
    )
    monkeypatch.setenv("MASSCUBEX_DECODE_THREADS", "1")
    process_file(src_det, tmp_path / "t1.parquet", config=Config(auto_tune=False), overwrite=True)
    monkeypatch.setenv("MASSCUBEX_DECODE_THREADS", "4")
    process_file(src_det, tmp_path / "t4.parquet", config=Config(auto_tune=False), overwrite=True)
    assert pq.read_table(tmp_path / "t1.parquet").to_pylist() == pq.read_table(tmp_path / "t4.parquet").to_pylist()
