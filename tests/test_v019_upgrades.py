"""Comprehensive unit, regression & C++/Python parity tests for MassCubeX v0.19.0."""

import gzip
import json
from pathlib import Path
import types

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
    # Under Scheme 1, 1-scan spike at 200.5 is retained qualitatively with
    # ms1_quant_status="poor_ms1_peak"; real 4-scan bell at 220.5 is "gap_filled"!
    hits_200 = [r for r in rows if abs(r["mz"] - 200.5) < 0.02]
    assert len(hits_200) == 1 and hits_200[0]["feature_origin"] == "ms2_seeded"
    assert hits_200[0]["ms1_quant_status"] == "poor_ms1_peak"
    hits_220 = [r for r in rows if abs(r["mz"] - 220.5) < 0.02]
    assert len(hits_220) == 1 and hits_220[0]["feature_origin"] == "ms2_seeded"
    assert hits_220[0]["ms1_quant_status"] == "gap_filled"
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


def test_native_loader_rejects_namespace_package_stub():
    from masscubex.native_pipeline import _is_valid_native_ext

    # A PEP 420 namespace package or partial stub lacks compiled C-API entry points.
    assert not _is_valid_native_ext(None)
    assert not _is_valid_native_ext(types.ModuleType("masscubex._native"))
    assert not _is_valid_native_ext(types.SimpleNamespace(inspect_acquisition=lambda p: None))


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
def test_native_vs_python_audit_regressions(tmp_path, monkeypatch):
    # (1) group_ions=False + associate_ms2=True must keep MS1 traces for instantaneous MAP scoring
    spectra_ms2 = []
    sid = 1
    for s in range(30):
        rt = float(s * 2.0)
        ya = 10000.0 * np.exp(-0.5 * ((rt - 20.0) / 4.5) ** 2)
        yb = 3000.0 * np.exp(-0.5 * ((rt - 32.0) / 3.0) ** 2)
        mzs, ys = [150.0, 450.0], [10.0, 10.0]
        if ya > 50.0:
            mzs.append(300.100)
            ys.append(ya)
        if yb > 50.0:
            mzs.append(300.102)
            ys.append(yb)
        ord_ = np.argsort(mzs)
        spectra_ms2.append(mzml_spectrum(sid, rt, np.array(mzs)[ord_], np.array(ys)[ord_]))
        sid += 1
        if s == 15:
            spectra_ms2.append(
                mzml_spectrum(
                    sid, 30.0, [100.0], [500.0], level=2, precursor=precursor_mzml(300.101, width=1.0)
                )
            )
            sid += 1
    src_ms2 = write_mzml(tmp_path / "nogroup_ms2.mzML", spectra_ms2)
    cfg_ms2 = Config(
        auto_tune=False, group_ions=False, associate_ms2=True, mz_tolerance_da=0.001, ms2_mz_tolerance_da=0.05
    )
    rows_ms2, _ = _run_parity(src_ms2, tmp_path / "nogroup", cfg_ms2, monkeypatch=monkeypatch)
    hit_b = [r for r in rows_ms2 if abs(r["mz"] - 300.102) < 0.0005]
    assert len(hit_b) == 1 and hit_b[0]["best_ms2_scan_number"] == 17

    # (2) Mixed >256 unlabelled-profile scans followed by explicit-profile scans in MS1-only mzML
    g0, v0 = _make_profile_peak(200.1, 5000.0)
    mzs0, ys0 = [], []
    for c in [200.1, 250.1, 300.1, 350.1, 400.1]:
        g, v = _make_profile_peak(c, 5000.0)
        mzs0.append(g)
        ys0.append(v)
    m0, y0 = np.concatenate(mzs0), np.concatenate(ys0)
    spectra_mix = []
    for s in range(260):
        rt = float(s * 2.0)
        sp = mzml_spectrum(s + 1, rt, m0 if s < 5 else g0, y0 if s < 5 else v0 * 0.1, mode="profile")
        spectra_mix.append(sp.replace('accession="MS:1000128"', 'accession="MS:9999999"'))
    for s in range(260, 275):
        rt = float(s * 2.0)
        amp = 9000.0 * np.exp(-0.5 * ((rt - 534.0) / 4.0) ** 2)
        g, v = _make_profile_peak(520.2, max(100.0, amp))
        spectra_mix.append(mzml_spectrum(s + 1, rt, g, v, mode="profile"))
    fc = (
        '<fileDescription><fileContent>'
        '<cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>'
        '</fileContent></fileDescription>'
    )
    src_mix = tmp_path / "mixed_prof_260.mzML"
    src_mix.write_text(
        '<mzML xmlns="http://psi.hupo.org/ms/mzml">'
        + fc
        + "<run><spectrumList>"
        + "".join(spectra_mix)
        + "</spectrumList></run></mzML>"
    )
    rows_mix, _ = _run_parity(
        src_mix, tmp_path / "mix", Config(auto_tune=False, associate_ms2=False), monkeypatch=monkeypatch
    )
    assert any(abs(r["mz"] - 520.2) < 0.05 for r in rows_mix)

    # (3) mzXML empty <peaks/> without precision attribute when peaksCount="0"
    src_empty_pk = tmp_path / "empty_peaks.mzXML"
    src_empty_pk.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">'
        '<msRun scanCount="6">'
        + "".join(
            mzxml_scan(i + 1, float(i * 2), [200.1], [1000.0], level=1, polarity="+", precision=32)
            for i in range(5)
        )
        + '<scan num="6" msLevel="1" peaksCount="0" polarity="+" centroided="1" retentionTime="PT10S"><peaks/></scan>'
        + "</msRun></mzXML>"
    )
    rows_ep, _ = _run_parity(src_empty_pk, tmp_path / "ep", Config(auto_tune=False), monkeypatch=monkeypatch)
    assert len(rows_ep) == 1

    # (4) mzXML invalid <dataProcessing centroided="bogus"/> rejected by both engines
    src_bad_dp = tmp_path / "bad_dp.mzXML"
    src_bad_dp.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">'
        '<msRun scanCount="1"><dataProcessing centroided="bogus"/>'
        '<scan num="1" msLevel="1" peaksCount="1" polarity="+" retentionTime="PT1S">'
        f'<peaks precision="64" byteOrder="network" pairOrder="m/z-int">{encode([200.1, 1000.0], 64, compress=False, endian=">")}</peaks>'
        "</scan></msRun></mzXML>"
    )
    with pytest.raises(ValueError, match="Invalid centroided value"):
        process_file(src_bad_dp, tmp_path / "bad_dp_nat.parquet", config=Config(auto_tune=False))

    # (5) Large peak_area >= 5e13 (x * 1e4 > 2^53) half-even rounding parity
    src_huge = write_mzml(
        tmp_path / "huge_area.mzML",
        [
            mzml_spectrum(i + 1, float(i * 2), [250.1], [5e12 * np.exp(-0.5 * ((i - 10) / 3.0) ** 2) + 1e11])
            for i in range(20)
        ],
    )
    _run_parity(
        src_huge,
        tmp_path / "huge",
        Config(auto_tune=False, include_peak_area=True, associate_ms2=False, group_ions=False),
        monkeypatch=monkeypatch,
    )

    # (6) 4-byte UTF-8 XML entity (&#x1F600;) in native_id + trailing non-gzip garbage BadGzipFile
    sp_u = [mzml_spectrum(i + 1, float(i * 2), [200.1], [1000.0]) for i in range(6)]
    sp_u.append(
        mzml_spectrum(
            7, 4.1, [100.0], [500.0], level=2, precursor=precursor_mzml(200.1, width=1.0)
        ).replace('id="scan=7"', 'id="ms2 &#x1F600;"')
    )
    src_u = write_mzml(tmp_path / "utf8_ent.mzML", sp_u)
    _, meta_u = _run_parity(src_u, tmp_path / "utf8", Config(auto_tune=False), monkeypatch=monkeypatch)
    assert meta_u["best_ms2_identifier_fallbacks"][0]["native_id"] == "ms2 \U0001f600"

    src_gz = write_mzml(
        tmp_path / "good_gz.mzML.gz",
        [mzml_spectrum(i + 1, float(i * 2), [200.1], [1000.0]) for i in range(6)],
    )
    src_garb = tmp_path / "trailing_garbage.mzML.gz"
    src_garb.write_bytes(src_gz.read_bytes() + b"NOT_GZIP_GARBAGE")
    with pytest.raises(gzip.BadGzipFile):
        process_file(src_garb, tmp_path / "garb.parquet", config=Config(auto_tune=False))

    # (7) Constant nominal m/z multi-peak traces + long 300-scan area pairwise summation parity
    sp_nom = []
    for s in range(300):
        rt = float(s * 0.5)
        y1 = 1e6 * np.exp(-0.5 * ((rt - 40.0) / 8.0) ** 2)
        y2 = 2e6 * np.exp(-0.5 * ((rt - 100.0) / 8.0) ** 2)
        sp_nom.append(mzml_spectrum(s + 1, rt, [129.0], [max(50.0, y1 + y2)]))
    src_nom = write_mzml(tmp_path / "nominal.mzML", sp_nom)
    _run_parity(
        src_nom,
        tmp_path / "nom",
        Config(auto_tune=False, include_peak_area=True, associate_ms2=False, group_ions=False),
        monkeypatch=monkeypatch,
    )


# ---------------------------------------------------------------------------
# 6. Bounded-RSS Streaming Stores, Sliding-Unmap XML & In-Place Index Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
@pytest.mark.parametrize("budget_mb", [0.0, 0.001])
@pytest.mark.parametrize("group_isf", [True, False])
def test_native_spilled_stores_dda_centroid_and_profile_parity(
    tmp_path, monkeypatch, budget_mb, group_isf
):
    monkeypatch.setenv("MASSCUBEX_DECODE_THREADS", "4")
    rng = np.random.default_rng(1906)

    # (a) DDA centroid with MS2 (both with and without precursor_intensity metadata), ISF, and seeding
    spectra_c = []
    sid = 1
    for s in range(40):
        rt = float(s * 2.0)
        bg_mz = np.linspace(110.0, 490.0, 32)
        bg_y = rng.uniform(40.0, 80.0, 32)
        mzs = list(bg_mz)
        ys = list(bg_y)
        env = np.exp(-0.5 * ((rt - 36.0) / 4.5) ** 2)
        if env > 0.05:
            mzs.extend([300.1000, 301.1034, 322.0819, 175.0500])
            ys.extend([12000.0 * env, 2500.0 * env, 3500.0 * env, 1800.0 * env])
        if 24 <= s <= 27:
            mzs.append(420.2500)
            ys.append({24: 180.0, 25: 500.0, 26: 460.0, 27: 170.0}[s])
        ord_ = np.argsort(mzs)
        spectra_c.append(mzml_spectrum(sid, rt, np.array(mzs)[ord_], np.array(ys)[ord_]))
        sid += 1
        if s in (17, 18, 19):
            # Omit precursor_intensity metadata so collect_ms2_metadata reads spilled preceding MS1!
            prec = precursor_mzml(300.1000, width=1.0).replace(
                '<cvParam accession="MS:1000042" value="1000"/>', ""
            )
            spectra_c.append(
                mzml_spectrum(
                    sid, rt + 0.1, [175.0500, 240.0000], [2500.0, 900.0], level=2, precursor=prec
                )
            )
            sid += 1
        if s == 25:
            spectra_c.append(
                mzml_spectrum(
                    sid,
                    rt + 0.1,
                    [120.0, 210.0],
                    [700.0, 500.0],
                    level=2,
                    precursor=precursor_mzml(420.2500, width=1.0),
                )
            )
            sid += 1

    src_c = write_mzml(tmp_path / f"spilled_cent_{budget_mb}_{group_isf}.mzML", spectra_c)
    cfg_c = Config(
        auto_tune=False,
        scan_cache_mb=budget_mb,
        group_isf=group_isf,
        include_ion_relations=True,
        include_peak_area=True,
    )
    rows_c, meta_c = _run_parity(
        src_c, tmp_path / f"c_{budget_mb}_{group_isf}", cfg_c, monkeypatch=monkeypatch
    )
    assert len(rows_c) >= 4
    assert meta_c["scan_cache"]["spilled_mmap"] is True

    # (b) DDA profile with forced spill across MS1Store, ProfileCentroidCache, and MS2PeakStore
    if group_isf:
        spectra_p = []
        sid = 1
        for s in range(30):
            rt = float(s * 2.0)
            amp1 = 9000.0 * np.exp(-0.5 * ((rt - 26.0) / 4.0) ** 2)
            amp2 = 4000.0 * np.exp(-0.5 * ((rt - 26.0) / 4.0) ** 2)
            m1, y1 = _make_profile_peak(250.1000, max(50.0, amp1))
            m2, y2 = _make_profile_peak(251.1034, max(50.0, amp2))
            m3, y3 = _make_profile_peak(150.0500, max(50.0, 0.2 * amp1))
            mz = np.concatenate([m1, m2, m3])
            y = np.concatenate([y1, y2, y3])
            ord_ = np.argsort(mz)
            spectra_p.append(
                mzml_spectrum(sid, rt, mz[ord_], y[ord_], mode="profile")
            )
            sid += 1
            if s == 13:
                spectra_p.append(
                    mzml_spectrum(
                        sid,
                        rt + 0.1,
                        [150.0500, 190.0000],
                        [1800.0, 900.0],
                        level=2,
                        mode="centroid",
                        precursor=precursor_mzml(250.1000, width=1.0),
                    )
                )
                sid += 1
            if s == 20:
                spectra_p.append(
                    mzml_spectrum(
                        sid,
                        rt + 0.1,
                        [110.0, 140.0],
                        [600.0, 400.0],
                        level=2,
                        mode="centroid",
                        precursor=precursor_mzml(380.2000, width=1.0),
                    )
                )
                sid += 1

        src_p = write_mzml(tmp_path / f"spilled_prof_{budget_mb}.mzML", spectra_p)
        # Test both inline profile cache spill (min_intensity=0) and ensure_profile_cache spill (min_intensity=5)
        for min_int in (0.0, 5.0):
            cfg_p = Config(
                auto_tune=False,
                scan_cache_mb=budget_mb,
                min_intensity=min_int,
                include_ion_relations=True,
            )
            rows_p, meta_p = _run_parity(
                src_p, tmp_path / f"p_{budget_mb}_{min_int}", cfg_p, monkeypatch=monkeypatch
            )
            assert len(rows_p) >= 2
            assert meta_p["scan_cache"]["spilled_mmap"] is True


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
def test_native_american_flag_sort_postfilter_and_sliding_mmap_unmap(tmp_path, monkeypatch):
    """Exercise >8 MiB XmlStream sliding munmap AND >4096-pt in-place American Flag Sort."""
    monkeypatch.setenv("MASSCUBEX_DECODE_THREADS", "4")
    rng = np.random.default_rng(1907)
    spectra = []
    n_scans = 60  # span = 118s (>= 60s, >= 40 scans -> runs 2D EIC bleed filter!)
    # ~420 uncompressed float64 points/scan (~12 KB XML/scan -> pad XML comments to exceed 9 MiB)
    pad_comment = "<!-- " + ("X" * 160000) + " -->"
    for s in range(n_scans):
        rt = float(s * 2.0)
        bg_mz = np.linspace(110.0, 890.0, 180)
        bg_y = rng.uniform(50.0, 90.0, 180)
        mzs = list(bg_mz)
        ys = list(bg_y)
        # 100 persistent elevated ions (ensures > 6,000 retained centroids -> triggers 1024-bucket sort)
        for k in range(100):
            mzs.append(150.0 + k * 5.0)
            ys.append(500.0 + 30.0 * np.sin(s * 0.2 + k))
        # Real peak + M+1 isotope
        env = np.exp(-0.5 * ((rt - 60.0) / 5.0) ** 2)
        if env > 0.05:
            mzs.extend([312.1500, 313.1534])
            ys.extend([25000.0 * env, 5000.0 * env])
        ord_ = np.argsort(mzs)
        sp = mzml_spectrum(s + 1, rt, np.array(mzs)[ord_], np.array(ys)[ord_], compress=False)
        spectra.append(pad_comment + sp)

    src = write_mzml(tmp_path / "sliding_unmap_big.mzML", spectra)
    assert src.stat().st_size > 9 * 1024 * 1024  # strictly exceeds 8 MiB sliding unmap chunk!

    # Verify standalone inspect_acquisition also crosses sliding unmap cleanly
    acq = inspect_acquisition(src)
    assert acq.ms_levels == {"1": n_scans}

    cfg = Config(auto_tune=False, associate_ms2=False, scan_cache_mb=0.05)
    rows, meta = _run_parity(src, tmp_path / "big_sort", cfg, monkeypatch=monkeypatch)
    assert meta["retained_centroids"] > 4096
    assert meta["scan_cache"]["spilled_mmap"] is True
    # Real peak + isotope must survive; persistent bleed must be suppressed
    assert any(abs(r["mz"] - 312.15) < 0.01 for r in rows)
    assert any(abs(r["mz"] - 313.1534) < 0.01 for r in rows)
    assert len(rows) < 20


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
def test_native_inline_profile_postfilter_pilot_and_spill_telemetry(tmp_path, monkeypatch):
    """Verify inline MS1-only profile postfilter + pilot prep parity across estimators & spill budgets."""
    monkeypatch.setenv("MASSCUBEX_DECODE_THREADS", "4")
    rng = np.random.default_rng(1908)
    # 30 MS1-only profile scans with 24 well-separated Gaussian chromatographic peaks so auto_tune calibrates!
    peak_specs = [
        (150.0 + k * 22.5, 16.0 + (k % 5) * 6.0, 4000.0 + k * 250.0)
        for k in range(24)
    ]
    spectra = []
    for s in range(30):
        rt = float(s * 2.0)
        m_parts, y_parts = [], []
        for pmz, prt, ph in peak_specs:
            amp = ph * np.exp(-0.5 * ((rt - prt) / 3.5) ** 2)
            # Small deterministic m/z jitter so pilot mass repeatability is realistic
            g, v = _make_profile_peak(pmz + rng.normal(0.0, 0.00015), max(15.0, amp))
            m_parts.append(g)
            y_parts.append(v)
        mz = np.concatenate(m_parts)
        y = np.concatenate(y_parts)
        ord_ = np.argsort(mz)
        spectra.append(mzml_spectrum(s + 1, rt, mz[ord_], y[ord_], mode="profile"))

    fc_ms1_only = (
        '<fileDescription><fileContent>'
        '<cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>'
        '<cvParam cvRef="MS" accession="MS:1000128" name="profile spectrum" value=""/>'
        '</fileContent></fileDescription>'
    )
    src = tmp_path / "ms1_only_prof_tuned.mzML"
    src.write_text(
        '<mzML xmlns="http://psi.hupo.org/ms/mzml">'
        + fc_ms1_only
        + "<run><spectrumList>"
        + "".join(spectra)
        + "</spectrumList></run></mzML>"
    )

    for est in ("robust", "low_tail", "clipped"):
        cfg = Config(auto_tune=True, noise_estimator=est, scan_cache_mb=64.0)
        rows, meta = _run_parity(src, tmp_path / f"est_{est}", cfg, monkeypatch=monkeypatch)
        assert len(rows) >= 20
        assert meta["parameter_tuning"]["polarities"]["positive"]["status"] == "tuned"
        assert meta["scan_cache"]["spilled_mmap"] is False

    # Forced spill on preproc_cache + pilot_cache must accurately report spilled_mmap=True and match Python
    cfg_spill = Config(auto_tune=True, scan_cache_mb=0.0)
    rows_s, meta_s = _run_parity(src, tmp_path / "spill0", cfg_spill, monkeypatch=monkeypatch)
    assert len(rows_s) >= 20
    assert meta_s["scan_cache"]["spilled_mmap"] is True


@pytest.mark.skipif(not native_available(), reason="Native C++17 extension not built")
def test_native_calib_precursor_matching_and_unwritable_tmpdir(tmp_path, monkeypatch):
    """Verify C++ O(N log P) match_calib_precursors parity (incl. precursor_ref polarity) and spill error handling."""
    monkeypatch.setenv("MASSCUBEX_DECODE_THREADS", "4")
    rng = np.random.default_rng(1909)
    peak_specs = [
        (160.0 + k * 21.0, 14.0 + (k % 5) * 6.0, 6000.0 + k * 200.0)
        for k in range(25)
    ]
    spectra = []
    sid = 1
    for s in range(32):
        rt = float(s * 2.0)
        mzs, ys = [], []
        for pmz, prt, ph in peak_specs:
            amp = ph * np.exp(-0.5 * ((rt - prt) / 3.5) ** 2)
            if amp > 20.0:
                mzs.append(pmz + rng.normal(0.0, 0.00012))
                ys.append(amp)
        if not mzs:
            mzs, ys = [120.0], [50.0]
        ord_ = np.argsort(mzs)
        ms1_id = sid
        spectra.append(mzml_spectrum(ms1_id, rt, np.array(mzs)[ord_], np.array(ys)[ord_]))
        sid += 1
        for k, (pmz, prt, _) in enumerate(peak_specs):
            if abs(rt - prt) <= 2.5:
                prec = precursor_mzml(pmz + 0.0004, width=1.0).replace(
                    "<precursor>", f'<precursor spectrumRef="scan={ms1_id}">'
                )
                sp2 = mzml_spectrum(
                    sid, rt + 0.1, [80.0, 110.0], [1000.0, 600.0], level=2, precursor=prec
                )
                # Strip MS2 polarity on every third scan so precursor_ref polarity inference is exercised
                if k % 3 == 0:
                    sp2 = sp2.replace('<cvParam accession="MS:1000130" value=""/>', "")
                spectra.append(sp2)
                sid += 1

    src = write_mzml(tmp_path / "calib_ms2.mzML", spectra)
    cfg = Config(auto_tune=True, group_ions=True, associate_ms2=True)
    rows, meta = _run_parity(src, tmp_path / "calib", cfg, monkeypatch=monkeypatch)
    assert len(rows) >= 22
    pol_info = meta["parameter_tuning"]["polarities"]["positive"]
    assert pol_info["status"] == "tuned"
    assert pol_info["ms2_status"] == "tuned"

    # Unwritable MASSCUBEX_TMPDIR during forced spill must raise cleanly and leave no lock/partial files
    monkeypatch.setenv("MASSCUBEX_TMPDIR", str(tmp_path / "no_such_spill_dir_xyz"))
    bad_out = tmp_path / "bad_spill.parquet"
    with pytest.raises(ValueError, match="temporary backing file"):
        process_file(src, bad_out, config=Config(auto_tune=False, scan_cache_mb=0.0))
    assert not bad_out.exists()
    assert not Path(str(bad_out) + ".lock").exists()
    assert not list(tmp_path.glob("*.partial"))


# ---------------------------------------------------------------------------
# 8. Scheme 1 (Qualitative MS2 Retention) & Stage 1 Audit Regression Tests
# ---------------------------------------------------------------------------


def test_scan_is_dense_distinguishes_wide_dynamic_orbitrap_from_qtof_carpet():
    from masscubex.noise_regions import _scan_is_dense

    rng = np.random.default_rng(2026)
    # 1. Rich Orbitrap FTMS scan: ~450 pts/100 Da with wide dynamic range (log-spread ~ 1.25) -> NOT dense carpet!
    mz_orb = np.sort(rng.uniform(100.0, 500.0, 1800))
    y_orb = 10.0 ** rng.uniform(3.0, 7.0, 1800)
    assert _scan_is_dense(mz_orb, y_orb, 100.0) is False

    # 2. Genuine Bruker Q-TOF shot-noise carpet: ~450 pts/100 Da with narrow log-spread (~0.30) -> dense carpet!
    y_qtof = rng.lognormal(3.5, 0.30, 1800)
    assert _scan_is_dense(mz_orb, y_qtof, 100.0) is True

    # 3. Extreme density (>= 1500 pts/100 Da) triggers unconditionally even with wide spread
    mz_ext = np.sort(rng.uniform(100.0, 300.0, 3200))
    y_ext = 10.0 ** rng.uniform(2.0, 7.0, 3200)
    assert _scan_is_dense(mz_ext, y_ext, 100.0) is True


def test_persistent_eic_bleed_folds_multiple_ms2_triggers_into_one_feature_parity(tmp_path, monkeypatch):
    # Persistent TFA-like solvent bleed at m/z 112.9856 spanning 200s with intermittent
    # scan dips splitting it into multiple segments (each sitting atop persistent background)
    # and 8 MS2 triggers across the run must fold into EXACTLY ONE ms2_seeded feature with
    # ms1_quant_status="persistent_bleed", peak_height=None, peak_area=None, 8 MS2 scans,
    # and rt_apex_seconds anchored to the selected best MS2 scan (strongest fragment signal).
    spectra = []
    sid = 1
    ms2_rts = [20.2, 46.2, 70.2, 96.2, 120.2, 146.2, 170.2, 186.2]
    best_target_rt = 120.2
    for s in range(100):
        rt = float(s * 2.0)
        # Drop out briefly every 15 scans so ROI builder produces multiple segments sitting on
        # persistent ~40k same-m/z background, triggering eic_bleed_flags across the whole run.
        mzs = [90.0]
        ys = [100.0]
        if s % 15 != 0:
            mzs.append(112.9856)
            ys.append(float(40000.0 + 3000.0 * np.sin(s * 0.4)))
        # Add a real narrow metabolite peak at m/z 250.1000 around RT 60s
        amp = 25000.0 * np.exp(-0.5 * ((rt - 60.0) / 3.0) ** 2)
        if amp > 500.0:
            mzs.append(250.1000)
            ys.append(float(amp))
        spectra.append(mzml_spectrum(sid, rt, mzs, ys, polarity="negative"))
        sid += 1
        for mrt in ms2_rts:
            if abs((rt + 0.2) - mrt) < 0.05:
                # Give rt=120.2 the strongest clean fragment signal so it is selected as best MS2
                f_int = [50000.0, 30000.0] if abs(mrt - best_target_rt) < 0.05 else [500.0, 300.0]
                spectra.append(
                    mzml_spectrum(
                        sid,
                        mrt,
                        [68.995, 95.012],
                        f_int,
                        level=2,
                        polarity="negative",
                        precursor=precursor_mzml(112.9856, width=1.0),
                    )
                )
                sid += 1

    src = write_mzml(tmp_path / "tfa_bleed.mzML", spectra)
    cfg = Config(auto_tune=False, noise_mode="adaptive", noise_estimator="robust", min_intensity=500.0)
    if native_available():
        rows, meta = _run_parity(src, tmp_path / "tfa_bleed", cfg, monkeypatch=monkeypatch)
    else:
        out = tmp_path / "tfa_bleed.parquet"
        process_file(src, out, config=cfg, overwrite=True)
        rows = pq.read_table(out).to_pylist()
        meta = json.loads(Path(str(out) + ".json").read_text())

    bleed_rows = [r for r in rows if abs(r["mz"] - 112.9856) < 0.01]
    assert len(bleed_rows) == 1
    br = bleed_rows[0]
    assert br["feature_origin"] == "ms2_seeded"
    assert br["ms1_quant_status"] == "persistent_bleed"
    assert br["gapfill_status"] == "persistent_bleed"
    assert br["peak_height"] is None and br["peak_area"] is None
    assert len(br["ms2_scan_numbers"] or []) == 8
    assert br["rt_apex_seconds"] == pytest.approx(best_target_rt, abs=1e-4)
    assert br["rt_start_seconds"] == pytest.approx(min(ms2_rts), abs=1e-4)
    assert br["rt_end_seconds"] == pytest.approx(max(ms2_rts), abs=1e-4)
    assert meta["ms2_assigned"] == 8 and meta["ms2_unassigned"] == 0


def test_negative_signed_precursor_charge_pif_and_stage2_grouping_fallback_parity(tmp_path, monkeypatch):
    # 1. Negative-mode MS2 with signed precursor charge (-2) must compute valid PIF with C++==Python parity
    # 2. Stage 2 adduct grouping must skip a closer-RT uncorrelated feature and match the slightly
    #    farther-RT truly correlated [M+Cl]- partner!
    spectra = []
    sid = 1
    m0 = 300.1000
    m_cl = m0 + 35.976678  # [M+Cl]- delta from [M-H]- (in default single-file ADDUCTS_NEGATIVE)
    for s in range(40):
        rt = float(s * 1.0)
        # Main ion [M-H]- peaks at RT=20.0; its [M+Cl]- partner has identical shape at RT=20.4;
        # an uncorrelated decoy sits closer in RT at 20.1 with an anti-correlated/broad shape.
        y_main = 10000.0 * np.exp(-0.5 * ((rt - 20.0) / 2.0) ** 2)
        y_partner = 3000.0 * np.exp(-0.5 * ((rt - 20.4) / 2.0) ** 2)
        y_decoy = 2000.0 * (
            np.exp(-0.5 * ((rt - 14.0) / 1.5) ** 2)
            + np.exp(-0.5 * ((rt - 20.1) / 4.5) ** 2)
            + np.exp(-0.5 * ((rt - 26.0) / 1.5) ** 2)
        )
        mzs, ys = [], []
        if y_main > 50.0:
            mzs.append(m0)
            ys.append(float(y_main))
        if y_partner > 50.0:
            mzs.append(m_cl)
            ys.append(float(y_partner))
        if y_decoy > 50.0:
            # Sits closer in RT (20.1 vs 20.4) and within group_mz_tolerance_da=0.005 of m_cl,
            # while separated beyond mz_tolerance_da=0.001 so it stays a distinct ROI;
            # uncorrelated shape ensures Stage 2 grouping skips it and pairs m_cl!
            mzs.append(m_cl + 0.003)
            ys.append(float(y_decoy))
        if not mzs:
            mzs, ys = [120.0], [100.0]
        ord_ = np.argsort(mzs)
        spectra.append(
            mzml_spectrum(sid, rt, np.array(mzs)[ord_], np.array(ys)[ord_], polarity="negative")
        )
        sid += 1
        if s == 20:
            # MS2 with signed negative charge state (-2) in cvParam
            prec_neg2 = (
                "<precursorList count='1'><precursor><isolationWindow>"
                f"<cvParam accession='MS:1000827' value='{m0}'/>"
                "<cvParam accession='MS:1000828' value='0.5'/>"
                "<cvParam accession='MS:1000829' value='0.5'/>"
                "</isolationWindow><selectedIonList count='1'><selectedIon>"
                f"<cvParam accession='MS:1000744' value='{m0}'/>"
                "<cvParam accession='MS:1000041' value='-2'/>"
                "</selectedIon></selectedIonList></precursor></precursorList>"
            )
            spectra.append(
                mzml_spectrum(
                    sid,
                    rt + 0.1,
                    [100.0, 180.0],
                    [2000.0, 4000.0],
                    level=2,
                    polarity="negative",
                    precursor=prec_neg2,
                )
            )
            sid += 1

    src = write_mzml(tmp_path / "neg_pif.mzML", spectra)
    cfg = Config(
        auto_tune=False,
        noise_mode="none",
        min_intensity=200.0,
        mz_tolerance_da=0.001,
        mz_tolerance_ppm=0.0,
        group_mz_tolerance_da=0.005,
        group_eic_mz_tolerance_da=0.001,
        group_ions=True,
    )
    if native_available():
        rows, _ = _run_parity(src, tmp_path / "neg_pif", cfg, monkeypatch=monkeypatch)
    else:
        out = tmp_path / "neg_pif.parquet"
        process_file(src, out, config=cfg, overwrite=True)
        rows = pq.read_table(out).to_pylist()
    r0 = [r for r in rows if abs(r["mz"] - m0) < 0.001][0]
    r_partner = [r for r in rows if abs(r["mz"] - m_cl) < 0.0008][0]
    assert r0["best_ms2_precursor_purity"] is not None
    assert 0.9 <= r0["best_ms2_precursor_purity"] <= 1.0
    assert r_partner["group_id"] is not None
    assert r_partner["group_id"] == r0["group_id"]


def test_mass_region_lookup_radius_inclusive_upper_bound():
    from masscubex.config import Config, MassRegion
    from masscubex.mass_tolerance import mass_radius

    cfg = Config(
        mz_tolerance_da=0.05,
        mz_tolerance_ppm=50.0,
        mass_regions=(
            MassRegion(0.0, 500.0, 0.002, 5.0, 0.004, 10.0, 0.004, 10.0),
            MassRegion(500.0, 1000.0, 0.008, 12.0, 0.010, 15.0, 0.010, 15.0),
        ),
    )
    # Exactly at 1000.0 (upper bound of last finite MassRegion) must match region 1, NOT fall through!
    assert mass_radius(1000.0, cfg, "ms1") == pytest.approx(0.012, abs=1e-12)
    assert mass_radius(1000.0, cfg, "ms2") == pytest.approx(0.015, abs=1e-12)


def test_non_utf8_latin1_xml_metadata_does_not_crash_native(tmp_path):
    from masscubex.acquisition import inspect_acquisition

    # ISO-8859-1 mzML with non-UTF-8 bytes (0xb5 = 'µ', 0xae = '®') in instrument model & native_id
    spectra = [
        mzml_spectrum(i + 1, float(i * 1.0), [250.1], [float(1000.0 * np.exp(-0.5 * ((i - 5.0) / 1.5) ** 2))])
        for i in range(12)
    ]
    xml_str = (
        '<?xml version="1.0" encoding="ISO-8859-1"?>'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml">'
        "<instrumentConfigurationList><instrumentConfiguration id='IC1'>"
        '<cvParam cvRef="MS" accession="MS:1000031" name="Vendor\xb5Model\xae" value=""/>'
        "</instrumentConfiguration></instrumentConfigurationList>"
        "<run><spectrumList>" + "".join(spectra) + "</spectrumList></run></mzML>"
    )
    src = tmp_path / "latin1.mzML"
    src.write_bytes(xml_str.encode("latin-1"))
    acq = inspect_acquisition(src)
    assert acq.spectra_inspected >= 1
    out = tmp_path / "latin1.parquet"
    res = process_file(src, out, config=Config(auto_tune=False, noise_mode="none", min_intensity=50.0))
    assert res.features >= 1


def test_ambiguous_polarity_ms2_no_cross_polarity_bleed_or_pif_leak_parity(tmp_path, monkeypatch):
    # Polarity-switching run with positive-only persistent bleed at m/z 112.9856 and clean negative MS1.
    # An unknown-polarity MS2 at m/z 112.9856 MUST stay ambiguous_polarity (not fold into positive
    # persistent_bleed and not leak a fabricated cross-polarity precursor_purity)!
    spectra = []
    sid = 1
    for s in range(100):
        rt = float(s * 2.0)
        mzs_p = [90.0]
        ys_p = [100.0]
        if s % 15 != 0:
            mzs_p.append(112.9856)
            ys_p.append(float(40000.0 + 3000.0 * np.sin(s * 0.4)))
        spectra.append(mzml_spectrum(sid, rt, mzs_p, ys_p, polarity="positive"))
        sid += 1
        spectra.append(mzml_spectrum(sid, rt + 0.5, [200.1], [500.0], polarity="negative"))
        sid += 1
        if s == 30:
            # No polarity cvParam -> polarity="unknown"
            sp2 = mzml_spectrum(
                sid,
                rt + 0.2,
                [68.995, 95.012],
                [5000.0, 3000.0],
                level=2,
                polarity=None,
                precursor=precursor_mzml(112.9856, width=1.0),
            )
            spectra.append(sp2)
            sid += 1
    src = write_mzml(tmp_path / "ambig_bleed.mzML", spectra)
    cfg = Config(auto_tune=False, noise_mode="adaptive", noise_estimator="robust", min_intensity=500.0)
    if native_available():
        rows, _ = _run_parity(src, tmp_path / "ambig_bleed", cfg, monkeypatch=monkeypatch)
    else:
        out = tmp_path / "ambig_bleed.parquet"
        process_file(src, out, config=cfg, overwrite=True)
        rows = pq.read_table(out).to_pylist()
    unk_rows = [r for r in rows if abs(r["mz"] - 112.9856) < 0.01 and r["feature_origin"] == "ms2_seeded"]
    assert len(unk_rows) == 1
    assert unk_rows[0]["ms1_quant_status"] == "ambiguous_polarity"
    assert unk_rows[0]["best_ms2_precursor_purity"] is None


def test_corrupt_huge_default_array_length_rejected_without_oom(tmp_path):
    import base64
    import zlib

    # Tiny valid zlib payload claiming defaultArrayLength=1_000_000_000 must NOT allocate 8 GB!
    tiny_z = base64.b64encode(zlib.compress(np.array([100.0], dtype="<f8").tobytes())).decode("ascii")
    xml = (
        '<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList>'
        '<spectrum index="0" id="scan=1" defaultArrayLength="1000000000">'
        '<cvParam accession="MS:1000511" value="1"/>'
        '<cvParam accession="MS:1000127" value=""/>'
        '<cvParam accession="MS:1000130" value=""/>'
        '<scanList count="1"><scan><cvParam accession="MS:1000016" value="1.0" unitAccession="UO:0000010"/></scan></scanList>'
        '<binaryDataArrayList count="2">'
        '<binaryDataArray><cvParam accession="MS:1000514" value=""/><cvParam accession="MS:1000523" value=""/>'
        f'<cvParam accession="MS:1000574" value=""/><binary>{tiny_z}</binary></binaryDataArray>'
        '<binaryDataArray><cvParam accession="MS:1000515" value=""/><cvParam accession="MS:1000523" value=""/>'
        f'<cvParam accession="MS:1000574" value=""/><binary>{tiny_z}</binary></binaryDataArray>'
        "</binaryDataArrayList></spectrum></spectrumList></run></mzML>"
    )
    src = tmp_path / "huge_len.mzML"
    src.write_text(xml, encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError)):
        process_file(src, tmp_path / "huge_len.parquet", config=Config(auto_tune=False))


def test_zero_mz_zero_intensity_empty_scan_placeholder_parity(tmp_path, monkeypatch):
    # Real Agilent Q-TOF / ProteoWizard mzML exports encode empty MS2 scans as a single
    # (mz=0.0, intensity=0.0) sentinel pair. Must normalize cleanly to empty spectra in both
    # C++17 and pure-Python, while still rejecting (0.0, >0) and (<0, 0.0).
    spectra = []
    sid = 1
    for i in range(12):
        rt = float(i * 1.0)
        amp = float(5000.0 * np.exp(-0.5 * ((i - 5.0) / 1.5) ** 2))
        spectra.append(mzml_spectrum(sid, rt, [250.1], [amp], polarity="positive"))
        sid += 1
        if i == 5:
            # Dummy empty MS2 scans with (mz=0.0, intensity=0.0) (matched + unmatched)
            spectra.append(
                mzml_spectrum(
                    sid,
                    rt + 0.1,
                    [0.0],
                    [0.0],
                    level=2,
                    polarity="positive",
                    precursor=precursor_mzml(250.1, width=1.0),
                )
            )
            sid += 1
            spectra.append(
                mzml_spectrum(
                    sid,
                    rt + 0.2,
                    [0.0],
                    [0.0],
                    level=2,
                    polarity="positive",
                    precursor=precursor_mzml(333.3, width=1.0),
                )
            )
            sid += 1
    src = write_mzml(tmp_path / "agilent_zero_placeholder.mzML", spectra)
    cfg = Config(auto_tune=False, noise_mode="none", min_intensity=50.0)
    if native_available():
        rows, meta = _run_parity(src, tmp_path / "zero_ph", cfg, monkeypatch=monkeypatch)
    else:
        out = tmp_path / "zero_ph.parquet"
        process_file(src, out, config=cfg, overwrite=True)
        rows = pq.read_table(out).to_pylist()
        meta = json.loads(Path(str(out) + ".json").read_text())
    assert len(rows) == 1
    assert rows[0]["best_ms2_peak_count"] == 0
    assert meta["ms2_unassigned_reasons"].get("empty_ms2_spectrum", 0) == 1

    # Corrupt (mz=0.0, intensity=10.0) and (mz=-1.0, intensity=0.0) must STILL be rejected!
    for bad_mz, bad_y, name in (([0.0], [10.0], "zero_mz_pos_int"), ([-1.0], [0.0], "neg_mz")):
        bad_src = write_mzml(
            tmp_path / f"{name}.mzML",
            [mzml_spectrum(1, 1.0, bad_mz, bad_y, polarity="positive")],
        )
        with pytest.raises((ValueError, RuntimeError)):
            process_file(bad_src, tmp_path / f"{name}.parquet", config=cfg)


def test_shimadzu_empty_zero_rt_ms1_placeholder_skipped_parity(tmp_path, monkeypatch):
    # Real Shimadzu LCMS-IT-TOF exports encode empty MS1 frames mid-run with rt=0.0.
    # Empty rt=0.0 scans after a prior same-polarity MS1 must be skipped cleanly in
    # both C++17 and pure-Python, while non-empty backward rt=0.0 scans MUST still fail.
    spectra = []
    sid = 1
    for i in range(12):
        rt = float(i * 1.1)
        amp = float(4000.0 * np.exp(-0.5 * ((i - 5.0) / 1.5) ** 2))
        spectra.append(mzml_spectrum(sid, rt, [250.1], [amp], polarity="negative"))
        sid += 1
        if i in (3, 7):
            spectra.append(mzml_spectrum(sid, 0.0, [], [], polarity="negative"))
            sid += 1
    src = write_mzml(tmp_path / "shimadzu_zero_rt.mzML", spectra)
    cfg = Config(auto_tune=False, noise_mode="none", min_intensity=50.0)
    if native_available():
        rows, meta = _run_parity(src, tmp_path / "shim_zrt", cfg, monkeypatch=monkeypatch)
    else:
        out = tmp_path / "shim_zrt.parquet"
        process_file(src, out, config=cfg, overwrite=True)
        rows = pq.read_table(out).to_pylist()
        meta = json.loads(Path(str(out) + ".json").read_text())
    assert len(rows) == 1
    assert meta["ms1_scans"] == 12

    # Non-empty backward rt=0.0 MS1 MUST still raise ValueError
    bad_src = write_mzml(
        tmp_path / "nonempty_back_rt.mzML",
        [
            mzml_spectrum(1, 1.0, [250.1], [500.0], polarity="negative"),
            mzml_spectrum(2, 0.0, [250.1], [500.0], polarity="negative"),
        ],
    )
    with pytest.raises((ValueError, RuntimeError)):
        process_file(bad_src, tmp_path / "nonempty_back_rt.parquet", config=cfg)


