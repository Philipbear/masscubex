"""Comprehensive unit and integration tests for MassCubeX study workflows.

Covers:
- Pre-alignment cohort grouping (pos/neg/FPS, C18 vs HILIC, blank attachment, label-free guard)
- CV-gated slope-bounded Huber-LOWESS RT correction (bijectivity, JSON serialization, no-hurt gate)
- O(N log N) polarity-strict alignment + on-demand MS2 isomer disambiguation + disjoint-cluster merge
- Cross-sample ion network (base-ion fallacy, CH2 homolog guard, variance-guarded veto, no MS2-less ISF)
- Streaming C++17 vs pure-Python targeted EIC gap filling (height, area, SNR, inverse warp, idempotency)
- Float64 PQN/TIC/median/ISTD normalization + verified QC-RLSC with strict RSD guard
- Native MS/MS annotation (.msp/.mgf/.json/.parquet, zero pickle, entropy+cosine any/all, hybrid, no MSI level)
- Pure NumPy/SciPy SVD PCA + Welch t / Mann-Whitney U / ANOVA / Kruskal-Wallis + BH-FDR
- End-to-end CLI workflow & subcommands with minimal Parquet+JSON default output (zero .msp)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import mzml_spectrum, write_mzml
from masscubex import (
    AlignConfig,
    AnnotateConfig,
    Config,
    NormalizeConfig,
    WorkflowConfig,
    align_inputs,
    normalize_study,
    partition_cohorts,
    process_file,
    run_workflow,
    stats_study,
)
from masscubex.cli import main as cli_main
from masscubex.ion_network import refine_cohort_ion_network
from masscubex.ms2_io import (
    clean_ms2_spectrum,
    read_ms2_spectra_by_index,
    spectral_similarity,
)
from masscubex.rt_correction import RTWarpModel, fit_rt_warp_from_anchors
from masscubex.stats import benjamini_hochberg
from masscubex.study_gapfill import extract_targeted_eics


def _gaussian_peak(rts, apex, sigma, height):
    return height * np.exp(-0.5 * ((rts - apex) / sigma) ** 2)


def _make_synthetic_mzml(
    path: Path,
    peaks: list[tuple[float, float, float, str]],
    *,
    rt_grid: np.ndarray | None = None,
    sigma: float = 2.0,
    ms2_events: list[tuple[float, float, str, list[float], list[float]]] | None = None,
) -> Path:
    """Create a synthetic centroid mzML with Gaussian MS1 peaks and optional MS2 spectra.

    ``peaks``: list of ``(mz, apex_rt_sec, height, polarity)``.
    ``ms2_events``: list of ``(rt_sec, precursor_mz, polarity, frag_mzs, frag_ints)``.
    """
    if rt_grid is None:
        rt_grid = np.arange(0.0, 120.0, 1.0, dtype=np.float64)
    polarities = sorted({p[3] for p in peaks}) or ["positive"]
    spectra = []
    scan_idx = 1

    # Merge MS1 scans and MS2 scans chronologically
    events: list[tuple[float, int, Any]] = []
    for rt in rt_grid:
        for pol in polarities:
            events.append((float(rt), 0, pol))
    for ev in ms2_events or []:
        events.append((float(ev[0]), 1, ev))
    events.sort(key=lambda x: (x[0], x[1]))

    for rt, kind, payload in events:
        if kind == 0:
            pol = payload
            mzs = []
            ints = []
            # Background low noise points so local noise > 0
            for bg_mz in (110.0, 210.0, 310.0, 410.0, 510.0):
                mzs.append(bg_mz)
                ints.append(5.0)
            for pmz, apex, h, ppol in peaks:
                if ppol != pol:
                    continue
                val = float(_gaussian_peak(rt, apex, sigma, h))
                if val >= 20.0:
                    mzs.append(pmz)
                    ints.append(val)
            order = np.argsort(mzs)
            spectra.append(
                mzml_spectrum(
                    scan_idx,
                    rt,
                    [mzs[i] for i in order],
                    [ints[i] for i in order],
                    level=1,
                    polarity=pol,
                )
            )
        else:
            _, pmz, pol, fmzs, fints = payload
            prec = (
                "<precursorList count=\"1\"><precursor>"
                "<isolationWindow>"
                f"<cvParam accession=\"MS:1000827\" value=\"{pmz}\"/>"
                "<cvParam accession=\"MS:1000828\" value=\"0.5\"/>"
                "<cvParam accession=\"MS:1000829\" value=\"0.5\"/>"
                "</isolationWindow>"
                "<selectedIonList count=\"1\"><selectedIon>"
                f"<cvParam accession=\"MS:1000744\" value=\"{pmz}\"/>"
                "</selectedIon></selectedIonList>"
                "</precursor></precursorList>"
            )
            spectra.append(
                mzml_spectrum(
                    scan_idx,
                    rt,
                    fmzs,
                    fints,
                    level=2,
                    polarity=pol,
                    precursor=prec,
                )
            )
        scan_idx += 1

    return write_mzml(path, spectra)


def _write_feature_parquet(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    vendor: str = "Thermo",
    instrument: list[str] | None = None,
    source_file: str | None = None,
) -> Path:
    """Write a synthetic per-file extracted feature Parquet + sidecar JSON."""
    cols = {
        "feature_id": [i + 1 for i in range(len(rows))],
        "mz": [float(r["mz"]) for r in rows],
        "rt_apex_seconds": [float(r["rt"]) for r in rows],
        "rt_start_seconds": [float(r.get("rt_start", r["rt"] - 3.0)) for r in rows],
        "rt_end_seconds": [float(r.get("rt_end", r["rt"] + 3.0)) for r in rows],
        "peak_height": [float(r.get("h", 1000.0)) for r in rows],
        "peak_area": [float(r.get("area", 3000.0)) for r in rows],
        "fwhm_seconds": [float(r.get("fwhm", 4.0)) for r in rows],
        "polarity": [str(r.get("polarity", "positive")) for r in rows],
        "feature_origin": [str(r.get("origin", "ms1_detected")) for r in rows],
        "adduct": [r.get("adduct") for r in rows],
        "charge": [r.get("charge") for r in rows],
        "isotope_state": [r.get("isotope_state") for r in rows],
        "is_in_source_fragment": [bool(r.get("is_isf", False)) for r in rows],
    }
    schema = pa.schema(
        [
            pa.field("feature_id", pa.int64()),
            pa.field("mz", pa.float64()),
            pa.field("rt_apex_seconds", pa.float64()),
            pa.field("rt_start_seconds", pa.float64()),
            pa.field("rt_end_seconds", pa.float64()),
            pa.field("peak_height", pa.float64()),
            pa.field("peak_area", pa.float64()),
            pa.field("fwhm_seconds", pa.float64()),
            pa.field("polarity", pa.string()),
            pa.field("feature_origin", pa.string()),
            pa.field("adduct", pa.string()),
            pa.field("charge", pa.int64()),
            pa.field("isotope_state", pa.string()),
            pa.field("is_in_source_fragment", pa.bool_()),
        ]
    )
    tbl = pa.Table.from_arrays([pa.array(cols[f.name], type=f.type) for f in schema], schema=schema)
    pq.write_table(tbl, path)
    default_src = str(path)
    if default_src.endswith(".features.parquet"):
        default_src = default_src[: -len(".features.parquet")] + ".mzML"
    else:
        default_src = str(path.with_suffix(".mzML"))
    sidecar = {
        "input": {"path": source_file or default_src},
        "acquisition": {
            "mode": "dda",
            "vendor": vendor,
            "instrument_models": instrument if instrument is not None else ["Q Exactive"],
        },
        "parameter_tuning": {"polarities": {}},
    }
    Path(str(path) + ".json").write_text(json.dumps(sidecar), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Cohort Grouping Tests
# ---------------------------------------------------------------------------


def test_cohorting_mixed_pos_neg_fps_c18_hilic_and_blank_attachment(tmp_path):
    rng = np.random.default_rng(42)
    base_mzs = np.linspace(120.0, 820.0, 120)
    c18_rts = rng.uniform(30.0, 580.0, size=120)
    # HILIC has completely different (permuted/reversed) elution order on the EXACT same instrument!
    hilic_rts = 610.0 - c18_rts + rng.normal(0.0, 20.0, size=120)
    hilic_rts = np.clip(hilic_rts, 25.0, 585.0)
    neg_mzs = np.linspace(130.0, 810.0, 100)
    neg_rts = rng.uniform(30.0, 580.0, size=100)

    tables = []
    # 4 C18 positive samples (with slight batch drift up to +8s)
    for i in range(4):
        shift = i * 2.5
        rows = [
            {"mz": float(m + rng.normal(0, 0.0005)), "rt": float(r + shift), "h": 5000.0, "polarity": "positive"}
            for m, r in zip(base_mzs, c18_rts)
        ]
        tables.append(_write_feature_parquet(tmp_path / f"QC_c18_pos_{i}.features.parquet", rows))

    # 1 sparse C18 solvent blank (only 12 background features matching C18 RTs!)
    blank_rows = [
        {"mz": float(base_mzs[k]), "rt": float(c18_rts[k] + 1.0), "h": 800.0, "polarity": "positive"}
        for k in range(0, 120, 10)
    ]
    tables.append(_write_feature_parquet(tmp_path / "Blank_MeOH_01.features.parquet", blank_rows))

    # 4 HILIC positive samples on the SAME Q Exactive instrument & SAME 600s gradient
    for i in range(4):
        rows = [
            {"mz": float(m + rng.normal(0, 0.0005)), "rt": float(r + rng.normal(0, 0.5)), "h": 5000.0, "polarity": "positive"}
            for m, r in zip(base_mzs, hilic_rts)
        ]
        tables.append(_write_feature_parquet(tmp_path / f"sample_hilic_pos_{i}.features.parquet", rows))

    # 3 Negative C18 samples
    for i in range(3):
        rows = [
            {"mz": float(m), "rt": float(r), "h": 4000.0, "polarity": "negative"}
            for m, r in zip(neg_mzs, neg_rts)
        ]
        tables.append(_write_feature_parquet(tmp_path / f"sample_c18_neg_{i}.features.parquet", rows))

    # 1 Fast Polarity Switching (FPS) file containing BOTH C18 positive AND C18 negative!
    fps_rows = [
        {"mz": float(m), "rt": float(r + 1.5), "h": 4500.0, "polarity": "positive"}
        for m, r in zip(base_mzs[:90], c18_rts[:90])
    ] + [
        {"mz": float(m), "rt": float(r + 1.0), "h": 4500.0, "polarity": "negative"}
        for m, r in zip(neg_mzs[:80], neg_rts[:80])
    ]
    tables.append(_write_feature_parquet(tmp_path / "FPS_both_01.features.parquet", fps_rows))

    # 1 empty table (should be cleanly excluded without crashing)
    empty_path = tmp_path / "empty.features.parquet"
    _write_feature_parquet(empty_path, [])
    tables.append(empty_path)

    res = partition_cohorts(tables, cohort_mode="auto")
    assert len(res.excluded) == 1
    assert res.excluded[0]["reason"] == "empty_feature_table"
    # Expect exactly 3 cohorts: C18-pos (4 + blank + FPS = 6), HILIC-pos (4), C18-neg (3 + FPS = 4)
    assert len(res.cohorts) == 3

    by_size = sorted((c.polarity, len(c.slices), {s.feature_table.name for s in c.slices}) for c in res.cohorts)
    neg_cohorts = [x for x in by_size if x[0] == "negative"]
    pos_cohorts = [x for x in by_size if x[0] == "positive"]
    assert len(neg_cohorts) == 1
    assert neg_cohorts[0][1] == 4
    assert "FPS_both_01.features.parquet" in neg_cohorts[0][2]

    assert len(pos_cohorts) == 2
    sizes_pos = sorted(x[1] for x in pos_cohorts)
    assert sizes_pos == [4, 6]
    c18_pos_names = [x[2] for x in pos_cohorts if x[1] == 6][0]
    assert "Blank_MeOH_01.features.parquet" in c18_pos_names
    assert "FPS_both_01.features.parquet" in c18_pos_names

    # Verify label-free discipline: aligning without sample_table NEVER guesses QC/Blank from filenames!
    out_dir = tmp_path / "aligned_multi"
    al_res = align_inputs(tables, out_dir, config=AlignConfig(cohort_mode="auto"))
    assert al_res["n_cohorts"] == 3
    for entry in json.loads((out_dir / "cohorts.json").read_text())["cohorts"]:
        stbl = pq.read_table(out_dir / entry["relative_dir"] / "samples.parquet")
        assert all(v is None for v in stbl["sample_type"].to_pylist())
        assert all(v is None for v in stbl["group"].to_pylist())


def test_cohorting_separates_different_instruments_and_gradients(tmp_path):
    mzs = np.linspace(150.0, 750.0, 60)
    rts_long = np.linspace(20.0, 1180.0, 60)
    rts_short = np.linspace(10.0, 290.0, 60)

    t1 = _write_feature_parquet(
        tmp_path / "qe_long_1.features.parquet",
        [{"mz": float(m), "rt": float(r)} for m, r in zip(mzs, rts_long)],
        vendor="Thermo",
        instrument=["Q Exactive"],
    )
    t2 = _write_feature_parquet(
        tmp_path / "qe_short_1.features.parquet",
        [{"mz": float(m), "rt": float(r)} for m, r in zip(mzs, rts_short)],
        vendor="Thermo",
        instrument=["Q Exactive"],
    )
    t3 = _write_feature_parquet(
        tmp_path / "qtof_long_1.features.parquet",
        [{"mz": float(m), "rt": float(r)} for m, r in zip(mzs, rts_long)],
        vendor="Agilent",
        instrument=["6545 Q-TOF"],
    )

    res = partition_cohorts([t1, t2, t3], cohort_mode="auto")
    assert len(res.cohorts) == 3


# ---------------------------------------------------------------------------
# 2. RT Correction Tests
# ---------------------------------------------------------------------------


def test_rt_correction_cv_gated_bijective_and_no_hurt_on_aligned():
    rng = np.random.default_rng(7)
    ref = np.linspace(20.0, 900.0, 80)

    # Case 1: Smooth nonlinear drift + 4 local order inversions
    true_shift = 6.0 * np.sin(ref / 200.0) + 0.015 * ref
    obs_drifted = ref - true_shift + rng.normal(0.0, 0.25, size=ref.size)
    # Inject order inversions
    obs_drifted[10], obs_drifted[11] = obs_drifted[11], obs_drifted[10]
    obs_drifted[40], obs_drifted[41] = obs_drifted[41], obs_drifted[40]

    model = fit_rt_warp_from_anchors("drifted_sample", obs_drifted, ref, mode="cv_gated")
    assert model.applied is True
    assert model.cv_mae_after is not None and model.cv_mae_before is not None
    assert model.cv_mae_after < 0.25 * model.cv_mae_before

    # Verify strict slope bounds and exact forward/inverse round-trip (including extrapolation)
    gx = np.asarray(model.grid_raw_rt)
    gy = np.asarray(model.grid_corrected_rt)
    slopes = np.diff(gy) / np.diff(gx)
    assert np.all(slopes >= 0.5 - 1e-9)
    assert np.all(slopes <= 2.0 + 1e-9)

    probe = np.array([0.0, 10.0, 50.0, 250.0, 500.0, 850.0, 1100.0])
    roundtrip = model.inverse(model.forward(probe))
    assert np.allclose(roundtrip, probe, atol=1e-9)

    # Pure JSON round-trip (zero pickle)
    rt_json = json.loads(json.dumps(model.to_dict()))
    restored = RTWarpModel.from_dict(rt_json)
    assert np.allclose(restored.forward(probe), model.forward(probe), atol=1e-3)

    # Case 2: Already well-aligned sample -> CV gate must NOT warp
    obs_clean = ref + rng.normal(0.0, 0.20, size=ref.size)
    model_clean = fit_rt_warp_from_anchors("clean_sample", obs_clean, ref, mode="cv_gated")
    assert model_clean.applied is False
    assert np.allclose(model_clean.forward(probe), probe)


# ---------------------------------------------------------------------------
# 3. Cross-Sample Ion Network Tests
# ---------------------------------------------------------------------------


def test_ion_network_base_ion_fallacy_ch2_guard_and_veto():
    from collections import Counter

    rng = np.random.default_rng(123)
    n_samp = 15
    # Varying biological abundance across 15 samples (high dynamic range, IQR > 2)
    conc_a = np.exp(rng.normal(8.0, 1.5, size=n_samp))
    conc_b = np.exp(rng.normal(8.0, 1.5, size=n_samp))
    conc_unrel = np.exp(rng.normal(8.0, 1.5, size=n_samp))

    # Compound A (Positive, M = 300.10000): [M+Na]+ is 5x TALLER than [M+H]+, [M+H-H2O]+ is 3x TALLER!
    M_a = 300.10000
    mz_mh = M_a + 1.007276
    mz_mna = M_a + 22.989221
    mz_mh2o = M_a - 17.003288
    mz_iso = mz_mna + 1.003355  # 13C of [M+Na]+
    # Co-eluting unrelated feature falsely grouped in single-file (should be VETOED!)
    mz_false_isf = 215.05000
    # Co-eluting arbitrary Δm correlated pair WITHOUT MS2 support (must NOT be labeled ISF!)
    mz_corr_homolog = mz_mh + 14.01565

    mz = np.array([mz_mh, mz_mna, mz_mh2o, mz_iso, mz_false_isf, mz_corr_homolog])
    rt = np.array([100.0, 100.1, 99.9, 100.1, 100.2, 100.0])
    H = np.vstack(
        [
            conc_a * 1.0 * rng.uniform(0.95, 1.05, n_samp),  # [M+H]+ (weakest!)
            conc_a * 5.0 * rng.uniform(0.95, 1.05, n_samp),  # [M+Na]+ (5x taller!)
            conc_a * 3.0 * rng.uniform(0.95, 1.05, n_samp),  # [M+H-H2O]+ (3x taller!)
            conc_a * 0.8 * rng.uniform(0.95, 1.05, n_samp),  # 13C of [M+Na]+
            conc_unrel * 2.0,  # unrelated!
            conc_a * 2.0 * rng.uniform(0.95, 1.05, n_samp),  # correlated +CH2 homolog
        ]
    )
    sf_rels = {
        (0, 4): Counter({"in_source_fragment": 10}),  # false single-file ISF -> must be vetoed!
    }
    cols, diag = refine_cohort_ion_network(
        polarity="positive",
        mz=mz,
        rt=rt,
        height_matrix=H,
        sf_relations=sf_rels,
        sf_feature_hints=[{}] * len(mz),
    )

    # Clique resolved with [M+H]+ as canonical base despite [M+Na]+ and [M+H-H2O]+ being taller!
    assert cols["adduct"][0] == "[M+H]+"
    assert cols["ion_relation"][0] == "base"
    assert cols["adduct"][1] == "[M+Na]+"
    assert cols["ion_relation"][1] == "adduct"
    assert cols["adduct"][2] == "[M+H-H2O]+"
    assert cols["ion_relation"][2] == "neutral_loss"
    assert cols["ion_group_id"][0] == cols["ion_group_id"][1] == cols["ion_group_id"][2]
    assert abs(cols["neutral_mass"][0] - M_a) < 0.001
    # 13C isotope attached to the same group
    assert cols["is_isotope"][3] is True
    assert cols["ion_group_id"][3] == cols["ion_group_id"][0]
    # False single-file ISF vetoed!
    assert cols["is_in_source_fragment"][4] is False
    assert diag["sf_links_vetoed"] >= 1
    # Correlated +CH2 homolog is NOT mislabeled as ISF or adduct
    assert cols["is_in_source_fragment"][5] is False
    assert cols["ion_group_id"][5] is None

    # Negative mode test: CH2 homolog guard + [M+NaCOOH-H]- & [M-H-CO2]- discovery
    M_neg = 400.20000
    mz_neg = np.array(
        [
            M_neg - 1.007276,  # [M-H]-
            M_neg + 66.980148,  # [M+NaCOOH-H]- (+67.9874 vs [M-H]-)
            M_neg - 44.997105,  # [M-H-CO2]- (-43.9898 vs [M-H]-)
            # Standalone CH2 lipid homolog pair separated by 14.01565 Da (no [M-H]-!)
            255.23295,
            269.24860,
        ]
    )
    rt_neg = np.array([200.0, 200.1, 199.9, 350.0, 350.2])
    H_neg = np.vstack(
        [
            conc_b * 1.0,
            conc_b * 4.0,  # sodium formate adduct 4x taller than [M-H]-
            conc_b * 2.0,
            conc_a * 2.0,
            conc_a * 1.8,
        ]
    )
    cols_n, _ = refine_cohort_ion_network(
        polarity="negative",
        mz=mz_neg,
        rt=rt_neg,
        height_matrix=H_neg,
        sf_relations={},
        sf_feature_hints=[{}] * len(mz_neg),
    )
    assert cols_n["adduct"][0] == "[M-H]-"
    assert cols_n["adduct"][1] == "[M+NaCOOH-H]-"
    assert cols_n["adduct"][2] == "[M-H-CO2]-"
    assert cols_n["ion_group_id"][0] == cols_n["ion_group_id"][1] == cols_n["ion_group_id"][2]
    # CH2 homolog pair (indices 3 & 4) MUST NOT be collapsed into phantom ([M+HCOO]-, [M+CH3COO]-)!
    assert cols_n["ion_group_id"][3] is None
    assert cols_n["ion_group_id"][4] is None


# ---------------------------------------------------------------------------
# 4. Native C++17 vs Pure-Python Parity: Targeted EIC Gapfill & MS2 Lookup
# ---------------------------------------------------------------------------


def test_native_vs_python_targeted_eics_and_ms2_lookup_parity(tmp_path, monkeypatch):
    mzml = _make_synthetic_mzml(
        tmp_path / "parity.mzML",
        peaks=[
            (200.1000, 30.0, 5000.0, "positive"),
            (350.2000, 60.0, 12000.0, "positive"),
            (250.1500, 45.0, 8000.0, "negative"),
        ],
        ms2_events=[
            (30.2, 200.1000, "positive", [85.05, 115.08, 155.10, 182.09], [300.0, 800.0, 1000.0, 400.0]),
            (45.2, 250.1500, "negative", [97.00, 145.05, 205.12], [500.0, 900.0, 700.0]),
        ],
    )
    tmz = np.array([200.1000, 350.2000, 250.1500, 499.9999])
    trad = np.array([0.005, 0.005, 0.005, 0.005])
    tr0 = np.array([22.0, 52.0, 37.0, 10.0])
    tr1 = np.array([38.0, 68.0, 53.0, 25.0])

    # Run native (if available)
    res_native = extract_targeted_eics(mzml, "positive", tmz, trad, tr0, tr1)
    # Run pure-Python
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    res_py = extract_targeted_eics(mzml, "positive", tmz, trad, tr0, tr1)

    for arr_n, arr_p in zip(res_native, res_py):
        np.testing.assert_allclose(arr_n, arr_p, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Polarity strictness: negative peak (index 2, m/z 250.15) MUST NOT appear in positive query!
    assert res_native[0][0] > 4500.0
    assert res_native[0][1] > 11000.0
    assert res_native[0][2] == 0.0
    assert res_native[0][3] == 0.0
    assert res_native[1][0] > 0.0  # positive trapezoidal area
    assert res_native[5][0] > 0.0  # positive local 100-Da-bin noise

    # On-demand MS2 lookup parity (extract to get exact spectrum_index values first)
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    out_pq = tmp_path / "parity.features.parquet"
    process_file(mzml, out_pq, config=Config(auto_tune=False))
    tbl = pq.read_table(out_pq)
    sidxs = [i for i in tbl["best_ms2_spectrum_index"].to_pylist() if i is not None]
    assert len(sidxs) >= 2

    ms2_nat = read_ms2_spectra_by_index(mzml, sidxs)
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    ms2_py = read_ms2_spectra_by_index(mzml, sidxs)
    assert set(ms2_nat.keys()) == set(ms2_py.keys()) == set(sidxs)
    for k in sidxs:
        np.testing.assert_allclose(ms2_nat[k].mz, ms2_py[k].mz, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ms2_nat[k].intensity, ms2_py[k].intensity, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Alignment MS2 Isomer Disambiguation Test
# ---------------------------------------------------------------------------


def test_alignment_ms2_isomer_disambiguation(tmp_path):
    # Two close-eluting structural isomers at m/z 250.1000:
    # Isomer A: RT=40s, fragments [80, 120, 160]
    # Isomer B: RT=44s, fragments [95, 145, 210]
    f1 = _make_synthetic_mzml(
        tmp_path / "s1.mzML",
        peaks=[
            (250.1000, 40.0, 8000.0, "positive"),
            (250.1000, 45.0, 7500.0, "positive"),
            (180.0500, 20.0, 5000.0, "positive"),
        ],
        sigma=1.0,
        ms2_events=[
            (40.1, 250.1000, "positive", [80.05, 120.08, 160.10], [500.0, 900.0, 700.0]),
            (45.1, 250.1000, "positive", [95.05, 145.08, 210.10], [600.0, 850.0, 750.0]),
        ],
    )
    # In s2, ONLY Isomer B is present, and its RT drifted to 42.0s (closer in RT to Isomer A=40s than B=45s!)
    # MS2 disambiguation MUST assign s2's peak to Isomer B despite being closer in RT to Isomer A!
    f2 = _make_synthetic_mzml(
        tmp_path / "s2.mzML",
        peaks=[
            (250.1000, 42.0, 7000.0, "positive"),
            (180.0500, 20.0, 5000.0, "positive"),
        ],
        sigma=1.0,
        ms2_events=[
            (42.1, 250.1000, "positive", [95.05, 145.08, 210.10], [610.0, 840.0, 760.0]),
        ],
    )
    ex_dir = tmp_path / "ex"
    ex_dir.mkdir()
    cfg_ex = Config(auto_tune=False, include_peak_area=True, include_ion_relations=True)
    p1 = ex_dir / "s1.features.parquet"
    p2 = ex_dir / "s2.features.parquet"
    process_file(f1, p1, config=cfg_ex)
    process_file(f2, p2, config=cfg_ex)

    out_dir = tmp_path / "aligned_iso"
    align_inputs(
        [p1, p2],
        out_dir,
        config=AlignConfig(
            cohort_mode="polarity",
            rt_correction="none",
            rt_tol_seconds=6.0,
            min_samples=1,
            ms2_isomer_disambiguation=True,
        ),
    )
    meta = json.loads((out_dir / "workflow_metadata.json").read_text())
    assert meta["alignment"]["ms2_isomer_disambiguation_checks"] >= 1
    assert meta["alignment"]["ms2_isomer_disambiguation_switches"] == 1

    ft = pq.read_table(out_dir / "aligned_features.parquet").to_pylist()
    iso_feats = sorted([r for r in ft if abs(r["mz"] - 250.1) < 0.01], key=lambda r: r["rt_seconds"])
    assert len(iso_feats) == 2
    # Earlier isomer (A, ~40s) should only be detected in 1 sample (s1), while isomer B (~43.5s) detected in 2!
    assert iso_feats[0]["detected_count"] == 1
    assert iso_feats[1]["detected_count"] == 2


# ---------------------------------------------------------------------------
# 6. Normalization (Float64 PQN/TIC/median/ISTD) + QC-RLSC RSD Guard Tests
# ---------------------------------------------------------------------------


def test_normalization_float64_pqn_and_qc_rlsc_with_rsd_guard(tmp_path):
    rng = np.random.default_rng(99)
    n_samples = 12
    # 6 QCs interspersed at injection orders 1, 3, 5, 7, 9, 11 (2 batches!) + 5 biological samples + 1 blank
    sample_names = [f"S{i:02d}" for i in range(n_samples)]
    # True dilution factors per sample (blank = 1.0)
    dilutions = [1.0, 2.0, 1.0, 0.5, 1.0, 1.5, 1.0, 0.8, 1.0, 2.5, 1.0, 1.0]
    # True signal drift across batches (batch 1 decays 2x, batch 2 has 0.5x step offset)
    orders = list(range(1, n_samples + 1))
    batches = ["B1"] * 6 + ["B2"] * 6
    stypes = ["qc", "sample", "qc", "sample", "qc", "sample", "qc", "sample", "qc", "sample", "qc", "blank"]
    groups = [None, "ctrl", None, "ctrl", None, "treat", None, "treat", None, "treat", None, None]

    # 30 features:
    # - features 0..9: feature-specific downward drift + 0.5x batch-2 offset (tests QC-RLSC!)
    # - features 10..19: pure dilution only (stable across run -> anchors PQN dilution!)
    # - features 20..29: sub-unit float64 intensities (would be truncated to 0 by legacy int64 cast!)
    mzs = np.linspace(150.0, 600.0, 30)
    rts = np.linspace(30.0, 400.0, 30)
    tables = []
    for j in range(n_samples):
        drift = (1.0 - 0.08 * (orders[j] - 1)) if batches[j] == "B1" else (0.50 * (1.0 - 0.05 * (orders[j] - 7)))
        rows = []
        for i in range(30):
            if stypes[j] == "blank":
                val = 10.0 if i < 5 else 0.0
                if val == 0.0:
                    continue
            elif i < 10:
                val = 1000.0 * (i + 1) * dilutions[j] * drift * rng.uniform(0.98, 1.02)
            elif i < 20:
                val = 1000.0 * (i + 1) * dilutions[j] * rng.uniform(0.99, 1.01)
            else:
                val = 0.25 * dilutions[j] * rng.uniform(0.99, 1.01)
            rows.append({"mz": float(mzs[i]), "rt": float(rts[i]), "h": float(val), "polarity": "positive"})
        tables.append(_write_feature_parquet(tmp_path / f"{sample_names[j]}.features.parquet", rows))

    # Write verified sample_table (plus verify low-confidence row handling separately)
    st_path = tmp_path / "sample_table.csv"
    with st_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "sample_type", "group", "batch", "injection_order", "confidence", "evidence"])
        for j in range(n_samples):
            w.writerow([sample_names[j], stypes[j], groups[j] or "", batches[j], orders[j], 1.0, "verified"])

    study_dir = tmp_path / "study_norm"
    align_inputs(
        tables,
        study_dir,
        sample_table=st_path,
        config=AlignConfig(cohort_mode="polarity", rt_correction="none", min_samples=2, refine_ion_network=False),
    )

    # First test PQN without QC-RLSC to verify exact dilution recovery & float64 sub-unit preservation
    normalize_study(
        study_dir,
        config=NormalizeConfig(method="pqn", qc_rlsc=False),
    )
    stbl = pq.read_table(study_dir / "samples.parquet").to_pylist()
    by_id = {r["sample_id"]: r for r in stbl}
    assert by_id["S11"]["norm_status"] == "blank_excluded"
    assert by_id["S11"]["norm_factor"] == 1.0
    # Verify ratio of dilution factors S01 (2.0x) vs S03 (0.5x) == ~4.0x
    assert abs((by_id["S01"]["norm_factor"] / by_id["S03"]["norm_factor"]) - 4.0) < 0.15

    obs = pq.read_table(study_dir / "aligned_observations.parquet").to_pylist()
    sub_unit_norms = [r["norm_intensity"] for r in obs if r["aligned_feature_id"] >= 21 and r["norm_intensity"] is not None]
    assert len(sub_unit_norms) > 50
    assert all(0.05 < v < 1.0 for v in sub_unit_norms)  # Float64 preserved (never cast to int64!)

    # Now run PQN + QC-RLSC (with min_points_per_batch=3 since each batch has 3 QCs)
    norm_rlsc = normalize_study(
        study_dir,
        config=NormalizeConfig(method="pqn", qc_rlsc=True, qc_min_points_per_batch=3),
    )
    rlsc_diag = norm_rlsc["results"][0]["qc_rlsc"]
    assert rlsc_diag["ran"] is True
    assert rlsc_diag["features_corrected"] >= 10
    assert rlsc_diag["median_qc_rsd_after"] <= rlsc_diag["median_qc_rsd_before"]
    # Verify drifted features (1..10) saw >5x RSD reduction!
    ft_rows = pq.read_table(study_dir / "aligned_features.parquet").to_pylist()
    for r in ft_rows[:10]:
        assert r["rlsc_applied"] is True
        assert r["qc_rsd_after"] < 0.25 * r["qc_rsd_before"]
    for r in ft_rows:
        if r["qc_rsd_before"] is not None and r["qc_rsd_after"] is not None:
            assert r["qc_rsd_after"] <= r["qc_rsd_before"] + 1e-9

    # Also verify TIC, median, and ISTD normalization run cleanly
    normalize_study(study_dir, config=NormalizeConfig(method="tic", qc_rlsc=False))
    normalize_study(study_dir, config=NormalizeConfig(method="median", qc_rlsc=False))
    normalize_study(study_dir, config=NormalizeConfig(method="istd", istd_feature_ids=(1, 2), qc_rlsc=False))


def test_low_confidence_sample_table_not_treated_as_verified(tmp_path):
    tables = [
        _write_feature_parquet(
            tmp_path / f"f{i}.features.parquet",
            [{"mz": 200.1, "rt": 50.0, "h": 1000.0 * (i + 1)}, {"mz": 300.2, "rt": 80.0, "h": 2000.0}],
        )
        for i in range(6)
    ]
    st_path = tmp_path / "uncertain.csv"
    with st_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "sample_type", "group", "injection_order", "confidence", "evidence"])
        for i in range(6):
            w.writerow([f"f{i}", "qc" if i < 4 else "sample", "A" if i < 3 else "B", i + 1, 0.4, "guessed"])

    study_dir = tmp_path / "study_lowconf"
    align_inputs(tables, study_dir, sample_table=st_path, config=AlignConfig(cohort_mode="polarity", rt_correction="none"))
    res_n = normalize_study(study_dir, config=NormalizeConfig(method="pqn", qc_rlsc=True))
    assert res_n["results"][0]["qc_rlsc"]["ran"] is False
    res_s = stats_study(study_dir)
    assert res_s["results"][0]["group_tests"]["ran"] is False


# ---------------------------------------------------------------------------
# 7. Native MS/MS Annotation Tests (Zero Pickle, Zero MSI Level, Entropy+Cosine)
# ---------------------------------------------------------------------------


def test_spectral_similarity_and_annotation_modes(tmp_path):
    # Direct unit test of exact entropy & cosine similarity
    mz1 = np.array([85.05, 115.08, 155.10, 182.09])
    i1 = np.array([300.0, 800.0, 1000.0, 400.0])
    cmz1, ci1 = clean_ms2_spectrum(mz1, i1, precursor_mz=200.10)
    ent_self, cos_self, n_self = spectral_similarity(cmz1, ci1, cmz1, ci1)
    assert abs(ent_self - 1.0) < 1e-9
    assert abs(cos_self - 1.0) < 1e-9
    assert n_self == 4

    # Orthogonal spectrum -> 0.0
    mz_orth = np.array([70.0, 99.0, 130.0])
    i_orth = np.array([1.0, 1.0, 1.0])
    ent_z, cos_z, n_z = spectral_similarity(cmz1, ci1, mz_orth, i_orth / 3.0)
    assert ent_z == 0.0 and cos_z == 0.0 and n_z == 0

    # Build 2 raw files with:
    # - Positive feature 1 (m/z 200.1000): exact identity match to Caffeine_Ref
    # - Positive feature 2 (m/z 214.11565): +14.01565 methylated analog (hybrid match to Caffeine_Ref!)
    # - Positive feature 3 (m/z 310.2000): matches ONLY negative entry (polarity-strict -> must NOT match!)
    # - Positive feature 4 (m/z 420.3000): no MS2 -> annotated via m/z-RT library
    peaks = [
        (200.1000, 30.0, 8000.0, "positive"),
        (214.11565, 50.0, 7000.0, "positive"),
        (310.2000, 70.0, 6000.0, "positive"),
        (420.3000, 90.0, 5000.0, "positive"),
    ]
    ms2_events = [
        (30.1, 200.1000, "positive", [85.05, 115.08, 155.10, 182.09], [300.0, 800.0, 1000.0, 400.0]),
        # Shifted fragments (+14.01565 on 2 fragments, 2 shared direct fragments -> 4 matched peaks in hybrid!)
        (50.1, 214.11565, "positive", [85.05, 115.08, 169.11565, 196.10565], [300.0, 800.0, 1000.0, 400.0]),
        (70.1, 310.2000, "positive", [90.05, 130.08, 175.10, 220.12], [500.0, 800.0, 900.0, 600.0]),
    ]
    raw1 = _make_synthetic_mzml(tmp_path / "ann1.mzML", peaks, ms2_events=ms2_events)
    raw2 = _make_synthetic_mzml(tmp_path / "ann2.mzML", peaks, ms2_events=ms2_events)

    # Create MSP reference library (with positive Caffeine_Ref, GNPS Comments SMILES/InChIKey,
    # and negative WrongPol_Ref at m/z 310.2000)
    msp_path = tmp_path / "ref.msp"
    msp_path.write_text(
        "Name: Caffeine_Ref\n"
        "PrecursorMZ: 200.1000\n"
        "Precursor_type: [M+H]+\n"
        "Ion_mode: POSITIVE\n"
        "Formula: C8H10N4O2\n"
        'Comments: "InChIKey=RYYVLZVUVIJVGH-UHFFFAOYSA-N" "SMILES=CN1C=NC2=C1C(=O)N(C(=O)N2C)C"\n'
        "Num Peaks: 4\n"
        "85.05 300\n115.08 800\n155.10 1000\n182.09 400\n\n"
        "Name: WrongPol_Ref\n"
        "PrecursorMZ: 310.2000\n"
        "Precursor_type: [M-H]-\n"
        "Ion_mode: NEGATIVE\n"
        "Num Peaks: 4\n"
        "90.05 500\n130.08 800\n175.10 900\n220.12 600\n",
        encoding="utf-8",
    )

    # Also test MGF, JSON, and Parquet library loaders + pickle rejection!
    pkl_path = tmp_path / "bad.pkl"
    pkl_path.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Pickle MS/MS libraries are not supported"):
        from masscubex.annotation import load_msms_library

        load_msms_library(pkl_path)

    mgf_path = tmp_path / "ref.mgf"
    mgf_path.write_text(
        "BEGIN IONS\nTITLE=Caffeine_MGF\nPEPMASS=200.1000 9999\nCHARGE=1+\n"
        "85.05 300\n115.08 800\n155.10 1000\n182.09 400\nEND IONS\n",
        encoding="utf-8",
    )
    json_lib = tmp_path / "ref.json"
    json_lib.write_text(
        json.dumps(
            [
                {
                    "name": "Caffeine_JSON",
                    "precursor_mz": 200.1000,
                    "polarity": "positive",
                    "peaks": [[85.05, 300], [115.08, 800], [155.10, 1000], [182.09, 400]],
                }
            ]
        ),
        encoding="utf-8",
    )
    pq_lib = tmp_path / "ref.parquet"
    pq.write_table(
        pa.table(
            {
                "name": ["Caffeine_PQ"],
                "precursor_mz": [200.1000],
                "polarity": ["positive"],
                "mz": [[85.05, 115.08, 155.10, 182.09]],
                "intensity": [[300.0, 800.0, 1000.0, 400.0]],
            }
        ),
        pq_lib,
    )
    from masscubex.annotation import load_msms_library

    assert len(load_msms_library(mgf_path).by_polarity["positive"]) == 1
    assert len(load_msms_library(json_lib).by_polarity["positive"]) == 1
    assert len(load_msms_library(pq_lib).by_polarity["positive"]) == 1

    # m/z-RT library for feature 4
    mzrt_path = tmp_path / "mzrt.csv"
    mzrt_path.write_text(
        "name,mz,rt_seconds,polarity,adduct\nTargeted_Std,420.3000,90.0,positive,[M+H]+\n",
        encoding="utf-8",
    )

    study_dir = tmp_path / "study_ann"
    run_workflow(
        [raw1, raw2],
        study_dir,
        msms_library=msp_path,
        mzrt_library=mzrt_path,
        config=WorkflowConfig(
            extract_config=Config(auto_tune=False, include_peak_area=True, include_ion_relations=True),
            align_config=AlignConfig(cohort_mode="polarity", rt_correction="none", min_samples=2),
            annotate_config=AnnotateConfig(
                entropy_cutoff=0.75,
                cosine_cutoff=0.70,
                match_logic="any",
                min_matched_peaks=3,
            ),
        ),
    )

    ft_tbl = pq.read_table(study_dir / "aligned_features.parquet")
    # STRICT USER REQUIREMENTS: NO msi_level column, NO .msp files exported!
    assert "msi_level" not in ft_tbl.column_names
    assert not any(p.suffix.lower() == ".msp" for p in study_dir.rglob("*"))

    rows = ft_tbl.to_pylist()
    by_mz = {round(r["mz"], 1): r for r in rows}

    # Feature 1: exact identity match with BOTH entropy, cosine, and Comments-parsed SMILES/InChIKey
    f1_row = by_mz[200.1]
    assert f1_row["annotation_name"] == "Caffeine_Ref"
    assert f1_row["annotation_search_mode"] == "identity"
    assert f1_row["annotation_entropy_similarity"] >= 0.99
    assert f1_row["annotation_cosine_similarity"] >= 0.99
    assert f1_row["annotation_matched_peaks"] == 4
    assert f1_row["annotation_inchikey"] == "RYYVLZVUVIJVGH-UHFFFAOYSA-N"
    assert f1_row["annotation_smiles"] == "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"

    # Feature 2 (+14.01565 Da analog): exact-match-only annotate MUST NOT label analog as Caffeine_Ref!
    f2_row = by_mz[214.1]
    assert f2_row["annotation_name"] is None

    # Feature 3: negative-only library entry MUST NOT match positive feature!
    f3_row = by_mz[310.2]
    assert f3_row["annotation_name"] is None

    # Feature 4: annotated via m/z-RT
    f4_row = by_mz[420.3]
    assert f4_row["annotation_name"] == "Targeted_Std"
    assert f4_row["annotation_search_mode"] == "mzrt"


# ---------------------------------------------------------------------------
# 8. Pure NumPy/SciPy Statistics (2-group & 3-group + SVD PCA + BH-FDR)
# ---------------------------------------------------------------------------


def test_stats_pca_2group_and_3group_bh_fdr(tmp_path):
    # Verify exact BH-FDR monotonicity and NaN preservation
    q = benjamini_hochberg(np.array([0.001, 0.01, np.nan, 0.5, 0.9]))
    assert np.isnan(q[2])
    assert q[0] <= q[1] <= q[3] <= q[4] <= 1.0
    assert abs(q[0] - 0.004) < 1e-12

    rng = np.random.default_rng(2026)
    n_feat = 20
    mzs = np.linspace(150.0, 550.0, n_feat)
    rts = np.linspace(30.0, 300.0, n_feat)

    # 3 groups (A, B, C) x 5 replicates = 15 samples
    groups_3 = ["A"] * 5 + ["B"] * 5 + ["C"] * 5
    tables = []
    for j, grp in enumerate(groups_3):
        rows = []
        for i in range(n_feat):
            base = 1000.0 * rng.uniform(0.92, 1.08)
            if i < 5 and grp == "B":
                base *= 16.0  # Strong +4 log2FC in group B
            elif i < 5 and grp == "C":
                base *= 4.0
            rows.append({"mz": float(mzs[i]), "rt": float(rts[i]), "h": float(base), "polarity": "positive"})
        tables.append(_write_feature_parquet(tmp_path / f"g3_{j:02d}.features.parquet", rows))

    # 3-group test
    st3 = tmp_path / "st3.csv"
    with st3.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "sample_type", "group"])
        for j, grp in enumerate(groups_3):
            w.writerow([f"g3_{j:02d}", "sample", grp])

    study3 = tmp_path / "study_3g"
    align_inputs(tables, study3, sample_table=st3, config=AlignConfig(cohort_mode="polarity", rt_correction="none"))
    res3 = stats_study(study3)
    diag3 = res3["results"][0]
    assert diag3["pca"]["ran"] is True
    assert len(diag3["pca"]["explained_variance_ratio"]) >= 2
    assert diag3["group_tests"]["parametric_test"] == "anova"
    assert diag3["group_tests"]["nonparametric_test"] == "kruskal_wallis"
    assert diag3["group_tests"]["significant_q_lt_0_05_parametric"] >= 5

    # 2-group test (A vs B only, using first 10 samples)
    st2 = tmp_path / "st2.csv"
    with st2.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "sample_type", "group"])
        for j in range(10):
            w.writerow([f"g3_{j:02d}", "sample", groups_3[j]])

    study2 = tmp_path / "study_2g"
    align_inputs(tables[:10], study2, sample_table=st2, config=AlignConfig(cohort_mode="polarity", rt_correction="none"))
    res2 = stats_study(study2)
    diag2 = res2["results"][0]
    assert diag2["group_tests"]["parametric_test"] == "welch_t"
    assert diag2["group_tests"]["nonparametric_test"] == "mann_whitney_u"
    ft2 = pq.read_table(study2 / "aligned_features.parquet").to_pylist()
    # First 5 planted features have log2FC ~ +4.0 and q < 0.01
    for row in ft2[:5]:
        assert abs(row["stats_log2_fc"] - 4.0) < 0.5
        assert row["stats_q_value"] < 0.01
        assert row["stats_nonparam_q_value"] < 0.05


# ---------------------------------------------------------------------------
# 9. End-to-End Streaming Gapfill (with Inverse RT Warp + Idempotency) & CLI
# ---------------------------------------------------------------------------


def test_end_to_end_cli_workflow_with_gapfill_idempotency_and_mixed_polarities(tmp_path):
    # 3 positive files where feature m/z 300.2000 is strong in f1 & f2, weak/below-min-scans in f3
    # (so f3 misses it in MS1 detection and MUST recover it via streaming gapfill!)
    # PLUS 2 negative files in the SAME input folder -> multi-cohort workflow!
    raw_dir = tmp_path / "mixed_raw"
    raw_dir.mkdir()

    # pos_3 has strong peaks at 200.1 (RT 30) & 450.3 (RT 90) so its gradient span matches pos_1/pos_2,
    # while 300.2 (RT 60.2) is a low 2-scan blip missed by extract and recovered via streaming gapfill!
    _make_synthetic_mzml(
        raw_dir / "pos_1.mzML",
        peaks=[(200.1, 30.0, 5000.0, "positive"), (300.2, 60.0, 6000.0, "positive"), (450.3, 90.0, 5500.0, "positive")],
    )
    _make_synthetic_mzml(
        raw_dir / "pos_2.mzML",
        peaks=[(200.1, 30.5, 5200.0, "positive"), (300.2, 60.5, 5800.0, "positive"), (450.3, 90.4, 5300.0, "positive")],
    )
    rt_grid = np.arange(0.0, 120.0, 1.0, dtype=np.float64)
    spectra_p3 = []
    for i_s, rt in enumerate(rt_grid, 1):
        mzs = [110.0, 210.0, 310.0, 410.0, 510.0]
        ints = [5.0, 5.0, 5.0, 5.0, 5.0]
        v1 = float(_gaussian_peak(rt, 30.2, 2.0, 4800.0))
        if v1 >= 20.0:
            mzs.append(200.1)
            ints.append(v1)
        v3 = float(_gaussian_peak(rt, 90.1, 2.0, 5100.0))
        if v3 >= 20.0:
            mzs.append(450.3)
            ints.append(v3)
        # 2-scan blip at 300.2, RT=60..61s (below min_scans=5 -> missed in extract, found in gapfill!)
        if rt in (60.0, 61.0):
            mzs.append(300.2)
            ints.append(280.0 if rt == 60.0 else 220.0)
        ord_m = np.argsort(mzs)
        spectra_p3.append(
            mzml_spectrum(i_s, float(rt), [mzs[k] for k in ord_m], [ints[k] for k in ord_m], level=1, polarity="positive")
        )
    write_mzml(raw_dir / "pos_3.mzML", spectra_p3)
    # Negative files in same folder
    _make_synthetic_mzml(
        raw_dir / "neg_1.mzML",
        peaks=[(250.1, 40.0, 7000.0, "negative"), (400.2, 80.0, 4500.0, "negative")],
    )
    _make_synthetic_mzml(
        raw_dir / "neg_2.mzML",
        peaks=[(250.1, 40.2, 6800.0, "negative"), (400.2, 80.1, 4700.0, "negative")],
    )

    out_dir = tmp_path / "wf_out"
    rc = cli_main(
        [
            "workflow",
            str(raw_dir),
            "-o",
            str(out_dir),
            "--workers",
            "1",
            "--rt-correction",
            "cv_gated",
        ]
    )
    assert rc == 0

    cohorts_json = json.loads((out_dir / "cohorts.json").read_text())
    assert cohorts_json["n_cohorts"] == 2
    pols = {c["polarity"] for c in cohorts_json["cohorts"]}
    assert pols == {"positive", "negative"}

    # Check positive cohort recovered weak signal via gapfill with both height & area + SNR
    pos_c = [c for c in cohorts_json["cohorts"] if c["polarity"] == "positive"][0]
    pos_dir = out_dir / pos_c["relative_dir"]
    obs1 = pq.read_table(pos_dir / "aligned_observations.parquet").to_pylist()
    gf_rows = [r for r in obs1 if r["status"] == "gap_filled"]
    assert len(gf_rows) >= 1
    assert all(r["peak_height"] > 0 and r["peak_area"] >= 0 for r in gf_rows)

    # Check gapfill idempotency via CLI `masscubex gapfill`
    rc_gf = cli_main(["gapfill", str(out_dir)])
    assert rc_gf == 0
    obs2 = pq.read_table(pos_dir / "aligned_observations.parquet").to_pylist()
    assert len(obs2) == len(obs1)

    # Verify cohorts dry-run CLI on extracted dir
    rc_c = cli_main(["cohorts", str(out_dir / "_extracted")])
    assert rc_c == 0

    # Verify minimal default output: NO .msp, NO .png, NO study-level .tsv (only reports/errors.tsv inside _extracted)
    study_files = [p for p in out_dir.rglob("*") if p.is_file() and "_extracted" not in p.parts]
    assert all(p.suffix in {".parquet", ".json"} for p in study_files)
    assert not any(p.suffix == ".msp" for p in out_dir.rglob("*"))


# ---------------------------------------------------------------------------
# 10. Regression Tests for Edge Cases, Parity, Overfitting Guards & Standalone CLIs
# ---------------------------------------------------------------------------


def test_qc_rlsc_loocv_guard_prevents_overfitting_pure_noise_on_uniform_qcs():
    from masscubex.normalization import _lowess_1d_eval, apply_qc_rlsc

    rng = np.random.default_rng(17)
    n_samples = 30
    orders = list(range(1, n_samples + 1))
    stypes = ["qc" if (i % 5 == 0) else "sample" for i in range(n_samples)]
    batches = ["B1"] * n_samples
    mat = rng.lognormal(mean=10.0, sigma=0.20, size=(60, n_samples))

    # LOWESS kernel must NOT collapse to exact self-interpolation on equally-spaced QCs
    qx = np.array([1.0, 6.0, 11.0, 16.0, 21.0, 26.0])
    qy = np.log2(mat[0, [0, 5, 10, 15, 20, 25]])
    fit = _lowess_1d_eval(qx, qy, qx, span=0.50)
    assert float(np.max(np.abs(qy - fit))) > 1e-3

    corr, _, diag = apply_qc_rlsc(
        mat, sample_types=stypes, injection_orders=orders, batches=batches
    )
    assert diag["ran"] is True
    # Pure iid noise should be overwhelmingly rejected by the LOO-CV RSD guard
    assert diag["features_reverted_by_rsd_guard"] >= 50
    bio_mask = np.array([s == "sample" for s in stypes])
    rsd_before = float(
        np.median(
            [np.std(mat[i, bio_mask], ddof=1) / np.mean(mat[i, bio_mask]) for i in range(60)]
        )
    )
    rsd_after = float(
        np.median(
            [np.std(corr[i, bio_mask], ddof=1) / np.mean(corr[i, bio_mask]) for i in range(60)]
        )
    )
    assert rsd_after <= rsd_before + 0.01


def test_ion_network_negative_charge_consistency_and_vetoed_adduct_suppression():
    from collections import Counter

    rng = np.random.default_rng(321)
    n_samp = 15
    conc_a = np.exp(rng.normal(8.0, 1.5, size=n_samp))
    conc_b = np.exp(rng.normal(8.0, 1.5, size=n_samp))
    M = 300.10000
    mz = np.array(
        [
            M - 1.007276,  # [M-H]-
            M + 34.969402,  # [M+Cl]-
            215.05000,  # vetoed spurious single-file adduct
            500.25000,  # standalone [M-H]-
        ]
    )
    rt = np.array([100.0, 100.1, 100.1, 250.0])
    H = np.vstack([conc_a, conc_a * 2.0, conc_b, conc_a])
    sf_rels = {(0, 2): Counter({"adduct": 12})}
    sf_hints = [
        {"charge": 1, "adduct": "[M-H]-"},
        {"charge": 1, "adduct": "[M+Cl]-"},
        {"charge": 1, "adduct": "[M+Na-2H]-"},
        {"charge": 1, "adduct": "[M-H]-"},
    ]
    cols, diag = refine_cohort_ion_network(
        polarity="negative",
        mz=mz,
        rt=rt,
        height_matrix=H,
        sf_relations=sf_rels,
        sf_feature_hints=sf_hints,
    )
    assert diag["sf_links_vetoed"] == 1
    # All charges in negative mode must use consistent unsigned positive magnitude (matching extract)
    assert cols["charge"] == [1, 1, 1, 1]
    # Vetoed/orphan non-core adduct MUST NOT leak onto ungrouped feature 2
    assert cols["ion_group_id"][2] is None
    assert cols["adduct"][2] is None
    assert cols["adduct"][3] == "[M-H]-"


def test_sample_table_subdir_disambiguation_and_low_conf_cohort_guard(tmp_path):
    from masscubex.study_io import load_sample_table, match_sample_metadata

    st = tmp_path / "subdirs.csv"
    st.write_text(
        "source_file,sample_type,batch,injection_order,cohort,confidence\n"
        "batch1/QC_01.mzML,qc,B1,1,C_A,0.95\n"
        "batch2/QC_01.mzML,qc,B2,1,C_B,0.95\n"
        "batch1/lowconf.mzML,qc,B1,2,GUESSED_COHORT,0.40\n",
        encoding="utf-8",
    )
    lookup = load_sample_table(st, min_confidence=0.8)
    m1 = match_sample_metadata("QC_01_1111", "/data/study/batch1/QC_01.mzML", None, lookup)
    m2 = match_sample_metadata("QC_01_2222", "/data/study/batch2/QC_01.mzML", None, lookup)
    m3 = match_sample_metadata("lowconf", "/data/study/batch1/lowconf.mzML", None, lookup)
    assert m1 is not None and m1.batch == "B1" and m1.cohort == "C_A"
    assert m2 is not None and m2.batch == "B2" and m2.cohort == "C_B"
    assert m3 is not None and m3.sample_type is None and m3.cohort is None

    # True duplicate exact key with conflicting metadata MUST still fail loudly
    st_bad = tmp_path / "dup.csv"
    st_bad.write_text(
        "source_file,sample_type\nbatch1/QC_01.mzML,qc\nbatch1/QC_01.mzML,blank\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Ambiguous duplicate sample_table key"):
        load_sample_table(st_bad)


def test_cohorting_bridge_resistance_resolution_tier_sparse_short_and_large_scale(tmp_path):
    rng = np.random.default_rng(77)

    def _mk(name, mzs, rts, vendor="Thermo", inst="Q Exactive", ppm=10.0):
        p = tmp_path / name
        tbl = pa.table(
            {
                "feature_id": pa.array(range(1, len(mzs) + 1), pa.int64()),
                "mz": pa.array(mzs, pa.float64()),
                "rt_apex_seconds": pa.array(rts, pa.float64()),
                "peak_height": pa.array([1000.0] * len(mzs), pa.float64()),
                "polarity": pa.array(["positive"] * len(mzs), pa.string()),
            }
        )
        pq.write_table(tbl, p)
        (tmp_path / (name + ".json")).write_text(
            json.dumps(
                {
                    "input": {"path": str(tmp_path / (name + ".mzML"))},
                    "acquisition": {
                        "mode": "dda",
                        "vendor": vendor,
                        "instrument_models": [inst] if inst else [],
                    },
                    "parameter_tuning": {
                        "polarities": {
                            "positive": {"applied_parameters": {"mz_tolerance_ppm": ppm}}
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        return p

    # 1. Sparse short-gradient SCFA file (80 features, 0..240s, 0 overlap) must NOT attach to 1200s C18
    c18_m = np.linspace(100.0, 900.0, 1000)
    c18_r = rng.uniform(30.0, 1180.0, 1000)
    tlist = [_mk(f"c18_{i}.features.parquet", c18_m, c18_r) for i in range(4)]
    tlist.append(
        _mk("scfa_short.features.parquet", np.linspace(105.5, 450.5, 80), rng.uniform(10.0, 240.0, 80))
    )
    res_sparse = partition_cohorts(tlist, cohort_mode="auto")
    assert len(res_sparse.cohorts) == 2

    # 2. Resolution tier check separates 5 ppm vs 40 ppm even when vendor != "unknown"
    hi_m = np.linspace(150.0, 750.0, 100)
    hi_r = np.linspace(30.0, 600.0, 100)
    res_tier = partition_cohorts(
        [
            _mk("hires.features.parquet", hi_m, hi_r, vendor="Thermo", inst="", ppm=5.0),
            _mk("lores.features.parquet", hi_m, hi_r, vendor="Thermo", inst="", ppm=40.0),
        ],
        cohort_mode="auto",
    )
    assert len(res_tier.cohorts) == 2

    # 3. Single contaminated bridge file must NOT merge two orthogonal cohorts
    a_m = np.linspace(120.0, 800.0, 200)
    a_r = rng.uniform(20.0, 600.0, 200)
    b_m = np.linspace(120.3, 800.3, 200)
    b_r = rng.uniform(20.0, 600.0, 200)
    bridge_tables = [_mk(f"brA_{i}.features.parquet", a_m, a_r) for i in range(4)]
    bridge_tables += [_mk(f"brB_{i}.features.parquet", b_m, b_r) for i in range(4)]
    mix_m = np.concatenate([a_m[:40], b_m[:40], np.linspace(200.7, 700.7, 120)])
    mix_r = np.concatenate([a_r[:40], b_r[:40], rng.uniform(20.0, 600.0, 120)])
    bridge_tables.append(_mk("bridge.features.parquet", mix_m, mix_r))
    res_br = partition_cohorts(bridge_tables, cohort_mode="auto")
    assert len(res_br.cohorts) == 2
    assert sorted(len(c.slices) for c in res_br.cohorts) == [4, 5]

    # 4. Large-scale (>120 rich slices) representative clustering path separates two 65-file methods
    from masscubex.cohorting import SliceSummary, _cluster_rich_slices

    large_slices = []
    for i in range(65):
        large_slices.append(
            SliceSummary(
                feature_table=Path(f"la_{i}.parquet"),
                source_file=None,
                polarity="positive",
                n_features=200,
                vendor="Thermo",
                instrument_model="QE",
                acquisition_mode="dda",
                rt_min=20.0,
                rt_max=600.0,
                rt_p02=25.0,
                rt_p98=590.0,
                mz_min=120.0,
                mz_max=800.0,
                tuned_mz_da=0.005,
                tuned_mz_ppm=10.0,
                tuned_fwhm_p50=4.0,
                sig_mz=a_m,
                sig_rt=a_r,
            )
        )
        large_slices.append(
            SliceSummary(
                feature_table=Path(f"lb_{i}.parquet"),
                source_file=None,
                polarity="positive",
                n_features=200,
                vendor="Thermo",
                instrument_model="QE",
                acquisition_mode="dda",
                rt_min=20.0,
                rt_max=600.0,
                rt_p02=25.0,
                rt_p98=590.0,
                mz_min=120.0,
                mz_max=800.0,
                tuned_mz_da=0.005,
                tuned_mz_ppm=10.0,
                tuned_fwhm_p50=4.0,
                sig_mz=b_m,
                sig_rt=b_r,
            )
        )
    large_groups = _cluster_rich_slices(large_slices, min_overlap=0.12)
    assert len(large_groups) == 2
    assert sorted(len(g) for g in large_groups) == [65, 65]


def test_unsorted_ms1_nan_targets_mzxml_and_profile_ms2_parity(tmp_path, monkeypatch):
    import gzip
    from conftest import mzxml_scan, write_mzxml

    # Out-of-order MS1 RTs + NaN/invalid targets + .mzML.gz
    specs = [
        mzml_spectrum(1, 10.0, [200.1], [100.0], level=1, polarity="positive"),
        mzml_spectrum(2, 12.0, [200.1], [500.0], level=1, polarity="positive"),
        mzml_spectrum(3, 11.0, [200.1], [300.0], level=1, polarity="positive"),
        mzml_spectrum(4, 14.0, [200.1], [200.0], level=1, polarity="positive"),
        mzml_spectrum(5, 13.0, [200.1], [400.0], level=1, polarity="positive"),
        mzml_spectrum(6, 15.0, [200.1], [50.0], level=1, polarity="positive"),
    ]
    mzml = write_mzml(tmp_path / "unsorted.mzML", specs)
    gz_mzml = tmp_path / "unsorted.mzML.gz"
    gz_mzml.write_bytes(gzip.compress(mzml.read_bytes()))

    tmz = np.array([200.1, np.nan, 200.1, 200.1])
    trad = np.array([0.01, 0.01, -0.01, 0.01])
    tr0 = np.array([10.0, np.nan, 10.0, 20.0])
    tr1 = np.array([15.0, 15.0, 15.0, 10.0])

    for path in (mzml, gz_mzml):
        monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
        res_nat = extract_targeted_eics(path, "positive", tmz, trad, tr0, tr1)
        monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
        res_py = extract_targeted_eics(path, "positive", tmz, trad, tr0, tr1)
        for a, b in zip(res_nat, res_py):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert abs(res_nat[1][0] - 1475.0) < 1e-9
        assert res_nat[0][1] == 0.0 and res_nat[0][2] == 0.0 and res_nat[0][3] == 0.0

    # Nested mzXML and mzXML.gz parity for both targeted EIC and MS2 lookup
    ms2_child = mzxml_scan(
        2,
        10.2,
        [85.05, 115.08, 155.10],
        [300.0, 800.0, 600.0],
        level=2,
        polarity="+",
        precursor='<precursorMz precursorScanNum="1">200.1</precursorMz>',
    )
    scans = [
        mzxml_scan(1, 10.0, [200.1, 300.2], [1000.0, 500.0], level=1, polarity="+", nested=ms2_child),
        mzxml_scan(3, 11.0, [200.1, 300.2], [4000.0, 600.0], level=1, polarity="+"),
        mzxml_scan(4, 12.0, [200.1, 300.2], [1500.0, 400.0], level=1, polarity="+"),
    ]
    for fname in ("nested.mzXML", "nested.mzXML.gz"):
        mx = write_mzxml(tmp_path / fname, scans)
        monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
        rc = extract_targeted_eics(
            mx, "positive", np.array([200.1]), np.array([0.01]), np.array([9.0]), np.array([13.0])
        )
        m2_c = read_ms2_spectra_by_index(mx, [1])
        monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
        rp = extract_targeted_eics(
            mx, "positive", np.array([200.1]), np.array([0.01]), np.array([9.0]), np.array([13.0])
        )
        m2_p = read_ms2_spectra_by_index(mx, [1])
        for a, b in zip(rc, rp):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(m2_c[1].mz, m2_p[1].mz, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(m2_c[1].intensity, m2_p[1].intensity, rtol=1e-12, atol=1e-12)


def test_msp_parser_header_variants_quoted_peaks_and_no_exactmass_fallback(tmp_path):
    from masscubex.annotation import load_msms_library

    msp = tmp_path / "nist_like.msp"
    msp.write_text(
        "Name: Valid_Entry\n"
        "Precursor_m/z: 201.1073\n"
        "ExactMass: 200.1000\n"
        "Ion Mode: Positive\n"
        "Precursor Type: [M+H]+\n"
        "InChI Key: AAAAAAAAAAAAAA-BBBBBBBBBB-N\n"
        "Num Peaks: 3\n"
        '85.0500 300.0 "C4H5O2+; 10 20"\n'
        '115.0800 800.0 "C6H11O2+; 30 40"\n'
        "155.1000 1000.0\n\n"
        "Name: Neutral_ExactMass_Only\n"
        "ExactMass: 200.1000\n"
        "Ion Mode: Positive\n"
        "Num Peaks: 3\n"
        "85.05 300\n115.08 800\n155.10 1000\n",
        encoding="utf-8",
    )
    lib = load_msms_library(msp)
    pos = lib.by_polarity.get("positive", [])
    assert len(pos) == 1
    assert pos[0].name == "Valid_Entry"
    assert abs(pos[0].precursor_mz - 201.1073) < 1e-6
    assert pos[0].inchikey == "AAAAAAAAAAAAAA-BBBBBBBBBB-N"
    assert pos[0].mz.size == 3


def test_stats_all_zero_excluded_from_fdr_and_constant_groups_zero_warnings():
    import warnings
    from masscubex.stats import compute_group_statistics

    mat = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 100.0, 100.0, 100.0],
            [10.0, 12.0, 11.0, 100.0, 110.0, 95.0],
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cols, _ = compute_group_statistics(
            mat, groups=["A", "A", "A", "B", "B", "B"], sample_types=["sample"] * 6
        )
    assert len(caught) == 0
    assert cols["stats_p_value"][0] is None and cols["stats_q_value"][0] is None
    assert cols["stats_p_value"][1] is None and cols["stats_nonparam_p_value"][1] is not None
    # With only 1 valid parametric test (row 2), BH q-value == p-value (not diluted by row 0!)
    assert abs(cols["stats_q_value"][2] - cols["stats_p_value"][2]) < 1e-12


def test_standalone_cli_subcommands_align_normalize_annotate_stats_and_workflow_istd(tmp_path):
    peaks = [
        (200.1000, 30.0, 8000.0, "positive"),
        (300.2000, 60.0, 6000.0, "positive"),
        (400.3000, 90.0, 5000.0, "positive"),
    ]
    ms2 = [
        (30.1, 200.1000, "positive", [85.05, 115.08, 155.10, 182.09], [300.0, 800.0, 1000.0, 400.0]),
    ]
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    ex_dir = tmp_path / "ex"
    ex_dir.mkdir()
    cfg_ex = Config(auto_tune=False, include_peak_area=True, include_ion_relations=True)
    for i, scale in enumerate((1.0, 1.1, 2.0, 2.2), 1):
        p_s = [(m, r, h * scale, pol) for m, r, h, pol in peaks]
        raw_p = _make_synthetic_mzml(raw_dir / f"s{i}.mzML", p_s, ms2_events=ms2)
        process_file(raw_p, ex_dir / f"s{i}.features.parquet", config=cfg_ex)

    st_path = tmp_path / "samples.csv"
    st_path.write_text(
        "sample_id,sample_type,group\ns1,sample,ctrl\ns2,sample,ctrl\ns3,sample,treat\ns4,sample,treat\n",
        encoding="utf-8",
    )
    msp_path = tmp_path / "lib.msp"
    msp_path.write_text(
        "Name: Std_A\nPrecursorMZ: 200.1000\nIon_mode: P\nNum Peaks: 4\n"
        "85.05 300\n115.08 800\n155.10 1000\n182.09 400\n",
        encoding="utf-8",
    )

    study_dir = tmp_path / "standalone_study"
    assert cli_main(["align", str(ex_dir), "-o", str(study_dir), "--rt-correction", "none"]) == 0
    assert (
        cli_main(
            [
                "normalize",
                str(study_dir),
                "--method",
                "istd",
                "--istd-features",
                "1",
                "--no-qc-rlsc",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "annotate",
                str(study_dir),
                "--msms-library",
                str(msp_path),
                "--match-logic",
                "all",
            ]
        )
        == 0
    )
    assert cli_main(["stats", str(study_dir), "--sample-table", str(st_path)]) == 0

    ft_rows = pq.read_table(study_dir / "aligned_features.parquet").to_pylist()
    assert any(r["annotation_name"] == "Std_A" for r in ft_rows)
    assert all(r["stats_test"] == "welch_t" for r in ft_rows)
    assert "msi_level" not in pq.read_table(study_dir / "aligned_features.parquet").column_names

    # Verify workflow CLI supports --norm-method istd --istd-features
    wf_istd = tmp_path / "wf_istd"
    assert (
        cli_main(
            [
                "workflow",
                str(ex_dir),
                "-o",
                str(wf_istd),
                "--from-extracted",
                "--no-gapfill",
                "--norm-method",
                "istd",
                "--istd-features",
                "1",
                "--no-qc-rlsc",
            ]
        )
        == 0
    )
    assert (wf_istd / "aligned_features.parquet").is_file()


def test_alignment_ms2_veto_and_disjoint_merge_guard(tmp_path):
    # File 1: Isomer A (40s) + Isomer B (45s); File 2: two peaks at 42s (B) and 43s (novel Isomer C)
    # File 2's Isomer C (43s) has MS2 completely contradicting BOTH A and B -> must NOT merge into A or B!
    f1 = _make_synthetic_mzml(
        tmp_path / "m1.mzML",
        peaks=[
            (250.1000, 40.0, 8000.0, "positive"),
            (250.1000, 45.0, 7500.0, "positive"),
            (180.0500, 20.0, 5000.0, "positive"),
        ],
        sigma=0.8,
        ms2_events=[
            (40.1, 250.1000, "positive", [80.05, 120.08, 160.10], [500.0, 900.0, 700.0]),
            (45.1, 250.1000, "positive", [95.05, 145.08, 210.10], [600.0, 850.0, 750.0]),
        ],
    )
    f2 = _make_synthetic_mzml(
        tmp_path / "m2.mzML",
        peaks=[
            (250.1000, 41.5, 7000.0, "positive"),  # Isomer C (distinct MS2!)
            (180.0500, 20.0, 5000.0, "positive"),
        ],
        sigma=0.8,
        ms2_events=[
            (41.6, 250.1000, "positive", [71.03, 133.09, 199.14], [700.0, 800.0, 650.0]),
        ],
    )
    ex_dir = tmp_path / "ex_veto"
    ex_dir.mkdir()
    cfg = Config(auto_tune=False, include_peak_area=True, include_ion_relations=True)
    p1 = ex_dir / "m1.features.parquet"
    p2 = ex_dir / "m2.features.parquet"
    process_file(f1, p1, config=cfg)
    process_file(f2, p2, config=cfg)

    out_dir = tmp_path / "al_veto"
    align_inputs(
        [p1, p2],
        out_dir,
        config=AlignConfig(
            cohort_mode="polarity",
            rt_correction="none",
            rt_tol_seconds=6.0,
            min_samples=1,
            ms2_isomer_disambiguation=True,
        ),
    )
    iso_rows = [
        r
        for r in pq.read_table(out_dir / "aligned_features.parquet").to_pylist()
        if abs(r["mz"] - 250.1) < 0.01
    ]
    # All 3 distinct MS2 isomers (A, B, C) must stay separate (never collapsed by Step 2 or Step 3 merge!)
    assert len(iso_rows) == 3
    assert all(r["detected_count"] == 1 for r in iso_rows)


def test_pif_purity_weighted_best_ms2_parity_and_chimeric_rejection(tmp_path, monkeypatch):
    # Target m/z 300.1000 peaks at RT=50s (width sigma=3s).
    # Contaminant m/z 300.3500 (inside +/-0.5 Da isolation window!) peaks at RT=50s with 4x height.
    # - Scan A at RT=45.5s (clean front shoulder): target ~2000, contaminant ~150 => PIF ~0.93, frag sum ~2000
    # - Scan B at RT=50.0s (chimeric apex): target ~8000, contaminant ~32000 => PIF ~0.20, frag sum ~15000 (from chimera!)
    # purity_weighted MUST pick clean Scan A over chimeric Scan B, and C++17 == pure-Python bit-for-bit!
    rt_grid = np.arange(30.0, 70.0, 1.0, dtype=np.float64)
    spectra = []
    scan_num = 1
    events: list[tuple[float, int, Any]] = [(float(rt), 0, None) for rt in rt_grid]
    events.append(
        (
            45.4,
            1,
            (
                300.1000,
                [85.05, 115.08, 155.10, 182.09, 210.12],
                [300.0, 400.0, 500.0, 450.0, 350.0],
            ),
        )
    )
    events.append(
        (
            50.4,
            1,
            (
                300.1000,
                [72.04, 85.05, 115.08, 130.09, 155.10, 182.09, 240.15],
                [4000.0, 1000.0, 1500.0, 3500.0, 2000.0, 1000.0, 2000.0],
            ),
        )
    )
    events.sort(key=lambda x: (x[0], x[1]))

    for rt, kind, payload in events:
        if kind == 0:
            mzs = [110.0, 210.0, 310.0, 410.0]
            ints = [5.0, 5.0, 5.0, 5.0]
            v_tgt = float(_gaussian_peak(rt, 50.0, 3.0, 8000.0))
            v_iso = 0.15 * v_tgt  # own 13C M+1 isotope at +1.003355 Da
            v_con = float(_gaussian_peak(rt, 50.5, 1.5, 32000.0))  # co-eluting chimera at +0.25 Da!
            if v_tgt >= 10.0:
                mzs.append(300.1000)
                ints.append(v_tgt)
            if v_iso >= 10.0:
                mzs.append(301.103355)
                ints.append(v_iso)
            if v_con >= 10.0:
                mzs.append(300.3500)
                ints.append(v_con)
            ord_m = np.argsort(mzs)
            spectra.append(
                mzml_spectrum(scan_num, rt, [mzs[i] for i in ord_m], [ints[i] for i in ord_m], level=1, polarity="positive")
            )
        else:
            pmz, fmzs, fints = payload
            prec = (
                '<precursorList count="1"><precursor>'
                "<isolationWindow>"
                f'<cvParam accession="MS:1000827" value="{pmz}"/>'
                '<cvParam accession="MS:1000828" value="0.5"/>'
                '<cvParam accession="MS:1000829" value="1.2"/>'
                "</isolationWindow>"
                '<selectedIonList count="1"><selectedIon>'
                f'<cvParam accession="MS:1000744" value="{pmz}"/>'
                "</selectedIon></selectedIonList>"
                "</precursor></precursorList>"
            )
            spectra.append(mzml_spectrum(scan_num, rt, fmzs, fints, level=2, polarity="positive", precursor=prec))
        scan_num += 1

    mzml = write_mzml(tmp_path / "pif_test.mzML", spectra)
    cfg = Config(auto_tune=False, best_ms2="purity_weighted")
    out_nat = tmp_path / "nat.features.parquet"
    out_py = tmp_path / "py.features.parquet"

    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    process_file(mzml, out_nat, config=cfg)
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    process_file(mzml, out_py, config=cfg)
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)

    r_nat = pq.read_table(out_nat).to_pylist()
    r_py = pq.read_table(out_py).to_pylist()
    assert r_nat == r_py

    tgt_rows = [r for r in r_nat if abs(r["mz"] - 300.1) < 0.01]
    assert len(tgt_rows) == 1
    row = tgt_rows[0]
    # Clean shoulder scan (PIF > 0.85, ignoring own 13C M+1 inside upper=+1.2 Da window!) must win over chimeric apex!
    assert row["best_ms2_precursor_purity"] is not None
    assert row["best_ms2_precursor_purity"] > 0.85
    assert row["best_ms2_peak_count"] == 5  # clean Scan A (5 peaks), NOT chimeric Scan B (7 peaks)


def test_pif_pipelined_precursor_ref_and_m2_isotope_trigger_rejection(tmp_path, monkeypatch):
    # Regression guard for Thermo Orbitrap Exploris 480 real-world behavior:
    # 1. Pipelined MS2 whose spectrumRef points 2 MS1 cycles earlier must STILL use the immediately
    #    preceding MS1 for bracketing PIF (not drop prev_ms1 and fall to 0 on peak tails).
    # 2. M+2 isotope-triggered MS2 (isolation_target_mz = pmz + 2.006 Da, lo=hi=1.0 Da) must NOT be
    #    silently recentered onto M0; it must get PIF=0 so a true M0-centered MS2 scan wins!
    rt_grid = np.arange(30.0, 65.0, 1.0, dtype=np.float64)
    spectra = []
    scan_num = 1
    events: list[tuple[float, int, Any]] = [(float(rt), 0, None) for rt in rt_grid]
    # Scan A (RT=45.4, pipelined ref pointing 2 MS1 scans earlier!): M0-centered clean scan
    events.append(
        (
            45.4,
            1,
            (
                "scan=10",  # 2+ MS1 scans earlier than preceding MS1!
                350.2000,
                350.2000,
                [85.05, 115.08, 155.10, 182.09],
                [400.0, 600.0, 500.0, 450.0],
            ),
        )
    )
    # Scan B (RT=50.4, huge fragment sum, but quadrupole isolated M+2 at 352.206 +-1.0 Da!):
    events.append(
        (
            50.4,
            1,
            (
                "scan=15",
                350.2000,
                352.2060,
                [86.05, 117.09, 157.11, 184.10, 212.13, 250.15],
                [4000.0, 6000.0, 5000.0, 4500.0, 3000.0, 2500.0],
            ),
        )
    )
    events.sort(key=lambda x: (x[0], x[1]))

    for rt, kind, payload in events:
        if kind == 0:
            mzs = [110.0, 210.0, 410.0]
            ints = [5.0, 5.0, 5.0]
            v = float(_gaussian_peak(rt, 50.0, 3.0, 10000.0))
            if v >= 10.0:
                mzs.extend([350.2000, 352.2060])
                ints.extend([v, 0.25 * v])
            ord_m = np.argsort(mzs)
            spectra.append(
                mzml_spectrum(scan_num, rt, [mzs[i] for i in ord_m], [ints[i] for i in ord_m], level=1, polarity="positive")
            )
        else:
            pref, pmz, iso_tgt, fmzs, fints = payload
            prec = (
                f'<precursorList count="1"><precursor spectrumRef="{pref}">'
                "<isolationWindow>"
                f'<cvParam accession="MS:1000827" value="{iso_tgt}"/>'
                '<cvParam accession="MS:1000828" value="1.0"/>'
                '<cvParam accession="MS:1000829" value="1.0"/>'
                "</isolationWindow>"
                '<selectedIonList count="1"><selectedIon>'
                f'<cvParam accession="MS:1000744" value="{pmz}"/>'
                "</selectedIon></selectedIonList>"
                "</precursor></precursorList>"
            )
            spectra.append(mzml_spectrum(scan_num, rt, fmzs, fints, level=2, polarity="positive", precursor=prec))
        scan_num += 1

    mzml = write_mzml(tmp_path / "pif_exploris.mzML", spectra)
    cfg = Config(auto_tune=False, best_ms2="purity_weighted")
    out_nat = tmp_path / "nat_exp.features.parquet"
    out_py = tmp_path / "py_exp.features.parquet"

    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    process_file(mzml, out_nat, config=cfg)
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    process_file(mzml, out_py, config=cfg)
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)

    r_nat = pq.read_table(out_nat).to_pylist()
    r_py = pq.read_table(out_py).to_pylist()
    assert r_nat == r_py

    tgt = [r for r in r_nat if abs(r["mz"] - 350.2) < 0.01]
    assert len(tgt) == 1
    assert tgt[0]["best_ms2_peak_count"] == 4  # M0-centered Scan A beats M+2-centered Scan B!
    assert tgt[0]["best_ms2_precursor_purity"] is not None
    assert tgt[0]["best_ms2_precursor_purity"] > 0.90


def test_alignment_1vs1_ms2_veto_charge_guard_and_cohorting_no_mz_range_gate(tmp_path):
    # 1. 1-vs-1 MS2 contradiction veto (Isomer A only in f1 at 40s, Isomer B only in f2 at 43.5s)
    f1 = _make_synthetic_mzml(
        tmp_path / "iso_a.mzML",
        peaks=[(250.1000, 40.0, 8000.0, "positive"), (180.0500, 20.0, 5000.0, "positive")],
        sigma=0.9,
        ms2_events=[(40.1, 250.1000, "positive", [80.05, 120.08, 160.10], [500.0, 900.0, 700.0])],
    )
    f2 = _make_synthetic_mzml(
        tmp_path / "iso_b.mzML",
        peaks=[(250.1000, 43.5, 7500.0, "positive"), (180.0500, 20.0, 5000.0, "positive")],
        sigma=0.9,
        ms2_events=[(43.6, 250.1000, "positive", [71.03, 133.09, 199.14], [700.0, 800.0, 650.0])],
    )
    ex = tmp_path / "ex_1v1"
    ex.mkdir()
    cfg = Config(auto_tune=False)
    p1, p2 = ex / "a.features.parquet", ex / "b.features.parquet"
    process_file(f1, p1, config=cfg)
    process_file(f2, p2, config=cfg)
    out = tmp_path / "al_1v1"
    align_inputs(
        [p1, p2],
        out,
        config=AlignConfig(cohort_mode="polarity", rt_correction="none", rt_tol_seconds=6.0, min_samples=1),
    )
    iso = [r for r in pq.read_table(out / "aligned_features.parquet").to_pylist() if abs(r["mz"] - 250.1) < 0.01]
    assert len(iso) == 2
    assert all(r["detected_count"] == 1 for r in iso)

    # 2. Charge guard: z=1 and z=2 at same m/z & RT must NEVER merge!
    t_z1 = _write_feature_parquet(
        tmp_path / "z1.features.parquet", [{"mz": 300.1000, "rt": 50.0, "h": 5000.0, "charge": 1}]
    )
    t_z2 = _write_feature_parquet(
        tmp_path / "z2.features.parquet", [{"mz": 300.1000, "rt": 50.1, "h": 5000.0, "charge": 2}]
    )
    out_z = tmp_path / "al_z"
    align_inputs([t_z1, t_z2], out_z, config=AlignConfig(cohort_mode="polarity", rt_correction="none", min_samples=1))
    assert pq.read_table(out_z / "aligned_features.parquet").num_rows == 2

    # 3. Auto cohorting without m/z-range gating keeps AcquireX/GPF sub-range scans with full-scan cohort
    rng = np.random.default_rng(11)
    full_m = np.linspace(100.0, 900.0, 200)
    full_r = rng.uniform(20.0, 580.0, 200)
    sub_mask = (full_m >= 100.0) & (full_m <= 350.0)
    gpf_tables = [
        _write_feature_parquet(
            tmp_path / f"full_{i}.features.parquet",
            [{"mz": float(m), "rt": float(r)} for m, r in zip(full_m, full_r)],
        )
        for i in range(3)
    ]
    gpf_tables.append(
        _write_feature_parquet(
            tmp_path / "gpf_low.features.parquet",
            [{"mz": float(m), "rt": float(r)} for m, r in zip(full_m[sub_mask], full_r[sub_mask])],
        )
    )
    res_gpf = partition_cohorts(gpf_tables, cohort_mode="auto")
    assert len(res_gpf.cohorts) == 1
    assert len(res_gpf.cohorts[0].slices) == 4


def test_gapfill_profile_edge_clip_and_noise_rejection_parity(tmp_path, monkeypatch):
    # Profile MS1 mzML with:
    # - Peak 1 at m/z 200.1, RT=30s (genuine Gaussian peak, 5+ scans)
    # - Peak 2 at m/z 300.2, RT=67s (neighboring isomer outside target window [56..64], whose tail climbs at edge 64s!)
    # - 1-scan random noise spike at m/z 400.3, RT=45s
    # - Pure continuous profile baseline = 15.0 everywhere (must NOT create fake positive gapfill!)
    rt_grid = np.arange(20.0, 80.0, 1.0, dtype=np.float64)
    mz_axis = np.concatenate(
        [
            np.linspace(199.95, 200.25, 61),
            np.linspace(299.95, 300.45, 81),
            np.linspace(400.15, 400.45, 61),
            np.linspace(499.85, 500.15, 61),
        ]
    )
    spectra = []
    for s_idx, rt in enumerate(rt_grid, 1):
        y = np.full_like(mz_axis, 15.0)  # flat profile continuum baseline!
        # Real peak 1 at m/z 200.1, RT=30s
        h1 = float(_gaussian_peak(rt, 30.0, 2.0, 5000.0))
        if h1 > 10.0:
            y += h1 * np.exp(-0.5 * ((mz_axis - 200.1) / 0.008) ** 2)
        # Neighbor isomer at m/z 300.2, RT=67s (climbs monotonically at edge RT=64s!)
        h2 = float(_gaussian_peak(rt, 67.0, 2.5, 9000.0))
        if h2 > 10.0:
            y += h2 * np.exp(-0.5 * ((mz_axis - 300.2) / 0.008) ** 2)
        # 1-scan isolated spike at m/z 400.3, RT=45s
        if rt == 45.0:
            y += 800.0 * np.exp(-0.5 * ((mz_axis - 400.3) / 0.008) ** 2)
        spectra.append(mzml_spectrum(s_idx, float(rt), mz_axis.tolist(), y.tolist(), level=1, mode="profile", polarity="positive"))

    prof_mzml = write_mzml(tmp_path / "prof_gf.mzML", spectra)
    tmz = np.array([200.1, 300.2, 400.3, 500.0])
    trad = np.array([0.01, 0.01, 0.01, 0.01])
    tr0 = np.array([25.0, 56.0, 41.0, 35.0])
    tr1 = np.array([35.0, 64.0, 49.0, 45.0])

    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    nat = extract_targeted_eics(prof_mzml, "positive", tmz, trad, tr0, tr1)
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    py = extract_targeted_eics(prof_mzml, "positive", tmz, trad, tr0, tr1)
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)

    for a, b in zip(nat, py):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)

    h, area, apex_rt, sc, ws, noise, edge = nat
    # Target 0 (real peak): interior, sc >= 5, high height, not edge-clipped
    assert h[0] > 4500.0 and sc[0] >= 5 and not bool(edge[0])
    # Target 1 (neighbor isomer climbing at edge RT=64): flagged as edge_clipped!
    assert bool(edge[1]) is True
    # Target 2 (1-scan spike): sc == 1 (rejected by min_scans >= 2!)
    assert int(sc[2]) == 1
    # Target 3 (pure flat profile continuum = 15.0): centroided away -> height == 0.0!
    assert h[3] == 0.0 and int(sc[3]) == 0


def test_post_gapfill_group_study_cl_m2_isotope_blank_fc_and_stats_filters(tmp_path):
    from masscubex import GroupConfig, StatsConfig, group_study

    rng = np.random.default_rng(55)
    # 2 blanks + 4 ctrl + 4 treat samples; plant:
    # - Chlorinated compound: [M+H]+ = 300.0500, 37Cl M+2 = 302.04705 (ratio ~0.32), [M+Na]+ = 322.03194
    # - Blank contaminant at m/z 250.1000 (high in blanks AND samples => blank_fold_change ~ 1.0)
    tables = []
    meta_rows = []
    for j in range(10):
        if j < 2:
            stype, grp, conc, blk = "blank", "", 0.0, 5000.0
        elif j < 6:
            stype, grp, conc, blk = "sample", "ctrl", float(rng.uniform(800, 1200)), 5200.0
        else:
            stype, grp, conc, blk = "sample", "treat", float(rng.uniform(8000, 12000)), 5100.0
        rows = [{"mz": 250.1000, "rt": 40.0, "h": blk, "polarity": "positive"}]
        if conc > 0.0:
            rows.extend(
                [
                    {"mz": 300.05000, "rt": 80.0, "h": conc, "polarity": "positive"},
                    {"mz": 302.04705, "rt": 80.05, "h": conc * 0.32, "polarity": "positive"},
                    {"mz": 322.03194, "rt": 80.02, "h": conc * 0.60, "polarity": "positive"},
                ]
            )
        sid = f"S{j:02d}"
        tables.append(_write_feature_parquet(tmp_path / f"{sid}.features.parquet", rows))
        meta_rows.append((sid, stype, grp))

    st_path = tmp_path / "st.csv"
    with st_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "sample_type", "group"])
        w.writerows(meta_rows)

    study_dir = tmp_path / "study_cl"
    align_inputs(
        tables,
        study_dir,
        sample_table=st_path,
        config=AlignConfig(cohort_mode="polarity", rt_correction="none", refine_ion_network=False),
    )
    grp_res = group_study(study_dir, config=GroupConfig(use_ms2_isf=False))
    assert grp_res["results"][0]["isotope_features"] >= 1
    assert grp_res["results"][0]["blank_contaminant_fc_lt_3"] == 1

    ft = {round(r["mz"], 2): r for r in pq.read_table(study_dir / "aligned_features.parquet").to_pylist()}
    assert ft[250.10]["blank_fold_change"] < 2.0
    assert ft[300.05]["blank_fold_change"] is None
    assert ft[300.05]["adduct"] == "[M+H]+" and ft[300.05]["adduct_evidence"] == "clique"
    assert ft[322.03]["adduct"] == "[M+Na]+" and ft[322.03]["adduct_evidence"] == "clique"
    assert ft[302.05]["is_isotope"] is True and ft[302.05]["isotope_state"] == "M+2"

    # Run stats with blank filter + exclude_redundant_ions + explicit control_group="treat" (flips log2_fc sign!)
    st_res = stats_study(
        study_dir,
        config=StatsConfig(
            control_group="treat",
            min_blank_fold_change=3.0,
            exclude_redundant_ions=True,
        ),
    )
    assert st_res["results"][0]["features_passing_filters"] == 2  # excludes blank (250.1) + M+2 isotope (302.05)
    ft2 = {round(r["mz"], 2): r for r in pq.read_table(study_dir / "aligned_features.parquet").to_pylist()}
    assert ft2[250.10]["stats_p_value"] is None
    assert ft2[302.05]["stats_p_value"] is None
    assert ft2[300.05]["stats_log2_fc"] < -2.0  # ctrl - treat < 0 when control_group="treat"


def test_stage2_cpp17_vs_pure_python_parity(tmp_path, monkeypatch):
    """Verify exact numerical parity between C++17 Stage 2 kernels and pure-Python fallback."""
    from masscubex.annotation import annotate_study, load_msms_library
    from masscubex.ion_network import GroupConfig, group_study
    from masscubex.native_pipeline import native_available
    from masscubex.normalization import apply_qc_rlsc
    from masscubex.stats import StatsConfig, compute_group_statistics
    from masscubex.study_gapfill import GapFillConfig, gapfill_study

    if not native_available():
        pytest.skip("Native C++17 extension not available")

    # 1. Build realistic multi-sample dataset (2 batches, QCs with drift, blanks, 3 groups, MS2 + adduct/isotope)
    rng = np.random.default_rng(2025)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    ex_dir = tmp_path / "ex"
    ex_dir.mkdir()
    cfg_ex = Config(auto_tune=False, include_peak_area=True, include_ion_relations=True)

    meta_rows = []
    ex_paths = []
    n_samples = 14
    for i in range(n_samples):
        if i in (0, 4, 8, 12):
            stype, grp = "qc", ""
        elif i == 1:
            stype, grp = "blank", ""
        elif i in (2, 3, 5, 6):
            stype, grp = "sample", "ctrl"
        elif i in (7, 9, 10):
            stype, grp = "sample", "low"
        else:
            stype, grp = "sample", "high"
        drift = 1.0 + 0.04 * i
        scale = 1.0 if stype != "sample" else (1.0 if grp == "ctrl" else (2.5 if grp == "low" else 5.0))
        peaks = []
        if stype == "blank":
            peaks.append((190.0500, 25.0, 4000.0, "positive"))
        else:
            base = 6000.0 * scale * drift * float(rng.uniform(0.92, 1.08))
            peaks.extend(
                [
                    (190.0500, 25.0, 4100.0, "positive"),
                    (300.1000, 50.0, base, "positive"),
                    (301.10335, 50.04, base * 0.14, "positive"),
                    (322.08194, 50.02, base * 0.65, "positive"),
                    (410.2000, 75.0, 5000.0 * drift * float(rng.uniform(0.9, 1.1)), "positive"),
                ]
            )
        ms2 = (
            [
                (50.1, 300.1000, "positive", [85.05, 115.08, 155.10, 210.12], [350.0, 800.0, 1000.0, 450.0]),
            ]
            if stype != "blank"
            else []
        )
        sid = f"S{i:02d}"
        raw_p = _make_synthetic_mzml(raw_dir / f"{sid}.mzML", peaks, ms2_events=ms2)
        ex_p = ex_dir / f"{sid}.features.parquet"
        process_file(raw_p, ex_p, config=cfg_ex)
        ex_paths.append(ex_p)
        meta_rows.append((sid, stype, grp, "B1", i + 1))

    st_path = tmp_path / "sample_table.csv"
    with st_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "sample_type", "group", "batch", "injection_order"])
        w.writerows(meta_rows)

    msp_path = tmp_path / "parity_lib.msp"
    msp_path.write_text(
        "Name: Parity_Std\nPrecursorMZ: 300.1000\nIon_mode: P\nPrecursor_type: [M+H]+\n"
        "Formula: C16H17NO5\nNum Peaks: 4\n"
        "85.05 350\n115.08 800\n155.10 1000\n210.12 450\n\n"
        "Name: Decoy_Neg\nPrecursorMZ: 300.1000\nIon_mode: N\nNum Peaks: 4\n"
        "85.05 350\n115.08 800\n155.10 1000\n210.12 450\n",
        encoding="utf-8",
    )
    mgf_path = tmp_path / "parity_lib.mgf"
    mgf_path.write_text(
        "BEGIN IONS\nTITLE=Parity_MGF\nPEPMASS=300.1000\nCHARGE=1+\n"
        "85.05 350\n115.08 800\n155.10 1000\n210.12 450\nEND IONS\n",
        encoding="utf-8",
    )

    def _run_full(out_dir: Path) -> dict[str, Any]:
        disc = partition_cohorts(ex_paths, cohort_mode="auto")
        align_inputs(
            ex_paths,
            out_dir,
            sample_table=st_path,
            config=AlignConfig(cohort_mode="auto", rt_correction="cv_gated"),
        )
        gapfill_study(out_dir, config=GapFillConfig(workers=2))
        group_study(out_dir, config=GroupConfig(use_ms2_isf=True))
        normalize_study(out_dir, config=NormalizeConfig(method="pqn", qc_rlsc=True))
        annotate_study(out_dir, msms_library=msp_path)
        stats_study(out_dir, config=StatsConfig())
        lib_mgf = load_msms_library(mgf_path)
        return {
            "n_cohorts": len(disc.cohorts),
            "features": pq.read_table(out_dir / "aligned_features.parquet").to_pylist(),
            "obs": pq.read_table(out_dir / "aligned_observations.parquet").to_pylist(),
            "samples": pq.read_table(out_dir / "samples.parquet").to_pylist(),
            "mgf_count": len(lib_mgf.pmz_sorted.get("positive", [])),
        }

    # Native C++17 run
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    res_cpp = _run_full(tmp_path / "out_cpp")

    # Pure-Python reference run
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    res_py = _run_full(tmp_path / "out_py")

    assert res_cpp["n_cohorts"] == res_py["n_cohorts"] == 1
    assert res_cpp["mgf_count"] == res_py["mgf_count"] == 1
    assert len(res_cpp["features"]) == len(res_py["features"])
    assert len(res_cpp["obs"]) == len(res_py["obs"])

    for rc, rp in zip(res_cpp["features"], res_py["features"]):
        assert abs(rc["mz"] - rp["mz"]) < 1e-5
        assert abs(rc["rt_seconds"] - rp["rt_seconds"]) < 0.02
        assert rc["detected_count"] == rp["detected_count"]
        assert rc["gapfilled_count"] == rp["gapfilled_count"]
        assert rc["adduct"] == rp["adduct"]
        assert rc["is_isotope"] == rp["is_isotope"]
        assert rc["annotation_name"] == rp["annotation_name"]
        assert rc["rlsc_applied"] == rp["rlsc_applied"]
        for col in (
            "qc_rsd_before",
            "qc_rsd_after",
            "annotation_entropy_similarity",
            "annotation_cosine_similarity",
            "stats_p_value",
            "stats_q_value",
            "stats_nonparam_p_value",
            "stats_nonparam_q_value",
        ):
            vc, vp = rc[col], rp[col]
            if vc is None or vp is None:
                assert vc is None and vp is None, f"Mismatch on {col}: {vc} vs {vp}"
            else:
                assert abs(vc - vp) < 1e-4, f"Drift on {col}: {vc} vs {vp}"

    # Direct kernel parity: QC-RLSC + 2-group Welch-t/Mann-Whitney + 3-group ANOVA/Kruskal-Wallis
    mat_test = rng.uniform(100.0, 5000.0, size=(30, 12))
    mat_test[:10, 6:] *= 4.0
    mat_test[25, :] = 0.0
    stypes_12 = ["qc", "sample", "sample", "qc", "sample", "sample", "qc", "sample", "sample", "qc", "sample", "sample"]
    orders_12 = list(range(1, 13))
    batches_12 = ["B1"] * 12
    groups_2 = [None, "A", "A", None, "A", "A", None, "B", "B", None, "B", "B"]

    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    c_mat_cpp, c_cols_cpp, _ = apply_qc_rlsc(
        mat_test, sample_types=stypes_12, injection_orders=orders_12, batches=batches_12
    )
    s2_cpp, _ = compute_group_statistics(mat_test, groups=groups_2, sample_types=stypes_12)

    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    c_mat_py, c_cols_py, _ = apply_qc_rlsc(
        mat_test, sample_types=stypes_12, injection_orders=orders_12, batches=batches_12
    )
    s2_py, _ = compute_group_statistics(mat_test, groups=groups_2, sample_types=stypes_12)

    np.testing.assert_allclose(c_mat_cpp, c_mat_py, rtol=1e-9, atol=1e-9)
    assert c_cols_cpp["rlsc_applied"] == c_cols_py["rlsc_applied"]
    for col in ("stats_p_value", "stats_q_value", "stats_nonparam_p_value", "stats_log2_fc"):
        for vc, vp in zip(s2_cpp[col], s2_py[col]):
            if vc is None or vp is None:
                assert vc is None and vp is None
            else:
                assert abs(vc - vp) < 1e-6, f"2-group parity mismatch on {col}: {vc} vs {vp}"


def test_stage1_extract_then_stage2_study_and_archive_metadata_raw_root(tmp_path):
    """Verify decoupled Stage 1 (extract) -> Stage 2 (study) and archive .metadata.json + --raw-root."""
    import shutil
    from masscubex import StudyConfig, run_study

    raw_root = tmp_path / "raw_repo"
    rel_dir = Path("massive/DS0001/batch1")
    (raw_root / rel_dir).mkdir(parents=True)

    peaks_base = [
        (200.1000, 30.0, 8000.0, "positive"),
        (222.08194, 30.02, 4800.0, "positive"),
        (350.2000, 60.0, 6000.0, "positive"),
    ]
    ms2_base = [
        (30.1, 200.1000, "positive", [85.05, 115.08, 155.10, 182.09], [300.0, 800.0, 1000.0, 400.0]),
    ]
    raw_files = []
    for i in range(1, 5):
        # Omit m/z 350.2 from file 4's high intensity (still weak peak in raw) so gapfill fires cleanly
        p_i = [
            (m, r, (h * (1.0 + 0.1 * i)) if not (i == 4 and m > 300) else 25.0, pol)
            for m, r, h, pol in peaks_base
        ]
        rp = _make_synthetic_mzml(raw_root / rel_dir / f"sample_{i:02d}.mzML", p_i, ms2_events=ms2_base)
        raw_files.append(rp)

    # Stage 1: run masscubex extract with NEW defaults (no --include-peak-area needed!)
    ex_dir = tmp_path / "stage1_out"
    assert cli_main(["extract", str(raw_root), "-o", str(ex_dir), "--no-auto-tune"]) == 0
    extracted_parquets = sorted(ex_dir.rglob("*.features.parquet"))
    assert len(extracted_parquets) == 4
    first_cols = set(pq.read_schema(extracted_parquets[0]).names)
    assert {"peak_height", "peak_area", "gaussian_similarity"} <= first_cols

    # Package as public-archive layout: <hash>.parquet + <hash>.metadata.json with deleted temp input.path
    # and permanent archive_source.relative_path, plus a catalog files.parquet that must be ignored!
    arch_dir = tmp_path / "archive_out"
    (arch_dir / "bundles").mkdir(parents=True)
    pq.write_table(pq.read_table(extracted_parquets[0]).slice(0, 1), arch_dir / "files.parquet")
    for idx, src_pq in enumerate(extracted_parquets, 1):
        sc = json.loads(Path(str(src_pq) + ".json").read_text(encoding="utf-8"))
        orig_raw = Path(sc["input"]["path"])
        rel_path = orig_raw.relative_to(raw_root).as_posix()
        sc["input"]["path"] = str(tmp_path / "deleted_scratch" / orig_raw.name)
        sc["archive_source"] = {
            "file_id": idx,
            "file_version_id": idx,
            "relative_path": rel_path,
            "path": orig_raw.name,
        }
        prefix = arch_dir / "bundles" / f"deadbeef{idx:04d}"
        shutil.copy2(src_pq, prefix.with_suffix(".parquet"))
        prefix.with_suffix(".metadata.json").write_text(json.dumps(sc), encoding="utf-8")

    msp_path = tmp_path / "lib.msp"
    msp_path.write_text(
        "Name: Archive_Std\nPrecursorMZ: 200.1000\nIon_mode: P\nNum Peaks: 4\n"
        "85.05 300\n115.08 800\n155.10 1000\n182.09 400\n",
        encoding="utf-8",
    )

    # Stage 2 via CLI `masscubex study` with --raw-root (resolves archive relative_path!)
    study_cli_dir = tmp_path / "stage2_cli"
    assert (
        cli_main(
            [
                "study",
                str(arch_dir),
                "-o",
                str(study_cli_dir),
                "--raw-root",
                str(raw_root),
                "--msms-library",
                str(msp_path),
                "--rt-correction",
                "none",
                "--workers",
                "2",
            ]
        )
        == 0
    )
    samples_rows = pq.read_table(study_cli_dir / "samples.parquet").to_pylist()
    assert len(samples_rows) == 4
    # Sample IDs must come from permanent relative_path, NOT opaque archive hash "deadbeef0001"!
    assert sorted(r["sample_id"] for r in samples_rows) == [
        "sample_01",
        "sample_02",
        "sample_03",
        "sample_04",
    ]
    feat_rows = pq.read_table(study_cli_dir / "aligned_features.parquet").to_pylist()
    assert any(r["annotation_name"] == "Archive_Std" for r in feat_rows)
    assert any(r["adduct"] == "[M+Na]+" for r in feat_rows)

    # Stage 2 offline via Python API `run_study` WITHOUT raw_root and run_gapfill=False (Parquet-only!)
    study_offline = tmp_path / "stage2_offline"
    res_off = run_study(
        [arch_dir],
        study_offline,
        config=StudyConfig(
            align_config=AlignConfig(rt_correction="none"),
            run_gapfill=False,
        ),
    )
    assert res_off["stage"] == "study"
    assert res_off["gapfill"] is None
    assert (study_offline / "aligned_features.parquet").is_file()
    off_samples = pq.read_table(study_offline / "samples.parquet").to_pylist()
    assert all(r["source_file"].startswith("massive/DS0001/") for r in off_samples)


# ---------------------------------------------------------------------------
# 11. Scheme 1 Stage 2 Defaults, Quant Isolation & Audit Bug Regression Tests
# ---------------------------------------------------------------------------


def test_align_defaults_min_samples_1_keep_ms2_singletons_and_quant_isolation(tmp_path):
    from masscubex.alignment import align_inputs
    from masscubex.annotation import AnnotateConfig, annotate_study
    from masscubex.normalization import NormalizeConfig, normalize_study
    from masscubex.stats import StatsConfig, stats_study
    from masscubex.study_gapfill import GapFillConfig, gapfill_study

    # Defaults check
    assert AlignConfig().min_samples == 1
    assert AlignConfig().keep_ms2_singletons is True

    # Build 4 samples (2 ctrl, 2 treat):
    # - Feat 1 (200.10): strong MS1 + MS2 in all 4 samples (quant_reliable=True)
    # - Feat 2 (250.20): MS1-only singleton in s1 (dropped when min_samples=2)
    # - Feat 3 (300.30): MS2-bearing singleton with poor_ms1_peak in s1 (KEPT by keep_ms2_singletons=True,
    #                    quant_reliable=False, isolated from stats/PQN, STILL annotated by MS/MS!)
    # - Feat 4 (112.99): persistent_bleed MS2 feature across all 4 samples (quant_reliable=False,
    #                    skipped by cross-sample gapfill, isolated from stats/PQN, STILL annotated!)
    raw_dir = tmp_path / "raw"
    ex_dir = tmp_path / "ex"
    raw_dir.mkdir()
    ex_dir.mkdir()
    for i, scale in enumerate((1.0, 1.1, 3.0, 3.3), 1):
        ms2_ev = [
            (30.1, 200.1000, "positive", [85.05, 115.08, 155.10], [300.0, 800.0, 1000.0]),
            (50.1, 112.9900, "positive", [65.02, 85.04, 95.06], [400.0, 900.0, 700.0]),
        ]
        if i == 1:
            ms2_ev.append(
                (70.1, 300.3000, "positive", [105.05, 145.08, 210.12], [500.0, 900.0, 1000.0])
            )
        raw_p = _make_synthetic_mzml(
            raw_dir / f"s{i}.mzML",
            [(200.1000, 30.0, 5000.0 * scale, "positive")],
            ms2_events=ms2_ev,
        )
        # Write controlled single-file feature table directly so ms1_quant_status tags are exact
        f_rows = [
            {
                "feature_id": 1,
                "mz": 200.1000,
                "rt_apex_seconds": 30.0,
                "rt_start_seconds": 26.0,
                "rt_end_seconds": 34.0,
                "peak_height": 5000.0 * scale,
                "peak_area": 15000.0 * scale,
                "polarity": "positive",
                "charge": 1,
                "adduct": "[M+H]+",
                "isotope_state": "M+0",
                "feature_origin": "ms1_detected",
                "ms1_quant_status": "ms1_detected",
                "ms2_count": 1,
                "best_ms2_spectrum_index": 32,  # will resolve exact index below
                "best_ms2_fragment_intensity": 2100.0,
            },
            {
                "feature_id": 2,
                "mz": 112.9900,
                "rt_apex_seconds": 50.1,
                "rt_start_seconds": 10.0,
                "rt_end_seconds": 90.0,
                "peak_height": None,
                "peak_area": None,
                "polarity": "positive",
                "charge": None,
                "adduct": None,
                "isotope_state": None,
                "feature_origin": "ms2_seeded",
                "ms1_quant_status": "persistent_bleed",
                "ms2_count": 1,
                "best_ms2_spectrum_index": 52,
                "best_ms2_fragment_intensity": 2000.0,
            },
        ]
        # Grab actual MS2 spectrum indices from the generated mzML
        ms2_map = read_ms2_spectra_by_index(raw_p, list(range(300)))
        ms2_by_pmz = {
            round(float(sp.precursor_mz), 2): int(sidx)
            for sidx, sp in ms2_map.items()
            if sp.precursor_mz is not None
        }
        f_rows[0]["best_ms2_spectrum_index"] = ms2_by_pmz[200.10]
        f_rows[1]["best_ms2_spectrum_index"] = ms2_by_pmz[112.99]
        if i == 1:
            f_rows.append(
                {
                    "feature_id": 3,
                    "mz": 250.2000,
                    "rt_apex_seconds": 40.0,
                    "rt_start_seconds": 37.0,
                    "rt_end_seconds": 43.0,
                    "peak_height": 2000.0,
                    "peak_area": 5000.0,
                    "polarity": "positive",
                    "charge": 1,
                    "adduct": None,
                    "isotope_state": None,
                    "feature_origin": "ms1_detected",
                    "ms1_quant_status": "ms1_detected",
                    "ms2_count": 0,
                    "best_ms2_spectrum_index": None,
                    "best_ms2_fragment_intensity": None,
                }
            )
            f_rows.append(
                {
                    "feature_id": 4,
                    "mz": 300.3000,
                    "rt_apex_seconds": 70.1,
                    "rt_start_seconds": 67.0,
                    "rt_end_seconds": 73.0,
                    "peak_height": 120.0,
                    "peak_area": 240.0,
                    "polarity": "positive",
                    "charge": None,
                    "adduct": None,
                    "isotope_state": None,
                    "feature_origin": "ms2_seeded",
                    "ms1_quant_status": "poor_ms1_peak",
                    "ms2_count": 1,
                    "best_ms2_spectrum_index": ms2_by_pmz[300.30],
                    "best_ms2_fragment_intensity": 2400.0,
                }
            )
        pq_path = ex_dir / f"s{i}.features.parquet"
        pq.write_table(pa.Table.from_pylist(f_rows), pq_path)
        (ex_dir / f"s{i}.features.parquet.json").write_text(
            json.dumps({"input": {"path": str(raw_p)}}), encoding="utf-8"
        )

    # 1. Align with min_samples=2, keep_ms2_singletons=True -> keeps 200.10, 112.99, 300.30; drops MS1-only 250.20
    st_dir = tmp_path / "study_ms2_keep"
    align_inputs(
        [ex_dir],
        st_dir,
        config=AlignConfig(
            rt_correction="none",
            min_samples=2,
            keep_ms2_singletons=True,
            refine_ion_network=False,
        ),
    )
    ft = pq.read_table(st_dir / "aligned_features.parquet").to_pylist()
    mzs_kept = sorted(round(r["mz"], 2) for r in ft)
    assert mzs_kept == [112.99, 200.10, 300.30]
    by_mz = {round(r["mz"], 2): r for r in ft}
    assert by_mz[200.10]["quant_reliable"] is True and by_mz[200.10]["ms1_detected_count"] == 4
    assert by_mz[112.99]["quant_reliable"] is False and by_mz[112.99]["ms1_detected_count"] == 0
    assert by_mz[300.30]["quant_reliable"] is False and by_mz[300.30]["ms1_detected_count"] == 0

    # 2. Align with min_samples=2, keep_ms2_singletons=False -> drops BOTH 250.20 and 300.30
    st_drop = tmp_path / "study_ms2_drop"
    align_inputs(
        [ex_dir],
        st_drop,
        config=AlignConfig(
            rt_correction="none",
            min_samples=2,
            keep_ms2_singletons=False,
            refine_ion_network=False,
        ),
    )
    ft_drop = pq.read_table(st_drop / "aligned_features.parquet").to_pylist()
    assert sorted(round(r["mz"], 2) for r in ft_drop) == [112.99, 200.10]

    # 3. Gapfill skips persistent_bleed, normalize & stats isolate quant_reliable=False,
    #    while annotate STILL identifies poor_ms1_peak (300.30) and persistent_bleed (112.99)!
    gapfill_study(st_dir, config=GapFillConfig(workers=1))
    normalize_study(st_dir, config=NormalizeConfig(method="pqn", qc_rlsc=False))

    msp = tmp_path / "qual_lib.msp"
    msp.write_text(
        "Name: Good_Metab\nPrecursorMZ: 200.1000\nIon_mode: P\nNum Peaks: 3\n"
        "85.05 300\n115.08 800\n155.10 1000\n\n"
        "Name: Poor_MS1_Metab\nPrecursorMZ: 300.3000\nIon_mode: P\nNum Peaks: 3\n"
        "105.05 500\n145.08 900\n210.12 1000\n\n"
        "Name: Bleed_Contam\nPrecursorMZ: 112.9900\nIon_mode: P\nNum Peaks: 3\n"
        "65.02 400\n85.04 900\n95.06 700\n",
        encoding="utf-8",
    )
    annotate_study(st_dir, msms_library=msp, config=AnnotateConfig())

    st_csv = tmp_path / "meta.csv"
    st_csv.write_text(
        "sample_id,sample_type,group\ns1,sample,ctrl\ns2,sample,ctrl\ns3,sample,treat\ns4,sample,treat\n",
        encoding="utf-8",
    )
    stats_study(st_dir, sample_table=st_csv, config=StatsConfig())
    ft_final = {
        round(r["mz"], 2): r
        for r in pq.read_table(st_dir / "aligned_features.parquet").to_pylist()
    }
    assert ft_final[200.10]["annotation_name"] == "Good_Metab"
    assert ft_final[300.30]["annotation_name"] == "Poor_MS1_Metab"
    assert ft_final[112.99]["annotation_name"] == "Bleed_Contam"
    assert ft_final[200.10]["stats_test"] == "welch_t" and ft_final[200.10]["stats_p_value"] is not None
    # Unreliable MS1 features MUST NOT enter differential stats or receive a test name
    assert ft_final[300.30]["stats_test"] is None and ft_final[300.30]["stats_p_value"] is None
    assert ft_final[112.99]["stats_test"] is None and ft_final[112.99]["stats_p_value"] is None


def test_ion_network_m0_truthiness_and_transitive_isf_cascade_resolution():
    from collections import Counter, defaultdict

    rng = np.random.default_rng(4242)
    n_samp = 12
    conc = np.exp(rng.normal(9.0, 1.4, size=n_samp))
    # 3-level ISF cascade: A (400.2) -> B (280.15) -> C (160.10)
    mz = np.array([400.2000, 280.1500, 160.1000, 323.0900])
    rt = np.array([50.0, 50.1, 50.1, 120.0])
    H = np.vstack([conc, conc * 0.4, conc * 0.2, conc * 0.5])
    ms2_by_f = {
        0: (np.array([100.0, 280.1500]), np.array([100.0, 900.0])),
        1: (np.array([90.0, 160.1000]), np.array([100.0, 800.0])),
    }
    sf_hints = [
        {"charge": 1, "adduct": "[M+H]+", "isotope_state": "M+0"},
        {"charge": 1, "adduct": None, "isotope_state": "M+0"},
        {"charge": 1, "adduct": None, "isotope_state": "M+0"},
        {"charge": 1, "adduct": "[M+Na]+", "isotope_state": "M+0"},
    ]
    cols, _ = refine_cohort_ion_network(
        polarity="positive",
        mz=mz,
        rt=rt,
        height_matrix=H,
        sf_relations=defaultdict(Counter),
        sf_feature_hints=sf_hints,
        ms2_peaks_by_feat=ms2_by_f,
        aligned_feature_ids=np.array([101, 202, 303, 404], dtype=np.int64),
    )
    # Transitive cascade C -> B -> A must resolve C's parent_aligned_feature_id to root A (101)
    assert cols["ion_relation"][1] == "in_source_fragment"
    assert cols["ion_relation"][2] == "in_source_fragment"
    assert cols["parent_aligned_feature_id"][1] == 101
    assert cols["parent_aligned_feature_id"][2] == 101
    assert cols["ion_group_id"][0] == cols["ion_group_id"][1] == cols["ion_group_id"][2]


def test_rt_correction_nan_ref_fallback_and_min_anchors_2():
    from masscubex.rt_correction import compute_cohort_rt_warps

    # Sample 0 has only 1 feature, Samples 1 & 2 share 2 features with a +4s shift.
    # Must not crash with NaN in ref_rt or n_folds < 2!
    models, diag = compute_cohort_rt_warps(
        ["s0", "s1", "s2"],
        [np.array([999.9]), np.array([200.1, 300.2]), np.array([200.1, 300.2])],
        [np.array([50.0]), np.array([40.0, 80.0]), np.array([44.0, 84.0])],
        [np.array([1000.0]), np.array([5000.0, 5000.0]), np.array([5000.0, 5000.0])],
        mode="cv_gated",
        min_anchors=2,
    )
    assert len(models) == 3
    assert all(np.isfinite(m.forward(50.0)) for m in models)
    assert diag["mode"] == "cv_gated"


def test_msms_library_cpp_vs_python_exact_parity_edge_cases_and_page_boundary(tmp_path, monkeypatch):
    from masscubex.annotation import load_msms_library

    # Edge cases: priority keys (Title before Name, CanonicalSMILES before SMILES),
    # null sentinels ("None", "N/A"), quoted Comments with spaces, single-number corrupted peak line,
    # invalid skipped record before fallback lib_N, and blank-line-separated MSP without Name:.
    msp_text = (
        "Name: Invalid_Missing_PMZ\n"
        "Ion_mode: P\n"
        "Num Peaks: 2\n"
        "80.0 500\n90.0 600\n\n"
        "Title: Secondary_Title\n"
        "Name: Primary_Name\n"
        "CanonicalSMILES: CCC\n"
        "SMILES: None\n"
        "Formula: N/A\n"
        "PrecursorMZ: 201.1000\n"
        "Ion_mode: P\n"
        'Comments: "Molecular Formula=C10H12O2" Precursor_type=[M+H]+ IsomericSMILES=CCO\n'
        "Num Peaks: 4\n"
        "85.05 300\n"
        "100.0\n"
        '115.08 800 "frag; 1 2"\n'
        "155.10 1000\n\n"
        "CompoundName: No_Name_Header\n"
        "Precursor_m/z: 310.2000\n"
        "Ion_polarity: Negative\n"
        "Num Peaks: 3\n"
        "95.01 400\n125.05 900\n180.09 700\n"
    )
    msp_p = tmp_path / "edge.msp"
    msp_p.write_text(msp_text, encoding="utf-8")

    mgf_text = (
        "# top-level comment\n"
        "BEGIN IONS\n"
        "# inside comment\n"
        "TITLE=Secondary_MGF\n"
        "NAME=Primary_MGF\n"
        "PEPMASS=250.1500 9999\n"
        "CHARGE=1+\n"
        'COMMENTS="Formula=C8H10N4O2" SMILES=CN1C=NC2=C1C(=O)N(C(=O)N2C)C\n'
        "110.05 500\n"
        "138.07 1000\n"
        "195.09 800\n"
        "END IONS\n"
    )
    mgf_p = tmp_path / "edge.mgf"
    mgf_p.write_text(mgf_text, encoding="utf-8")

    # Exact 4096-byte page-aligned file ending in a digit with NO trailing newline (mmap SIGSEGV test!)
    base_rec = (
        "Name: PageBound\nPrecursorMZ: 201.10\nIon_mode: P\nNum Peaks: 3\n"
        "80.0 200\n110.0 500\n150.0 900"
    )
    pad_len = 4096 - len(base_rec) - len("Comments: \n")
    page_msp = tmp_path / "page4096.msp"
    page_msp.write_bytes(
        ("Comments: " + ("x" * pad_len) + "\n" + base_rec).encode("ascii")
    )
    assert page_msp.stat().st_size == 4096

    for lib_path in (msp_p, mgf_p, page_msp):
        monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
        lib_cpp = load_msms_library(lib_path)
        monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
        lib_py = load_msms_library(lib_path)
        assert sorted(lib_cpp.by_polarity.keys()) == sorted(lib_py.by_polarity.keys())
        for pol in lib_cpp.by_polarity:
            ec = lib_cpp.by_polarity[pol]
            ep = lib_py.by_polarity[pol]
            assert len(ec) == len(ep)
            for a, b in zip(ec, ep):
                assert a.library_id == b.library_id
                assert a.name == b.name
                assert a.polarity == b.polarity
                assert a.precursor_mz == pytest.approx(b.precursor_mz, abs=1e-12)
                assert a.adduct == b.adduct
                assert a.formula == b.formula
                assert a.smiles == b.smiles
                assert a.inchikey == b.inchikey
                np.testing.assert_allclose(a.mz, b.mz, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(a.intensity, b.intensity, rtol=1e-12, atol=1e-12)


def test_stats_unknown_control_group_and_standard_excluded_from_pca(tmp_path):
    from masscubex.stats import StatsConfig, compute_group_statistics, stats_cohort

    mat = np.array([[10.0, 12.0, 50.0, 55.0]])
    with pytest.raises(ValueError, match="control_group"):
        compute_group_statistics(
            mat,
            groups=["A", "A", "B", "B"],
            sample_types=["sample"] * 4,
            control_group="NO_SUCH_GROUP",
        )
    # Verify stats_cohort excludes sample_type="standard" from PCA scores (NaN pc1)
    cdir = tmp_path / "std_pca_cohort"
    cdir.mkdir()
    s_meta = [
        ("s1", "sample", "A"),
        ("s2", "sample", "A"),
        ("s3", "sample", "B"),
        ("s4", "sample", "B"),
        ("std1", "standard", None),
    ]
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "sample_index": idx,
                    "sample_id": sid,
                    "feature_table": f"{sid}.features.parquet",
                    "source_file": f"{sid}.mzML",
                    "polarity": "positive",
                    "cohort_id": "c1",
                    "n_input_features": 3,
                    "n_aligned_features": 3,
                    "rt_warp_applied": False,
                    "rt_warp_anchors": 0,
                    "sample_type": st,
                    "group": grp,
                }
                for idx, (sid, st, grp) in enumerate(s_meta)
            ]
        ),
        cdir / "samples.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "aligned_feature_id": fid,
                    "polarity": "positive",
                    "mz": 100.0 + fid * 100.1,
                    "rt_seconds": 30.0 * fid,
                    "rt_start_seconds": 30.0 * fid - 2.0,
                    "rt_end_seconds": 30.0 * fid + 2.0,
                    "detected_count": 5,
                    "detected_rate": 1.0,
                    "gapfilled_count": 0,
                    "ms2_sample_count": 0,
                    "is_isotope": False,
                    "is_in_source_fragment": False,
                    "quant_reliable": True,
                }
                for fid in (1, 2, 3)
            ]
        ),
        cdir / "aligned_features.parquet",
    )
    obs = []
    vals = [
        [100.0, 110.0, 500.0, 520.0, 9999.0],
        [400.0, 420.0, 120.0, 130.0, 8888.0],
        [200.0, 260.0, 310.0, 290.0, 7777.0],
    ]
    for fid, row_v in enumerate(vals, 1):
        for sidx, v in enumerate(row_v):
            obs.append(
                {
                    "aligned_feature_id": fid,
                    "sample_index": sidx,
                    "peak_height": v,
                    "peak_area": v * 2.0,
                    "status": "ms1_detected",
                    "ms1_quant_status": "ms1_detected",
                }
            )
    pq.write_table(pa.Table.from_pylist(obs), cdir / "aligned_observations.parquet")
    (cdir / "workflow_metadata.json").write_text("{}", encoding="utf-8")
    res = stats_cohort(cdir, config=StatsConfig())
    assert res["pca"]["ran"] is True
    s_out = {r["sample_id"]: r for r in pq.read_table(cdir / "samples.parquet").to_pylist()}
    assert s_out["s1"]["pca_pc1"] is not None
    assert s_out["std1"]["pca_pc1"] is None


def test_workflow_runs_group_stage_when_gapfill_disabled(tmp_path):
    from masscubex.ion_network import GroupConfig
    from masscubex.workflow import WorkflowConfig, run_workflow

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    M = 300.1000
    peaks = [(M + 1.007276, 40.0, 8000.0, "positive"), (M + 22.989218, 40.1, 3000.0, "positive")]
    for i, sc in enumerate((1.0, 1.5, 2.2), 1):
        _make_synthetic_mzml(
            raw_dir / f"s{i}.mzML", [(m, r, h * sc, p) for m, r, h, p in peaks]
        )
    out = tmp_path / "wf_nogf"
    res = run_workflow(
        [raw_dir],
        out,
        config=WorkflowConfig(
            extract_config=Config(auto_tune=False, include_ion_relations=True),
            align_config=AlignConfig(rt_correction="none"),
            group_config=GroupConfig(rt_tol_seconds=2.5),
            run_gapfill=False,
            run_group=True,
            run_normalize=False,
            run_stats=False,
            workers=1,
        ),
    )
    assert res["gapfill"] is None
    assert res["ion_network"] is not None


def test_stage2_native_bindings_reject_invalid_shapes_and_oob_indices():
    from masscubex.native_pipeline import _get_native, native_available

    if not native_available():
        pytest.skip("Native C++17 extension not built")
    ext = _get_native()
    assert ext is not None

    # 1D height array passed to 2D-expecting ion_network_eval_nm_edges -> ValueError (not segfault!)
    with pytest.raises(ValueError):
        ext.ion_network_eval_nm_edges(
            np.array([100.0]),
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([100.0]),
            np.array([10.0]),
            np.array([1000.0]),  # 1D instead of 2D!
            np.array([1000.0]),
            np.array([1.0]),
            np.array([1.0]),
            np.array([1.0]),
            np.array([], dtype=np.uint64),
            np.array([], dtype=np.float64),
            1.0,
            0.01,
            10.0,
            3.0,
            1,
        )

    # OOB cluster index in align_greedy_1to1 -> ValueError
    with pytest.raises(ValueError):
        ext.align_greedy_1to1(
            np.array([0.1]),
            np.array([0], dtype=np.int32),
            np.array([99], dtype=np.int32),
            5,
            5,
        )

    # Out-of-bounds group ID in kruskal_wallis_batch -> ValueError
    with pytest.raises(ValueError):
        ext.kruskal_wallis_batch(
            np.ones((2, 3), dtype=np.float64),
            np.array([0, 1, 9], dtype=np.int32),
            np.ones(2, dtype=np.uint8),
            2,
            1,
        )

    # Non-monotonic CSR offsets in cohorts_overlap_batch -> ValueError
    with pytest.raises(ValueError):
        ext.cohorts_overlap_batch(
            np.array([100.0, 200.0]),
            np.array([10.0, 20.0]),
            np.array([0, 5, 2], dtype=np.int64),
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([10.0]),
            0.01,
            15.0,
            1,
        )

    # Zero rt_tol or zero mz_tol in align_find_candidates / align_merge_pairs -> ValueError (no NaN sort UB!)
    with pytest.raises(ValueError):
        ext.align_find_candidates(
            np.array([100.0]),
            np.array([0], dtype=np.int32),
            np.array([100.0]),
            np.array([10.0]),
            np.array([1], dtype=np.int32),
            np.array([100.0]),
            np.array([10.0]),
            np.array([1], dtype=np.int32),
            0.01,
            10.0,
            0.0,  # rt_tol == 0!
            1.0,
            1.0,
            1,
        )
    with pytest.raises(ValueError):
        ext.align_merge_pairs(
            np.array([100.0, 100.001]),
            np.array([0, 1], dtype=np.int32),
            np.array([100.0, 100.001]),
            np.array([10.0, 10.1]),
            np.array([1, 1], dtype=np.int32),
            0.0,
            0.0,  # both mz tolerances zero!
            5.0,
            1.0,
            1.0,
            1,
        )


def test_second_pass_audit_regressions_stage2(tmp_path, monkeypatch):
    from masscubex.alignment import align_inputs
    from masscubex.annotation import load_msms_library
    from masscubex.ms2_io import spectral_similarity
    from masscubex.stats import compute_group_statistics
    from masscubex.study_gapfill import GapFillConfig, gapfill_cohort
    from masscubex.study_io import observations_to_dense_matrix
    from masscubex.workflow import WorkflowConfig, run_workflow

    # 1. observations_to_dense_matrix non-contiguous feature_ids C++ == pure-Python parity
    obs_tbl = pa.table(
        {
            "aligned_feature_id": pa.array([10, 20, 30], type=pa.int64()),
            "sample_index": pa.array([0, 1, 0], type=pa.int32()),
            "peak_height": pa.array([100.0, 200.0, 300.0], type=pa.float64()),
            "status": pa.array(["ms1_detected", "gap_filled", None], type=pa.string()),
        }
    )
    afids = np.array([10, 20, 30], dtype=np.int64)
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    m_c, s_c = observations_to_dense_matrix(obs_tbl, 3, 2, feature_ids=afids)
    m_c2, _ = observations_to_dense_matrix(obs_tbl, 3, 2, feature_id_to_row={10: 0})
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    m_p, s_p = observations_to_dense_matrix(obs_tbl, 3, 2, feature_ids=afids)
    m_p2, _ = observations_to_dense_matrix(obs_tbl, 3, 2, feature_id_to_row={10: 0})
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    np.testing.assert_allclose(m_c, m_p)
    np.testing.assert_array_equal(s_c, s_p)
    assert m_p[0, 0] == 100.0 and m_p[1, 1] == 200.0 and m_p[2, 0] == 300.0
    assert s_p[2, 0] == 0  # null status mapped cleanly to 0
    np.testing.assert_allclose(m_c2, m_p2)
    assert m_c2[0, 0] == 100.0 and m_c2[1, 1] == 0.0 and m_c2[2, 0] == 0.0

    # 2. Nullable ms1_quant_status & polarity in Parquet must not crash cohorting/alignment
    null_dir = tmp_path / "null_pq"
    null_dir.mkdir()
    for i in (1, 2):
        p = null_dir / f"s{i}.features.parquet"
        pq.write_table(
            pa.table(
                {
                    "feature_id": pa.array([1, 2], type=pa.int64()),
                    "mz": pa.array([200.1, 300.2], type=pa.float64()),
                    "rt_apex_seconds": pa.array([30.0, 60.0], type=pa.float64()),
                    "peak_height": pa.array([1000.0, 2000.0], type=pa.float64()),
                    "polarity": pa.array(["positive", None], type=pa.string()),
                    "ms1_quant_status": pa.array([None, "poor_ms1_peak"], type=pa.string()),
                }
            ),
            p,
        )
    plan = partition_cohorts(sorted(null_dir.glob("*.parquet")), cohort_mode="polarity")
    assert {c.polarity for c in plan.cohorts} == {"positive", "unknown"}
    al_null = tmp_path / "al_null"
    align_inputs([null_dir], al_null, config=AlignConfig(rt_correction="none", refine_ion_network=False))
    c_unk = [d for d in al_null.rglob("aligned_features.parquet") if "unknown" in d.parent.name][0].parent
    assert pq.read_table(c_unk / "aligned_features.parquet").num_rows == 1

    # 3. Unbalanced Mann-Whitney U (2 vs 15, tie-free) C++ == pure-Python exact parity
    rng = np.random.default_rng(999)
    mat_u = np.hstack([rng.normal(10.0, 1.0, (25, 2)), rng.normal(12.0, 1.0, (25, 15))])
    grps_u = ["A"] * 2 + ["B"] * 15
    st_u = ["sample"] * 17
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    c_u, _ = compute_group_statistics(mat_u, groups=grps_u, sample_types=st_u)
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    p_u, _ = compute_group_statistics(mat_u, groups=grps_u, sample_types=st_u)
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    np.testing.assert_allclose(c_u["stats_nonparam_p_value"], p_u["stats_nonparam_p_value"], rtol=1e-12, atol=1e-12)

    # 4. Idempotent gapfill quant_reliable reset when re-run with stricter threshold
    raw_gf = tmp_path / "raw_gf"
    ex_gf = tmp_path / "ex_gf"
    raw_gf.mkdir()
    ex_gf.mkdir()
    p1 = _make_synthetic_mzml(raw_gf / "s1.mzML", [(200.1, 30.0, 5000.0, "positive")])
    p2 = _make_synthetic_mzml(raw_gf / "s2.mzML", [(200.1, 30.0, 5000.0, "positive")])
    # s1 has poor_ms1_peak only; s2 has no detection so gapfill rescues s2!
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "feature_id": 1,
                    "mz": 200.1,
                    "rt_apex_seconds": 30.0,
                    "rt_start_seconds": 27.0,
                    "rt_end_seconds": 33.0,
                    "peak_height": 100.0,
                    "peak_area": 200.0,
                    "polarity": "positive",
                    "feature_origin": "ms2_seeded",
                    "ms1_quant_status": "poor_ms1_peak",
                }
            ]
        ),
        ex_gf / "s1.features.parquet",
    )
    (ex_gf / "s1.features.parquet.json").write_text(json.dumps({"input": {"path": str(p1)}}))
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "feature_id": 1,
                    "mz": 400.4,
                    "rt_apex_seconds": 60.0,
                    "rt_start_seconds": 57.0,
                    "rt_end_seconds": 63.0,
                    "peak_height": 3000.0,
                    "peak_area": 8000.0,
                    "polarity": "positive",
                    "feature_origin": "ms1_detected",
                    "ms1_quant_status": "detected",
                }
            ]
        ),
        ex_gf / "s2.features.parquet",
    )
    (ex_gf / "s2.features.parquet.json").write_text(json.dumps({"input": {"path": str(p2)}}))
    al_gf = tmp_path / "al_gf"
    align_inputs([ex_gf], al_gf, config=AlignConfig(rt_correction="none", refine_ion_network=False))
    gapfill_cohort(al_gf, config=GapFillConfig(workers=1, min_peak_height=10.0))
    f_after1 = {round(r["mz"], 1): r for r in pq.read_table(al_gf / "aligned_features.parquet").to_pylist()}
    assert f_after1[200.1]["quant_reliable"] is True
    gapfill_cohort(al_gf, config=GapFillConfig(workers=1, min_peak_height=1e9))
    f_after2 = {round(r["mz"], 1): r for r in pq.read_table(al_gf / "aligned_features.parquet").to_pylist()}
    assert f_after2[200.1]["gapfilled_count"] == 0
    assert f_after2[200.1]["quant_reliable"] is False

    # 5. GNPS JSON peaks_json + MSP/MGF edge cases (quoted note, spaced quote in peak, -2 charge, 0-byte, >64-char float)
    gnps_j = tmp_path / "gnps.json"
    gnps_j.write_text(
        json.dumps(
            [
                {
                    "spectrum_id": "CCMSLIB0001",
                    "Compound_Name": "GNPS_Test",
                    "Precursor_MZ": "201.1000",
                    "Adduct": "[M+H]+",
                    "Charge": "1",
                    "peaks_json": "[[85.05, 300.0], [115.08, 800.0], [155.10, 1000.0]]",
                }
            ]
        ),
        encoding="utf-8",
    )
    glib = load_msms_library(gnps_j)
    assert len(glib.by_polarity["positive"]) == 1
    assert glib.by_polarity["positive"][0].name == "GNPS_Test"

    edge2 = tmp_path / "edge2.msp"
    long_num = "115." + ("0" * 65) + "8"
    edge2.write_text(
        "Name: Edge2\n"
        "PrecursorMZ: 250.1000\n"
        "Charge: -2\n"
        "Comments: None\n"
        'Comment: "note" x=1 "Formula=C6H12O6" "Name=Ignored"\n'
        "Num Peaks: 3\n"
        '85.05 "midtag" 300.0\n'
        f"{long_num} 800.0\n"
        "155.10 1000.0\n",
        encoding="utf-8",
    )
    empty_msp = tmp_path / "empty.msp"
    empty_msp.write_bytes(b"")
    for lp in (edge2, empty_msp):
        monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
        lc = load_msms_library(lp)
        monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
        lp_py = load_msms_library(lp)
        monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
        assert sorted(lc.by_polarity.keys()) == sorted(lp_py.by_polarity.keys())
        if lp == edge2:
            assert "negative" in lc.by_polarity
            ec0, ep0 = lc.by_polarity["negative"][0], lp_py.by_polarity["negative"][0]
            assert ec0.formula == ep0.formula == "C6H12O6"
            assert ec0.mz.size == ep0.mz.size == 3
            np.testing.assert_allclose(ec0.mz, ep0.mz, rtol=1e-12, atol=1e-12)

    # 6. spectral_similarity negative-intensity parity when already_cleaned=True
    ma = np.array([85.0, 115.0, 155.0])
    ia = np.array([0.8, -0.2, 0.4])
    ib = np.array([0.5, 0.2, 0.3])
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    sc_n = spectral_similarity(ma, ia, ma, ib, already_cleaned=True)
    monkeypatch.setenv("MASSCUBEX_PURE_PYTHON", "1")
    sc_p = spectral_similarity(ma, ia, ma, ib, already_cleaned=True)
    monkeypatch.delenv("MASSCUBEX_PURE_PYTHON", raising=False)
    assert sc_n[0] == pytest.approx(sc_p[0], abs=1e-12)
    assert sc_n[1] == pytest.approx(sc_p[1], abs=1e-12)
    assert sc_n[2] == sc_p[2]

    # 7. run_workflow with shared --extract-dir must NOT ingest unrelated stale feature tables
    shared_ex = tmp_path / "shared_ex"
    shared_ex.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [{"feature_id": 1, "mz": 999.9, "rt_apex_seconds": 10.0, "peak_height": 9999.0, "polarity": "positive"}]
        ),
        shared_ex / "stale_other_study.features.parquet",
    )
    wf_raw = tmp_path / "wf_raw"
    wf_raw.mkdir()
    _make_synthetic_mzml(wf_raw / "cur1.mzML", [(200.1, 30.0, 5000.0, "positive")])
    _make_synthetic_mzml(wf_raw / "cur2.mzML", [(200.1, 30.1, 5100.0, "positive")])
    wf_out = tmp_path / "wf_shared_out"
    run_workflow(
        [wf_raw],
        wf_out,
        extract_dir=shared_ex,
        config=WorkflowConfig(
            extract_config=Config(auto_tune=False),
            align_config=AlignConfig(rt_correction="none", refine_ion_network=False),
            run_gapfill=False,
            run_group=False,
            run_normalize=False,
            run_stats=False,
            workers=1,
        ),
    )
    wf_samples = pq.read_table(wf_out / "samples.parquet").to_pylist()
    assert sorted(r["sample_id"] for r in wf_samples) == ["cur1", "cur2"]


def test_usi_lookup_end_to_end_multi_vendor_edge_cases_and_cli(tmp_path, monkeypatch):
    """Verify Stage 1 ms2_spectrum_indices, compact Stage 2 ms2_index.parquet, and USI->quant lookup.

    Covers:
    - Thermo-style unique scan numbers (omits native_id column in ms2_index.parquet for min size)
    - Non-best MS2 scans across multiple samples + ms2_seeded singleton features
    - Polarity-switching file split across positive/negative cohorts
    - SCIEX-style missing scan_number (:index: and :nativeId: work; :scan: never substitutes index)
    - Waters-style duplicate scan=1 (:scan:1 -> ambiguous_scan; :index: and :nativeId: -> matched)
    - Duplicate basenames in separate subdirs (bare basename -> ambiguous_file; relpath -> matched)
    - MS1-only cohort emits NO ms2_index.parquet (0 bytes overhead)
    - MASST TSV --usi-file & masscubex lookup-usi CLI (parquet + tsv)
    """
    from test_ms2 import precursor_mzml
    from masscubex.cli import main as cli_main
    from masscubex.study_io import discover_cohort_dirs
    from masscubex.usi import lookup_usis, parse_usi

    # 0. Strict parse_usi checks
    p_ok = parse_usi("mzspec:MSV000094756:ccms_peak/s1.mzML:scan:42:PEPTIDE/2")
    assert p_ok.collection == "MSV000094756"
    assert p_ok.ms_run == "ccms_peak/s1.mzML"
    assert p_ok.index_flag == "scan" and p_ok.index_int == 42
    assert p_ok.interpretation == "PEPTIDE/2"
    for bad in ("", "notmzspec:a:b:scan:1", "mzspec:a:b:scan:-1", "mzspec:a:b:scan:abc", "mzspec:a:b:badflag:1"):
        with pytest.raises(ValueError):
            parse_usi(bad)

    # 1. Build a 2-sample Thermo-like DDA study (each feature gets MULTIPLE MS2 scans)
    #    plus an MS1-only file in a separate study to verify 0-byte ms2_index omission.
    def _write_multi_ms2_mzml(path: Path, *, amp1: float, amp2: float, extra_ms2_only: bool = False):
        spectra = []
        sid = 1
        for i in range(25):
            rt = float(i * 1.0)
            y1 = float(amp1 * np.exp(-0.5 * ((rt - 8.0) / 1.5) ** 2))
            y2 = float(amp2 * np.exp(-0.5 * ((rt - 16.0) / 1.5) ** 2))
            mzs, ys = [], []
            if y1 > 10.0:
                mzs.append(250.1000)
                ys.append(y1)
            if y2 > 10.0:
                mzs.append(350.2000)
                ys.append(y2)
            spectra.append(mzml_spectrum(sid, rt, mzs, ys, polarity="positive"))
            sid += 1
            # Attach 2 MS2 scans to feature 1 (one off-apex, one at apex) so non-best USI is tested
            if i in (7, 8):
                spectra.append(
                    mzml_spectrum(
                        sid,
                        rt + 0.1,
                        [100.05, 150.08, 200.09],
                        [1000.0 * (2 if i == 8 else 1), 800.0, 500.0],
                        level=2,
                        polarity="positive",
                        precursor=precursor_mzml(250.1000, width=1.0),
                    )
                )
                sid += 1
            if i == 16 and extra_ms2_only:
                # MS2-seeded singleton with no MS1 peak at m/z 410.25
                spectra.append(
                    mzml_spectrum(
                        sid,
                        rt + 0.2,
                        [120.05, 180.08, 260.12],
                        [900.0, 700.0, 400.0],
                        level=2,
                        polarity="positive",
                        precursor=precursor_mzml(410.2500, width=1.0),
                    )
                )
                sid += 1
        return write_mzml(path, spectra)

    raw_dir = tmp_path / "MSV000099001" / "peak"
    raw_dir.mkdir(parents=True)
    _write_multi_ms2_mzml(raw_dir / "S1.mzML", amp1=5000.0, amp2=4000.0, extra_ms2_only=True)
    _write_multi_ms2_mzml(raw_dir / "S2.mzML", amp1=12000.0, amp2=8000.0, extra_ms2_only=False)

    st_csv = tmp_path / "samples.csv"
    st_csv.write_text("sample_id,sample_type,group,confidence\nS1,sample,Ctrl,1.0\nS2,sample,Treat,1.0\n", encoding="utf-8")

    study_out = tmp_path / "study_dda"
    run_workflow(
        [raw_dir],
        study_out,
        sample_table=st_csv,
        config=WorkflowConfig(
            extract_config=Config(auto_tune=False, noise_mode="none", min_intensity=50.0),
            align_config=AlignConfig(rt_correction="none", refine_ion_network=False),
            run_gapfill=True,
            run_group=False,
            run_normalize=True,
            run_stats=False,
            workers=1,
        ),
    )

    # Compact ms2_index.parquet must exist AND omit native_id column when scan numbers are unique
    ms2_idx_path = study_out / "ms2_index.parquet"
    assert ms2_idx_path.is_file()
    ms2_tbl = pq.read_table(ms2_idx_path)
    assert ms2_tbl.column_names == ["sample_index", "spectrum_index", "scan_number", "aligned_feature_id"]
    assert ms2_tbl.num_rows == 5  # 2 MS2 on S1 f1 + 1 MS2-seeded on S1 + 2 MS2 on S2 f1

    # Verify EVERY MS2 row in ms2_index resolves via :scan:, :index:, AND :nativeId:
    rows_idx = ms2_tbl.to_pylist()
    s1_scans = [r for r in rows_idx if r["sample_index"] == 0]
    s2_scans = [r for r in rows_idx if r["sample_index"] == 1]
    assert len(s1_scans) == 3 and len(s2_scans) == 2
    # Both S1's non-best MS2 scan AND S2's MS2 scan map to the SAME aligned_feature_id!
    u_s1_scan0 = f"mzspec:MSV000099001:S1.mzML:scan:{s1_scans[0]['scan_number']}"
    u_s1_idx1 = f"mzspec:MSV000099001:peak/S1.mzML:index:{s1_scans[1]['spectrum_index']}"
    u_s1_seed = f"mzspec:MSV000099001:S1:nativeId:scan={s1_scans[2]['scan_number']}"
    u_s2_scan0 = f"mzspec:MSV000099001:S2.mzML:scan:{s2_scans[0]['scan_number']}"
    u_s2_scan1 = f"mzspec:MSV000099001:S2.mzML:scan:{s2_scans[1]['scan_number']}"
    u_wrong_ds = f"mzspec:MSV000011111:S1.mzML:scan:{s1_scans[0]['scan_number']}"
    u_bad_rel = f"mzspec:MSV000099001:wrongdir/S1.mzML:scan:{s1_scans[0]['scan_number']}"
    u_bad_scan = "mzspec:MSV000099001:S1.mzML:scan:999999"
    u_invalid = "not-a-usi"

    res = lookup_usis(
        study_out,
        [u_s1_scan0, u_s1_idx1, u_s1_seed, u_s2_scan0, u_s2_scan1, u_wrong_ds, u_bad_rel, u_bad_scan, u_invalid],
        include_quant=True,
        include_missing_samples=True,
    )
    m_rows = res.match_rows()
    assert [r["status"] for r in m_rows] == [
        "matched",
        "matched",
        "matched",
        "matched",
        "matched",
        "unmatched_file",
        "unmatched_file",
        "unmatched_scan",
        "invalid_usi",
    ]
    # All 4 MS2 scans across S1 & S2 map to the SAME aligned_feature_id!
    afid_250 = m_rows[0]["aligned_feature_id"]
    assert m_rows[1]["aligned_feature_id"] == afid_250
    assert m_rows[3]["aligned_feature_id"] == afid_250
    assert m_rows[4]["aligned_feature_id"] == afid_250
    assert m_rows[0]["quant_reliable"] is True
    assert m_rows[2]["aligned_feature_id"] != afid_250  # MS2-seeded singleton m/z 410.25
    assert m_rows[2]["quant_reliable"] is False
    # Exactly ONE of the 4 MS2 scans for feature 250.1 is the cohort's best_ms2
    assert sum(1 for r in (m_rows[0], m_rows[1], m_rows[3], m_rows[4]) if r["is_best_ms2"]) == 1

    # Full per-sample cohort quantification table has BOTH S1 (Ctrl) and S2 (Treat) for every matched feature!
    q_rows = res.quant_rows()
    q_250 = {r["sample_id"]: r for r in q_rows if r["aligned_feature_id"] == afid_250}
    assert set(q_250.keys()) == {"S1", "S2"}
    assert q_250["S1"]["group"] == "Ctrl" and q_250["S2"]["group"] == "Treat"
    assert q_250["S2"]["peak_height"] > q_250["S1"]["peak_height"] > 0.0
    assert q_250["S1"]["norm_intensity"] is not None and q_250["S2"]["norm_intensity"] is not None

    # 2. MS1-only cohort emits NO ms2_index.parquet (0 bytes overhead)
    ms1_raw = tmp_path / "ms1_only"
    ms1_raw.mkdir()
    _make_synthetic_mzml(ms1_raw / "M1.mzML", [(200.1, 30.0, 5000.0, "positive")])
    ms1_out = tmp_path / "study_ms1"
    run_workflow(
        [ms1_raw],
        ms1_out,
        config=WorkflowConfig(
            extract_config=Config(auto_tune=False),
            align_config=AlignConfig(rt_correction="none", refine_ion_network=False),
            run_gapfill=False,
            run_group=False,
            run_normalize=False,
            run_stats=False,
            workers=1,
        ),
    )
    assert not (ms1_out / "ms2_index.parquet").exists()

    # 3. SCIEX-style (scan_number=None) + Waters-style (duplicate scan=1) + polarity-switching + duplicate basenames
    edge_pos = tmp_path / "edge" / "POS"
    edge_neg = tmp_path / "edge" / "NEG"
    edge_pos.mkdir(parents=True)
    edge_neg.mkdir(parents=True)

    # SCIEX/Waters hybrid file: one SCIEX nativeId (no scan_number) + two Waters duplicate scan=1 on 2 distinct features
    edge_specs = []
    sid = 1
    for i in range(15):
        rt = float(i * 1.0)
        y1 = float(6000.0 * np.exp(-0.5 * ((rt - 5.0) / 1.5) ** 2))
        y2 = float(7000.0 * np.exp(-0.5 * ((rt - 10.0) / 1.5) ** 2))
        mzs, ys = [], []
        if y1 > 10.0:
            mzs.append(220.1)
            ys.append(y1)
        if y2 > 10.0:
            mzs.append(330.2)
            ys.append(y2)
        edge_specs.append(mzml_spectrum(sid, rt, mzs, ys, polarity="positive"))
        sid += 1
        if i == 5:
            # SCIEX-style non-numeric nativeId -> scan_number is None
            sp_sciex = mzml_spectrum(
                sid, rt + 0.1, [90.0, 120.0, 150.0], [500.0, 400.0, 300.0],
                level=2, polarity="positive", precursor=precursor_mzml(220.1, width=1.0),
            ).replace(f'id="scan={sid}"', 'id="sample=1 period=1 cycle=5 experiment=2"')
            edge_specs.append(sp_sciex)
            sid += 1
            # Waters duplicate scan=1 on feature 1
            sp_w1 = mzml_spectrum(
                sid, rt + 0.2, [91.0, 121.0, 151.0], [500.0, 400.0, 300.0],
                level=2, polarity="positive", precursor=precursor_mzml(220.1, width=1.0),
            ).replace(f'id="scan={sid}"', 'id="function=2 process=0 scan=1"')
            edge_specs.append(sp_w1)
            sid += 1
        if i == 10:
            # Waters duplicate scan=1 on feature 2
            sp_w2 = mzml_spectrum(
                sid, rt + 0.2, [110.0, 140.0, 190.0], [600.0, 500.0, 400.0],
                level=2, polarity="positive", precursor=precursor_mzml(330.2, width=1.0),
            ).replace(f'id="scan={sid}"', 'id="function=3 process=0 scan=1"')
            edge_specs.append(sp_w2)
            sid += 1
    write_mzml(edge_pos / "DUP.mzML", edge_specs)

    # Identical basename DUP.mzML in NEG subdir (tests ambiguous_file vs relative path)
    neg_specs = []
    sid = 1
    for i in range(15):
        rt = float(i * 1.0)
        y = float(5000.0 * np.exp(-0.5 * ((rt - 7.0) / 1.5) ** 2))
        neg_specs.append(mzml_spectrum(sid, rt, [280.1], [y] if y > 10.0 else [], polarity="negative") if y > 10.0 else mzml_spectrum(sid, rt, [], [], polarity="negative"))
        sid += 1
        if i == 7:
            neg_specs.append(
                mzml_spectrum(
                    sid, rt + 0.1, [100.0, 150.0, 200.0], [700.0, 500.0, 300.0],
                    level=2, polarity="negative", precursor=precursor_mzml(280.1, width=1.0),
                )
            )
            sid += 1
    write_mzml(edge_neg / "DUP.mzML", neg_specs)

    edge_out = tmp_path / "study_edge"
    run_workflow(
        [edge_pos / "DUP.mzML", edge_neg / "DUP.mzML"],
        edge_out,
        config=WorkflowConfig(
            extract_config=Config(auto_tune=False, noise_mode="none", min_intensity=50.0),
            align_config=AlignConfig(rt_correction="none", refine_ion_network=False),
            run_gapfill=False,
            run_group=False,
            run_normalize=False,
            run_stats=False,
            workers=1,
        ),
    )

    # Verify POS cohort ms2_index HAS native_id column (SCIEX/Waters fallbacks), NEG cohort OMITS it!
    cdirs_e = discover_cohort_dirs(edge_out)
    pos_cd = [d for d in cdirs_e if "positive" in d.name][0]
    neg_cd = [d for d in cdirs_e if "negative" in d.name][0]
    assert "native_id" in pq.read_table(pos_cd / "ms2_index.parquet").column_names
    assert "native_id" not in pq.read_table(neg_cd / "ms2_index.parquet").column_names

    pos_idx_rows = pq.read_table(pos_cd / "ms2_index.parquet").to_pylist()
    sciex_row = [r for r in pos_idx_rows if r["native_id"] == "sample=1 period=1 cycle=5 experiment=2"][0]
    assert sciex_row["scan_number"] is None

    res_edge = lookup_usis(
        edge_out,
        [
            "mzspec:LOCAL:DUP.mzML:scan:1",  # bare basename across POS/DUP & NEG/DUP -> ambiguous_file
            "mzspec:LOCAL:POS/DUP.mzML:scan:1",  # duplicate Waters scan=1 on 2 features -> ambiguous_scan
            "mzspec:LOCAL:POS/DUP.mzML:nativeId:function=2 process=0 scan=1",  # Waters exact nativeId -> matched
            "mzspec:LOCAL:POS/DUP.mzML:nativeId:function=3 process=0 scan=1",  # Waters exact nativeId -> matched (different feat!)
            "mzspec:LOCAL:POS/DUP.mzML:nativeId:sample=1 period=1 cycle=5 experiment=2",  # SCIEX nativeId -> matched
            f"mzspec:LOCAL:POS/DUP.mzML:index:{sciex_row['spectrum_index']}",  # SCIEX :index: -> matched
            f"mzspec:LOCAL:POS/DUP.mzML:scan:{sciex_row['spectrum_index']}",  # :scan: MUST NOT substitute spectrum_index!
        ],
        include_quant=False,
    )
    er = res_edge.match_rows()
    assert [r["status"] for r in er] == [
        "ambiguous_file",
        "ambiguous_scan",
        "matched",
        "matched",
        "matched",
        "matched",
        "unmatched_scan",
    ]
    assert len(er[1]["candidate_feature_ids"]) == 2
    assert er[2]["aligned_feature_id"] != er[3]["aligned_feature_id"]
    assert er[4]["aligned_feature_id"] == er[5]["aligned_feature_id"] == er[2]["aligned_feature_id"]

    # 4. CLI lookup-usi with MASST-style TSV --usi-file and parquet/tsv outputs
    masst_tsv = tmp_path / "masst_hits.tsv"
    masst_tsv.write_text(f"Compound\tUSI\tCosine\nHit1\t{u_s1_scan0}\t0.92\nHit2\t{u_s2_scan0}\t0.88\n", encoding="utf-8")
    cli_out = tmp_path / "usi_cli_out"
    rc = cli_main(["lookup-usi", str(study_out), "--usi-file", str(masst_tsv), "-o", str(cli_out), "--format", "tsv", "--include-missing"])
    assert rc == 0
    assert (cli_out / "usi_matches.tsv").is_file()
    assert (cli_out / "usi_quantification.tsv").is_file()
    summary_j = json.loads((cli_out / "usi_lookup_summary.json").read_text())
    assert summary_j["matched"] == 2 and summary_j["unique_matched_features"] == 1 and summary_j["quant_rows"] == 2

