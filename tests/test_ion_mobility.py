"""Ion-mobility MS1 frame collapsing, FAIMS rejection, and non-IM invariance."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from masscubex import Config, iter_feature_rows, process_file
from masscubex.readers import MS2Scan, iter_ms1, iter_scans
from conftest import encode, mzml_spectrum, write_mzml
from test_ms2 import precursor_mzml
from test_polarity_switching import switching_file


def _cv(accession, value="", **attrs):
    extra = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    return f'<cvParam accession="{accession}" value="{value}" {extra}/>'


def _im_spectrum(
    index,
    rt,
    mz,
    intensity,
    *,
    level=1,
    mode="centroid",
    polarity="positive",
    scan_cv="",
    im_array=None,
    im_array_accession="MS:1003006",
    precursor="",
    scan_window=None,
    native_id=None,
):
    spec = mzml_spectrum(
        index,
        rt,
        mz,
        intensity,
        level=level,
        mode=mode,
        polarity=polarity,
        precursor=precursor,
    )
    if native_id is not None:
        spec = spec.replace(f'id="scan={index}"', f'id="{native_id}"')
    if scan_cv:
        spec = spec.replace("</scan>", scan_cv + "</scan>")
    if scan_window is not None:
        lo, hi = scan_window
        window_xml = (
            "<scanWindowList><scanWindow>"
            + _cv("MS:1000501", lo)
            + _cv("MS:1000500", hi)
            + "</scanWindow></scanWindowList>"
        )
        spec = spec.replace("</scan>", window_xml + "</scan>")
    if im_array is not None:
        terms = _cv(im_array_accession) + _cv("MS:1000523") + _cv("MS:1000574")
        arr_xml = f"<binaryDataArray>{terms}<binary>{encode(im_array)}</binary></binaryDataArray>"
        spec = spec.replace("</binaryDataArrayList>", arr_xml + "</binaryDataArrayList>")
    return spec


def test_non_im_outputs_are_identical_across_policies(tmp_path):
    source = switching_file(tmp_path, profile=True, weak_seeds=True)
    out_collapse = tmp_path / "collapse.parquet"
    out_error = tmp_path / "error.parquet"
    res_collapse = process_file(
        source, out_collapse, config=Config(ion_mobility_policy="collapse")
    )
    res_error = process_file(source, out_error, config=Config(ion_mobility_policy="error"))
    assert res_collapse.features == res_error.features
    assert res_collapse.ms1_scans == res_error.ms1_scans
    assert out_collapse.read_bytes() == out_error.read_bytes()
    meta = json.loads((tmp_path / "collapse.parquet.json").read_text())
    assert meta["ion_mobility_ms1_frames"] == 0
    assert meta["ion_mobility_ms1_source_scans"] == 0
    assert meta["ion_mobility_ms1_array_spectra"] == 0
    assert meta["acquisition_policy"]["requested_ion_mobility_policy"] == "collapse"
    assert meta["acquisition_policy"]["ion_mobility_collapsed"] is False


@pytest.mark.parametrize("accession", ["MS:1002476", "MS:1002815", "MS:1001581"])
@pytest.mark.parametrize("placeholder", ["nan", "NaN", ""])
def test_nan_or_empty_mobility_placeholder_is_ignored(tmp_path, accession, placeholder):
    heights = [100, 300, 700, 1000, 700, 300, 100]
    plain = write_mzml(
        tmp_path / "plain.mzML",
        [mzml_spectrum(i, float(i), [200.1234], [h]) for i, h in enumerate(heights, start=1)],
    )
    with_nan = write_mzml(
        tmp_path / "msnbase_nan.mzML",
        [
            _im_spectrum(
                i,
                float(i),
                [200.1234],
                [h],
                scan_cv=_cv(accession, placeholder),
            )
            for i, h in enumerate(heights, start=1)
        ],
    )
    # Even ion_mobility_policy="error" must accept non-IM MSnbase nan placeholders.
    out_plain = tmp_path / "plain.parquet"
    out_nan = tmp_path / "nan.parquet"
    process_file(plain, out_plain, config=Config(ion_mobility_policy="error"))
    process_file(with_nan, out_nan, config=Config(ion_mobility_policy="error"))
    assert out_nan.read_bytes() == out_plain.read_bytes()
    meta = json.loads((tmp_path / "nan.parquet.json").read_text())
    assert meta["ion_mobility_ms1_frames"] == 0
    assert meta["acquisition_policy"]["ion_mobility_collapsed"] is False


@pytest.mark.parametrize("bad_value", ["inf", "-inf", "not-a-number"])
def test_invalid_mobility_metadata_number_fails(tmp_path, bad_value):
    path = write_mzml(
        tmp_path / "bad.mzML",
        [_im_spectrum(1, 1.0, [200.0], [1000.0], scan_cv=_cv("MS:1002476", bad_value))],
    )
    with pytest.raises(ValueError, match="Invalid spectrum metadata number"):
        list(iter_ms1(path))


@pytest.mark.parametrize("policy", ["collapse", "error"])
@pytest.mark.parametrize("referenced", [False, True])
@pytest.mark.parametrize("location", ["scan", "spectrum"])
def test_faims_cv_is_always_rejected(tmp_path, policy, referenced, location):
    group = ""
    if referenced:
        group = (
            '<referenceableParamGroupList><referenceableParamGroup id="faims">'
            + _cv("MS:1001581", "-45.0")
            + "</referenceableParamGroup></referenceableParamGroupList>"
        )
        cv_xml = '<referenceableParamGroupRef ref="faims"/>'
    else:
        cv_xml = _cv("MS:1001581", "-45.0")
    spec = _im_spectrum(
        1, 1.0, [200.0], [1000.0], scan_cv=cv_xml if location == "scan" else ""
    )
    if location == "spectrum":
        spec = spec.replace("<scanList>", cv_xml + "<scanList>")
    path = write_mzml(tmp_path / "faims.mzML", [spec], groups=group)
    with pytest.raises(ValueError, match="FAIMS-resolved MS1 scans"):
        list(iter_ms1(path, ion_mobility_policy=policy))


def test_premerged_two_array_timstof_extracts_identically(tmp_path):
    heights = [200, 600, 1400, 2000, 1400, 600, 200]
    baseline = write_mzml(
        tmp_path / "plain.mzML",
        [mzml_spectrum(i, float(i), [300.12345], [h]) for i, h in enumerate(heights, start=1)],
    )
    tims = write_mzml(
        tmp_path / "tims_2arr.mzML",
        [
            _im_spectrum(
                i,
                float(i),
                [300.12345],
                [h],
                scan_cv=_cv("MS:1002815", "0.969694"),
                native_id=f"merged={i - 1} frame={i} scanStart=1 scanEnd=1001",
            )
            for i, h in enumerate(heights, start=1)
        ],
    )
    with pytest.raises(ValueError, match="Ion-mobility-resolved MS1 scans must be collapsed"):
        process_file(tims, tmp_path / "err.parquet", config=Config(ion_mobility_policy="error"))

    out_base = tmp_path / "base.parquet"
    out_tims = tmp_path / "tims.parquet"
    process_file(baseline, out_base)
    process_file(tims, out_tims)
    assert list(iter_feature_rows(out_tims)) == list(iter_feature_rows(out_base))
    meta = json.loads((tmp_path / "tims.parquet.json").read_text())
    assert meta["ion_mobility_ms1_frames"] == len(heights)
    assert meta["ion_mobility_ms1_source_scans"] == len(heights)
    assert meta["ion_mobility_ms1_array_spectra"] == 0
    assert meta["acquisition_policy"]["ion_mobility_collapsed"] is True


@pytest.mark.parametrize("with_scalar", [True, False])
def test_three_array_combined_im_collapses_before_noise_and_in_ms2(tmp_path, with_scalar):
    # Signal at m/z 285.27773 is split across 5 mobility slices whose individual
    # intensities at frame 1/7 (10, 25, 30, 25, 10) are ALL below the adaptive
    # background threshold (~45), while their sum (100) is above threshold.
    # Summing before adaptive noise guarantees exact parity with the collapsed 2D scan.
    bg_mz = [210.0 + k * 2.0 for k in range(30)]
    bg_int = [10.0, 15.0, 20.0, 25.0, 30.0] + [35.0] * 25  # lowest 5: mean=20, sd=7.07 -> thr=41.2
    heights = [100.0, 300.0, 800.0, 1500.0, 800.0, 300.0, 100.0]

    plain_spectra = []
    im_spectra = []
    for i, total in enumerate(heights, start=1):
        plain_spectra.append(
            mzml_spectrum(i, float(i), bg_mz + [285.27773], bg_int + [total])
        )
        # Unsorted m/z split across 5 mobility bins with exact duplicate m/z.
        slices = [total * f for f in (0.1, 0.25, 0.3, 0.25, 0.1)]
        im_mz = [285.27773, *bg_mz[:15], 285.27773, 285.27773, *bg_mz[15:], 285.27773, 285.27773]
        im_int = [slices[0], *bg_int[:15], slices[1], slices[2], *bg_int[15:], slices[3], slices[4]]
        im_k0 = [0.87, *([0.70] * 15), 0.88, 0.89, *([0.71] * 15), 0.90, 0.91]
        im_spectra.append(
            _im_spectrum(
                i,
                float(i),
                im_mz,
                im_int,
                scan_cv=_cv("MS:1002815", "0.95") if with_scalar else "",
                im_array=im_k0,
                im_array_accession="MS:1003006",
            )
        )

    # MS2 fragment at m/z 150.0 split into two 300-intensity mobility slices (sum=600 > 500 floor).
    plain_spectra.append(
        mzml_spectrum(
            100,
            4.1,
            [150.0],
            [600.0],
            level=2,
            precursor=precursor_mzml(mass=285.27773, intensity=None, ref=""),
        )
    )
    im_spectra.append(
        _im_spectrum(
            100,
            4.1,
            [150.0, 150.0],
            [300.0, 300.0],
            level=2,
            im_array=[0.88, 0.89],
            im_array_accession="MS:1003006",
            precursor=precursor_mzml(mass=285.27773, intensity=None, ref=""),
        )
    )

    plain_path = write_mzml(tmp_path / "plain.mzML", plain_spectra)
    im_path = write_mzml(tmp_path / "im3.mzML", im_spectra)

    with pytest.raises(ValueError, match="Ion-mobility-resolved MS1 scans must be collapsed"):
        list(iter_ms1(im_path, ion_mobility_policy="error"))

    out_plain = tmp_path / "plain.parquet"
    out_im = tmp_path / "im.parquet"
    process_file(plain_path, out_plain, config=Config(auto_tune=False))
    process_file(im_path, out_im, config=Config(auto_tune=False))
    rows_plain = list(iter_feature_rows(out_plain))
    rows_im = list(iter_feature_rows(out_im))
    assert rows_im == rows_plain
    assert len(rows_im) == 1
    assert rows_im[0]["best_ms2_scan_number"] == 100
    meta = json.loads((tmp_path / "im.parquet.json").read_text())
    assert meta["ion_mobility_ms1_frames"] == len(heights)
    assert meta["ion_mobility_ms1_array_spectra"] == len(heights)
    # Verify MS2 fragment survived 500 cutoff only because duplicate m/z summed to 600.
    ms2_records = [s for s in iter_scans(im_path, decode_ms2=True) if isinstance(s, MS2Scan)]
    assert len(ms2_records) == 1
    np.testing.assert_array_equal(ms2_records[0].mz, [150.0])
    np.testing.assert_array_equal(ms2_records[0].intensity, [600.0])


@pytest.mark.parametrize("budget", [0, 0.001, 64])
@pytest.mark.parametrize("estimator", ["low_tail", "consistency"])
def test_uncollapsed_centroid_im_frames_match_collapsed_reference(tmp_path, budget, estimator):
    heights = [200.0, 600.0, 1400.0, 2000.0, 1400.0, 600.0, 200.0]
    ref_spectra = []
    im_spectra = []
    idx = 1
    for frame, total in enumerate(heights, start=1):
        rt = float(frame)
        ref_spectra.append(
            _im_spectrum(
                frame,
                rt,
                [206.97392, 310.11111],
                [total, total * 0.5],
                scan_window=(50.0, 1000.0),
            )
        )
        # Split each frame across 4 drift scans: empty, partial, partial, partial.
        im_spectra.append(
            _im_spectrum(
                idx,
                rt,
                [],
                [],
                scan_cv=_cv("MS:1002815", "1.45"),
                scan_window=(50.0, 500.0),
                native_id=f"frame={frame} scan=1",
            )
        )
        idx += 1
        im_spectra.append(
            _im_spectrum(
                idx,
                rt,
                [206.97392],
                [total * 0.4],
                scan_cv=_cv("MS:1002815", "1.10"),
                scan_window=(100.0, 1000.0),
                native_id=f"frame={frame} scan=2",
            )
        )
        idx += 1
        # Interleaved same-RT MS2 inside frame 4 must yield after collapsed MS1 frame 4.
        if frame == 4:
            ms2_spec = _im_spectrum(
                900,
                rt,
                [120.0],
                [2000.0],
                level=2,
                scan_cv=_cv("MS:1002815", "1.05"),
                precursor=precursor_mzml(mass=206.97392, intensity=None, ref=""),
            )
            im_spectra.append(ms2_spec)
            ref_spectra.append(ms2_spec)
        im_spectra.append(
            _im_spectrum(
                idx,
                rt,
                [206.97392, 310.11111],
                [total * 0.6, total * 0.5],
                scan_cv=_cv("MS:1002815", "0.80"),
                native_id=f"frame={frame} scan=3",
            )
        )
        idx += 1
        if frame == 3:
            # Normal post-frame MS2 at later RT.
            ms2_post = _im_spectrum(
                901,
                rt + 0.1,
                [130.0],
                [3000.0],
                level=2,
                scan_cv=_cv("MS:1002815", "0.95"),
                precursor=precursor_mzml(mass=206.97392, intensity=None, ref=""),
            )
            im_spectra.append(ms2_post)
            ref_spectra.append(ms2_post)

    ref_path = write_mzml(tmp_path / "ref.mzML", ref_spectra)
    im_path = write_mzml(tmp_path / "im.mzML", im_spectra)

    # Check merged acquisition_range and ordering directly.
    stream = list(iter_scans(im_path))
    ms1 = [s for s in stream if not isinstance(s, MS2Scan)]
    assert len(ms1) == len(heights)
    assert all(s.ion_mobility_scans == 3 for s in ms1)
    assert ms1[0].acquisition_range == (50.0, 1000.0)
    # Interleaved same-RT MS2 (scan=900) must follow collapsed frame 4 (rt=4.0).
    pos_frame4 = next(i for i, s in enumerate(stream) if not isinstance(s, MS2Scan) and s.rt == 4.0)
    pos_ms2_900 = next(i for i, s in enumerate(stream) if isinstance(s, MS2Scan) and s.scan_number == 900)
    assert pos_frame4 < pos_ms2_900

    config = Config(
        auto_tune=False,
        noise_mode="adaptive",
        noise_estimator=estimator,
        scan_cache_mb=budget,
    )
    out_ref = tmp_path / "ref.parquet"
    out_im = tmp_path / "im.parquet"
    process_file(ref_path, out_ref, config=config)
    process_file(im_path, out_im, config=config)
    strip_idx = {"apex_scan_index", "best_ms2_spectrum_index", "ms2_spectrum_indices"}
    assert [{k: v for k, v in r.items() if k not in strip_idx} for r in iter_feature_rows(out_im)] == [
        {k: v for k, v in r.items() if k not in strip_idx} for r in iter_feature_rows(out_ref)
    ]
    meta = json.loads((tmp_path / "im.parquet.json").read_text())
    assert meta["ms1_scans"] == len(heights)
    assert meta["ion_mobility_ms1_frames"] == len(heights)
    assert meta["ion_mobility_ms1_source_scans"] == 3 * len(heights)


def test_uncollapsed_im_keeps_polarities_separate_at_same_rt(tmp_path):
    spectra = []
    for frame in range(1, 7):
        rt = float(frame)
        for pol, mz, height in [("positive", 200.0, 1000.0), ("negative", 250.0, 2000.0)]:
            spectra.append(
                _im_spectrum(
                    len(spectra) + 1,
                    rt,
                    [mz],
                    [height * 0.4],
                    polarity=pol,
                    scan_cv=_cv("MS:1002815", "1.2"),
                )
            )
            spectra.append(
                _im_spectrum(
                    len(spectra) + 1,
                    rt,
                    [mz],
                    [height * 0.6],
                    polarity=pol,
                    scan_cv=_cv("MS:1002815", "0.9"),
                )
            )
    path = write_mzml(tmp_path / "pol_im.mzML", spectra)
    out = tmp_path / "out.parquet"
    process_file(path, out, config=Config(auto_tune=False, noise_mode="none"))
    rows = list(iter_feature_rows(out))
    assert {(r["polarity"], r["mz"], r["peak_height"]) for r in rows} == {
        ("positive", 200.0, 1000.0),
        ("negative", 250.0, 2000.0),
    }


def test_uncollapsed_profile_im_shared_tof_grid_matches_summed_profile(tmp_path):
    # Realistic TOF sqrt(m/z) grid spacing (~0.0025 Da at m/z 52, ~0.0062 Da at m/z 325).
    k = np.arange(15)
    grid_lo = (np.sqrt(52.0) + k * 0.000174) ** 2
    grid_hi = (np.sqrt(325.0) + k * 0.000174) ** 2
    grid = np.concatenate([grid_lo, grid_hi])

    peak_lo = np.exp(-0.5 * ((np.arange(15) - 7) / 1.5) ** 2)
    peak_hi = np.exp(-0.5 * ((np.arange(15) - 7) / 1.5) ** 2)
    heights = [300.0, 800.0, 1800.0, 2500.0, 1800.0, 800.0, 300.0]

    ref_spectra = []
    im_spectra = []
    idx = 1
    for frame, h in enumerate(heights, start=1):
        rt = float(frame)
        y_lo = h * peak_lo
        y_hi = h * 0.8 * peak_hi
        ref_spectra.append(
            mzml_spectrum(frame, rt, grid, np.concatenate([y_lo, y_hi]), mode="profile")
        )
        # Drift scan 1 has peak_lo (40%) + peak_hi (30%); drift scan 2 has peak_lo (60%) + peak_hi (70%).
        im_spectra.append(
            _im_spectrum(
                idx,
                rt,
                grid_lo,
                y_lo * 0.4,
                mode="profile",
                scan_cv=_cv("MS:1002476", "10.0"),
            )
        )
        idx += 1
        im_spectra.append(
            _im_spectrum(
                idx,
                rt,
                grid,
                np.concatenate([y_lo * 0.6, y_hi * 0.3]),
                mode="profile",
                scan_cv=_cv("MS:1002476", "10.12"),
            )
        )
        idx += 1
        im_spectra.append(
            _im_spectrum(
                idx,
                rt,
                grid_hi,
                y_hi * 0.7,
                mode="profile",
                scan_cv=_cv("MS:1002476", "10.24"),
            )
        )
        idx += 1

    ref_path = write_mzml(tmp_path / "profile_ref.mzML", ref_spectra)
    im_path = write_mzml(tmp_path / "profile_im.mzML", im_spectra)
    out_ref = tmp_path / "ref.parquet"
    out_im = tmp_path / "im.parquet"
    cfg = Config(auto_tune=False, noise_mode="none")
    process_file(ref_path, out_ref, config=cfg)
    process_file(im_path, out_im, config=cfg)
    rows_ref = list(iter_feature_rows(out_ref))
    rows_im = list(iter_feature_rows(out_im))
    assert len(rows_im) == 2
    assert [{k: v for k, v in r.items() if k != "apex_scan_index"} for r in rows_im] == [
        {k: v for k, v in r.items() if k != "apex_scan_index"} for r in rows_ref
    ]


def test_uncollapsed_profile_im_shifted_grid_fails_explicitly(tmp_path):
    grid1 = np.array([100.00, 100.01, 100.02, 100.03, 100.04])
    grid2 = grid1 + 0.005  # shifted half a grid step -> would create sawtooth profile
    y = np.array([0.0, 50.0, 100.0, 50.0, 0.0])
    path = write_mzml(
        tmp_path / "shifted_profile_im.mzML",
        [
            _im_spectrum(1, 1.0, grid1, y, mode="profile", scan_cv=_cv("MS:1002476", "1.0")),
            _im_spectrum(2, 1.0, grid2, y, mode="profile", scan_cv=_cv("MS:1002476", "1.2")),
        ],
    )
    with pytest.raises(ValueError, match="do not share a common m/z grid"):
        list(iter_ms1(path))


def test_uncollapsed_profile_im_high_mz_local_shift_fails_even_with_low_mz_shared_peak(tmp_path):
    # Low-m/z shared peak has tighter step (2 mDa) than the shifted high-m/z peak (6 mDa shifted by 3 mDa).
    lo = np.array([100.000, 100.002, 100.004, 100.006, 100.008])
    hi1 = np.array([1000.000, 1000.006, 1000.012, 1000.018, 1000.024])
    hi2 = hi1 + 0.003
    y5 = np.array([0.0, 50.0, 100.0, 50.0, 0.0])
    path = write_mzml(
        tmp_path / "local_shifted_profile_im.mzML",
        [
            _im_spectrum(
                1,
                1.0,
                np.concatenate([lo, hi1]),
                np.concatenate([y5, y5]),
                mode="profile",
                scan_cv=_cv("MS:1002476", "1.0"),
            ),
            _im_spectrum(
                2,
                1.0,
                np.concatenate([lo, hi2]),
                np.concatenate([y5, y5]),
                mode="profile",
                scan_cv=_cv("MS:1002476", "1.2"),
            ),
        ],
    )
    with pytest.raises(ValueError, match="do not share a common m/z grid"):
        list(iter_ms1(path))


def test_mislabeled_centroid_timstof_profile_is_inferred_file_wide_and_matches_profile(tmp_path):
    # Simulate Bruker timsTOF raw TOF bins (~2.5 mDa step) mislabelled MS:1000127 (centroid).
    # Include a leading empty frame and a sparse tail frame (1 peak only) to verify the
    # file-level decision applies consistently to every frame without per-scan flipping.
    offsets = np.arange(-3, 4) * 0.0025
    shape = np.array([10.0, 40.0, 200.0, 1000.0, 200.0, 40.0, 10.0])
    centers = [200.1, 300.2, 400.3]
    scales = [0.2, 0.6, 1.0, 0.8, 0.5, 0.25, 0.15]

    mislabeled_spectra = [
        _im_spectrum(1, 0.5, [], [], mode="centroid", scan_cv=_cv("MS:1002815", "0.95"))
    ]
    explicit_profile_spectra = [
        mzml_spectrum(1, 0.5, [], [], mode="profile")
    ]
    for i, s in enumerate(scales, start=2):
        rt = float(i)
        # Last frame has only 1 peak (would miss per-scan >=4 threshold, must stay profile!).
        frame_centers = centers[:1] if i == len(scales) + 1 else centers
        mz = np.concatenate([c + offsets for c in frame_centers])
        y = np.concatenate([s * shape for _ in frame_centers])
        # Split across 2 mobility slices in a 3-array spectrum to exercise both collapse & inference.
        mz_split = np.concatenate([mz, mz])
        y_split = np.concatenate([y * 0.4, y * 0.6])
        k0 = np.concatenate([np.full(len(mz), 0.85), np.full(len(mz), 0.90)])
        mislabeled_spectra.append(
            _im_spectrum(
                i,
                rt,
                mz_split,
                y_split,
                mode="centroid",
                scan_cv=_cv("MS:1002815", "0.95"),
                im_array=k0,
            )
        )
        explicit_profile_spectra.append(mzml_spectrum(i, rt, mz, y, mode="profile"))

    mislabeled_path = write_mzml(tmp_path / "mislabeled_tims.mzML", mislabeled_spectra)
    profile_path = write_mzml(tmp_path / "explicit_profile.mzML", explicit_profile_spectra)

    scans = list(iter_ms1(mislabeled_path))
    assert len(scans) == len(scales) + 1
    assert all(not s.centroided and s.ion_mobility_profile_inferred for s in scans)

    out_im = tmp_path / "im.parquet"
    out_prof = tmp_path / "prof.parquet"
    cfg = Config(auto_tune=False, noise_mode="none")
    process_file(mislabeled_path, out_im, config=cfg)
    process_file(profile_path, out_prof, config=cfg)
    rows_im = list(iter_feature_rows(out_im))
    rows_prof = list(iter_feature_rows(out_prof))
    assert len(rows_im) == 3  # 3 clean single peaks, not 3 * 7 = 21 split TOF bins!
    assert rows_im == rows_prof
    meta = json.loads((tmp_path / "im.parquet.json").read_text())
    assert meta["ion_mobility_ms1_profile_inferred_frames"] == len(scales) + 1
    assert meta["acquisition_policy"]["ion_mobility_profile_inferred"] is True

    # Respect --profile-mode reject when profile-sampled IM data are inferred.
    with pytest.raises(ValueError, match="Profile MS1 spectrum"):
        process_file(
            mislabeled_path,
            tmp_path / "reject.parquet",
            config=Config(auto_tune=False, profile_mode="reject"),
        )


def test_true_centroid_im_is_not_reclassified_as_profile(tmp_path):
    # Dense true centroids (spaced >= 0.05 Da, not on a <=20 mDa uniform profile grid).
    mz = np.array([150.05, 150.12, 150.25, 150.41, 150.60, 200.10, 200.22, 200.39, 200.51, 200.70])
    y = np.array([100.0, 300.0, 900.0, 300.0, 100.0, 80.0, 250.0, 800.0, 250.0, 80.0])
    path = write_mzml(
        tmp_path / "true_centroid_im.mzML",
        [
            _im_spectrum(i, float(i), mz, y, mode="centroid", scan_cv=_cv("MS:1002815", "0.95"))
            for i in range(1, 8)
        ],
    )
    scans = list(iter_ms1(path))
    assert all(s.centroided and not s.ion_mobility_profile_inferred for s in scans)


def test_mixed_centroid_and_profile_im_frame_fails(tmp_path):
    path = write_mzml(
        tmp_path / "mixed_mode_im.mzML",
        [
            _im_spectrum(1, 1.0, [100.0], [10.0], mode="centroid", scan_cv=_cv("MS:1002815", "1.1")),
            _im_spectrum(2, 1.0, [100.0], [10.0], mode="profile", scan_cv=_cv("MS:1002815", "1.0")),
        ],
    )
    with pytest.raises(ValueError, match="mixes centroid and profile"):
        list(iter_ms1(path))


def test_im_collapse_intensity_overflow_fails_cleanly(tmp_path):
    path = write_mzml(
        tmp_path / "overflow_im.mzML",
        [
            _im_spectrum(1, 1.0, [100.0], [1e308], scan_cv=_cv("MS:1002815", "1.1")),
            _im_spectrum(2, 1.0, [100.0], [1e308], scan_cv=_cv("MS:1002815", "1.0")),
        ],
    )
    out = tmp_path / "out.parquet"
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="overflow"):
            process_file(path, out)
    assert not out.exists()
    assert not Path(str(out) + ".json").exists()


@pytest.mark.parametrize("value", ["invalid", None, True, [], {}])
def test_ion_mobility_policy_validation(value):
    with pytest.raises(ValueError, match="ion_mobility_policy"):
        Config(ion_mobility_policy=value)


def test_cli_ion_mobility_policy_flag(tmp_path):
    heights = [100.0, 300.0, 600.0, 900.0, 600.0, 300.0, 100.0]
    path = write_mzml(
        tmp_path / "im_cli.mzML",
        [
            _im_spectrum(
                i,
                float(i),
                [200.0, 200.0],
                [h * 0.4, h * 0.6],
                scan_cv=_cv("MS:1002815", "0.9"),
                im_array=[0.88, 0.92],
            )
            for i, h in enumerate(heights, start=1)
        ],
    )
    out_ok = tmp_path / "ok"
    run_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "masscubex",
            "extract",
            str(path),
            "-o",
            str(out_ok),
            "--ion-mobility-policy",
            "collapse",
        ],
        capture_output=True,
        text=True,
    )
    assert run_ok.returncode == 0, run_ok.stderr
    result_ok = json.loads(run_ok.stdout)
    assert result_ok["status"] == "ok" and result_ok["features"] == 1

    out_err = tmp_path / "err"
    run_err = subprocess.run(
        [
            sys.executable,
            "-m",
            "masscubex",
            "extract",
            str(path),
            "-o",
            str(out_err),
            "--ion-mobility-policy",
            "error",
        ],
        capture_output=True,
        text=True,
    )
    assert run_err.returncode == 1
    result_err = json.loads(run_err.stdout)
    assert result_err["status"] == "error"
    assert "Ion-mobility-resolved MS1 scans must be collapsed" in result_err["error"]
