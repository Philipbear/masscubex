"""MS2-seeded features quantified from a second, streaming pass over raw MS1.

These are forced local EIC measurements, not new noise-qualified detections.
Only unmatched usable precursors are queried. A bounded decoded-scan cache can
provide this pass; larger files are streamed again from disk.
"""

from bisect import bisect_left, bisect_right, insort
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import heapq

import numpy as np
from numba import njit

from .centroid import centroid_profile
from .features import Feature
from .gapfill_refinement import _radius, refine_measurement, merge_refined
from .measurements import gaussian_similarity_and_fwhm, noise_score_at_apex
from .ms2 import MS2Assignment, apply_ms2_assignments, ineligible_reason
from .readers import iter_ms1
from .summary import _core3_level, _has_continuity_core, _is_noisy_guard
from .tuning import config_for
from .mass_tolerance import mass_radius
from .noise_regions import (
    _scan_is_dense,
    profile_baseline_bins,
    regional_thresholds_with_density,
)


@njit(cache=True, nogil=True)
def eic_intensities(mz, intensity, targets, radii):
    """Take the largest raw centroid/profile sample inside each target interval."""
    result = np.zeros(len(targets))
    for i in range(len(targets)):
        tolerance = radii[i]
        left = np.searchsorted(mz, targets[i] - tolerance)
        right = np.searchsorted(mz, targets[i] + tolerance, side="right")
        for j in range(left, right):
            result[i] = max(result[i], intensity[j])
    return result


@dataclass(slots=True)
class _Measurement:
    feature_index: int
    polarity: str | None
    scans: int = 0
    previous_rt: float | None = None
    previous_intensity: float = 0.0
    area: float = 0.0
    trace: list = field(default_factory=list)
    refine: bool = False
    samples: list = field(default_factory=list)
    sampled_values: int = 0
    sampling_limit: bool = False
    retained_values: int = 0
    finalized: bool = False
    noise_references: list = field(default_factory=list)
    dense_scans: int = 0
    dense_thresholds: list = field(default_factory=list)
    has_continuity_core: bool = False
    core3_level: float = 0.0
    noisy_guard: bool = False
    jagged_dense: bool = False
    hits_poor_shape: bool = False


def _impute_missing_height(feature, measurement, config):
    """Use a noise-derived placeholder only when MS1 is absent, never as an area."""
    if feature.ms1_quant_status not in {"no_ms1_signal", "no_local_ms1_signal"}:
        return
    feature.gapfill_status = feature.ms1_quant_status
    feature.peak_height = feature.peak_area = feature.intensity = None
    # Up to three closest compatible MS1 scans in the query window. Unsupported
    # regions (threshold zero) provide no basis for a positive imputation.
    thresholds = [row[2] for row in measurement.noise_references if row[2] > 0]
    if not thresholds:
        return
    threshold = float(np.median(thresholds))
    feature.apex_noise_threshold = threshold
    if config.gapfill_noise_fraction == 0:
        return
    feature.peak_height = config.gapfill_noise_fraction * threshold
    feature.intensity = feature.peak_height if config.quant_method == "peak_height" else None
    feature.ms1_quant_status = "imputed_noise"
    # No measured peak, area, trace or scan count is manufactured. Keep the
    # gapfill_status reason and MS2 seed metadata so the placeholder is auditable.


def _build_discarded_indices(discarded_spans):
    """Split discarded MS1 spans into (poor_shape_index, bleed_index) by polarity."""
    poor_by_pol = {}
    bleed_by_pol = {}
    for span in discarded_spans:
        mz, start, end, polarity = span[0], span[1], span[2], span[3]
        is_bleed = bool(span[4]) if len(span) >= 5 else False
        target = bleed_by_pol if is_bleed else poor_by_pol
        target.setdefault(polarity, []).append((float(mz), float(start), float(end)))

    def _compile(by_pol):
        index = {}
        for polarity, rows in by_pol.items():
            rows.sort(key=lambda item: item[0])
            index[polarity] = (
                np.array([r[0] for r in rows], dtype=np.float64),
                np.array([r[1] for r in rows], dtype=np.float64),
                np.array([r[2] for r in rows], dtype=np.float64),
            )
        return index

    return _compile(poor_by_pol), _compile(bleed_by_pol)


def _hits_discarded_span(scan, polarity, effective, discarded_index):
    """Return True when an MS2 precursor sits on an explicitly rejected MS1 bleed/noise span."""
    if not discarded_index:
        return False
    entry = discarded_index.get(polarity)
    if entry is None and polarity == "unknown" and len(discarded_index) == 1:
        entry = next(iter(discarded_index.values()))
    if entry is None:
        return False
    masses, starts, ends = entry
    tol = max(
        mass_radius(scan.precursor_mz, effective, "ms1"),
        min(0.025, mass_radius(scan.precursor_mz, effective, "ms2")),
    )
    rt_pad = max(float(effective.ms2_rt_tolerance), 1.0)
    left = int(np.searchsorted(masses, scan.precursor_mz - tol))
    right = int(np.searchsorted(masses, scan.precursor_mz + tol, side="right"))
    for idx in range(left, right):
        if starts[idx] - rt_pad <= scan.rt <= ends[idx] + rt_pad:
            return True
    return False


def _classify_seeded_ms1_quality(feature, measurement, effective, trace_arr=None):
    """Compute shape metrics and tag poor-MS1 ms2_seeded features without deleting MS2.

    Poor MS1 peak shape or low MS1 SNR only indicates that the feature is unsuitable
    for MS1 quantification — qualitative MS/MS identification is always preserved.
    """
    is_dense_carpet = (
        effective.noise_mode == "adaptive"
        and effective.noise_estimator == "robust"
        and measurement.scans > 0
        and measurement.dense_scans * 2 >= measurement.scans
    )
    if feature.scan_count <= 0 or feature.ms1_quant_status != "gap_filled":
        return
    y = trace_arr[:, 0] if trace_arr is not None and len(trace_arr) > 0 else None
    t = trace_arr[:, 1] if trace_arr is not None and len(trace_arr) > 0 else None
    gsim_val = feature.gaussian_similarity
    nsc_val = feature.noise_score
    noisy_guard = measurement.noisy_guard
    jagged_dense = measurement.jagged_dense
    if not measurement.refine and y is not None and len(y) > 0:
        apex = int(np.argmax(y))
        if len(y) >= 2:
            gs_val, fwhm_val = gaussian_similarity_and_fwhm(t, y, apex)
            gsim_val = float(gs_val)
            feature.gaussian_similarity = gsim_val
            feature.fwhm_seconds = float(fwhm_val)
        if len(y) >= 5:
            nsc_val = float(noise_score_at_apex(y, apex))
            feature.noise_score = nsc_val
            noisy_guard = bool(
                _is_noisy_guard(y, apex, nsc_val, effective.peak_noise_score_limit)
            )
            jagged_dense = bool(_is_noisy_guard(y, apex, nsc_val, 1.5))
        else:
            nsc_val = 0.0
            feature.noise_score = 0.0
            gsim_val = gsim_val if gsim_val is not None else 0.0
            noisy_guard = False
            jagged_dense = False
        measurement.core3_level = float(_core3_level(y))

    if measurement.hits_poor_shape:
        feature.ms1_quant_status = "poor_ms1_peak"
        return
    gsim_guard_limit = 0.70 if is_dense_carpet else 0.50
    if (
        effective.peak_shape_guard
        and feature.scan_count >= 5
        and noisy_guard
        and gsim_val is not None
        and gsim_val < gsim_guard_limit
    ):
        feature.ms1_quant_status = "poor_ms1_peak"
        return
    if is_dense_carpet:
        thresholds = [row[2] for row in measurement.dense_thresholds if row[2] > 0]
        if not thresholds:
            thresholds = [row[2] for row in measurement.noise_references if row[2] > 0]
        if thresholds:
            thr = float(np.median(thresholds))
            height = float(feature.peak_height or 0.0)
            gsim = float(gsim_val or 0.0)
            core3 = float(measurement.core3_level)
            sig_core_ok = core3 >= max(0.45 * thr, 0.30 * height)
            if measurement.refine:
                if (
                    (not measurement.has_continuity_core and height <= 2.0 * thr)
                    or (height <= 2.5 * thr and not sig_core_ok)
                    or (height <= thr and (gsim < 0.50 or (jagged_dense and gsim < 0.75)))
                ):
                    feature.ms1_quant_status = "poor_ms1_peak"
            elif y is not None and len(y) > 0:
                dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
                loc_pad = max(float(effective.ms2_rt_tolerance), 2.0 * dt, 1.0)
                has_local = bool(np.any(y[np.abs(t - feature.seed_rt_seconds) <= loc_pad] > 0))
                if not has_local:
                    feature.ms1_quant_status = "poor_ms1_peak"
                    return
                has_core = bool(_has_continuity_core(y, 3))
                if height <= 2.5 * thr and (
                    not has_core
                    or not sig_core_ok
                    or gsim < 0.50
                    or (jagged_dense and gsim < 0.75)
                ):
                    feature.ms1_quant_status = "poor_ms1_peak"


def seed_ms2_features(
    features,
    records,
    assignments,
    source,
    config,
    stats,
    configs=None,
    *,
    scan_source=None,
    discarded_spans=None,
):
    """Keep existing assignments and measure unmatched precursors on raw MS1.

    Each seed is anchored to its first MS2 m/z and time. Later scans can reuse it
    only inside that fixed time window and the normal MS2 mass tolerance; the
    window never expands through a chain of scans. No polarity is guessed in a
    mixed-polarity run. IDs are feature-list positions plus one, as in the TSV.
    """
    stats.update(
        ms2_matched_detected=stats["ms2_assigned"],
        ms2_initially_unassigned=stats["ms2_unassigned"],
        ms2_initial_unassigned_reasons=stats["ms2_unassigned_reasons"].copy(),
        ms2_seeded_scans=0,
        ms2_seeded_features=0,
        ms2_gapfill_passes=0,
        ms2_gapfill_sample_points=0,
        ms2_gapfill_peak_retained_values=0,
        ms2_gapfill_status_counts={},
    )
    if not config.ms2_seeded_features:
        return assignments
    polarities = stats["ms1_polarities"]
    ms2_polarities = {s.polarity for s in records} - {"unknown"}
    poor_shape_index, bleed_index = (
        _build_discarded_indices(discarded_spans) if discarded_spans else ({}, {})
    )
    measurements = []
    feat_to_meas = {}
    seed_index = []  # Sorted (m/z, feature index); only non-bleed added features are indexed.
    bleed_seed_index = []  # Sorted (m/z, feature index) for folded persistent_bleed features.
    first_feature = len(features)
    for i in sorted(range(len(records)), key=lambda i: records[i].spectrum_index):
        scan = records[i]
        if assignments[i].feature_index is not None:
            continue
        polarity = scan.polarity
        if polarity == "unknown" and len(polarities) == 1:
            polarity = polarities[0]
        effective = config_for(polarity, config, configs)
        if ineligible_reason(scan, effective):
            continue
        if scan.peak_count is not None and scan.peak_count == 0:
            assignments[i] = MS2Assignment(None, "empty_ms2_spectrum")
            continue
        extraction_polarity = polarity
        if polarity == "unknown" and len(polarities) > 1:
            extraction_polarity = None
        elif polarities == ["unknown"]:
            extraction_polarity = "unknown" if len(ms2_polarities) <= 1 else None
        tolerance = mass_radius(scan.precursor_mz, effective, "ms2")
        if extraction_polarity is not None and _hits_discarded_span(
            scan, extraction_polarity, effective, bleed_index
        ):
            # Fold persistent column/solvent bleed MS2 triggers per (polarity, m/z) into
            # a single qualitative-only feature rather than dropping or duplicating rows.
            bleft = bisect_left(bleed_seed_index, (scan.precursor_mz - tolerance, -1))
            bright = bisect_right(bleed_seed_index, (scan.precursor_mz + tolerance, len(features)))
            bcands = [
                j
                for _, j in bleed_seed_index[bleft:bright]
                if features[j].polarity == polarity
                and abs(features[j].mz - scan.precursor_mz) <= tolerance
            ]
            if bcands:
                best = min(
                    bcands,
                    key=lambda j: (abs(features[j].mz - scan.precursor_mz), j),
                )
                bf = features[best]
                if scan.rt < bf.rt_start_seconds:
                    bf.rt_start_seconds = scan.rt
                if scan.rt > bf.rt_end_seconds:
                    bf.rt_end_seconds = scan.rt
            else:
                best = len(features)
                features.append(
                    Feature(
                        mz=scan.precursor_mz,
                        rt_apex_seconds=scan.rt,
                        rt_start_seconds=scan.rt,
                        rt_end_seconds=scan.rt,
                        peak_height=None,
                        peak_area=None,
                        scan_count=0,
                        apex_noise_threshold=None,
                        apex_threshold_ratio=None,
                        polarity=polarity,
                        intensity=None,
                        quant_method=config.quant_method,
                        feature_origin="ms2_seeded",
                        seed_precursor_mz=scan.precursor_mz,
                        seed_rt_seconds=scan.rt,
                        gapfill_status="persistent_bleed",
                        ms1_quant_status="persistent_bleed",
                        trace=np.empty((0, 2)) if config.group_ions else None,
                    )
                )
                insort(bleed_seed_index, (scan.precursor_mz, best))
            assignments[i] = MS2Assignment(best, "seeded")
            stats["ms2_seeded_scans"] += 1
            continue
        hits_poor_shape = extraction_polarity is not None and _hits_discarded_span(
            scan, extraction_polarity, effective, poor_shape_index
        )
        refined = (
            stats.get("parameter_tuning", {}).get("polarities", {}).get(polarity, {}).get("status")
            == "tuned"
        )
        left = bisect_left(seed_index, (scan.precursor_mz - tolerance, -1))
        right = bisect_right(seed_index, (scan.precursor_mz + tolerance, len(features)))
        candidates = [
            j
            for _, j in seed_index[left:right]
            if not refined
            and features[j].polarity == polarity
            and abs(features[j].seed_rt_seconds - scan.rt) <= effective.ms2_seed_rt_tolerance
        ]
        if candidates:
            best = min(
                candidates,
                key=lambda j: (
                    abs(features[j].mz - scan.precursor_mz),
                    abs(features[j].rt_apex_seconds - scan.rt),
                    j,
                ),
            )
            if hits_poor_shape and best in feat_to_meas:
                measurements[feat_to_meas[best]].hits_poor_shape = True
        else:
            best = len(features)
            features.append(
                Feature(
                    mz=scan.precursor_mz,
                    rt_apex_seconds=scan.rt,
                    rt_start_seconds=max(0.0, scan.rt - effective.ms2_gapfill_rt_window),
                    rt_end_seconds=scan.rt + effective.ms2_gapfill_rt_window,
                    peak_height=None,
                    peak_area=None,
                    scan_count=0,
                    apex_noise_threshold=None,
                    apex_threshold_ratio=None,
                    polarity=polarity,
                    intensity=None,
                    quant_method=config.quant_method,
                    feature_origin="ms2_seeded",
                    seed_precursor_mz=scan.precursor_mz,
                    seed_rt_seconds=scan.rt,
                    gapfill_status="fixed_window",
                    ms1_quant_status=(
                        "ambiguous_polarity" if extraction_polarity is None else "no_ms1_scans"
                    ),
                    trace=np.empty((0, 2)) if config.group_ions else None,
                )
            )
            feat_to_meas[best] = len(measurements)
            measurements.append(
                _Measurement(
                    best,
                    extraction_polarity,
                    refine=refined,
                    hits_poor_shape=hits_poor_shape,
                )
            )
            insort(seed_index, (scan.precursor_mz, best))
        assignments[i] = MS2Assignment(best, "seeded")
        stats["ms2_seeded_scans"] += 1

    # One bounded target schedule per polarity permits interleaved acquisition
    # times between polarities. Existing MS1 validation guarantees order within it.
    schedules = {}
    for polarity in polarities:
        ids = [i for i, m in enumerate(measurements) if m.polarity == polarity]
        if ids:
            ids.sort(key=lambda i: features[measurements[i].feature_index].rt_start_seconds)
            schedules[polarity] = [ids, 0, {}, []]
    targets = np.array([features[m.feature_index].mz for m in measurements])
    retained_values = 0

    def finish_refined(measurement):
        nonlocal retained_values
        if not measurement.refine or measurement.finalized:
            return
        feature = features[measurement.feature_index]
        effective = config_for(feature.polarity, config, configs)
        refine_measurement(feature, measurement, effective)
        _impute_missing_height(feature, measurement, effective)
        retained_values -= measurement.retained_values
        measurement.retained_values = 0
        measurement.samples.clear()
        measurement.finalized = True

    if schedules:
        stats["ms2_gapfill_passes"] = 1
        with closing(
            scan_source.ms1()
            if scan_source is not None
            else iter_ms1(
                source,
                assume_centroid=config.assume_centroid,
                ion_mobility_policy=config.ion_mobility_policy,
                infer_ms1_representation=config.infer_ms1_representation,
            )
        ) as scans:
            for scan in scans:
                if scan.polarity not in schedules:
                    continue
                schedule = schedules[scan.polarity]
                ids, cursor, active, ends = schedule
                while cursor < len(ids):
                    i = ids[cursor]
                    feature = features[measurements[i].feature_index]
                    if feature.rt_start_seconds > scan.rt:
                        break
                    active[i] = None
                    heapq.heappush(ends, (feature.rt_end_seconds, i))
                    cursor += 1
                schedule[1] = cursor
                while ends and ends[0][0] < scan.rt:
                    expired = heapq.heappop(ends)[1]
                    active.pop(expired, None)
                    finish_refined(measurements[expired])
                if not active:
                    continue
                query_ids = np.fromiter(active, dtype=np.int64, count=len(active))
                effective = config_for(scan.polarity, config, configs)
                use_robust = (
                    effective.noise_mode == "adaptive"
                    and effective.noise_estimator == "robust"
                )
                refine_ids = [
                    int(i)
                    for i in query_ids
                    if measurements[i].refine and not measurements[i].sampling_limit
                ]
                fixed_ids = [int(i) for i in query_ids if not measurements[i].refine]
                raw_mz, raw_y = scan.mz, scan.intensity
                need_centroid = not scan.centroided and (bool(refine_ids) or use_robust)
                if need_centroid:
                    base_raw = profile_baseline_bins(
                        raw_mz, raw_y, float(effective.noise_window_da)
                    )
                    raw_mz, raw_y, _ = centroid_profile(
                        raw_mz,
                        raw_y,
                        base_raw,
                        base_raw,
                        config.profile_min_points,
                        float(config.profile_gap_factor),
                    )
                fixed_values = (
                    eic_intensities(
                        scan.mz,
                        scan.intensity,
                        targets[fixed_ids],
                        np.array([_radius(targets[i], effective) for i in fixed_ids]),
                    )
                    if fixed_ids
                    else None
                )
                is_dense_centroid = (
                    bool(_scan_is_dense(raw_mz, raw_y, float(effective.noise_window_da)))
                    if use_robust and (scan.centroided or need_centroid)
                    else False
                )
                scan_rt = scan.rt
                ref_ids = []
                ref_dists = []
                dense_extra_ids = []
                dense_extra_dists = []
                for i in query_ids:
                    measurement = measurements[i]
                    feature = features[measurement.feature_index]
                    measurement.scans += 1
                    dist = abs(scan_rt - feature.seed_rt_seconds)
                    nr = measurement.noise_references
                    need_ref = len(nr) < 3 or dist <= nr[-1][0]
                    if need_ref:
                        ref_ids.append(int(i))
                        ref_dists.append(dist)
                    if is_dense_centroid:
                        measurement.dense_scans += 1
                        dt_list = measurement.dense_thresholds
                        if len(dt_list) < 3 or dist <= dt_list[-1][0]:
                            if not (scan.centroided and need_ref):
                                dense_extra_ids.append(int(i))
                                dense_extra_dists.append(dist)
                if ref_ids:
                    ref_thresholds, _ = regional_thresholds_with_density(
                        scan.mz,
                        scan.intensity,
                        targets[ref_ids],
                        effective,
                        dense_scan=(is_dense_centroid if scan.centroided else None),
                    )
                    for i, dist, threshold in zip(ref_ids, ref_dists, ref_thresholds):
                        measurement = measurements[i]
                        insort(measurement.noise_references, (dist, scan_rt, float(threshold)))
                        del measurement.noise_references[3:]
                        if scan.centroided and is_dense_centroid:
                            dt_list = measurement.dense_thresholds
                            if len(dt_list) < 3 or dist <= dt_list[-1][0]:
                                insort(dt_list, (dist, scan_rt, float(threshold)))
                                del dt_list[3:]
                if dense_extra_ids:
                    dense_thresholds, _ = regional_thresholds_with_density(
                        raw_mz,
                        raw_y,
                        targets[dense_extra_ids],
                        effective,
                        dense_scan=True,
                    )
                    for i, dist, dense_thr in zip(
                        dense_extra_ids, dense_extra_dists, dense_thresholds
                    ):
                        measurement = measurements[i]
                        insort(
                            measurement.dense_thresholds, (dist, scan_rt, float(dense_thr))
                        )
                        del measurement.dense_thresholds[3:]
                if refine_ids:
                    r_targets = targets[refine_ids]
                    r_radii = np.array(
                        [_radius(float(t_val), effective) for t_val in r_targets],
                        dtype=np.float64,
                    )
                    lefts = np.searchsorted(raw_mz, r_targets - r_radii)
                    rights = np.searchsorted(raw_mz, r_targets + r_radii, side="right")
                    for i, a, b in zip(refine_ids, lefts, rights):
                        a_idx, b_idx = int(a), int(b)
                        measurement = measurements[i]
                        span = b_idx - a_idx
                        measurement.sampled_values += span
                        if (
                            span > 64
                            or measurement.sampled_values > 100000
                            or len(measurement.samples) >= 10000
                        ):
                            measurement.sampling_limit = True
                            retained_values -= measurement.retained_values
                            measurement.retained_values = 0
                            measurement.samples.clear()
                        else:
                            measurement.samples.append(
                                (scan_rt, raw_mz[a_idx:b_idx].copy(), raw_y[a_idx:b_idx].copy())
                            )
                            measurement.retained_values += span
                            retained_values += span
                            stats["ms2_gapfill_peak_retained_values"] = max(
                                stats["ms2_gapfill_peak_retained_values"], int(retained_values)
                            )
                if fixed_ids:
                    for i, value in zip(fixed_ids, fixed_values):
                        measurement = measurements[i]
                        feature = features[measurement.feature_index]
                        if measurement.previous_rt is not None:
                            delta = scan_rt - measurement.previous_rt
                            if delta <= effective.gapfill_max_gap_seconds:
                                measurement.area += (
                                    delta * (measurement.previous_intensity + value) * 0.5
                                )
                        measurement.previous_rt = scan_rt
                        measurement.previous_intensity = float(value)
                        if value > 0:
                            feature.scan_count += 1
                            if value > (feature.peak_height or 0.0):
                                feature.peak_height = float(value)
                                feature.rt_apex_seconds = scan_rt
                        measurement.trace.append((float(value), scan_rt))
    for measurement in measurements:
        feature = features[measurement.feature_index]
        effective = config_for(feature.polarity, config, configs)
        if measurement.refine:
            finish_refined(measurement)
            _classify_seeded_ms1_quality(feature, measurement, effective)
            continue
        feature.gapfill_mz_radius_da = _radius(feature.mz, effective)
        trace_arr = None
        if measurement.scans:
            if not np.isfinite(measurement.area):
                raise ValueError("MS2-seeded MS1 peak area overflow")
            feature.peak_height = feature.peak_height or 0.0
            feature.peak_area = measurement.area
            feature.intensity = (
                feature.peak_height if config.quant_method == "peak_height" else feature.peak_area
            )
            feature.ms1_quant_status = "gap_filled" if feature.scan_count else "no_ms1_signal"
            if measurement.trace:
                trace_arr = np.asarray(measurement.trace, dtype=np.float64)
                measurement.trace.clear()
            if config.group_ions and trace_arr is not None:
                feature.trace = trace_arr
            _impute_missing_height(feature, measurement, effective)
            _classify_seeded_ms1_quality(feature, measurement, effective, trace_arr)
    assignments = merge_refined(features, assignments, first_feature, config, configs)
    stats["ms2_seeded_scans"] = sum(
        1 for a in assignments if a.feature_index is not None and a.reason == "seeded"
    )
    stats["ms2_seeded_features"] = len(features) - first_feature
    stats["ms2_gapfill_sample_points"] = sum(m.scans for m in measurements)
    stats["ms2_gapfill_status_counts"] = dict(
        sorted(Counter(f.ms1_quant_status for f in features[first_feature:]).items())
    )
    apply_ms2_assignments(features, records, assignments, config, stats)
    # Anchor folded persistent_bleed features' RT apex to their selected best MS2 scan.
    if bleed_seed_index:
        rec_by_sidx = {r.spectrum_index: r for r in records}
        for feature in features[first_feature:]:
            if (
                feature.ms1_quant_status == "persistent_bleed"
                and feature.best_ms2_spectrum_index is not None
            ):
                best_rec = rec_by_sidx.get(feature.best_ms2_spectrum_index)
                if best_rec is not None and best_rec.rt is not None:
                    feature.rt_apex_seconds = float(best_rec.rt)
    return assignments
