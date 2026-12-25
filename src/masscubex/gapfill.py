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
from .summary import _has_continuity_core
from .tuning import config_for
from .mass_tolerance import mass_radius
from .noise_regions import (
    _scan_is_dense,
    profile_baseline_bins,
    regional_thresholds,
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


def _build_discarded_index(discarded_spans):
    """Index discarded MS1 bleed/sawtooth spans by polarity for O(log N) lookup."""
    by_polarity = {}
    for mz, start, end, polarity in discarded_spans:
        by_polarity.setdefault(polarity, []).append((float(mz), float(start), float(end)))
    index = {}
    for polarity, rows in by_polarity.items():
        rows.sort(key=lambda item: item[0])
        index[polarity] = (
            np.array([r[0] for r in rows], dtype=np.float64),
            np.array([r[1] for r in rows], dtype=np.float64),
            np.array([r[2] for r in rows], dtype=np.float64),
        )
    return index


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


def _seeded_prune_reason(feature, measurement, effective, trace_arr=None):
    """Reject non-chromatographic sawtooth/dense-shot-noise ms2_seeded raw EICs."""
    if feature.ms1_quant_status != "gap_filled" or feature.scan_count <= 0:
        return None
    y = trace_arr[:, 0] if trace_arr is not None and len(trace_arr) > 0 else None
    t = trace_arr[:, 1] if trace_arr is not None and len(trace_arr) > 0 else None
    gsim_val = feature.gaussian_similarity
    nsc_val = feature.noise_score
    if not measurement.refine and y is not None and len(y) > 0:
        apex = int(np.argmax(y))
        if len(y) >= 5:
            nsc_val = float(noise_score_at_apex(y, apex))
            gsim_val = float(gaussian_similarity_and_fwhm(t, y, apex)[0])
        else:
            nsc_val = 0.0
            gsim_val = 0.0
    if (
        effective.peak_shape_guard
        and feature.scan_count >= 5
        and nsc_val is not None
        and gsim_val is not None
        and nsc_val > effective.peak_noise_score_limit
        and gsim_val < 0.50
    ):
        return "noisy_ms1_gapfill"
    if (
        effective.noise_mode == "adaptive"
        and effective.noise_estimator == "robust"
        and measurement.scans > 0
        and measurement.dense_scans * 2 >= measurement.scans
    ):
        thresholds = [row[2] for row in measurement.dense_thresholds if row[2] > 0]
        if not thresholds:
            thresholds = [row[2] for row in measurement.noise_references if row[2] > 0]
        if thresholds:
            thr = float(np.median(thresholds))
            height = float(feature.peak_height or 0.0)
            gsim = float(gsim_val or 0.0)
            if measurement.refine:
                if height <= thr and (not measurement.has_continuity_core or gsim < 0.50):
                    return "noise_floor_ms2_seed"
            elif y is not None and len(y) > 0:
                dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
                loc_pad = max(float(effective.ms2_rt_tolerance), 2.0 * dt, 1.0)
                has_local = bool(np.any(y[np.abs(t - feature.seed_rt_seconds) <= loc_pad] > 0))
                if not has_local:
                    return "noise_floor_ms2_seed"
                has_core = bool(_has_continuity_core(y, 3))
                if height <= 2.0 * thr and (not has_core or gsim < 0.50):
                    return "noise_floor_ms2_seed"
    return None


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
    discarded_index = _build_discarded_index(discarded_spans) if discarded_spans else {}
    measurements = []
    seed_index = []  # Sorted (m/z, feature index); only added features are indexed.
    first_feature = len(features)
    for i in sorted(range(len(records)), key=lambda i: records[i].spectrum_index):
        scan = records[i]
        if assignments[i].feature_index is not None or ineligible_reason(scan, config):
            continue
        if scan.peak_count is not None and scan.peak_count == 0:
            assignments[i] = MS2Assignment(None, "empty_ms2_spectrum")
            continue
        polarity = scan.polarity
        if polarity == "unknown" and len(polarities) == 1:
            polarity = polarities[0]
        effective = config_for(polarity, config, configs)
        if _hits_discarded_span(scan, polarity, effective, discarded_index):
            assignments[i] = MS2Assignment(None, "discarded_ms1_noise")
            continue
        refined = (
            stats.get("parameter_tuning", {}).get("polarities", {}).get(polarity, {}).get("status")
            == "tuned"
        )
        extraction_polarity = polarity
        if polarity == "unknown" and len(polarities) > 1:
            extraction_polarity = None
        elif polarities == ["unknown"]:
            extraction_polarity = "unknown" if len(ms2_polarities) <= 1 else None
        tolerance = mass_radius(scan.precursor_mz, effective, "ms2")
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
            measurements.append(_Measurement(best, extraction_polarity, refine=refined))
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
                raw_mz, raw_y = scan.mz, scan.intensity
                need_centroid = not scan.centroided and (
                    any(measurements[i].refine for i in query_ids)
                    or (
                        effective.noise_mode == "adaptive"
                        and effective.noise_estimator == "robust"
                    )
                )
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
                values = eic_intensities(
                    scan.mz,
                    scan.intensity,
                    targets[query_ids],
                    np.array([_radius(targets[i], effective) for i in query_ids]),
                )
                thresholds, scan_dense = regional_thresholds_with_density(
                    scan.mz, scan.intensity, targets[query_ids], effective
                )
                dense_thresholds = thresholds
                if scan.centroided:
                    is_dense_centroid = bool(scan_dense)
                elif need_centroid and effective.noise_mode == "adaptive" and effective.noise_estimator == "robust":
                    is_dense_centroid = bool(
                        _scan_is_dense(raw_mz, raw_y, float(effective.noise_window_da))
                    )
                    if is_dense_centroid:
                        dense_thresholds = regional_thresholds(
                            raw_mz, raw_y, targets[query_ids], effective
                        )
                else:
                    is_dense_centroid = False
                keep_fixed_trace = (
                    config.group_ions
                    or effective.peak_shape_guard
                    or (
                        effective.noise_mode == "adaptive"
                        and effective.noise_estimator == "robust"
                    )
                )
                for i, value, threshold, dense_thr in zip(
                    query_ids, values, thresholds, dense_thresholds
                ):
                    measurement = measurements[i]
                    feature = features[measurement.feature_index]
                    measurement.scans += 1
                    if is_dense_centroid:
                        measurement.dense_scans += 1
                        insort(
                            measurement.dense_thresholds,
                            (abs(scan.rt - feature.seed_rt_seconds), scan.rt, float(dense_thr)),
                        )
                        del measurement.dense_thresholds[3:]
                    insort(
                        measurement.noise_references,
                        (abs(scan.rt - feature.seed_rt_seconds), scan.rt, float(threshold)),
                    )
                    del measurement.noise_references[3:]
                    if measurement.refine:
                        if measurement.sampling_limit:
                            continue
                        radius = _radius(targets[i], effective)
                        a, b = (
                            np.searchsorted(raw_mz, targets[i] - radius),
                            np.searchsorted(raw_mz, targets[i] + radius, side="right"),
                        )
                        measurement.sampled_values += b - a
                        if (
                            b - a > 64
                            or measurement.sampled_values > 100000
                            or len(measurement.samples) >= 10000
                        ):
                            measurement.sampling_limit = True
                            retained_values -= measurement.retained_values
                            measurement.retained_values = 0
                            measurement.samples.clear()
                        else:
                            measurement.samples.append(
                                (scan.rt, raw_mz[a:b].copy(), raw_y[a:b].copy())
                            )
                            measurement.retained_values += b - a
                            retained_values += b - a
                            stats["ms2_gapfill_peak_retained_values"] = max(
                                stats["ms2_gapfill_peak_retained_values"], int(retained_values)
                            )
                        continue
                    if measurement.previous_rt is not None:
                        delta = scan.rt - measurement.previous_rt
                        if delta <= effective.gapfill_max_gap_seconds:
                            measurement.area += (
                                delta * (measurement.previous_intensity + value) * 0.5
                            )
                    measurement.previous_rt = scan.rt
                    measurement.previous_intensity = float(value)
                    if value > 0:
                        feature.scan_count += 1
                        if value > (feature.peak_height or 0.0):
                            feature.peak_height = float(value)
                            feature.rt_apex_seconds = scan.rt
                    if keep_fixed_trace:
                        measurement.trace.append((float(value), scan.rt))
    pruned_reasons = {}
    for measurement in measurements:
        feature = features[measurement.feature_index]
        effective = config_for(feature.polarity, config, configs)
        if measurement.refine:
            finish_refined(measurement)
            reason = _seeded_prune_reason(feature, measurement, effective)
            if reason is not None:
                pruned_reasons[measurement.feature_index] = reason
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
            reason = _seeded_prune_reason(feature, measurement, effective, trace_arr)
            if reason is not None:
                pruned_reasons[measurement.feature_index] = reason
    if pruned_reasons:
        retained = features[:first_feature]
        remap = {i: i for i in range(first_feature)}
        for old_idx in range(first_feature, len(features)):
            if old_idx not in pruned_reasons:
                remap[old_idx] = len(retained)
                retained.append(features[old_idx])
        features[:] = retained
        assignments = [
            (
                MS2Assignment(None, pruned_reasons[a.feature_index])
                if a.feature_index in pruned_reasons
                else MS2Assignment(remap[a.feature_index], a.reason)
                if a.feature_index is not None
                else a
            )
            for a in assignments
        ]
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
    return assignments
