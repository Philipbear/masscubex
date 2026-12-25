"""MS2 association without loading an entire file's MS1 or fragment spectra."""

from collections import Counter
from dataclasses import dataclass, replace
import math

import numpy as np

from .readers import MS2Scan
from .tuning import config_for
from .mass_tolerance import mass_radius
from .upstream_adapter import preprocess_ms2


def _matches_parent_ref(parent, precursor_ref):
    return parent.native_id == precursor_ref or precursor_ref in parent.collapsed_native_ids


class MS2Collector:
    def __init__(self, config, configs=None):
        self.config = config
        self.configs = configs
        self.records = []
        self.noise_records = (
            []
            if config.noise_mode == "adaptive" and config.noise_estimator == "consistency"
            else None
        )

    def ms1_stream(self, scans):
        """Collect compact MS2 records while yielding MS1 scans to the extractor."""
        previous = {}
        for scan in scans:
            if not isinstance(scan, MS2Scan):
                previous[scan.polarity] = scan
                yield scan
                continue
            if self.noise_records is not None:
                # Noise protection uses original acquisition metadata, before
                # association infers polarity/intensity or prunes fragments.
                self.noise_records.append(replace(scan, mz=None, intensity=None))
            if scan.polarity == "unknown":
                scan.polarity_source = "unknown"
                if scan.precursor_ref:
                    parents = [
                        s
                        for s in previous.values()
                        if _matches_parent_ref(s, scan.precursor_ref)
                    ]
                    if len(parents) == 1 and parents[0].polarity != "unknown":
                        scan.polarity = parents[0].polarity
                        scan.polarity_source = "precursor_reference"
            effective = config_for(scan.polarity, self.config, self.configs)
            preprocess_ms2(scan, effective)
            if scan.precursor_intensity is not None and scan.precursor_intensity > 0:
                scan.intensity_source = "metadata"
            else:
                scan.precursor_intensity = None
                parent = previous.get(scan.polarity)
                if parent is None and len(previous) == 1:
                    candidate = next(iter(previous.values()))
                    if "unknown" in (candidate.polarity, scan.polarity):
                        parent = candidate
                if (
                    parent is not None
                    and scan.rt is not None
                    and scan.precursor_mz is not None
                    and 0 <= scan.rt - parent.rt <= effective.precursor_max_age_seconds
                    and (
                        not scan.precursor_ref
                        or _matches_parent_ref(parent, scan.precursor_ref)
                    )
                ):
                    tolerance = mass_radius(scan.precursor_mz, effective, "ms2")
                    left = np.searchsorted(parent.mz, scan.precursor_mz - tolerance)
                    right = np.searchsorted(parent.mz, scan.precursor_mz + tolerance, side="right")
                    if right > left:
                        if parent.centroided:
                            closest = left + np.argmin(
                                abs(parent.mz[left:right] - scan.precursor_mz)
                            )
                            value = float(parent.intensity[closest])
                        else:
                            value = float(np.max(parent.intensity[left:right]))
                        if value > 0:
                            scan.precursor_intensity = value
                            scan.intensity_source = "preceding_ms1"
                            scan._intensity_polarity = parent.polarity
            if scan.mz is not None and len(scan.mz):
                if scan.fragment_intensity is None:
                    scan.fragment_intensity = float(np.sum(scan.intensity, dtype=np.float64))
                if scan.peak_count is None:
                    scan.peak_count = int(len(scan.mz))
                keep = np.flatnonzero(
                    scan.intensity >= scan.intensity.max() * self.config.isf_min_relative_intensity
                )
                if self.config.isf_max_peaks and len(keep) > self.config.isf_max_peaks:
                    order = np.argsort(-scan.intensity[keep], kind="stable")
                    keep = np.sort(keep[order[: self.config.isf_max_peaks]])
                scan.mz, scan.intensity = scan.mz[keep], scan.intensity[keep]
            elif scan.mz is not None and scan.peak_count is None:
                scan.peak_count = 0
            self.records.append(scan)


@dataclass(frozen=True, slots=True)
class MS2Assignment:
    feature_index: int | None
    reason: str


def ineligible_reason(scan, config):
    """Return only metadata/explicit-policy exclusions, never a guessed DIA label."""
    if scan.precursor_count > 1:
        return "multiple_precursors"
    if scan.precursor_count < 1 or scan.precursor_mz is None:
        return "missing_precursor_mz"
    if scan.rt is None:
        return "missing_retention_time"
    if (
        config.ms2_max_isolation_width > 0
        and scan.isolation_width is not None
        and scan.isolation_width > config.ms2_max_isolation_width
    ):
        return "isolation_width_limit"
    return None


def _instantaneous_intensity(feature, rt):
    """Interpolate MS1 feature intensity at the MS2 acquisition retention time."""
    trace = feature.trace
    if trace is not None and len(trace) > 0:
        times = trace[:, 1]
        values = trace[:, 0]
        if len(times) == 1:
            return float(values[0])
        if times[0] <= rt <= times[-1]:
            return float(np.interp(rt, times, values))
        return 0.0
    return float(feature.peak_height or 0.0)


def associate_ms2(features, records, config, stats, configs=None):
    """Assign each single-precursor MS2 to at most one chromatographic feature.

    When multiple features overlap in polarity, m/z and RT, score candidates by
    instantaneous MS1 intensity at the MS2 RT weighted by a Gaussian mass-error
    likelihood (preventing distant strong neighbors from stealing weak targets).
    """
    if not records:
        apply_ms2_assignments(features, records, [], config, stats)
        return []
    masses = np.array([feature.mz for feature in features], dtype=np.float64)
    order = np.argsort(masses, kind="stable")
    sorted_masses = masses[order]
    edges = np.asarray(
        [
            (f._peak_edges[0] * 60.0, f._peak_edges[1] * 60.0)
            if f._peak_edges is not None
            else (f.rt_start_seconds, f.rt_end_seconds)
            for f in features
        ],
        dtype=np.float64,
    ).reshape(-1, 2)
    assignments = []
    polarities = set(stats.get("ms1_polarities", [f.polarity for f in features]))
    mixed = len(polarities) > 1 or (
        "unknown" in polarities and len({s.polarity for s in records} - {"unknown"}) > 1
    )
    for scan in records:
        if (
            mixed
            and scan.intensity_source == "preceding_ms1"
            and (scan.polarity == "unknown" or scan._intensity_polarity != scan.polarity)
        ):
            scan.precursor_intensity = None
            scan.intensity_source = "unavailable"
        effective = config_for(scan.polarity, config, configs)
        reason = ineligible_reason(scan, effective)
        if reason is not None:
            assignments.append(MS2Assignment(None, reason))
            continue
        if scan.polarity == "unknown" and mixed:
            assignments.append(MS2Assignment(None, "ambiguous_polarity"))
            continue
        tolerance = mass_radius(scan.precursor_mz, effective, "ms2")
        left = np.searchsorted(sorted_masses, scan.precursor_mz - tolerance)
        right = np.searchsorted(sorted_masses, scan.precursor_mz + tolerance, side="right")
        mass_candidates = order[left:right]
        polarity_candidates = [
            int(i)
            for i in mass_candidates
            if (
                features[i].polarity == scan.polarity
                or (not mixed and (scan.polarity == "unknown" or features[i].polarity == "unknown"))
            )
            and abs(features[i].mz - scan.precursor_mz) < tolerance
        ]
        rt_margin = effective.ms2_rt_tolerance
        candidates = [
            i
            for i in polarity_candidates
            if edges[i, 0] - rt_margin <= scan.rt <= edges[i, 1] + rt_margin
        ]
        if (
            scan.polarity == "unknown"
            and len({features[i].polarity for i in candidates} - {"unknown"}) > 1
        ):
            assignments.append(MS2Assignment(None, "ambiguous_polarity"))
            continue
        if not candidates:
            reason = (
                "no_feature_mz"
                if not len(mass_candidates)
                else "no_feature_polarity"
                if not polarity_candidates
                else "no_feature_rt"
            )
            assignments.append(MS2Assignment(None, reason))
            continue
        if len(candidates) == 1:
            best = candidates[0]
        else:
            sigma_mz = max(
                0.002,
                min(tolerance / 3.0, mass_radius(scan.precursor_mz, effective, "ms1")),
            )

            def candidate_rank(i):
                feat = features[i]
                dmz = abs(feat.mz - scan.precursor_mz)
                inst = _instantaneous_intensity(feat, scan.rt)
                height = float(feat.peak_height or 0.0)
                eff_int = inst if inst > 0.0 else 0.05 * height
                z = dmz / sigma_mz
                mass_weight = math.exp(-0.5 * z * z) if z < 25.0 else 0.0
                return (
                    eff_int * mass_weight,
                    -dmz,
                    -abs(scan.rt - feat.rt_apex_seconds),
                    height,
                    -i,
                )

            best = max(candidates, key=candidate_rank)
        assignments.append(MS2Assignment(best, "matched"))
    apply_ms2_assignments(features, records, assignments, config, stats)
    return assignments


def apply_ms2_assignments(features, records, assignments, config, stats):
    """Publish scan references and best spectra from the single authoritative mapping."""
    if len(assignments) != len(records):
        raise ValueError("Every MS2 record must have exactly one assignment outcome")
    assigned = [[] for _ in features]
    unresolved = []
    reasons = Counter()
    for i, (scan, assignment) in enumerate(zip(records, assignments)):
        if assignment.feature_index is not None:
            assigned[assignment.feature_index].append(i)
        else:
            reasons[assignment.reason] += 1
            unresolved.append(
                {
                    "spectrum_index": scan.spectrum_index,
                    "native_id": scan.native_id,
                    "scan_number": scan.scan_number,
                    "rt_seconds": scan.rt,
                    "precursor_mz": scan.precursor_mz,
                    "polarity": scan.polarity,
                    "precursor_count": scan.precursor_count,
                    "isolation_width": scan.isolation_width,
                    "reason": assignment.reason,
                    "polarity_source": scan.polarity_source,
                }
            )
    stats.update(
        ms2_scans=len(records),
        ms2_assigned=len(records) - len(unresolved),
        ms2_unassigned=len(unresolved),
        ms2_skipped_wide_isolation=reasons["isolation_width_limit"],
        ms2_skipped_multiprecursor=reasons["multiple_precursors"],
        ms2_missing_metadata=reasons["missing_precursor_mz"] + reasons["missing_retention_time"],
        ms2_ambiguous_polarity=reasons["ambiguous_polarity"],
        ms2_unassigned_reasons=dict(sorted(reasons.items())),
        unassigned_ms2=unresolved,
        ms2_polarity_inferences=[
            {
                "spectrum_index": s.spectrum_index,
                "native_id": s.native_id,
                "polarity": s.polarity,
                "precursor_ref": s.precursor_ref,
            }
            for s in records
            if s.polarity_source == "precursor_reference"
        ],
    )
    fallback_ids = []
    stats["best_ms2_apex_fallback_feature_ids"] = fallback_ids
    scan_number_counts = Counter(scan.scan_number for scan in records)
    reference_fallbacks = []
    stats["ms2_identifier_fallbacks"] = reference_fallbacks
    identifier_fallbacks = []
    stats["best_ms2_identifier_fallbacks"] = identifier_fallbacks
    for feature_id, (feature, indices) in enumerate(zip(features, assigned), 1):
        if not indices and feature.ms2_count == 0:
            continue
        indices.sort(key=lambda i: records[i].spectrum_index)
        feature._ms2_records = tuple(indices)
        feature.ms2_count = len(indices)
        feature.ms2_scan_numbers = tuple(records[i].scan_number for i in indices)
        feature.ms2_native_ids = tuple(records[i].native_id for i in indices)
        feature.ms2_spectrum_indices = tuple(records[i].spectrum_index for i in indices)
        for position, index in enumerate(indices):
            scan = records[index]
            if scan.scan_number is None or scan_number_counts[scan.scan_number] > 1:
                reference_fallbacks.append(
                    {
                        "feature_id": feature_id,
                        "ms2_list_index": position,
                        "scan_number": scan.scan_number,
                        "native_id": scan.native_id,
                        "spectrum_index": scan.spectrum_index,
                    }
                )
        feature.best_ms2_scan_number = None
        feature.best_ms2_native_id = None
        feature.best_ms2_spectrum_index = None
        feature.best_ms2_precursor_mz = None
        feature.best_ms2_isolation_width = None
        feature.best_ms2_peak_count = None
        feature.best_ms2_selection_method = None
        feature.best_ms2_score = None
        feature.best_ms2_fragment_intensity = None
        feature.best_ms2_precursor_intensity = None
        feature.best_ms2_precursor_intensity_source = None
        if not indices:
            continue

        def value(scan):
            return (
                scan.fragment_intensity
                if config.best_ms2 == "fragment_intensity"
                else scan.precursor_intensity
            )

        def ranking(i):
            scan = records[i]
            intensity = value(scan)
            has_val = intensity is not None
            score = intensity if has_val else -1.0
            distance = abs(scan.rt - feature.rt_apex_seconds)
            return (
                (-distance, score, -scan.spectrum_index)
                if config.best_ms2 == "apex"
                else (has_val, score, -distance, -scan.spectrum_index)
            )

        best = records[max(indices, key=ranking)]
        feature.best_ms2_scan_number = best.scan_number
        feature.best_ms2_native_id = best.native_id
        feature.best_ms2_spectrum_index = best.spectrum_index
        feature.best_ms2_precursor_mz = best.precursor_mz
        feature.best_ms2_isolation_width = best.isolation_width
        feature.best_ms2_peak_count = (
            best.peak_count
            if best.peak_count is not None
            else (int(len(best.mz)) if best.mz is not None else None)
        )
        if best.scan_number is None or scan_number_counts[best.scan_number] > 1:
            identifier_fallbacks.append(
                {
                    "feature_id": feature_id,
                    "native_id": best.native_id,
                    "spectrum_index": best.spectrum_index,
                }
            )
        method = config.best_ms2
        if method != "apex" and value(best) is None:
            method = "apex_fallback"
            fallback_ids.append(feature_id)
        feature.best_ms2_selection_method = method
        feature.best_ms2_score = (
            abs(best.rt - feature.rt_apex_seconds)
            if method in {"apex", "apex_fallback"}
            else value(best)
        )
        feature.best_ms2_fragment_intensity = best.fragment_intensity
        feature.best_ms2_precursor_intensity = best.precursor_intensity
        feature.best_ms2_precursor_intensity_source = best.intensity_source
