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


_C13_DELTA = 1.003354835
_PRECURSOR_REMOVAL_DA = 1.6


def _isolation_window_bounds(scan, target_tol: float) -> tuple[float, float]:
    """Resolve effective quadrupole isolation window [win_lo, win_hi] in Da."""
    pmz = float(scan.precursor_mz)
    iso_center = (
        float(scan.isolation_target_mz)
        if scan.isolation_target_mz is not None
        and math.isfinite(scan.isolation_target_mz)
        and scan.isolation_target_mz > 0.0
        else pmz
    )
    w_lo = (
        float(scan.isolation_lower_offset)
        if scan.isolation_lower_offset is not None
        and math.isfinite(scan.isolation_lower_offset)
        and scan.isolation_lower_offset > 0.0
        else (
            0.5 * float(scan.isolation_width)
            if scan.isolation_width is not None
            and math.isfinite(scan.isolation_width)
            and scan.isolation_width > 0.0
            else 0.5
        )
    )
    w_hi = (
        float(scan.isolation_upper_offset)
        if scan.isolation_upper_offset is not None
        and math.isfinite(scan.isolation_upper_offset)
        and scan.isolation_upper_offset > 0.0
        else (
            0.5 * float(scan.isolation_width)
            if scan.isolation_width is not None
            and math.isfinite(scan.isolation_width)
            and scan.isolation_width > 0.0
            else 0.5
        )
    )
    # Keep the true physical quadrupole isolation window center whenever finite & plausible.
    # Never silently recenter M+1 / M+2 isotope-triggered scans back onto M0 (that would
    # fabricate a high PIF for an isotope-fragmented spectrum whose fragments are 13C-shifted).
    # Only fall back to pmz if isolation_target_mz is manifestly corrupt (> max(10 Da, 2*width)).
    if abs(iso_center - pmz) > max(10.0, 2.0 * (w_lo + w_hi)):
        iso_center = pmz
    return iso_center - w_lo, iso_center + w_hi


def _scan_pif_components(
    mz: np.ndarray,
    intensity: np.ndarray,
    centroided: bool,
    target_mz: float,
    win_lo: float,
    win_hi: float,
    target_tol: float,
    precursor_charge: int | None,
) -> tuple[float, float]:
    """Compute (target_intensity, contaminant_intensity) within an MS1 isolation window.

    Excludes the target precursor's own M+1 / M+2 isotopes (bounded at <= 1.2x target)
    so wide windows or z>=2 precursors are not penalized for their own isotope envelope.
    """
    n = int(mz.size)
    if n == 0:
        return 0.0, 0.0
    left = int(np.searchsorted(mz, win_lo, side="left"))
    right = int(np.searchsorted(mz, win_hi, side="right"))
    if right <= left:
        return 0.0, 0.0

    peaks_mz: list[float] = []
    peaks_y: list[float] = []
    if centroided:
        for j in range(left, right):
            yv = float(intensity[j])
            if yv > 0.0:
                peaks_mz.append(float(mz[j]))
                peaks_y.append(yv)
    else:
        i = max(1, left)
        lim = min(right, n - 1)
        while i < lim:
            if intensity[i] <= intensity[i - 1]:
                i += 1
                continue
            r = i
            while r + 1 < n and intensity[r + 1] == intensity[i]:
                r += 1
            if r < n - 1 and intensity[r] > intensity[r + 1]:
                apex = (i + r) // 2
                am = float(mz[apex])
                ay = float(intensity[apex])
                if win_lo <= am <= win_hi and ay > 0.0:
                    peaks_mz.append(am)
                    peaks_y.append(ay)
            i = r + 1
        if not peaks_mz:
            best_j = left + int(np.argmax(intensity[left:right]))
            by = float(intensity[best_j])
            if by > 0.0:
                peaks_mz.append(float(mz[best_j]))
                peaks_y.append(by)
        elif len(peaks_mz) > 1:
            pmax = max(peaks_y)
            floor = 0.01 * pmax
            fm = []
            fy = []
            for m_k, y_k in zip(peaks_mz, peaks_y):
                if y_k >= floor:
                    fm.append(m_k)
                    fy.append(y_k)
            peaks_mz, peaks_y = fm, fy

    if not peaks_mz:
        return 0.0, 0.0

    i_target = 0.0
    non_target: list[tuple[float, float]] = []
    for m_k, y_k in zip(peaks_mz, peaks_y):
        if abs(m_k - target_mz) <= target_tol:
            i_target += y_k
        else:
            non_target.append((m_k, y_k))

    az = abs(int(precursor_charge)) if precursor_charge is not None else 0
    z = az if 1 <= az <= 3 else 1
    iso_tol = max(target_tol, 0.015 / z)
    m1_step = _C13_DELTA / z
    m2_lo = 1.9950 / z - iso_tol
    m2_hi = 2.0070 / z + iso_tol
    i_contam = 0.0
    for m_k, y_k in non_target:
        if i_target > 0.0 and m_k > target_mz:
            dm = m_k - target_mz
            if y_k <= 1.2 * i_target and (
                abs(dm - m1_step) <= iso_tol or (m2_lo <= dm <= m2_hi)
            ):
                continue
        i_contam += y_k
    return i_target, i_contam


def _finalize_pif(
    scan,
    it1: float | None,
    ic1: float | None,
    t1: float | None,
    it2: float | None = None,
    ic2: float | None = None,
    t2: float | None = None,
) -> None:
    if t1 is not None and t2 is not None and t2 > t1 and scan.rt is not None:
        alpha = max(0.0, min(1.0, (float(scan.rt) - t1) / (t2 - t1)))
        i_t = (1.0 - alpha) * it1 + alpha * it2
        i_c = (1.0 - alpha) * ic1 + alpha * ic2
    elif t1 is not None:
        i_t, i_c = it1, ic1
    elif t2 is not None:
        i_t, i_c = it2, ic2
    else:
        scan.precursor_purity = None
        return
    tot = i_t + i_c
    if tot > 0.0 and math.isfinite(tot):
        scan.precursor_purity = max(0.0, min(1.0, i_t / tot))
    else:
        scan.precursor_purity = None


def purity_weighted_ms2_scores(
    pifs: list[float | None],
    clean_frags: list[float | None],
    inf_peaks: list[int | None],
    total_frags: list[float | None],
    peak_counts: list[int | None],
) -> tuple[list[float], bool]:
    """Scale-invariant PIF^2 * log-relative-sensitivity * fragment-richness MS2 quality score.

    Shared identically by single-file extraction and cross-sample cohort best-MS2 selection.
    Returns ``(scores, has_any_signal)``.
    """
    n = len(pifs)
    if n == 0:
        return [], False
    use_clean = any(v is not None and math.isfinite(v) and v > 0.0 for v in clean_frags)
    eff_pifs: list[float] = []
    s_targets: list[float] = []
    n_effs: list[int] = []
    s_max = 0.0
    for i in range(n):
        raw_pif = pifs[i]
        pif = (
            max(0.01, min(1.0, float(raw_pif)))
            if raw_pif is not None and math.isfinite(raw_pif)
            else 0.5
        )
        if use_clean:
            fv = clean_frags[i]
            f_eff = float(fv) if fv is not None and math.isfinite(fv) and fv > 0.0 else 0.0
            nv = inf_peaks[i]
            n_eff = int(nv) if nv is not None and nv > 0 else 0
        else:
            fv = total_frags[i]
            f_eff = float(fv) if fv is not None and math.isfinite(fv) and fv > 0.0 else 0.0
            nv = peak_counts[i]
            n_eff = int(nv) if nv is not None and nv > 0 else 0
        st = pif * f_eff
        eff_pifs.append(pif)
        s_targets.append(st)
        n_effs.append(n_eff)
        if st > s_max:
            s_max = st
    if s_max <= 0.0:
        return [0.0] * n, False
    scores: list[float] = []
    for i in range(n):
        st = s_targets[i]
        if st <= 0.0:
            scores.append(0.0)
            continue
        pif = eff_pifs[i]
        g_sens = max(0.05, min(1.0, 1.0 + math.log10(st / s_max) / 3.0))
        nf = n_effs[i]
        g_pk = (float(nf) / float(nf + 2)) if nf > 0 else 0.1
        scores.append((pif * pif) * g_sens * g_pk)
    return scores, True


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
        pending_pif: list[tuple] = []
        for scan in scans:
            if not isinstance(scan, MS2Scan):
                # Finalize bracketing PIF interpolation for pending MS2 scans matching this MS1 polarity
                if pending_pif:
                    still_pending = []
                    for item in pending_pif:
                        (
                            ms2_s,
                            eff_cfg,
                            win_lo,
                            win_hi,
                            target_tol,
                            exp_pol,
                            it1,
                            ic1,
                            t1,
                        ) = item
                        if exp_pol is None or exp_pol == scan.polarity:
                            if (
                                ms2_s.rt is not None
                                and 0.0 <= scan.rt - ms2_s.rt <= eff_cfg.precursor_max_age_seconds
                            ):
                                it2, ic2 = _scan_pif_components(
                                    scan.mz,
                                    scan.intensity,
                                    scan.centroided,
                                    float(ms2_s.precursor_mz),
                                    win_lo,
                                    win_hi,
                                    target_tol,
                                    ms2_s.precursor_charge,
                                )
                                _finalize_pif(ms2_s, it1, ic1, t1, it2, ic2, float(scan.rt))
                            else:
                                _finalize_pif(ms2_s, it1, ic1, t1)
                        else:
                            still_pending.append(item)
                    pending_pif = still_pending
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

            # Resolve preceding MS1 scan (used for both precursor_intensity fallback and PIF)
            parent = previous.get(scan.polarity)
            if parent is None and len(previous) == 1:
                candidate = next(iter(previous.values()))
                if "unknown" in (candidate.polarity, scan.polarity):
                    parent = candidate
            valid_parent = (
                parent is not None
                and scan.rt is not None
                and scan.precursor_mz is not None
                and 0 <= scan.rt - parent.rt <= effective.precursor_max_age_seconds
                and (not scan.precursor_ref or _matches_parent_ref(parent, scan.precursor_ref))
            )

            if scan.precursor_intensity is not None and scan.precursor_intensity > 0:
                scan.intensity_source = "metadata"
            else:
                scan.precursor_intensity = None
                if valid_parent:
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

            # Compute preceding-MS1 half of bracketing PIF and queue for next-MS1 interpolation.
            # Note: PIF measures the physical quadrupole composition at t = scan.rt, so it uses
            # the chronologically closest preceding same-polarity MS1 even on pipelined instruments
            # (e.g., Orbitrap Exploris 480) where precursor_ref points 1-2 MS1 cycles earlier.
            valid_pif_prev = (
                parent is not None
                and scan.rt is not None
                and scan.precursor_mz is not None
                and 0 <= scan.rt - parent.rt <= effective.precursor_max_age_seconds
            )
            if (
                scan.precursor_count == 1
                and scan.precursor_mz is not None
                and math.isfinite(scan.precursor_mz)
                and scan.rt is not None
                and math.isfinite(scan.rt)
            ):
                target_tol = max(0.01, mass_radius(float(scan.precursor_mz), effective, "ms1"))
                win_lo, win_hi = _isolation_window_bounds(scan, target_tol)
                if valid_pif_prev:
                    it1, ic1 = _scan_pif_components(
                        parent.mz,
                        parent.intensity,
                        parent.centroided,
                        float(scan.precursor_mz),
                        win_lo,
                        win_hi,
                        target_tol,
                        scan.precursor_charge,
                    )
                    t1: float | None = float(parent.rt)
                    exp_pol: str | None = (
                        scan.polarity if scan.polarity != "unknown" else parent.polarity
                    )
                else:
                    it1, ic1, t1 = None, None, None
                    exp_pol = scan.polarity if scan.polarity != "unknown" else None
                pending_pif.append(
                    (scan, effective, win_lo, win_hi, target_tol, exp_pol, it1, ic1, t1)
                )

            if scan.mz is not None and len(scan.mz):
                if scan.fragment_intensity is None:
                    scan.fragment_intensity = float(np.sum(scan.intensity, dtype=np.float64))
                if scan.peak_count is None:
                    scan.peak_count = int(len(scan.mz))
                if scan.clean_fragment_intensity is None:
                    if (
                        scan.precursor_mz is not None
                        and math.isfinite(scan.precursor_mz)
                        and scan.precursor_mz > 0.0
                    ):
                        cmask = (scan.mz < float(scan.precursor_mz) - _PRECURSOR_REMOVAL_DA) & (
                            scan.intensity > 0.0
                        )
                    else:
                        cmask = scan.intensity > 0.0
                    if np.any(cmask):
                        cy = scan.intensity[cmask]
                        scan.clean_fragment_intensity = float(np.sum(cy, dtype=np.float64))
                        cmax = float(np.max(cy))
                        scan.informative_peak_count = int(np.count_nonzero(cy >= 0.01 * cmax))
                    else:
                        scan.clean_fragment_intensity = 0.0
                        scan.informative_peak_count = 0
                keep = np.flatnonzero(
                    scan.intensity >= scan.intensity.max() * self.config.isf_min_relative_intensity
                )
                if self.config.isf_max_peaks and len(keep) > self.config.isf_max_peaks:
                    order = np.argsort(-scan.intensity[keep], kind="stable")
                    keep = np.sort(keep[order[: self.config.isf_max_peaks]])
                scan.mz, scan.intensity = scan.mz[keep], scan.intensity[keep]
            elif scan.mz is not None:
                if scan.peak_count is None:
                    scan.peak_count = 0
                if scan.clean_fragment_intensity is None:
                    scan.clean_fragment_intensity = 0.0
                    scan.informative_peak_count = 0
            self.records.append(scan)

        for ms2_s, _, _, _, _, _, it1, ic1, t1 in pending_pif:
            _finalize_pif(ms2_s, it1, ic1, t1)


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
        if mixed and scan.polarity == "unknown":
            scan.precursor_purity = None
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
        mass_candidates = [
            int(i)
            for i in order[left:right]
            if abs(features[int(i)].mz - scan.precursor_mz) < tolerance
        ]
        polarity_candidates = [
            i
            for i in mass_candidates
            if (
                features[i].polarity == scan.polarity
                or (not mixed and (scan.polarity == "unknown" or features[i].polarity == "unknown"))
            )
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
        feature.best_ms2_precursor_purity = None
        feature.best_ms2_precursor_intensity = None
        feature.best_ms2_precursor_intensity_source = None
        if not indices:
            continue

        if config.best_ms2 == "purity_weighted":
            pw_scores, has_pw_signal = purity_weighted_ms2_scores(
                [records[i].precursor_purity for i in indices],
                [records[i].clean_fragment_intensity for i in indices],
                [records[i].informative_peak_count for i in indices],
                [records[i].fragment_intensity for i in indices],
                [
                    records[i].peak_count
                    if records[i].peak_count is not None
                    else (int(len(records[i].mz)) if records[i].mz is not None else None)
                    for i in indices
                ],
            )
            score_by_i = dict(zip(indices, pw_scores))

            def ranking_pw(i):
                scan = records[i]
                distance = abs(scan.rt - feature.rt_apex_seconds)
                if not has_pw_signal:
                    return (-distance, 0.0, -scan.spectrum_index)
                return (score_by_i[i], -distance, -scan.spectrum_index)

            best_i = max(indices, key=ranking_pw)
            best = records[best_i]
            best_score_val = score_by_i[best_i] if has_pw_signal else None
        else:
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

            best_i = max(indices, key=ranking)
            best = records[best_i]
            best_score_val = value(best)
            has_pw_signal = best_score_val is not None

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
        if method != "apex" and not has_pw_signal:
            method = "apex_fallback"
            fallback_ids.append(feature_id)
        feature.best_ms2_selection_method = method
        feature.best_ms2_score = (
            abs(best.rt - feature.rt_apex_seconds)
            if method in {"apex", "apex_fallback"}
            else best_score_val
        )
        feature.best_ms2_fragment_intensity = best.fragment_intensity
        feature.best_ms2_precursor_purity = best.precursor_purity
        feature.best_ms2_precursor_intensity = best.precursor_intensity
        feature.best_ms2_precursor_intensity_source = best.intensity_source
