"""Bounded, deterministic calibration from strong MS1 peaks, separately by polarity.

This estimates repeatability and chromatographic timing, not absolute mass
accuracy. Noise settings are never tuned. Unsupported estimates retain the
configured fallback values and carry explicit reasons in provenance.
"""

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, replace
import heapq
import time

import numpy as np
from numba import njit

from .centroid import centroid_profile
from .calibration import measure_representative, reference_measurements
from .config import Config, TUNABLE_FIELDS
from .features import TraceTracker
from .mass_tolerance import MassRegion, calibration_edges
from .noise_regions import profile_baseline_bins
from .pilot_sampling import AcquisitionRange, discover_ranges, strongest_per_region
from .readers import MS2Scan, iter_scans
from .upstream_adapter import merge_centroids


POLICY_VERSION = 6


def config_for(polarity, config, configs=None):
    if not configs:
        return config
    if polarity in configs:
        return configs[polarity]
    if polarity == "unknown" and len(configs) == 1:
        return next(iter(configs.values()))
    return config


@dataclass(frozen=True, slots=True)
class Representative:
    mz: float
    rt: float
    start: float
    end: float
    height: float
    fwhm: float
    width: float
    mass_error_da: float
    mass_error_ppm: float
    observations: int
    gaussian_similarity: float = 1.0


@dataclass
class TuningResult:
    configs: dict
    diagnostics: dict


@njit(cache=True, nogil=True)
def competing_peaks(mz, intensity, indices, ppm, da):
    flags = np.zeros(len(indices))
    for k, i in enumerate(indices):
        tolerance = max(da, mz[i] * ppm * 1e-6)
        left = np.searchsorted(mz, mz[i] - tolerance)
        right = np.searchsorted(mz, mz[i] + tolerance, side="right")
        for j in range(left, right):
            if i != j and intensity[j] >= intensity[i] * 0.2:
                flags[k] = 1.0
                break
    return flags


def representative(trace, config):
    """Measure a complete, isolated peak for the calibration candidate pool."""
    values, reason = measure_representative(
        trace,
        float(config.tuning_search_da),
        float(config.tuning_search_ppm),
        float(config.tuning_min_gaussian_similarity),
    )
    return (
        (Representative(*reference_measurements(trace)), None)
        if values is not None
        else (None, reason)
    )


def _inliers(values, floor=1e-9):
    """MAD screen with a multiplicative floor; zero spread cannot reject everything."""
    values = np.asarray(values, dtype=float)
    logs = np.log(np.maximum(values, floor))
    center = np.median(logs)
    scale = 1.4826 * np.median(np.abs(logs - center))
    return np.abs(logs - center) <= max(4.5 * scale, np.log(4.0))


def select_representatives(candidates, maximum):
    """Prefer strong peaks within m/z/RT strata, avoiding a single dominant region."""
    if not candidates:
        return []
    masses = np.array([p.mz for p in candidates])
    times = np.array([p.rt for p in candidates])
    mz_edges = np.quantile(masses, [0.25, 0.5, 0.75])
    rt_edges = np.quantile(times, [0.25, 0.5, 0.75])
    cells = {}
    for peak in sorted(candidates, key=lambda p: (-p.height, p.rt, p.mz)):
        key = (int(np.searchsorted(mz_edges, peak.mz)), int(np.searchsorted(rt_edges, peak.rt)))
        cells.setdefault(key, []).append(peak)
    selected = []
    depth = 0
    while len(selected) < maximum:
        added = False
        for key in sorted(cells):
            if depth < len(cells[key]):
                selected.append(cells[key][depth])
                added = True
                if len(selected) == maximum:
                    break
        if not added:
            break
        depth += 1
    return selected


def _screen_representatives(peaks, config):
    """Screen the candidate pool before outliers can occupy the final quota."""
    if not peaks:
        return [], 0
    keep = _inliers([p.fwhm for p in peaks]) & _mass_inliers([p.mass_error_ppm for p in peaks])
    clean = [p for p, use in zip(peaks, keep) if use]
    return select_representatives(clean, config.tuning_max_peaks), len(peaks)


def _mass_inliers(errors_ppm):
    """Reject an unusually large Q95 error, without excluding precise anchors.

    The 1 ppm additive margin handles zero/quantized residuals. This robust
    one-sided screen precedes, and is distinct from, the mean + 3 SD fit.
    """
    values = np.asarray(errors_ppm, dtype=float)
    center = np.median(values)
    robust_sd = 1.4826 * np.median(np.abs(values - center))
    return values <= center + max(4.5 * robust_sd, 1.0)


def _mass_estimate(errors, config, minimum=(0.0005, 5.0)):
    """One Q95 absolute residual per peak; mean + k * sample SD across peaks."""
    values = np.array([[error, error / mass * 1e6] for error, mass in errors])
    mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
    estimate = np.minimum(
        np.maximum(minimum, mean + config.tuning_mass_sigma * sd),
        [config.tuning_search_da, config.tuning_search_ppm],
    )
    return tuple(float(v) for v in estimate), {
        "count": len(errors),
        "mean_da_ppm": mean.tolist(),
        "sample_sd_da_ppm": sd.tolist(),
        "sigma_multiplier": config.tuning_mass_sigma,
    }


def _precursor_errors(peaks, scans, config, polarity):
    """Match against the union of selected peaks, so regional edges hide no competitor."""
    matcher = getattr(scans, "_match_precursor_residuals", None)
    if matcher is not None:
        residuals = matcher(peaks, config, polarity)
        return {p: float(np.quantile(v, 0.95)) for p, v in zip(peaks, residuals) if len(v)}
    residuals = [[] for _ in peaks]
    for scan in scans:
        if (
            scan.polarity != polarity
            or scan.precursor_count != 1
            or scan.precursor_mz is None
            or scan.rt is None
            or scan.precursor_mz_source != "selected_ion"
        ):
            continue
        tolerance = max(
            config.tuning_search_da, scan.precursor_mz * config.tuning_search_ppm * 1e-6
        )
        hits = [
            i
            for i, p in enumerate(peaks)
            if p.start <= scan.rt <= p.end and abs(p.mz - scan.precursor_mz) <= tolerance
        ]
        if len(hits) == 1:
            index = hits[0]
            residuals[index].append(abs(scan.precursor_mz - peaks[index].mz))
    return {p: float(np.quantile(v, 0.95)) for p, v in zip(peaks, residuals) if v}


def _screen_precursor_errors(peaks, errors):
    values = [(errors[p], p.mz) for p in peaks if p in errors]
    if not values:
        return []
    keep = _mass_inliers([e / m * 1e6 for e, m in values])
    return [value for value, use in zip(values, keep) if use]


def derive_settings(peaks, intervals, ms2, config, polarity, *, mass_range=None):
    """Independent MS1 and precursor estimates, each requiring >=20 representatives."""
    defaults = Config()
    locked = set(config.tuning_locked) | {
        key for key in TUNABLE_FIELDS if getattr(config, key) != getattr(defaults, key)
    }
    info = {"status": "insufficient_representatives", "protected_parameters": sorted(locked)}
    updates = {}
    intervals = np.asarray(intervals, dtype=float)
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    if len(intervals):
        intervals = intervals[_inliers(intervals)]
    dt = float(np.median(intervals)) if len(intervals) else None
    info["ms1_interval_seconds"] = dt
    qualified = [p for p in peaks if p.gaussian_similarity >= config.tuning_min_gaussian_similarity]
    selected, before = _screen_representatives(qualified, config)
    info["representatives_before_outlier_screen"] = before
    info["representative_count"] = len(selected)
    if config.include_tuning_representatives:
        info["representatives"] = [asdict(p) for p in selected]
    info["ms2_status"] = "insufficient_representatives"
    if len(selected) >= config.tuning_min_peaks and dt is not None and polarity != "unknown":
        info["status"] = "tuned"
        # Each representative gets one vote, regardless of intensity/scan count.
        (da, ppm), info["ms1_error_statistics"] = _mass_estimate(
            [(p.mass_error_da, p.mz) for p in selected], config
        )
        widths = np.array([p.width for p in selected])
        fwhm = np.array([p.fwhm for p in selected])
        typical = float(np.median(fwhm))
        fast = float(np.quantile(fwhm, 0.1))
        cycle_high = float(np.quantile(intervals, 0.95))
        updates.update(
            mz_tolerance_da=da,
            mz_tolerance_ppm=ppm,
            gapfill_mz_tolerance_da=da,
            gapfill_mz_tolerance_ppm=ppm,
            max_gap_seconds=min(
                max(10.0, 2.0 * cycle_high), max(3.0 * cycle_high, 0.5 * typical)
            ),
            precursor_max_age_seconds=cycle_high * 2,
            gapfill_max_gap_seconds=cycle_high * (config.max_gap_scans + 1) * 1.25,
            ms2_rt_tolerance=max(cycle_high, 0.15 * typical),
            ms2_gapfill_rt_window=min(
                config.tuning_block_seconds, max(3 * cycle_high, float(np.quantile(widths, 0.9)))
            ),
            ms2_seed_rt_tolerance=max(dt, 0.5 * fast),
            group_mz_tolerance_da=max(0.002, da),
            group_mz_tolerance_ppm=ppm,
            group_eic_mz_tolerance_da=max(0.002, da),
            group_rt_tolerance=min(10.0, max(1.5 * cycle_high, 0.25 * typical, 1.5)),
        )
        info["fwhm_seconds_p10_p50_p90"] = np.quantile(fwhm, [0.1, 0.5, 0.9]).tolist()
        info["mass_range"] = [min(p.mz for p in selected), max(p.mz for p in selected)]
        info["rt_range"] = [min(p.rt for p in selected), max(p.rt for p in selected)]
    elif polarity == "unknown":
        info["status"] = "unknown_polarity"
    regions = _derive_mass_regions(
        qualified, selected, ms2, config, polarity, mass_range, updates, info, locked
    )
    info["estimated_parameters"] = dict(updates)
    applied = {key: value for key, value in updates.items() if key not in locked}
    info["applied_parameters"] = applied
    return replace(config, **applied, mass_regions=regions), info


def _derive_mass_regions(peaks, selected, ms2, config, polarity, mass_range, updates, info, locked):
    """Regional fits have independent evidence; sparse regions use a file-wide envelope."""
    edges = calibration_edges(config, mass_range)
    pools, records = [], []
    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        candidates = [
            p
            for p in peaks
            if low <= p.mz
            and (high is None or p.mz < high or index == len(edges) - 2 and p.mz == high)
        ]
        regional, before = _screen_representatives(candidates, config)
        pools.append(regional)
        records.append(
            {
                "lower": low,
                "upper": high,
                "candidate_count": len(candidates),
                "representatives_before_outlier_screen": before,
                "representative_count": len(regional),
            }
        )
    # Distinct peaks only. A peak chosen both globally and locally still gets one vote.
    union = sorted(set(selected).union(*(set(p) for p in pools)), key=lambda p: (p.mz, p.rt))
    errors = _precursor_errors(union, ms2, config, polarity) if info["status"] == "tuned" else {}
    global_errors = _screen_precursor_errors(selected, errors)
    info["ms2_representative_count"] = len(global_errors)
    ms1 = (
        updates.get("mz_tolerance_da", config.mz_tolerance_da),
        updates.get("mz_tolerance_ppm", config.mz_tolerance_ppm),
    )
    if len(global_errors) >= config.tuning_min_peaks:
        pair, info["ms2_error_statistics"] = _mass_estimate(global_errors, config, ms1)
        updates["ms2_mz_tolerance_da"], updates["ms2_mz_tolerance_ppm"] = pair
        info["ms2_status"] = "tuned"
    estimates = []
    for regional, record in zip(pools, records):
        values = {}
        eligible = info["status"] == "tuned" and len(regional) >= config.tuning_min_peaks
        record["ms1_status"] = "tuned" if eligible else "file_wide_fallback"
        if eligible:
            pair, record["ms1_error_statistics"] = _mass_estimate(
                [(p.mass_error_da, p.mz) for p in regional], config
            )
            values.update(
                mz_tolerance_da=pair[0],
                mz_tolerance_ppm=pair[1],
                gapfill_mz_tolerance_da=pair[0],
                gapfill_mz_tolerance_ppm=pair[1],
            )
        regional_errors = _screen_precursor_errors(regional, errors)
        record["ms2_representative_count"] = len(regional_errors)
        record["ms2_status"] = "file_wide_fallback"
        if eligible and len(regional_errors) >= config.tuning_min_peaks:
            pair, record["ms2_error_statistics"] = _mass_estimate(
                regional_errors, config, (values["mz_tolerance_da"], values["mz_tolerance_ppm"])
            )
            values.update(ms2_mz_tolerance_da=pair[0], ms2_mz_tolerance_ppm=pair[1])
            record["ms2_status"] = "tuned"
        estimates.append(values)
    # Transfer relative error between mass regions, not an absolute error learned
    # at an unrelated mass. Supported regions retain their independent Da/ppm fit.
    mass_fields = (
        "mz_tolerance_da",
        "mz_tolerance_ppm",
        "ms2_mz_tolerance_da",
        "ms2_mz_tolerance_ppm",
        "gapfill_mz_tolerance_da",
        "gapfill_mz_tolerance_ppm",
    )
    if records:
        for prefix, status in (
            ("", info["status"]),
            ("gapfill_", info["status"]),
            ("ms2_", info["ms2_status"]),
        ):
            if status != "tuned":
                continue
            ppm_key = prefix + "mz_tolerance_ppm"
            updates[prefix + "mz_tolerance_da"] = 0.0005
            updates[ppm_key] = max(
                [updates[ppm_key]] + [values[ppm_key] for values in estimates if ppm_key in values]
            )
            if prefix in ("", "gapfill_"):
                # A sparse region borrows a fit from other ions. Its incoming
                # mass and previously observed mass can both fluctuate. Combine
                # their error scales in quadrature for this fallback only;
                # apply the usual 5 ppm floor and pilot cap afterwards.
                statistics = [info["ms1_error_statistics"]] + [
                    r["ms1_error_statistics"] for r in records if "ms1_error_statistics" in r
                ]
                relative_error = max(
                    s["mean_da_ppm"][1] + config.tuning_mass_sigma * s["sample_sd_da_ppm"][1]
                    for s in statistics
                )
                updates[ppm_key] = min(
                    config.tuning_search_ppm, max(5.0, np.sqrt(2) * relative_error)
                )
    if info["status"] == "tuned" and info["ms2_status"] != "tuned":
        # When MS1 calibrates cleanly but MS2 has too few selected-ion anchors
        # (e.g., mzXML, blanks, or low-MS2 standards), scale a bounded fallback
        # from the tuned MS1 envelope instead of retaining the raw 0.1 Da default.
        updates["ms2_mz_tolerance_da"] = max(
            updates["mz_tolerance_da"],
            min(config.tuning_search_da, max(0.01, 2.0 * updates["mz_tolerance_da"])),
        )
        updates["ms2_mz_tolerance_ppm"] = max(
            updates["mz_tolerance_ppm"],
            min(config.tuning_search_ppm, max(10.0, 2.0 * updates["mz_tolerance_ppm"])),
        )
        info["ms2_status"] = "ms1_fallback"
    info["regional_fallback_policy"] = "ppm_envelope_with_absolute_floor"
    info["ms1_fallback_transfer_factor"] = float(np.sqrt(2))
    fallback = {key: updates.get(key, getattr(config, key)) for key in mass_fields}
    models = []
    indices = {p: index for index, p in enumerate(union)}
    for regional, record, estimate in zip(pools, records, estimates):
        effective = {**fallback, **estimate}
        # Sparse MS2 evidence cannot reduce the local MS1-derived minimum. When
        # the polarity falls back from tuned MS1, each MS1-tuned region scales
        # from its own local MS1 tolerances instead of inheriting a broader
        # high-mass region's file-wide fallback.
        if record["ms2_status"] != "tuned":
            if info["ms2_status"] == "ms1_fallback" and record["ms1_status"] == "tuned":
                effective["ms2_mz_tolerance_da"] = max(
                    effective["mz_tolerance_da"],
                    min(config.tuning_search_da, max(0.01, 2.0 * effective["mz_tolerance_da"])),
                )
                effective["ms2_mz_tolerance_ppm"] = max(
                    effective["mz_tolerance_ppm"],
                    min(config.tuning_search_ppm, max(10.0, 2.0 * effective["mz_tolerance_ppm"])),
                )
            for unit in ("da", "ppm"):
                effective["ms2_mz_tolerance_" + unit] = max(
                    effective["ms2_mz_tolerance_" + unit], effective["mz_tolerance_" + unit]
                )
        record["estimated_parameters"] = dict(effective)
        for key in locked & set(mass_fields):
            effective[key] = getattr(config, key)
        models.append(MassRegion(record["lower"], record["upper"], **effective))
        if config.include_tuning_representatives:
            record["representative_indices"] = [indices[p] for p in regional]
        record["effective_parameters"] = effective
    if config.include_tuning_representatives:
        info["regional_representatives"] = [asdict(p) for p in union]
    if info["status"] == "tuned":
        updates["group_mz_tolerance_ppm"] = updates["mz_tolerance_ppm"]
        updates["group_mz_tolerance_da"] = max(0.002, updates["mz_tolerance_da"])
        updates["group_eic_mz_tolerance_da"] = max(
            0.002,
            max([updates["mz_tolerance_da"]] + [m.mz_tolerance_da for m in models]),
        )
    info["regions"] = records
    info["regional_layout"] = (
        "equal_width" if config.tuning_mz_regions is not None else "fixed_breaks"
    )
    info["regional_status"] = (
        "configured_regions"
        if config.mass_regions
        else "enabled"
        if records
        else "missing_mass_range"
    )
    return config.mass_regions or tuple(models)


def calibrate_file(source, config, *, scan_source=None):
    if not config.auto_tune:
        return TuningResult({}, {"enabled": False, "policy_version": POLICY_VERSION})
    started = time.perf_counter()
    pilot_config = replace(
        config,
        min_scans=5,
        max_gap_scans=1,
        group_ions=False,
        mz_tolerance_da=config.tuning_search_da,
        mz_tolerance_ppm=config.tuning_search_ppm,
        mass_regions=(),
    )
    states = {}
    ms2 = []
    previous = {}
    sequence = 0
    region_count = config.tuning_mz_regions or len(config.tuning_mz_breaks) + 1
    # Equal-width boundaries must be fixed before selecting any centroid. The
    # default fixed layout avoids this pass; bounded ScanSource replay handles
    # it without an extra XML read when the optional layout fits in the cache.
    ranges = (
        discover_ranges(source, config, scan_source) if config.tuning_mz_regions is not None else {}
    )

    def consume(state, traces):
        nonlocal sequence
        for trace in traces:
            peak, reason = representative(trace, config)
            if peak is None:
                state["rejected"][reason] += 1
                continue
            state["candidates"] += 1
            sequence += 1
            item = (peak.height, sequence, peak)
            region = int(np.searchsorted(state["sampling_breaks"], peak.mz, side="right"))
            state["candidate_counts"][region] += 1
            pool = state["heaps"][region]
            if len(pool) < config.tuning_max_peaks * 10:
                heapq.heappush(pool, item)
            elif item[:2] > pool[0][:2]:
                heapq.heapreplace(pool, item)

    with closing(
        scan_source.scans(ms2_metadata_only_on_overflow=True)
        if scan_source is not None
        else iter_scans(
            source,
            assume_centroid=config.assume_centroid,
            include_ms2=config.associate_ms2,
            ion_mobility_policy=config.ion_mobility_policy,
            infer_ms1_representation=config.infer_ms1_representation,
        )
    ) as scans:
        for scan in scans:
            if isinstance(scan, MS2Scan):
                # Calibration needs precursor metadata only. The bounded source
                # keeps its own replay copy; never pin full fragment arrays in
                # this file-wide list after the source cache overflows.
                scan.mz = scan.intensity = None
                if scan.polarity == "unknown" and scan.precursor_ref:
                    parents = [
                        s
                        for s in previous.values()
                        if s.native_id == scan.precursor_ref
                        or scan.precursor_ref in s.collapsed_native_ids
                    ]
                    if len(parents) == 1 and parents[0].polarity != "unknown":
                        scan.polarity = parents[0].polarity
                ms2.append(scan)
                continue
            previous[scan.polarity] = scan
            if scan.polarity not in states:
                edges = calibration_edges(
                    config, ranges.get(scan.polarity, AcquisitionRange()).bounds
                ) or [0.0, None]
                count = len(edges) - 1
                states[scan.polarity] = {
                    "tracker": TraceTracker(pilot_config),
                    "start": scan.rt,
                    "block_scans": 0,
                    "last_rt": None,
                    "intervals": [],
                    "interval_count": 0,
                    "rng": np.random.default_rng(
                        {"positive": 1, "negative": 2, "unknown": 3}[scan.polarity]
                    ),
                    "heaps": [[] for _ in range(count)],
                    "sampling_edges": edges,
                    "sampling_breaks": np.array(edges[1:-1], dtype=float),
                    "selected_centroids": np.zeros(count, dtype=np.int64),
                    "candidate_counts": np.zeros(count, dtype=np.int64),
                    "rejected": Counter(),
                    "candidates": 0,
                    "scans": 0,
                    "mass_range": AcquisitionRange(),
                }
            state = states[scan.polarity]
            state["mass_range"].add(scan)
            if state["last_rt"] is not None:
                delta = scan.rt - state["last_rt"]
                if delta <= 0:
                    raise ValueError(
                        "MS1 retention times must increase strictly within each polarity"
                    )
                state["interval_count"] += 1
                if len(state["intervals"]) < 4096:
                    state["intervals"].append(delta)
                else:
                    position = int(state["rng"].integers(state["interval_count"]))
                    if position < 4096:
                        state["intervals"][position] = delta
            state["last_rt"] = scan.rt
            state["scans"] += 1
            tracker = state["tracker"]
            if (
                scan.rt - state["start"] >= config.tuning_block_seconds
                or state["block_scans"] >= config.tuning_block_scans
            ):
                consume(state, tracker.flush())
                state["start"], state["block_scans"] = scan.rt, 0
            state["block_scans"] += 1
            mz, y = scan.mz, scan.intensity
            if not scan.centroided:
                if config.profile_mode == "reject":
                    raise ValueError("Profile MS1 spectrum; profile_mode is 'reject'")
                base_raw = profile_baseline_bins(mz, y, float(config.noise_window_da))
                mz, y, _ = centroid_profile(
                    mz, y, base_raw, base_raw, config.profile_min_points, float(config.profile_gap_factor)
                )
            elif scan.ion_mobility_scans > 1 and config.centroid_mz_tolerance_da > 0:
                # Merge sub-mDa drift-scan centroid jitter before competing_peaks check.
                mz, y, _ = merge_centroids(
                    mz, y, np.zeros(len(mz), dtype=np.float64), config.centroid_mz_tolerance_da
                )
            indices, counts = strongest_per_region(
                mz, y, state["sampling_breaks"], config.tuning_peak_limit
            )
            state["selected_centroids"] += counts
            flags = competing_peaks(
                mz, y, indices, config.tuning_search_ppm, config.tuning_search_da
            )
            consume(state, tracker.add(mz[indices], y[indices], flags, scan.rt))
    configs, diagnostics = {}, {}
    for polarity, state in states.items():
        consume(state, state["tracker"].flush())
        configs[polarity], info = derive_settings(
            [item[2] for pool in state["heaps"] for item in pool],
            state["intervals"],
            ms2,
            config,
            polarity,
            mass_range=state["mass_range"].bounds,
        )
        info.update(
            ms1_scans=state["scans"],
            candidates=state["candidates"],
            rejected_candidates=dict(sorted(state["rejected"].items())),
            **state["mass_range"].diagnostics(),
            retained_candidates=sum(map(len, state["heaps"])),
            pilot_sampling_regions=[
                {
                    "lower": low,
                    "upper": high,
                    "selected_centroids": int(state["selected_centroids"][index]),
                    "qualified_candidates": int(state["candidate_counts"][index]),
                    "retained_candidates": len(state["heaps"][index]),
                }
                for index, (low, high) in enumerate(
                    zip(state["sampling_edges"], state["sampling_edges"][1:])
                )
            ],
        )
        diagnostics[polarity] = info
    return TuningResult(
        configs,
        {
            "enabled": True,
            "policy_version": POLICY_VERSION,
            "elapsed_seconds": time.perf_counter() - started,
            "minimum_representatives": config.tuning_min_peaks,
            "peak_sampling": "strongest_per_region",
            "peak_limit_per_region": config.tuning_peak_limit,
            "candidate_limit_per_region": config.tuning_max_peaks * 10,
            "range_discovery_pass": config.tuning_mz_regions is not None,
            "mass_regions": region_count,
            "mz_breaks": list(config.tuning_mz_breaks)
            if config.tuning_mz_regions is None
            else None,
            "minimum_gaussian_similarity": config.tuning_min_gaussian_similarity,
            "mass_sigma": config.tuning_mass_sigma,
            "search_da": config.tuning_search_da,
            "search_ppm": config.tuning_search_ppm,
            "polarities": diagnostics,
            "effective_configs": {p: c.to_dict() for p, c in configs.items()},
        },
    )
