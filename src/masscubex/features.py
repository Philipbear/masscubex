"""Compiled online ion traces backed by recyclable array pools.

Only active traces are retained. Finished traces are segmented and emitted;
there is no Python object or Python append call per centroid.
"""

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .config import Config
from .mass_tolerance import ms1_radius, ms1_region_array
from .summary import _span_state, summarize_intervals


# Float state per live trace (float64 running intensity-weighted m/z prevents drift).
WEIGHTED_MZ, TOTAL_INTENSITY, LAST_INTENSITY, LAST_OBSERVED_TIME = range(4)
# Integer state: linked-list endpoints and observation/gap counters.
HEAD_NODE, TAIL_NODE, NODE_COUNT, OBSERVATION_COUNT, MISSING_SCANS = range(5)


@njit(cache=True, inline="always")
def _append_observation(
    slot,
    mz,
    intensity,
    rt,
    threshold,
    scan_index,
    track_layout,
    nodes,
    node_scans,
    links,
    free_nodes,
    available,
):
    """Append one observation to a trace, consuming one free pool node."""
    available -= 1
    node = free_nodes[available]
    nodes[node, 0] = mz
    nodes[node, 1] = intensity
    nodes[node, 2] = rt
    nodes[node, 3] = threshold
    node_scans[node] = scan_index
    links[node] = -1
    if track_layout[slot, NODE_COUNT] == 0:
        track_layout[slot, HEAD_NODE] = node
    else:
        links[track_layout[slot, TAIL_NODE]] = node
    track_layout[slot, TAIL_NODE] = node
    track_layout[slot, NODE_COUNT] += 1
    return available


@njit(cache=True, nogil=True)
def _advance_tracks(
    mz,
    intensity,
    threshold,
    rt,
    scan_index,
    ppm,
    da,
    regions,
    max_gaps,
    max_seconds,
    first_scan,
    active,
    active_count,
    track_values,
    track_layout,
    nodes,
    node_scans,
    links,
    free_tracks,
    available_tracks,
    free_nodes,
    available_nodes,
):
    previous_active = active[:active_count].copy()
    used = np.zeros(mz.size, dtype=np.bool_)
    finished_tracks = np.empty(active_count, dtype=np.int64)
    finished_count = 0
    active_count = 0
    for slot in previous_active:
        if max_seconds > 0.0 and rt - track_values[slot, LAST_OBSERVED_TIME] > max_seconds:
            finished_tracks[finished_count] = slot
            finished_count += 1
            continue
        target = track_values[slot, WEIGHTED_MZ]
        tolerance = ms1_radius(target, da, ppm, regions)
        best = -1
        if mz.size:
            index = np.searchsorted(mz, target)
            if index == 0:
                if mz[0] - target < tolerance:
                    best = 0
            elif index == mz.size:
                if target - mz[-1] < tolerance:
                    best = mz.size - 1
            else:
                before, after = target - mz[index - 1], mz[index] - target
                if after < before and after < tolerance:
                    best = index
                elif before <= after and before < tolerance:
                    best = index - 1
        if best >= 0 and not used[best]:
            used[best] = True
            w = float(intensity[best])
            m_val = float(mz[best])
            new_total = track_values[slot, TOTAL_INTENSITY] + w
            if np.isfinite(new_total) and new_total > 0.0:
                track_values[slot, WEIGHTED_MZ] += (
                    m_val - track_values[slot, WEIGHTED_MZ]
                ) * (w / new_total)
            elif w > 0.0:
                track_values[slot, WEIGHTED_MZ] = 0.5 * (
                    track_values[slot, WEIGHTED_MZ] + m_val
                )
            track_values[slot, TOTAL_INTENSITY] = new_total
            track_values[slot, LAST_INTENSITY] = w
            track_values[slot, LAST_OBSERVED_TIME] = rt
            track_layout[slot, OBSERVATION_COUNT] += 1
            track_layout[slot, MISSING_SCANS] = 0
            available_nodes = _append_observation(
                slot,
                m_val,
                w,
                rt,
                float(threshold[best]),
                scan_index,
                track_layout,
                nodes,
                node_scans,
                links,
                free_nodes,
                available_nodes,
            )
        else:
            track_values[slot, LAST_INTENSITY] = 0.0
            track_layout[slot, MISSING_SCANS] += 1
            if track_layout[slot, MISSING_SCANS] > max_gaps:
                finished_tracks[finished_count] = slot
                finished_count += 1
                continue
            available_nodes = _append_observation(
                slot,
                target,
                0.0,
                rt,
                0.0,
                -1,
                track_layout,
                nodes,
                node_scans,
                links,
                free_nodes,
                available_nodes,
            )
        active[active_count] = slot
        active_count += 1
    for j in range(mz.size):
        if used[j]:
            continue
        available_tracks -= 1
        slot = free_tracks[available_tracks]
        track_layout[slot, :] = 0
        track_layout[slot, OBSERVATION_COUNT] = 1
        w = float(intensity[j])
        m_val = float(mz[j])
        track_values[slot, WEIGHTED_MZ] = m_val
        track_values[slot, TOTAL_INTENSITY] = w
        track_values[slot, LAST_INTENSITY] = w
        track_values[slot, LAST_OBSERVED_TIME] = rt
        available_nodes = _append_observation(
            slot,
            m_val,
            w,
            rt,
            float(threshold[j]),
            scan_index,
            track_layout,
            nodes,
            node_scans,
            links,
            free_nodes,
            available_nodes,
        )
        active[active_count] = slot
        active_count += 1
    if not first_scan and active_count > 1:
        ids = active[:active_count].copy()
        order = np.argsort(-track_values[ids, LAST_INTENSITY], kind="mergesort")
        active[:active_count] = ids[order]
    return active_count, available_tracks, available_nodes, finished_tracks[:finished_count][::-1]


@njit(cache=True)
def _take_trace(
    slot,
    minimum,
    track_layout,
    nodes,
    node_scans,
    links,
    free_tracks,
    available_tracks,
    free_nodes,
    available_nodes,
):
    """Copy one qualified trace and its scan indices, then release pool storage."""
    keep = track_layout[slot, OBSERVATION_COUNT] >= minimum
    n_nodes = track_layout[slot, NODE_COUNT]
    trace = np.empty((n_nodes if keep else 0, 4), dtype=np.float64)
    scans = np.empty(n_nodes if keep else 0, dtype=np.int64)
    node = track_layout[slot, HEAD_NODE]
    for j in range(n_nodes):
        if keep:
            for column in range(4):
                trace[j, column] = nodes[node, column]
            scans[j] = node_scans[node]
        free_nodes[available_nodes] = node
        available_nodes += 1
        node = links[node]
    free_tracks[available_tracks] = slot
    return trace, scans, available_tracks + 1, available_nodes


@njit(cache=True, nogil=True)
def _drain_tracks(
    finished_tracks,
    minimum,
    track_layout,
    nodes,
    node_scans,
    links,
    free_tracks,
    available_tracks,
    free_nodes,
    available_nodes,
):
    """Materialize qualified completed traces and recycle their pool storage."""
    traces = []
    scan_lists = []
    for slot in finished_tracks:
        trace, scans, available_tracks, available_nodes = _take_trace(
            slot,
            minimum,
            track_layout,
            nodes,
            node_scans,
            links,
            free_tracks,
            available_tracks,
            free_nodes,
            available_nodes,
        )
        if len(trace):
            traces.append(trace)
            scan_lists.append(scans)
    return traces, scan_lists, available_tracks, available_nodes


class TraceTracker:
    """State for one file and polarity; never shared between workers."""

    def __init__(self, config: Config, capacity=1024, node_capacity=8192):
        self.config = config
        self.mass_regions = ms1_region_array(config)
        self.track_values = np.zeros((capacity, 4), dtype=np.float64)
        self.track_layout = np.zeros((capacity, 5), dtype=np.int64)
        self.nodes = np.empty((node_capacity, 4), dtype=np.float64)
        self.node_scans = np.empty(node_capacity, dtype=np.int64)
        self.links = np.empty(node_capacity, dtype=np.int64)
        self.free_tracks = np.arange(capacity, dtype=np.int64)
        self.free_nodes = np.arange(node_capacity, dtype=np.int64)
        self.active = np.empty(capacity, dtype=np.int64)
        self.available_tracks, self.available_nodes, self.active_count = capacity, node_capacity, 0
        self.last_rt = -np.inf
        self.peak_active_traces = 0
        self.peak_live_nodes = 0

    def _ensure(self, peaks):
        if self.available_tracks < peaks:
            old = len(self.track_values)
            size = max(old * 2, old + peaks - self.available_tracks)
            self.track_values = np.vstack((self.track_values, np.zeros((size - old, 4))))
            self.track_layout = np.vstack(
                (self.track_layout, np.zeros((size - old, 5), dtype=np.int64))
            )
            free = np.empty(size, dtype=np.int64)
            free[: self.available_tracks] = self.free_tracks[: self.available_tracks]
            free[self.available_tracks : self.available_tracks + size - old] = np.arange(old, size)
            self.free_tracks = free
            self.available_tracks += size - old
            active = np.empty(size, dtype=np.int64)
            active[: self.active_count] = self.active[: self.active_count]
            self.active = active
        needed = self.active_count + peaks
        if self.available_nodes < needed:
            old = len(self.nodes)
            size = max(old * 2, old + needed - self.available_nodes)
            self.nodes = np.vstack((self.nodes, np.empty((size - old, 4))))
            self.node_scans = np.concatenate((self.node_scans, np.empty(size - old, dtype=np.int64)))
            self.links = np.concatenate((self.links, np.empty(size - old, dtype=np.int64)))
            free = np.empty(size, dtype=np.int64)
            free[: self.available_nodes] = self.free_nodes[: self.available_nodes]
            free[self.available_nodes : self.available_nodes + size - old] = np.arange(old, size)
            self.free_nodes = free
            self.available_nodes += size - old

    def _finish(self, finished_tracks):
        traces, scan_lists, self.available_tracks, self.available_nodes = _drain_tracks(
            finished_tracks,
            self.config.min_scans,
            self.track_layout,
            self.nodes,
            self.node_scans,
            self.links,
            self.free_tracks,
            self.available_tracks,
            self.free_nodes,
            self.available_nodes,
        )
        return traces, scan_lists

    def _advance(self, mz, intensity, threshold, rt, scan_index=-1):
        if rt <= self.last_rt:
            raise ValueError(
                "MS1 retention times must increase strictly within each polarity; "
                "sort scans or collapse ion-mobility frames before extraction"
            )
        first_scan = not np.isfinite(self.last_rt)
        self.last_rt = rt
        mz = np.ascontiguousarray(mz, dtype=np.float64)
        intensity = np.ascontiguousarray(intensity, dtype=np.float64)
        threshold = np.ascontiguousarray(threshold, dtype=np.float64)
        self._ensure(len(mz))
        self.active_count, self.available_tracks, self.available_nodes, finished_tracks = (
            _advance_tracks(
                mz,
                intensity,
                threshold,
                float(rt),
                int(scan_index),
                float(self.config.mz_tolerance_ppm),
                float(self.config.mz_tolerance_da),
                self.mass_regions,
                self.config.max_gap_scans,
                float(self.config.max_gap_seconds),
                first_scan,
                self.active,
                self.active_count,
                self.track_values,
                self.track_layout,
                self.nodes,
                self.node_scans,
                self.links,
                self.free_tracks,
                self.available_tracks,
                self.free_nodes,
                self.available_nodes,
            )
        )
        self.peak_active_traces = max(self.peak_active_traces, self.active_count)
        self.peak_live_nodes = max(self.peak_live_nodes, len(self.nodes) - self.available_nodes)
        return finished_tracks

    def add(self, mz, intensity, threshold, rt, scan_index=-1):
        """Return raw completed traces, used by the calibration pilot."""
        traces, _ = self._finish(self._advance(mz, intensity, threshold, rt, scan_index))
        return traces

    def flush(self):
        finished_tracks = self.active[: self.active_count].copy()
        self.active_count = 0
        traces, _ = self._finish(finished_tracks)
        return traces

    def _finish_features(self, finished_tracks, polarity, discarded_spans=None):
        traces, scan_lists = self._finish(finished_tracks)
        for trace, scan_indices in zip(traces, scan_lists):
            yield from summarize_trace(
                trace,
                self.config,
                polarity,
                scan_indices=scan_indices,
                discarded_spans=discarded_spans,
            )

    def add_features(
        self, mz, intensity, threshold, rt, polarity="unknown", scan_index=-1, discarded_spans=None
    ):
        """Return features from the completed traces in this scan."""
        return self._finish_features(
            self._advance(mz, intensity, threshold, rt, scan_index),
            polarity,
            discarded_spans=discarded_spans,
        )

    def flush_features(self, polarity="unknown", discarded_spans=None):
        """Finish the remaining traces at EOF without a per-trace Python loop."""
        finished_tracks = self.active[: self.active_count].copy()
        self.active_count = 0
        return self._finish_features(finished_tracks, polarity, discarded_spans=discarded_spans)


@dataclass(slots=True)
class Feature:
    mz: float
    rt_apex_seconds: float
    rt_start_seconds: float
    rt_end_seconds: float
    peak_height: float | None
    peak_area: float | None
    scan_count: int
    apex_noise_threshold: float | None
    apex_threshold_ratio: float | None = field(metadata={"tsv": False})
    polarity: str
    fwhm_seconds: float | None = None
    noise_score: float | None = None
    apex_scan_index: int | None = None
    intensity: float | None = field(default=0.0, metadata={"tsv": False})
    quant_method: str = field(default="peak_height", metadata={"tsv": False})
    ms2_count: int = field(default=0, metadata={"tsv": False})
    ms2_scan_numbers: tuple = ()
    ms2_native_ids: tuple = field(default=(), metadata={"tsv": False})
    ms2_spectrum_indices: tuple = ()
    best_ms2_scan_number: int | None = None
    best_ms2_native_id: str | None = field(default=None, metadata={"tsv": False})
    best_ms2_spectrum_index: int | None = None
    best_ms2_precursor_mz: float | None = None
    best_ms2_isolation_width: float | None = None
    best_ms2_peak_count: int | None = None
    best_ms2_selection_method: str | None = field(default=None, metadata={"tsv": False})
    best_ms2_score: float | None = field(default=None, metadata={"tsv": False})
    best_ms2_fragment_intensity: float | None = None
    best_ms2_precursor_purity: float | None = None
    best_ms2_precursor_intensity: float | None = field(default=None, metadata={"tsv": False})
    best_ms2_precursor_intensity_source: str | None = field(default=None, metadata={"tsv": False})
    adduct: str | None = None
    charge: int | None = None
    group_id: int | None = None
    is_isotope: bool | None = field(default=None, metadata={"tsv": False})
    isotope_state: str | None = None
    is_in_source_fragment: bool | None = None
    ion_relations: tuple = ()
    feature_origin: str = "ms1_detected"
    ms1_quant_status: str = "detected"
    seed_precursor_mz: float | None = field(default=None, metadata={"tsv": False})
    seed_rt_seconds: float | None = field(default=None, metadata={"tsv": False})
    gapfill_status: str | None = None
    gapfill_mz_radius_da: float | None = field(default=None, metadata={"tsv": False})
    gaussian_similarity: float | None = None
    segmentation_status: str = field(default="not_applicable", metadata={"tsv": False})
    trace: np.ndarray | None = field(default=None, repr=False, metadata={"tsv": False})
    _ms2_records: tuple = field(default=(), repr=False, metadata={"tsv": False})
    _parent_mz: float = field(default=0.0, repr=False, metadata={"tsv": False})
    _peak_edges: tuple | None = field(default=None, repr=False, metadata={"tsv": False})


def summarize_trace(
    trace, config: Config, polarity="unknown", *, scan_indices=None, discarded_spans=None
):
    """Segment and summarize one ion trace into chromatographic features."""
    trace = np.asarray(trace, dtype=np.float64)
    if not len(trace):
        return
    first, stop, observed, _ = _span_state(trace[:, 1], 0, len(trace))
    if observed < config.min_scans:
        return
    yield from summarize_intervals(
        trace,
        config,
        polarity,
        Feature,
        segmentation_status,
        scan_indices=scan_indices,
        discarded_spans=discarded_spans,
    )


def segmentation_status(enabled, split, guarded):
    if not enabled:
        return "disabled"
    result = "split" if split else "unsplit"
    return "guarded_" + result if guarded else result


def warmup():
    """Compile/load the fixed numerical kernel set once per long-lived worker."""
    from .noise import estimate_noise
    from .noise_regions import eic_bleed_flags, profile_baseline_bins, regional_thresholds
    from .centroid import centroid_profile
    from .grouping import warmup_matching, trace_correlation
    from .grouping_spectra import extract_eic
    from .gapfill import eic_intensities
    from .calibration import measure_representative
    from .gapfill_refinement import _eic
    from .summary import _core3_level, _has_continuity_core, _span_state, maxima
    from .tuning import competing_peaks
    from .peak_shapes import gaussian_similarity as pilot_gaussian_similarity
    from .upstream_adapter import merge_centroids
    from .readers import _decode_numpress_linear, _decode_numpress_pic

    config = Config(min_scans=2)
    mz = np.array([100.0, 200.0], dtype=np.float64)
    intensity = np.array([10.0, 20.0], dtype=np.float64)
    threshold = estimate_noise(mz, intensity, config)[2]
    estimate_noise(mz, intensity, Config(noise_estimator="low_tail"))
    profile_baseline_bins(mz, intensity, 100.0)
    merge_centroids(mz, intensity, threshold, 0.002)
    tracker = TraceTracker(config)
    tracker.add(mz, intensity, threshold, 0.0, 0)
    tracker.add(mz, intensity, threshold, 1.0, 1)
    tracker.flush()
    tracker.add_features(mz, intensity, threshold, 2.0, "positive", 2)
    tracker.add_features(mz, intensity, threshold, 3.0, "positive", 3)
    list(tracker.flush_features("positive"))
    centroid_profile(mz, intensity, np.zeros(2), threshold, 3, 4.0)
    # Prime read-only float64 array views as well (memmap / Replay cache).
    ro_mz = mz.copy()
    ro_int = intensity.copy()
    ro_mz.flags.writeable = False
    ro_int.flags.writeable = False
    estimate_noise(ro_mz, ro_int, config)
    centroid_profile(ro_mz, ro_int, np.zeros(2), threshold, 3, 4.0)
    trace = np.column_stack((intensity, np.arange(2, dtype=np.float64)))
    trace_correlation(trace, trace)
    pilot_gaussian_similarity(trace[:, 1], intensity)
    warmup_matching()
    shape = np.column_stack((np.arange(7), [1, 2, 4, 8, 4, 2, 1])).astype(np.float64)
    _span_state(shape[:, 1], 0, len(shape))
    _has_continuity_core(shape[:, 1], 3)
    _core3_level(shape[:, 1])
    maxima(shape[:, 1], config)
    points = np.column_stack((mz, intensity))
    points.flags.writeable = False  # Grouping reads a read-only memory map.
    extract_eic(points, np.array([0]), np.array([2]), np.array([0]), 100.0, 0.005)
    eic_bleed_flags(
        points,
        np.array([0], dtype=np.int64),
        np.array([2], dtype=np.int64),
        np.array([0.0], dtype=np.float64),
        np.array([100.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
        np.array([10.0], dtype=np.float64),
        np.array([0.01], dtype=np.float64),
    )
    eic_intensities(mz, intensity, mz, np.full(len(mz), 0.01))
    eic_intensities(ro_mz, ro_int, mz, np.full(len(mz), 0.01))
    regional_thresholds(mz, intensity, mz, config)
    list(summarize_trace(np.column_stack((mz, intensity, mz, threshold)), config))
    measure_representative(np.zeros((2, 4)), 0.05, 100.0, 0.8)
    competing_peaks(mz, intensity, np.arange(2, dtype=np.int64), 50.0, 0.025)
    _eic(mz, intensity, np.array([0, 2], dtype=np.int64), 100.0, 0.01)
    _decode_numpress_pic(np.empty(0, dtype=np.uint8))
    _decode_numpress_linear(np.zeros(8, dtype=np.uint8))
