"""Batch independent float64 mass queries in ion grouping (NumPy 1.x and 2.x).

Only candidate discovery is batched. Assignments, correlations, overwrites and
envelope propagation retain their deterministic order in grouping.py.
"""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def anchor_snapshot(packed, offsets, assigned, anchor, width):
    """Filter one anchor's cached queries against its initial assignment mask."""
    first = anchor * width
    start, stop = offsets[first], offsets[first + width]
    selected = np.empty(stop - start, dtype=packed.dtype)
    boundaries = np.empty(width + 1, dtype=np.int64)
    boundaries[0] = 0
    count = 0
    for query in range(width):
        for i in range(offsets[first + query], offsets[first + query + 1]):
            candidate = packed[i]
            if assigned[candidate] < 0:
                selected[count] = candidate
                count += 1
        boundaries[query + 1] = count
    return selected[:count], boundaries


@njit(cache=True, nogil=True)
def static_query_index(
    sorted_masses,
    sorted_ids,
    masses,
    targets,
    polarities,
    observed,
    apices,
    polarity,
    rt_radius,
    priority,
    da,
    ppm,
    budget=8_000_000,
):
    """Build a bounded CSR index of immutable float64 mass/RT candidates."""
    rows, width = targets.shape
    if width == 0 or rows * width + 1 > budget or rows > 2**31 - 1 or budget > 2**31 - 1:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    offsets = np.zeros(rows * width + 1, dtype=np.int32)
    result = np.empty(min(max(rows, 1), budget, 65536), dtype=np.int32)
    count = 0
    for anchor in range(rows):
        for query in range(width):
            key = anchor * width + query
            if polarities[anchor] != polarity or not observed[anchor]:
                offsets[key + 1] = count
                continue
            target = targets[anchor, query]
            if not np.isfinite(target) or target <= 0.0:
                offsets[key + 1] = count
                continue
            tolerance = max(da, target * ppm * 1e-6)
            first = np.searchsorted(sorted_masses, target - tolerance)
            stop = np.searchsorted(sorted_masses, target + tolerance, side="right")
            start = count
            for j in range(first, stop):
                candidate = sorted_ids[j]
                if (
                    candidate != anchor
                    and abs(masses[candidate] - target) < tolerance
                    and polarities[candidate] == polarity
                    and observed[candidate]
                    and abs(apices[candidate] - apices[anchor]) < rt_radius
                ):
                    if count == len(result):
                        if count == budget:
                            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
                        grown = np.empty(min(budget, len(result) * 2), dtype=np.int32)
                        grown[:count] = result
                        result = grown
                    result[count] = candidate
                    count += 1
            offsets[key + 1] = count
            if count - start > 1:
                selected = result[start:count].copy()
                result[start:count] = selected[np.argsort(priority[selected])]
    return result[:count], offsets


def target_tables(masses, rules, defaults, config, present):
    """Precompute float64 adduct/neutral-loss target tables across NumPy 1.x & 2.x."""
    if (
        not np.isfinite(masses).all()
        or np.max(np.abs(masses), initial=0) >= 1e20
        or sum(len(rules[p]) for p in present if p in rules) * len(masses) * 8 > 64 * 1024**2
    ):
        return {}
    values = np.asarray(masses, dtype=np.float64)
    tables = {}
    for polarity in present:
        if polarity not in rules or not rules[polarity]:
            continue
        base = defaults[polarity]
        neutral = (abs(base.charge) * values - base.mass_shift) / base.molecules
        targets = np.empty((len(values), len(rules[polarity])), dtype=np.float64)
        for i, rule in enumerate(rules[polarity]):
            targets[:, i] = (rule.molecules * neutral + rule.mass_shift) / abs(rule.charge)
        tables[polarity] = targets
    return tables


@njit(cache=True, nogil=True)
def snapshot_queries(
    sorted_masses,
    sorted_ids,
    masses,
    targets,
    limits,
    lower,
    upper,
    assigned,
    polarities,
    observed,
    apices,
    anchor,
    rt_radius,
    priority,
):
    """Discover all initial float64 candidates against the same eligibility snapshot."""
    starts = np.searchsorted(sorted_masses, lower)
    stops = np.searchsorted(sorted_masses, upper, side="right")
    capacity = int(np.sum(stops - starts))
    if capacity > max(65536, len(masses)):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    result = np.empty(capacity, dtype=np.int64)
    offsets = np.empty(len(targets) + 1, dtype=np.int64)
    count = 0
    offsets[0] = 0
    for query in range(len(targets)):
        start = count
        target = targets[query]
        limit = limits[query]
        if target > 0.0 and np.isfinite(target):
            for i in range(starts[query], stops[query]):
                candidate = sorted_ids[i]
                if (
                    candidate != anchor
                    and abs(masses[candidate] - target) < limit
                    and assigned[candidate] < 0
                    and polarities[candidate] == polarities[anchor]
                    and observed[candidate]
                    and abs(apices[candidate] - apices[anchor]) < rt_radius
                ):
                    result[count] = candidate
                    count += 1
        if count - start > 1:
            selected = result[start:count].copy()
            result[start:count] = selected[np.argsort(priority[selected])]
        offsets[query + 1] = count
    return result[:count], offsets
