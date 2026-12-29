"""Dual-step (+1/z, +2/z) DAG isotope envelope and adduct/neutral-loss/ISF grouping.

Key design guarantees:
- Full float64 mass arithmetic and NumPy 1.x/2.x batched CSR candidate discovery.
- Dual-step (+1/z, +2/z) nuclear mass-defect bands with file-tuned differential
  tolerances (handles Cl/Br/S missing M+1 and M+2/M+4 > M+0, rejects +H2 pairs).
- Charge-consistent resolution (z=3, 2, 1) with fractional-step requirement and
  mass/precision guards preventing +2/(z=2) collisions and Q-TOF z=2/3 inflation.
- Minimum 3 shared positive EIC scans required for correlation (never n<3 -> 1.0).
- Clean reassignment resetting stale flags and propagating child isotope envelopes.
- Distinct neutral_loss relation and strict frag_mz < anchor.mz for ISF.
"""

from collections import defaultdict
import math

import numpy as np
from numba import njit

from .adducts import catalog, selected_adducts
from .grouping_queries import anchor_snapshot, snapshot_queries, static_query_index, target_tables
from .mass_tolerance import mass_radius
from .measurements import pearson_correlation
from .tuning import config_for


C13_DELTA = 1.003354835
_EXCLUDED_GROUP_STATUSES = frozenset({"poor_ms1_peak", "persistent_bleed"})


@njit(cache=True, nogil=True)
def _matching_candidates(
    sorted_masses,
    sorted_ids,
    masses,
    lower,
    upper,
    target,
    tolerance,
    assigned_epoch,
    epoch,
    snapshot,
    polarities,
    observed,
    apices,
    anchor,
    rt_radius,
    priority,
):
    """Search and filter float64 mass/RT/eligibility candidates."""
    first = np.searchsorted(sorted_masses, lower)
    stop = np.searchsorted(sorted_masses, upper, side="right")
    if stop <= first:
        return np.empty(0, dtype=np.int64)
    selected = np.empty(stop - first, dtype=np.int64)
    count = 0
    for i in range(first, stop):
        candidate = sorted_ids[i]
        if candidate == anchor:
            continue
        if not abs(masses[candidate] - target) < tolerance:
            continue
        eligible = assigned_epoch[candidate] < 0 or (
            snapshot and assigned_epoch[candidate] == epoch
        )
        if (
            eligible
            and polarities[candidate] == polarities[anchor]
            and observed[candidate]
            and abs(apices[candidate] - apices[anchor]) < rt_radius
        ):
            selected[count] = candidate
            count += 1
    selected = selected[:count]
    if count < 2:
        return selected
    return selected[np.argsort(priority[selected])]


@njit(cache=True, nogil=True)
def _eligible_candidates(
    ids, assigned_epoch, epoch, snapshot, polarities, observed, apices, anchor, rt_radius, priority
):
    """Filter pre-selected mass candidates with eligibility and RT rules."""
    selected = np.empty(len(ids), dtype=np.int64)
    count = 0
    for candidate in ids:
        if candidate == anchor:
            continue
        eligible = assigned_epoch[candidate] < 0 or (
            snapshot and assigned_epoch[candidate] == epoch
        )
        if (
            eligible
            and polarities[candidate] == polarities[anchor]
            and observed[candidate]
            and abs(apices[candidate] - apices[anchor]) < rt_radius
        ):
            selected[count] = candidate
            count += 1
    selected = selected[:count]
    if count < 2:
        return selected
    return selected[np.argsort(priority[selected])]


def warmup_matching():
    """Compile query kernels once before a long-lived file worker starts."""
    masses = np.array([100.0, 122.0], dtype=np.float64)
    ids = np.array([0, 1], dtype=np.int64)
    epochs = np.array([-1, -1], dtype=np.int64)
    polarities = np.array([1, 1], dtype=np.int8)
    observed = np.array([True, True])
    apices = np.array([0.0, 0.0])
    _matching_candidates(
        masses,
        ids,
        masses,
        99.99,
        100.01,
        100.0,
        0.01,
        epochs,
        1,
        True,
        polarities,
        observed,
        apices,
        0,
        3.0,
        ids,
    )
    _eligible_candidates(ids, epochs, 1, True, polarities, observed, apices, 0, 3.0, ids)
    static_query_index(
        masses,
        ids,
        masses,
        np.array([[122.0], [100.0]], dtype=np.float64),
        polarities,
        observed,
        apices,
        1,
        3.0,
        ids,
        0.01,
        0.0,
    )
    anchor_snapshot(
        np.array([0], dtype=np.int32), np.array([0, 1], dtype=np.int32), epochs, 0, 1
    )
    snapshot_queries(
        masses,
        ids,
        masses,
        np.array([122.0]),
        np.array([0.01]),
        np.array([121.99]),
        np.array([122.01]),
        epochs,
        polarities,
        observed,
        apices,
        0,
        3.0,
        ids,
    )


def trace_correlation(a, b):
    """Shared-positive-scan Pearson correlation paired by acquisition time."""
    _, ia, ib = np.intersect1d(a[:, 1], b[:, 1], assume_unique=True, return_indices=True)
    x, y = a[ia, 0], b[ib, 0]
    return _positive_correlation(x, y)


def _positive_correlation(x, y):
    """Pearson correlation on aligned samples; requires >=3 shared positive scans."""
    keep = (x > 0) & (y > 0)
    n = int(np.count_nonzero(keep))
    if n < 3:
        return n, float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        return n, float(pearson_correlation(x[keep], y[keep]))


def isotope_targets(mass, charge=1):
    """Exact 13C M+1..M+3 centers for charge state ``charge``."""
    step = C13_DELTA / abs(charge)
    return [(f"M+{i}", float(mass) + i * step) for i in range(1, 4)]


def _discover_isotope_envelopes(
    features,
    masses,
    apices,
    heights,
    polarities,
    sorted_ids,
    sorted_masses,
    config,
    configs,
    spectra,
    stats=None,
):
    """Discover monoisotopic-rooted (+1/z, +2/z) isotope envelopes via DAG components.

    Returns:
        envelopes: dict[root_idx, list[tuple[node_idx, step, charge, corr, n_pos, target_mz]]]
        iso_child_root: dict[child_idx, root_idx]  (only for step > 0 members)
        charge_of: dict[node_idx, int]
    """
    n = len(features)
    if n < 2:
        return {}, {}, {}

    valid_polarities = {"positive", "negative"}
    eff_by_pol = {
        pol: config_for(pol, config, configs)
        for pol in set(polarities)
        if pol in valid_polarities
    }
    pt_pols = (
        stats.get("parameter_tuning", {}).get("polarities", {})
        if isinstance(stats, dict)
        else {}
    )
    has_tuned = {
        pol: (
            pt_pols[pol].get("status") == "tuned"
            if pol in pt_pols
            else bool(configs and pol in configs)
        )
        for pol in eff_by_pol
    }

    # Cache prepared EIC query per (anchor_idx, eic_tol_rounded) so repeated partner
    # queries for one peak reuse the scan-time join.
    prepared_queries = {}

    def eic_corr_pair(u, v):
        fu, fv = features[u], features[v]
        if fu.trace is None or fv.trace is None:
            return 0, float("nan")
        anchor_idx, partner_idx = (u, v) if heights[u] >= heights[v] else (v, u)
        fa = features[anchor_idx]
        times = fa.trace[:, 1]
        x = fa.trace[:, 0]
        if len(times) < 3:
            return 0, float("nan")
        eff = eff_by_pol[fa.polarity]
        eic_tol = max(eff.group_eic_mz_tolerance_da, mass_radius(masses[partner_idx], eff, "ms1"))
        qkey = (anchor_idx, round(eic_tol, 6))
        query = prepared_queries.get(qkey)
        if query is None:
            prepare = getattr(spectra, "prepare_query", None)
            if prepare is not None:
                query = prepare(times, fa.polarity, eic_tol)
            else:
                def query(mass, _t=times, _p=fa.polarity, _r=eic_tol):
                    return spectra.eic(mass, _t, _p, _r)
            prepared_queries[qkey] = query
        y = query(masses[partner_idx])
        ordered = len(times) <= 1 or bool(np.all(times[:-1] < times[1:]))
        if ordered:
            n_pos, r_pos = _positive_correlation(x, y)
            if n_pos >= 3:
                with np.errstate(invalid="ignore", divide="ignore"):
                    r_full = float(pearson_correlation(x, y))
            else:
                r_full = float("nan")
        else:
            n_pos, r_pos = trace_correlation(fa.trace, np.column_stack((y, times)))
            r_full = r_pos
        best_n = n_pos
        best_r = r_pos if (n_pos >= 3 and math.isfinite(r_pos)) else -1.0
        if n_pos >= 3 and math.isfinite(r_full) and r_full > best_r:
            best_r = r_full
        # GroupingSpectra holds noise-filtered MS1 scans, whereas ms2_seeded
        # features carry raw unfiltered MS1 traces. Also check direct trace
        # alignment when either feature is ms2_seeded.
        if (
            (fu.feature_origin == "ms2_seeded" or fv.feature_origin == "ms2_seeded")
            and len(fu.trace) >= 3
            and len(fv.trace) >= 3
        ):
            tn, tr = trace_correlation(fu.trace, fv.trace)
            if tn >= 3 and math.isfinite(tr) and (best_n < 3 or tr > best_r):
                best_n, best_r = tn, tr
        if best_n < 3:
            return best_n, float("nan")
        return best_n, best_r

    def diff_tolerance(mz_val, pol):
        eff = eff_by_pol[pol]
        if has_tuned[pol]:
            return math.sqrt(2.0) * mass_radius(mz_val, eff, "ms1")
        return max(eff.group_mz_tolerance_da, mz_val * eff.group_mz_tolerance_ppm * 1e-6)

    remaining = {
        i
        for i in range(n)
        if polarities[i] in valid_polarities
        and features[i].scan_count >= 3
        and heights[i] > 0
        and features[i].ms1_quant_status not in _EXCLUDED_GROUP_STATUSES
    }
    envelopes = {}
    iso_child_root = {}
    charge_of = {}
    iso_corr_z1 = min(0.80, config.group_min_correlation)

    for z in (3, 2, 1):
        edges = []  # (u, v, step, corr, n_pos, mass_err_abs)
        min_neutral = 450.0 if z == 3 else 200.0 if z == 2 else 0.0
        min_corr = max(0.88, config.group_min_correlation) if z > 1 else iso_corr_z1
        band1_lo, band1_hi = (0.9963, 1.0043) if z == 1 else (0.9980, 1.0045)
        band2_lo, band2_hi = 1.9950, 2.0070

        for u in remaining:
            mz_u = masses[u]
            if z > 1 and z * mz_u < min_neutral:
                continue
            pol = polarities[u]
            eff = eff_by_pol[pol]
            dtol = diff_tolerance(mz_u, pol)
            eps = min(dtol / z, 0.006 / z) if z > 1 else dtol
            rt_tol = min(eff.group_rt_tolerance, 1.5) if z > 1 else eff.group_rt_tolerance
            max_r1 = max(0.0015 * (z * mz_u) + 0.35, 1.1 if z == 1 else 0.0)
            min_r1 = 0.02 if z > 1 else 0.0

            # Step +1/z
            lo1 = mz_u + band1_lo / z - eps
            hi1 = mz_u + band1_hi / z + eps
            i0 = int(np.searchsorted(sorted_masses, lo1))
            i1 = int(np.searchsorted(sorted_masses, hi1, side="right"))
            for idx in range(i0, i1):
                v = int(sorted_ids[idx])
                if v == u or v not in remaining or polarities[v] != pol:
                    continue
                if abs(apices[v] - apices[u]) > rt_tol:
                    continue
                ratio = heights[v] / heights[u]
                if not (min_r1 <= ratio <= max_r1):
                    continue
                n_pos, r = eic_corr_pair(u, v)
                if n_pos >= 3 and math.isfinite(r) and r >= min_corr:
                    dm_err = abs((masses[v] - mz_u) - C13_DELTA / z)
                    edges.append((u, v, 1, r, n_pos, dm_err))

            # Step +2/z (for z>1, only retained if component also contains a fractional +1/z edge).
            # Cap the upper edge at 2.0110/z (nuclear midpoint between 13C2=2.00671 and +H2=2.01565)
            # so wide-tolerance Q-TOF lipidomics never misgroups saturated/unsaturated +H2 pairs.
            lo2 = mz_u + band2_lo / z - eps
            hi2 = mz_u + min(band2_hi / z + eps, 2.0110 / z)
            j0 = int(np.searchsorted(sorted_masses, lo2))
            j1 = int(np.searchsorted(sorted_masses, hi2, side="right"))
            for idx in range(j0, j1):
                v = int(sorted_ids[idx])
                if v == u or v not in remaining or polarities[v] != pol:
                    continue
                if abs(apices[v] - apices[u]) > rt_tol:
                    continue
                ratio = heights[v] / heights[u]
                if ratio > 6.0:
                    continue
                n_pos, r = eic_corr_pair(u, v)
                if n_pos >= 3 and math.isfinite(r) and r >= min_corr:
                    dm = masses[v] - mz_u
                    dm_err = min(
                        abs(dm - 1.995796 / z),  # 34S
                        abs(dm - 1.997050 / z),  # 37Cl
                        abs(dm - 1.997954 / z),  # 81Br
                        abs(dm - 2.004245 / z),  # 18O
                        abs(dm - (2.0 * C13_DELTA) / z),  # 13C2
                    )
                    edges.append((u, v, 2, r, n_pos, dm_err))

        if not edges:
            continue

        if z > 1:
            # Require at least one genuine fractional +1/z edge per component so
            # +2/(z=2) == +1.00 Da can never collide with z=1 (+13C).
            step1_nodes = set()
            for u, v, st, _, _, _ in edges:
                if st == 1:
                    step1_nodes.add(u)
                    step1_nodes.add(v)
            edges = [e for e in edges if (e[0] in step1_nodes or e[1] in step1_nodes)]
            if not edges:
                continue

        adj = defaultdict(list)
        out_adj = defaultdict(list)
        nodes_in_graph = set()
        for u, v, st, r, n_pos, dm_err in edges:
            adj[u].append(v)
            adj[v].append(u)
            out_adj[u].append((v, st, r, n_pos, dm_err))
            nodes_in_graph.add(u)
            nodes_in_graph.add(v)

        visited = set()
        for start in sorted(nodes_in_graph, key=lambda i: masses[i]):
            if start in visited:
                continue
            comp = []
            stack = [start]
            visited.add(start)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            comp.sort(key=lambda i: masses[i])
            # Peel independent monoisotopic envelopes from the component so closely
            # eluting isomers (whose cross-edges merged them into one undirected
            # component) each recover their own isotope envelope instead of being
            # abandoned after the first root.
            uncommitted = set(comp)
            while True:
                in_deg = {}
                has_out = set()
                for u in uncommitted:
                    for v, _, _, _, _ in out_adj[u]:
                        if v in uncommitted:
                            has_out.add(u)
                            in_deg[v] = in_deg.get(v, 0) + 1
                if not has_out:
                    break
                root_cands = [u for u in has_out if in_deg.get(u, 0) == 0]
                if not root_cands:
                    root_cands = list(has_out)
                root = min(root_cands, key=lambda i: (masses[i], -heights[i], i))
                # Step-by-step topological DP from root: commit the unique winning
                # node at step s ONLY after all edges from steps s-1 and s-2 have
                # been evaluated, so a losing candidate at step s can never spawn
                # orphan descendants at steps s+1 or s+2.
                step_node = {0: root}
                committed_nodes = {root}
                best_for_step = {}  # step -> (rank_tuple, node, corr, n_pos, target_mz, edge_step)
                step = 0
                while True:
                    if step > 0:
                        cand = best_for_step.get(step)
                        if cand is not None and cand[1] not in committed_nodes:
                            step_node[step] = cand[1]
                            committed_nodes.add(cand[1])
                    u = step_node.get(step)
                    if u is not None:
                        for v, st, r, n_pos, dm_err in out_adj[u]:
                            if v not in uncommitted or v in committed_nodes:
                                continue
                            step_v = step + st
                            # Universal cumulative & 2-step +H2 guard across ALL steps >= 2
                            # (prevents M+0->M+2, M+1->M+3, M+2->M+4 +H2 leaks on wide Q-TOF).
                            if step_v >= 2:
                                if (masses[v] - masses[root]) > step_v * 1.0055 / z:
                                    continue
                                prev2 = step_node.get(step_v - 2)
                                if prev2 is not None and (masses[v] - masses[prev2]) > 2.0110 / z:
                                    continue
                            rt_diff = abs(apices[v] - apices[u])
                            rank = (r, -rt_diff, -dm_err, heights[v], -v)
                            prev = best_for_step.get(step_v)
                            if prev is None or rank > prev[0]:
                                target_mz = masses[root] + step_v * (C13_DELTA / z)
                                best_for_step[step_v] = (rank, v, r, n_pos, target_mz, st)
                    step += 1
                    if step not in best_for_step and (step + 1) not in best_for_step:
                        break
                members = [
                    (
                        step_node[k],
                        k,
                        z,
                        best_for_step[k][2],
                        best_for_step[k][3],
                        best_for_step[k][4],
                    )
                    for k in sorted(step_node)
                    if k > 0
                ]
                if not members or (
                    z > 1 and not any(best_for_step[k][5] == 1 for k in step_node if k > 0)
                ):
                    uncommitted.discard(root)
                    continue
                envelopes[root] = members
                charge_of[root] = z
                remaining.discard(root)
                uncommitted.discard(root)
                for node, _, zz, _, _, _ in members:
                    iso_child_root[node] = root
                    charge_of[node] = zz
                    remaining.discard(node)
                    uncommitted.discard(node)

    # Stage 1b: Strictly leaf-only absorption of weak ms2_seeded (scan_count < 3)
    # isotope candidates under co-eluting MS1-supported (>= 3 scan) parents.
    # Weak leaves never become M+0 roots, never invent z > 1, never chain, and
    # never duplicate an already-occupied (root, step) slot.
    parent_info = {}  # node_idx -> (root_idx, step_u, z)
    root_step_node = {}  # (root_idx, step) -> node_idx
    occupied_steps = set()
    for root_idx, members in envelopes.items():
        z_root = charge_of[root_idx]
        parent_info[root_idx] = (root_idx, 0, z_root)
        root_step_node[(root_idx, 0)] = root_idx
        for node_idx, step_k, zz, _, _, _ in members:
            parent_info[node_idx] = (root_idx, step_k, zz)
            root_step_node[(root_idx, step_k)] = node_idx
            occupied_steps.add((root_idx, step_k))
    for u in remaining:
        parent_info[u] = (u, 0, 1)
        root_step_node[(u, 0)] = u

    if parent_info:
        parent_ids = np.array(
            sorted(parent_info, key=lambda idx: masses[idx]), dtype=np.int64
        )
        parent_masses = masses[parent_ids]
        # Collect best candidate per unoccupied (root_idx, step_v) to preserve
        # the unique-node-per-step invariant across both Stage 1 and Stage 1b.
        best_leaf_for_slot = {}  # (root_idx, step_v) -> (rank, v, z, parent_u)
        for v in range(n):
            if v in iso_child_root or v in envelopes:
                continue
            fv = features[v]
            pol = polarities[v]
            if (
                pol not in valid_polarities
                or fv.feature_origin != "ms2_seeded"
                or fv.scan_count >= 3
                or fv.ms1_quant_status == "persistent_bleed"
            ):
                continue
            eff = eff_by_pol[pol]
            v_mz = masses[v]
            v_rt = apices[v]
            v_h = heights[v]
            # Uncorrelated leaves use a tight MS2 mass bound (<= 5 mDa) plus
            # nuclear midpoint caps (1.0055/z vs +H; 2.0110/z vs +H2).
            ms2_tol = min(0.005, mass_radius(v_mz, eff, "ms2"))
            rt_pad = max(eff.ms2_rt_tolerance, 1.0)
            i0 = int(np.searchsorted(parent_masses, v_mz - 2.03))
            i1 = int(np.searchsorted(parent_masses, v_mz - 0.30, side="right"))
            best_cand = None  # (rank, root_idx, step_v, z, parent_u)
            for idx in range(i0, i1):
                u = int(parent_ids[idx])
                if polarities[u] != pol:
                    continue
                root_idx, step_u, z = parent_info[u]
                rt_tol = min(eff.group_rt_tolerance, 1.5) if z > 1 else eff.group_rt_tolerance
                fu = features[u]
                if abs(v_rt - apices[u]) > rt_tol:
                    continue
                if not (fu.rt_start_seconds - rt_pad <= v_rt <= fu.rt_end_seconds + rt_pad):
                    continue
                dtol = diff_tolerance(masses[u], pol)
                eps = min(max(dtol, ms2_tol) / z, 0.005 / z) if z > 1 else max(dtol, ms2_tol)
                dm = v_mz - masses[u]
                band1_lo, band1_hi = (0.9963, 1.0043) if z == 1 else (0.9980, 1.0045)
                step_v = None
                dm_err = None
                if band1_lo / z - eps <= dm <= min(band1_hi / z + eps, 1.0055 / z):
                    cand_step = step_u + 1
                    if (root_idx, cand_step) in occupied_steps:
                        continue
                    if cand_step >= 2:
                        if (v_mz - masses[root_idx]) > cand_step * 1.0055 / z:
                            continue
                        prev2 = root_step_node.get((root_idx, cand_step - 2))
                        if prev2 is not None and (v_mz - masses[prev2]) > 2.0110 / z:
                            continue
                    max_r1 = min(1.0, 0.0015 * (z * masses[u]) + 0.35)
                    if v_h > 0.0 and v_h > heights[u] * max_r1:
                        continue
                    step_v = cand_step
                    dm_err = abs(dm - C13_DELTA / z)
                elif 1.9950 / z - eps <= dm <= min(2.0070 / z + eps, 2.0110 / z):
                    cand_step = step_u + 2
                    if (root_idx, cand_step) in occupied_steps:
                        continue
                    if cand_step >= 2:
                        if (v_mz - masses[root_idx]) > cand_step * 1.0055 / z:
                            continue
                        prev2 = root_step_node.get((root_idx, cand_step - 2))
                        if prev2 is not None and (v_mz - masses[prev2]) > 2.0110 / z:
                            continue
                    if v_h > 0.0 and v_h > heights[u]:
                        continue
                    step_v = cand_step
                    dm_err = min(
                        abs(dm - 1.995796 / z),
                        abs(dm - 1.997050 / z),
                        abs(dm - 1.997954 / z),
                        abs(dm - 2.004245 / z),
                        abs(dm - (2.0 * C13_DELTA) / z),
                    )
                else:
                    continue
                rank = (-abs(v_rt - apices[u]), -dm_err, heights[u], -root_idx)
                if best_cand is None or rank > best_cand[0]:
                    best_cand = (rank, root_idx, step_v, z, u)
            if best_cand is None:
                continue
            rank, root_idx, step_v, z, parent_u = best_cand
            slot = (root_idx, step_v)
            prev_slot = best_leaf_for_slot.get(slot)
            if prev_slot is None or (rank, -v) > (prev_slot[0], -prev_slot[1]):
                best_leaf_for_slot[slot] = (rank, v, z, parent_u)

        for (root_idx, step_v), (_, v, z, parent_u) in sorted(best_leaf_for_slot.items()):
            fv = features[v]
            n_pos = 0
            if (
                fv.scan_count > 0
                and fv.trace is not None
                and len(fv.trace) > 0
                and features[parent_u].trace is not None
            ):
                pu_tr = features[parent_u].trace
                _, iu, iv = np.intersect1d(
                    pu_tr[:, 1], fv.trace[:, 1], assume_unique=True, return_indices=True
                )
                n_pos = int(np.count_nonzero((pu_tr[iu, 0] > 0) & (fv.trace[iv, 0] > 0)))
            target_mz = masses[root_idx] + step_v * (C13_DELTA / z)
            envelopes.setdefault(root_idx, []).append((v, step_v, z, None, n_pos, target_mz))
            iso_child_root[v] = root_idx
            charge_of[v] = z
            charge_of.setdefault(root_idx, z)

    return envelopes, iso_child_root, charge_of


def group_ions(features, records, config, stats, configs=None, *, spectra=None):
    """Discover DAG isotope envelopes, then greedily group adducts, neutral losses and ISF."""
    stats.update(
        adduct_relations=0,
        neutral_loss_relations=0,
        isf_relations=0,
        isotope_relations=0,
        ion_groups=0,
    )
    if not features:
        return
    if any(f.trace is None for f in features):
        raise ValueError("Ion grouping requires retained feature traces")
    if spectra is None:
        raise ValueError("Ion grouping requires processed MS1 spectra for EIC extraction")

    rules = selected_adducts(config.adduct_ids, config.custom_adducts)
    defaults = {"positive": catalog()[1], "negative": catalog()[5]}
    rules_by_polarity = {
        polarity: [r for r in rules if r.polarity == polarity and r.name != base.name]
        for polarity, base in defaults.items()
    }
    masses = np.array([f.mz for f in features], dtype=np.float64)
    apices = np.array([f.rt_apex_seconds for f in features], dtype=np.float64)
    heights = np.array([f.peak_height or 0.0 for f in features], dtype=np.float64)
    polarities = [f.polarity for f in features]
    polarity_codes = np.array(
        [{"positive": 1, "negative": -1}.get(p, 0) for p in polarities], dtype=np.int8
    )
    observed = np.array(
        [
            f.scan_count >= 3 and f.ms1_quant_status not in _EXCLUDED_GROUP_STATUSES
            for f in features
        ],
        dtype=np.bool_,
    )
    order = np.argsort(-heights, kind="stable")
    priority = np.empty(len(order), dtype=np.int64)
    priority[order] = np.arange(len(order))
    sorted_ids = np.argsort(masses, kind="stable")
    sorted_masses = masses[sorted_ids]

    # Stage 1: Dual-step (+1/z, +2/z) DAG isotope envelope discovery.
    envelopes, iso_child_root, charge_of = _discover_isotope_envelopes(
        features,
        masses,
        apices,
        heights,
        polarities,
        sorted_ids,
        sorted_masses,
        config,
        configs,
        spectra,
        stats=stats,
    )

    # Pre-build float64 batched CSR query indices (active on BOTH NumPy 1.x & 2.x).
    present_polarities = {p for p in polarities if p in defaults}
    tables = target_tables(masses, rules_by_polarity, defaults, config, present_polarities)
    indices = {}
    for polarity, table in tables.items():
        eff = config_for(polarity, config, configs)
        if (
            np.isfinite(table).all()
            and np.max(np.abs(table), initial=0) < 1e20
            and eff.group_mz_tolerance_ppm < 1e12
        ):
            packed, offsets = static_query_index(
                sorted_masses,
                sorted_ids,
                masses,
                table,
                polarity_codes,
                observed,
                apices,
                1 if polarity == "positive" else -1,
                float(eff.group_rt_tolerance),
                priority,
                float(eff.group_mz_tolerance_da),
                float(eff.group_mz_tolerance_ppm),
            )
            if len(offsets):
                indices[polarity] = packed, offsets, table.shape[1]

    assigned_epoch = np.full(len(features), -1, dtype=np.int64)
    epoch = 0
    links = defaultdict(list)
    parent_of = {}
    children_isotopes = defaultdict(list)

    def matches(target, anchor, eff, snapshot=False):
        tolerance = max(eff.group_mz_tolerance_da, target * eff.group_mz_tolerance_ppm * 1e-6)
        lower, upper = target - tolerance, target + tolerance
        if not (math.isfinite(lower) and math.isfinite(upper)):
            return []
        return _matching_candidates(
            sorted_masses,
            sorted_ids,
            masses,
            float(lower),
            float(upper),
            float(target),
            float(tolerance),
            assigned_epoch,
            epoch,
            snapshot,
            polarity_codes,
            observed,
            apices,
            anchor,
            float(eff.group_rt_tolerance),
            priority,
        ).tolist()

    def attach_envelope(root_idx):
        """Attach a monoisotopic root's DAG isotope envelope to its current group/adduct."""
        members = envelopes.get(root_idx)
        if not members:
            return
        root_feat = features[root_idx]
        children_isotopes[root_idx].clear()
        for child_idx, step_k, z, corr, n_pos, target_mz in members:
            prev = parent_of.get(child_idx)
            if prev is not None and prev != root_idx:
                links[prev] = [
                    lk for lk in links[prev] if lk["partner_feature_id"] != child_idx + 1
                ]
                links[child_idx] = [
                    lk for lk in links[child_idx] if lk["partner_feature_id"] != prev + 1
                ]
            parent_of[child_idx] = root_idx
            assigned_epoch[child_idx] = epoch
            cf = features[child_idx]
            cf.group_id = root_feat.group_id
            cf.adduct = root_feat.adduct
            cf.charge = z
            cf.is_isotope = True
            cf.isotope_state = f"M+{step_k}"
            if config.group_isf:
                cf.is_in_source_fragment = False
            children_isotopes[root_idx].append(child_idx)
            # Avoid duplicate links if re-propagating adduct update for same parent
            existing = any(
                lk["partner_feature_id"] == child_idx + 1 and lk["relation"] == "isotope"
                for lk in links[root_idx]
            )
            if not existing:
                proof = dict(
                    relation="isotope",
                    status="assigned",
                    isotope_state=f"M+{step_k}",
                    correlation=(
                        None if corr is None or not math.isfinite(corr) else float(corr)
                    ),
                    shared_scans=int(n_pos),
                    mass_error_ppm=float((masses[child_idx] - target_mz) / target_mz * 1e6),
                )
                links[root_idx].append({**proof, "partner_feature_id": child_idx + 1})
                links[child_idx].append({**proof, "partner_feature_id": root_idx + 1})

    def own(child, parent):
        """Assign ``child`` under ``parent`` and cleanly reset any stale role flags."""
        previous = parent_of.get(child)
        if previous is not None:
            links[previous] = [
                link for link in links[previous] if link["partner_feature_id"] != child + 1
            ]
            links[child] = [
                link for link in links[child] if link["partner_feature_id"] != previous + 1
            ]
        parent_of[child] = parent
        assigned_epoch[child] = epoch
        cf = features[child]
        cf.group_id = features[parent].group_id
        cf.is_isotope = False
        cf.isotope_state = "M+0"
        if config.group_isf:
            cf.is_in_source_fragment = False

    for i, f in enumerate(features):
        if f.polarity in defaults:
            z = charge_of.get(i, abs(defaults[f.polarity].charge))
            f.charge = z
            if z > 1:
                f.adduct = f"[M+{z}H]{z}+" if f.polarity == "positive" else f"[M-{z}H]{z}-"
            else:
                f.adduct = defaults[f.polarity].name
            f.group_id = None
            f.isotope_state = "M+0"
            f.is_isotope = False
            f.is_in_source_fragment = False if config.group_isf else None
        else:
            f.adduct = None
            f.charge = None
            f.group_id = None
            f.isotope_state = None
            f.is_isotope = None
            f.is_in_source_fragment = None

    for anchor in order:
        anchor = int(anchor)
        f = features[anchor]
        if assigned_epoch[anchor] >= 0 or f.polarity not in defaults:
            continue
        # Never allow a confirmed DAG isotope child (e.g. intense Br2 M+2) to start
        # a competing anchor before its monoisotopic M+0 root.
        if anchor in iso_child_root:
            continue
        epoch += 1
        assigned_epoch[anchor] = epoch
        stats["ion_groups"] += 1
        f.group_id = stats["ion_groups"]
        f.isotope_state = "M+0"
        f.is_isotope = False
        if not observed[anchor]:
            continue
        attach_envelope(anchor)
        anchor_iso_set = set(children_isotopes.get(anchor, ()))
        eff = config_for(f.polarity, config, configs)
        base = defaults[f.polarity]
        table = tables.get(f.polarity)
        index = indices.get(f.polarity)
        packed = offsets = None
        use_static = index is not None and not (f.charge and f.charge > 1)
        if f.charge and f.charge > 1:
            # Confirmed multiply-charged anchors do not follow z=1 [M+H]+/[M-H]-
            # adduct/dimer formulas (prevents [M+2H]2+ from claiming [M+H]+ as [2M+H]+).
            neutral = None
            ions = []
        else:
            if use_static:
                packed, offsets = anchor_snapshot(*index[:2], assigned_epoch, anchor, index[2])
            neutral = base.neutral_mass(masses[anchor]) if table is None else None
            ions = [
                (
                    i,
                    rule,
                    float(rule.mz(neutral)) if table is None else float(table[anchor, i]),
                    None,
                )
                for i, rule in enumerate(rules_by_polarity[f.polarity])
                if not use_static or offsets[i] != offsets[i + 1]
            ]
        best = (
            None
            if not f._ms2_records
            else next(
                (
                    records[i]
                    for i in f._ms2_records
                    if records[i].spectrum_index == f.best_ms2_spectrum_index
                ),
                None,
            )
        )
        if config.group_isf and best is not None and best.mz is not None:
            fragment_query = len(rules_by_polarity[f.polarity])
            max_frag_mz = masses[anchor] - max(0.5, mass_radius(masses[anchor], eff, "ms1"))
            ions.extend(
                (fragment_query + k, None, float(mass), k)
                for k, mass in enumerate(best.mz)
                if float(mass) < max_frag_mz
            )
        if table is not None and not use_static and ions:
            targets = np.array([ion[2] for ion in ions], dtype=np.float64)
            limits = np.maximum(
                eff.group_mz_tolerance_da, targets * eff.group_mz_tolerance_ppm * 1e-6
            )
            lower, upper = targets - limits, targets + limits
            if (
                np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and np.max(np.abs(targets), initial=0) < 1e20
                and np.max(limits, initial=0) < 1e20
            ):
                packed, offsets = snapshot_queries(
                    sorted_masses,
                    sorted_ids,
                    masses,
                    targets,
                    limits,
                    lower,
                    upper,
                    assigned_epoch,
                    polarity_codes,
                    observed,
                    apices,
                    anchor,
                    float(eff.group_rt_tolerance),
                    priority,
                )
                if not len(offsets):
                    offsets = None

        times = f.trace[:, 1]
        ordered_times = None
        eic_queries = {}

        def get_eic(partner_mz):
            eic_tol = max(eff.group_eic_mz_tolerance_da, mass_radius(partner_mz, eff, "ms1"))
            qkey = round(eic_tol, 6)
            query = eic_queries.get(qkey)
            if query is None:
                prepare = getattr(spectra, "prepare_query", None)
                if prepare is not None:
                    query = prepare(times, f.polarity, eic_tol)
                else:
                    def query(mass, _r=eic_tol):
                        return spectra.eic(mass, times, f.polarity, _r)
                eic_queries[qkey] = query
            return query(partner_mz)

        anchor_charge = f.charge or 1
        for pos, (query_idx, rule, target, product) in enumerate(ions):
            if target <= 0:
                continue
            if use_static:
                candidates = (
                    matches(target, anchor, eff, snapshot=True)
                    if offsets is None or query_idx >= index[2]
                    else packed[offsets[query_idx] : offsets[query_idx + 1]]
                )
            else:
                candidates = (
                    matches(target, anchor, eff, snapshot=True)
                    if offsets is None
                    else packed[offsets[pos] : offsets[pos + 1]]
                )
            # Exclude this anchor's own isotope children, isotope children of other roots,
            # features whose confirmed envelope charge disagrees with the adduct rule, and
            # (for ISF) fragments with charge > anchor charge (physically impossible).
            candidates = [
                int(c)
                for c in candidates
                if int(c) not in anchor_iso_set
                and int(c) not in iso_child_root
                and (
                    (int(c) not in charge_of or charge_of[int(c)] <= anchor_charge)
                    if rule is None
                    else (int(c) not in charge_of or charge_of[int(c)] == abs(rule.charge))
                )
            ]
            if not candidates:
                continue
            candidates.sort(key=lambda j: (abs(apices[j] - apices[anchor]), int(priority[j])))
            if ordered_times is None:
                ordered_times = len(times) <= 1 or bool(np.all(times[:-1] < times[1:]))
            child = None
            count = 0
            correlation = float("nan")
            for cand_j in candidates:
                y = get_eic(masses[cand_j])
                if ordered_times:
                    c_cnt, c_corr = _positive_correlation(f.trace[:, 0], y)
                else:
                    c_cnt, c_corr = trace_correlation(f.trace, np.column_stack((y, times)))
                g_cand = features[cand_j]
                if (
                    (f.feature_origin == "ms2_seeded" or g_cand.feature_origin == "ms2_seeded")
                    and g_cand.trace is not None
                    and len(g_cand.trace) >= 3
                    and len(f.trace) >= 3
                ):
                    t_cnt, t_corr = trace_correlation(f.trace, g_cand.trace)
                    if t_cnt >= 3 and math.isfinite(t_corr) and (
                        c_cnt < 3 or not math.isfinite(c_corr) or t_corr > c_corr
                    ):
                        c_cnt, c_corr = t_cnt, t_corr
                if (
                    c_cnt >= 3
                    and math.isfinite(c_corr)
                    and c_corr > config.group_min_correlation
                ):
                    child = cand_j
                    count = c_cnt
                    correlation = c_corr
                    break
            if child is None:
                continue
            own(child, anchor)
            g = features[child]
            error = float((masses[child] - target) / target * 1e6)
            proof = dict(
                status="assigned",
                correlation=float(correlation),
                shared_scans=int(count),
                mass_error_ppm=error,
            )
            if rule is not None:
                g.adduct = rule.name
                if child not in charge_of:
                    g.charge = abs(rule.charge)
                if neutral is None:
                    neutral = base.neutral_mass(masses[anchor])
                rel_kind = "neutral_loss" if rule.kind == "neutral_loss" else "adduct"
                proof.update(relation=rel_kind, neutral_mass=float(neutral))
                links[anchor].append(
                    {
                        **proof,
                        "partner_feature_id": child + 1,
                        "ion": f.adduct,
                        "partner_ion": rule.name,
                    }
                )
                links[child].append(
                    {
                        **proof,
                        "partner_feature_id": anchor + 1,
                        "ion": rule.name,
                        "partner_ion": f.adduct,
                    }
                )
            else:
                if g.charge is not None and g.charge != anchor_charge:
                    g.adduct = (
                        base.name
                        if g.charge == 1
                        else (
                            f"[M+{g.charge}H]{g.charge}+"
                            if f.polarity == "positive"
                            else f"[M-{g.charge}H]{g.charge}-"
                        )
                    )
                else:
                    g.adduct = f.adduct
                g.is_in_source_fragment = True
                proof.update(
                    relation="in_source_fragment",
                    parent_feature_id=anchor + 1,
                    fragment_feature_id=child + 1,
                    parent_ion=f.adduct,
                    fragment_ion=g.adduct,
                    ms2_supported=True,
                    evidence_ms2_scan_number=best.scan_number,
                    evidence_ms2_native_id=best.native_id,
                    evidence_ms2_spectrum_index=best.spectrum_index,
                    fragment_mz=target,
                    fragment_relative_intensity=(
                        float(best.intensity[product] / best_max)
                        if (best_max := float(best.intensity.max())) > 0.0
                        else 0.0
                    ),
                )
                links[anchor].append({**proof, "role": "parent", "partner_feature_id": child + 1})
                links[child].append({**proof, "role": "fragment", "partner_feature_id": anchor + 1})
            # Propagate updated group_id and adduct to child's own DAG isotope envelope.
            attach_envelope(child)

    # Catch any orphan isotope children whose root had scan_count == 0 (should be rare).
    for i, f in enumerate(features):
        if f.group_id is None and f.polarity in defaults:
            stats["ion_groups"] += 1
            f.group_id = stats["ion_groups"]

    for i, feature in enumerate(features):
        feature.ion_relations = tuple(links.get(i, ()))
        feature.trace = None

    # Count final surviving relationships (not intermediate overwritten assignments).
    stats.update(
        adduct_relations=0,
        neutral_loss_relations=0,
        isf_relations=0,
        isotope_relations=0,
    )
    counters = {
        "adduct": "adduct_relations",
        "neutral_loss": "neutral_loss_relations",
        "in_source_fragment": "isf_relations",
        "isotope": "isotope_relations",
    }
    for index, relations in links.items():
        parent = index + 1
        for link in relations:
            if parent < link["partner_feature_id"]:
                stats[counters[link["relation"]]] += 1
