"""Cross-sample clique adduct, neutral-loss, dimer, isotope, and MS2-ISF refinement.

Addresses two empirically verified failure modes of single-file grouping:
1. Base-ion fallacy: adducts/losses such as [M+Na]+, [M+NH4]+, [M+H-H2O]+,
   [M+HCOO]-, and [M+CH3COO]- frequently exceed [M+H]+ / [M-H]- in intensity.
   Neutral-mass hypothesis voting over exact-mass co-eluting cliques resolves
   base ions and cross-adduct pairs ([M+Na]+ <-> [M+NH4]+) without assuming
   [M+H]+ / [M-H]- is tallest.
2. False co-eluting coincidences & low-variance cohorts: uses variance-guarded
   veto (n_common >= 8, anchor_iqr >= 1.5, r_log < 0.50, ratio_mad > 1.5) to
   reject spurious single-file links, while using log2 ratio MAD alongside
   correlation so true isotopes/adducts in homogeneous low-variance cohorts
   are still recognized. Arbitrary unknown Δm pairs are NEVER labeled ISF
   without MS2 evidence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

from numba import njit
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .adducts import ATOMIC_MASS, ELECTRON_MASS
from .ms2_io import MS2SpectrumCache, clean_ms2_spectrum
from .native_pipeline import _get_native, native_available
from .output import iter_feature_rows
from .study_io import (
    UNQUANTIFIED_MS1_STATUSES,
    aligned_features_schema,
    arrow_dict_encode_safe,
    discover_cohort_dirs,
    normalize_polarity_str,
    observations_to_dense_matrix,
    read_json,
    resolve_raw_file,
    study_threads,
    update_parquet_columns,
    write_json_atomic,
)


@dataclass(frozen=True)
class AlignIonForm:
    name: str
    polarity: str
    charge: int
    molecules: int
    mass_shift: float
    kind: str  # "core", "adduct", "dimer", "multicharge", "neutral_loss"
    prior_weight: float
    tier: int = 1  # 1 = core/common pair-eligible, 2 = exotic solvent/NL requiring core + strong support

    def neutral_mass(self, mz: float) -> float:
        return (abs(self.charge) * mz - self.mass_shift) / self.molecules

    def mz(self, neutral_mass: float) -> float:
        return (self.molecules * neutral_mass + self.mass_shift) / abs(self.charge)


def _form(
    name: str,
    charge: int,
    *,
    molecules: int = 1,
    kind: str = "adduct",
    prior_weight: float = 2.0,
    tier: int = 1,
    **atoms: int,
) -> AlignIonForm:
    shift = sum(ATOMIC_MASS[el] * cnt for el, cnt in atoms.items()) - charge * ELECTRON_MASS
    pol = "positive" if charge > 0 else "negative"
    return AlignIonForm(
        name=name,
        polarity=pol,
        charge=charge,
        molecules=molecules,
        mass_shift=shift,
        kind=kind,
        prior_weight=prior_weight,
        tier=tier,
    )


# Empirically validated two-tier positive & negative catalogs (does NOT alter single-file extract defaults)
ALIGN_FORMS_POS: tuple[AlignIonForm, ...] = (
    _form("[M+H]+", 1, kind="core", prior_weight=3.2, tier=1, H=1),
    _form("[M+Na]+", 1, kind="adduct", prior_weight=2.4, tier=1, Na=1),
    _form("[M+NH4]+", 1, kind="adduct", prior_weight=2.2, tier=1, N=1, H=4),
    _form("[M+K]+", 1, kind="adduct", prior_weight=2.0, tier=1, K=1),
    _form("[M+H+CH3OH]+", 1, kind="adduct", prior_weight=1.5, tier=2, C=1, H=5, O=1),
    _form("[M+H+CH3CN]+", 1, kind="adduct", prior_weight=1.6, tier=2, C=2, H=4, N=1),
    _form("[M+Na+CH3CN]+", 1, kind="adduct", prior_weight=1.5, tier=2, C=2, H=3, N=1, Na=1),
    _form("[M+2Na-H]+", 1, kind="adduct", prior_weight=1.6, tier=2, Na=2, H=-1),
    _form("[M+H-H2O]+", 1, kind="neutral_loss", prior_weight=1.3, tier=2, H=-1, O=-1),
    _form("[M+H-2H2O]+", 1, kind="neutral_loss", prior_weight=1.0, tier=2, H=-3, O=-2),
    _form("[M+H-NH3]+", 1, kind="neutral_loss", prior_weight=1.2, tier=2, N=-1, H=-2),
    _form("[M+H-CO]+", 1, kind="neutral_loss", prior_weight=1.1, tier=2, C=-1, H=1, O=-1),
    _form("[M+H-HCOOH]+", 1, kind="neutral_loss", prior_weight=1.1, tier=2, C=-1, H=-1, O=-2),
    _form("[2M+H]+", 1, molecules=2, kind="dimer", prior_weight=1.8, tier=1, H=1),
    _form("[2M+Na]+", 1, molecules=2, kind="dimer", prior_weight=1.7, tier=1, Na=1),
    _form("[2M+NH4]+", 1, molecules=2, kind="dimer", prior_weight=1.5, tier=1, N=1, H=4),
    _form("[M+2H]2+", 2, kind="multicharge", prior_weight=1.4, tier=1, H=2),
)

ALIGN_FORMS_NEG: tuple[AlignIonForm, ...] = (
    _form("[M-H]-", -1, kind="core", prior_weight=3.2, tier=1, H=-1),
    _form("[M+Cl]-", -1, kind="adduct", prior_weight=2.2, tier=1, Cl=1),
    _form("[M+HCOO]-", -1, kind="adduct", prior_weight=2.4, tier=1, C=1, H=1, O=2),
    _form("[M+CH3COO]-", -1, kind="adduct", prior_weight=2.2, tier=1, C=2, H=3, O=2),
    _form("[M+Na-2H]-", -1, kind="adduct", prior_weight=2.0, tier=1, Na=1, H=-2),
    _form("[M+K-2H]-", -1, kind="adduct", prior_weight=1.7, tier=1, K=1, H=-2),
    _form("[M+NaCOOH-H]-", -1, kind="adduct", prior_weight=2.1, tier=1, C=1, O=2, Na=1),
    _form("[M+2NaCOOH-H]-", -1, kind="adduct", prior_weight=1.6, tier=2, C=2, H=1, O=4, Na=2),
    _form("[M+Br]-", -1, kind="adduct", prior_weight=1.5, tier=2, Br=1),
    _form("[M-H-H2O]-", -1, kind="neutral_loss", prior_weight=1.3, tier=2, H=-3, O=-1),
    _form("[M-H-CO2]-", -1, kind="neutral_loss", prior_weight=1.4, tier=2, C=-1, H=-1, O=-2),
    _form("[2M-H]-", -1, molecules=2, kind="dimer", prior_weight=1.8, tier=1, H=-1),
    _form("[2M+Na-2H]-", -1, molecules=2, kind="dimer", prior_weight=1.6, tier=1, Na=1, H=-2),
    _form("[2M+HCOO]-", -1, molecules=2, kind="dimer", prior_weight=1.6, tier=1, C=1, H=1, O=2),
    _form("[2M+CH3COO]-", -1, molecules=2, kind="dimer", prior_weight=1.5, tier=1, C=2, H=3, O=2),
    _form("[M-2H]2-", -2, kind="multicharge", prior_weight=1.4, tier=1, H=-2),
)

# Forbidden 2-ion pairs whose exact Δm collides with ubiquitous biological homologous series (CH2 = 14.01565)
_FORBIDDEN_SOLO_PAIRS = frozenset(
    {
        frozenset({"[M+HCOO]-", "[M+CH3COO]-"}),
        frozenset({"[2M+HCOO]-", "[2M+CH3COO]-"}),
    }
)


@njit(cache=True, nogil=True)
def _pair_stats_fast(x: np.ndarray, y: np.ndarray):
    """Fast compiled cross-sample log2 correlation, ratio MAD, anchor IQR, and P(A>0|B>0)."""
    n_s = x.size
    n_c = 0
    n_y = 0
    for k in range(n_s):
        yk = y[k]
        if yk > 0.0:
            n_y += 1
            if x[k] > 0.0:
                n_c += 1
    if n_c < 2:
        return 0, 0.0, 0.0, 0.0, 0.0

    lx = np.empty(n_c, dtype=np.float64)
    ly = np.empty(n_c, dtype=np.float64)
    lr = np.empty(n_c, dtype=np.float64)
    idx = 0
    sx = 0.0
    sy = 0.0
    for k in range(n_s):
        xk = x[k]
        yk = y[k]
        if xk > 0.0 and yk > 0.0:
            a = math.log2(xk)
            b = math.log2(yk)
            lx[idx] = a
            ly[idx] = b
            lr[idx] = b - a
            sx += a
            sy += b
            idx += 1

    r_log = 0.0
    if n_c >= 3:
        mx = sx / n_c
        my = sy / n_c
        vx = 0.0
        vy = 0.0
        cov = 0.0
        for i in range(n_c):
            dx = lx[i] - mx
            dy = ly[i] - my
            vx += dx * dx
            vy += dy * dy
            cov += dx * dy
        if vx > 1e-18 and vy > 1e-18:
            r_log = cov / math.sqrt(vx * vy)
            if not np.isfinite(r_log):
                r_log = 0.0

    # Median & MAD of log2 ratio
    lr.sort()
    mid = n_c // 2
    med_r = lr[mid] if (n_c & 1) == 1 else 0.5 * (lr[mid - 1] + lr[mid])
    dev = np.empty(n_c, dtype=np.float64)
    for i in range(n_c):
        d = lr[i] - med_r
        dev[i] = -d if d < 0.0 else d
    dev.sort()
    med_d = dev[mid] if (n_c & 1) == 1 else 0.5 * (dev[mid - 1] + dev[mid])
    ratio_mad = 1.4826 * med_d

    # Linear-interpolated IQR of lx (matches np.quantile(lx, [0.25, 0.75]))
    anchor_iqr = 0.0
    if n_c >= 4:
        lx.sort()
        p25 = 0.25 * (n_c - 1)
        i25 = int(p25)
        f25 = p25 - i25
        q25 = lx[i25] * (1.0 - f25) + lx[min(i25 + 1, n_c - 1)] * f25
        p75 = 0.75 * (n_c - 1)
        i75 = int(p75)
        f75 = p75 - i75
        q75 = lx[i75] * (1.0 - f75) + lx[min(i75 + 1, n_c - 1)] * f75
        anchor_iqr = q75 - q25

    p_a_given_b = float(n_c) / float(n_y if n_y > 0 else 1)
    return n_c, r_log, ratio_mad, anchor_iqr, p_a_given_b


@njit(cache=True, nogil=True)
def _scan_neutral_mass_edges(
    hyp_m: np.ndarray,
    hyp_u: np.ndarray,
    hyp_f: np.ndarray,
    mz: np.ndarray,
    rt: np.ndarray,
    form_mol: np.ndarray,
    form_z: np.ndarray,
    form_shift: np.ndarray,
    scan_dm: float,
    mz_tol_da: float,
    mz_tol_ppm: float,
    rt_tol: float,
):
    """Find all co-eluting exact-mass neutral-mass pairs (a_pos, b_pos) in O(H log H)."""
    n_hyp = hyp_m.size
    # Two-pass exact-size allocation (avoids Python list overhead)
    count = 0
    for a in range(n_hyp):
        m_a = hyp_m[a]
        u = hyp_u[a]
        fa = hyp_f[a]
        rt_u = rt[u]
        mz_u = mz[u]
        tol_u = mz_tol_da
        ppm_u = mz_u * mz_tol_ppm * 1e-6
        if ppm_u > tol_u:
            tol_u = ppm_u
        mol_a = form_mol[fa]
        z_a = form_z[fa]
        sh_a = form_shift[fa]
        limit = m_a + scan_dm
        b = a + 1
        while b < n_hyp and hyp_m[b] <= limit:
            v = hyp_u[b]
            fb = hyp_f[b]
            if v != u and fb != fa:
                drt = rt[v] - rt_u
                if drt < 0.0:
                    drt = -drt
                if drt <= rt_tol:
                    mz_v = mz[v]
                    tol_v = mz_tol_da
                    ppm_v = mz_v * mz_tol_ppm * 1e-6
                    if ppm_v > tol_v:
                        tol_v = ppm_v
                    pred_v = (form_mol[fb] * m_a + form_shift[fb]) / form_z[fb]
                    if abs(pred_v - mz_v) <= tol_v:
                        pred_u = (mol_a * hyp_m[b] + sh_a) / z_a
                        if abs(pred_u - mz_u) <= tol_u:
                            count += 1
            b += 1

    out_a = np.empty(count, dtype=np.int64)
    out_b = np.empty(count, dtype=np.int64)
    pos = 0
    for a in range(n_hyp):
        m_a = hyp_m[a]
        u = hyp_u[a]
        fa = hyp_f[a]
        rt_u = rt[u]
        mz_u = mz[u]
        tol_u = mz_tol_da
        ppm_u = mz_u * mz_tol_ppm * 1e-6
        if ppm_u > tol_u:
            tol_u = ppm_u
        mol_a = form_mol[fa]
        z_a = form_z[fa]
        sh_a = form_shift[fa]
        limit = m_a + scan_dm
        b = a + 1
        while b < n_hyp and hyp_m[b] <= limit:
            v = hyp_u[b]
            fb = hyp_f[b]
            if v != u and fb != fa:
                drt = rt[v] - rt_u
                if drt < 0.0:
                    drt = -drt
                if drt <= rt_tol:
                    mz_v = mz[v]
                    tol_v = mz_tol_da
                    ppm_v = mz_v * mz_tol_ppm * 1e-6
                    if ppm_v > tol_v:
                        tol_v = ppm_v
                    pred_v = (form_mol[fb] * m_a + form_shift[fb]) / form_z[fb]
                    if abs(pred_v - mz_v) <= tol_v:
                        pred_u = (mol_a * hyp_m[b] + sh_a) / z_a
                        if abs(pred_u - mz_u) <= tol_u:
                            out_a[pos] = a
                            out_b[pos] = b
                            pos += 1
            b += 1
    return out_a, out_b


def pair_cross_sample_stats(x: np.ndarray, y: np.ndarray) -> dict[str, float] | None:
    """Compute cross-sample log2 correlation, log2 ratio MAD, dynamic range, and P(A>0|B>0).

    ``x`` should be the stronger (higher median positive intensity) feature and ``y`` the weaker.
    """
    n_c, r_log, ratio_mad, anchor_iqr, p_a_given_b = _pair_stats_fast(
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
    )
    if n_c < 2:
        return None
    return {
        "n": float(n_c),
        "r_log": float(r_log),
        "ratio_mad": float(ratio_mad),
        "anchor_iqr": float(anchor_iqr),
        "p_a_given_b": float(p_a_given_b),
    }


def is_cross_sample_vetoed(stats: dict[str, float] | None) -> bool:
    """Variance-guarded veto: reject single-file link only with sufficient variance & strong disagreement."""
    if stats is None:
        return False
    return (
        stats["n"] >= 8.0
        and stats["anchor_iqr"] >= 1.5
        and stats["r_log"] < 0.50
        and stats["ratio_mad"] > 1.5
    )


def passes_cross_sample_support(
    stats: dict[str, float] | None,
    *,
    sf_support_rate: float = 0.0,
    n_samples: int = 1,
) -> tuple[bool, float]:
    """Evaluate whether two aligned features have sufficient cross-sample (or single-file) support."""
    if stats is None:
        if n_samples <= 2 and sf_support_rate >= 0.5:
            return True, min(0.9, 0.5 + 0.4 * sf_support_rate)
        return False, 0.0
    if is_cross_sample_vetoed(stats):
        return False, 0.0

    n_c = stats["n"]
    r_log = stats["r_log"]
    mad = stats["ratio_mad"]
    iqr = stats["anchor_iqr"]
    pab = stats["p_a_given_b"]

    # High-confidence single-file consensus not vetoed by cross-sample data
    if sf_support_rate >= 0.5 and n_c >= 2:
        if n_c < 6 or (r_log >= 0.50 and mad <= 1.5) or (iqr < 1.5 and mad <= 0.80):
            score = 0.5 * max(0.0, r_log) + 0.3 * max(0.0, 1.0 - mad / 2.0) + 0.2 * sf_support_rate
            return True, max(0.5, min(1.0, score))

    # Pure cross-sample recovery (fixing base-ion fallacy & missing adducts)
    if n_c >= 6:
        # Normal/high biological variance cohort
        if iqr >= 1.5:
            if r_log >= 0.80 and mad <= 1.20 and pab >= 0.70:
                score = 0.6 * r_log + 0.3 * max(0.0, 1.0 - mad / 1.5) + 0.1 * pab
                return True, max(0.5, min(1.0, score))
        else:
            # Low-variance homogeneous cohort (e.g., plasma replicates): rely on tight log-ratio MAD + moderate r_log
            if (r_log >= 0.55 and mad <= 0.45 and pab >= 0.85) or (
                r_log >= 0.80 and mad <= 1.0 and pab >= 0.75
            ):
                score = 0.45 * max(0.0, r_log) + 0.45 * max(0.0, 1.0 - mad / 0.8) + 0.1 * pab
                return True, max(0.5, min(1.0, score))
    elif n_c >= 3:
        if r_log >= 0.85 and mad <= 0.60 and pab >= 0.75:
            score = 0.6 * r_log + 0.4 * max(0.0, 1.0 - mad)
            return True, max(0.5, min(1.0, score))
    elif n_samples <= 3 and n_c >= 2 and sf_support_rate >= 0.5:
        return True, 0.7

    return False, 0.0


def compute_blank_fold_changes(
    matrix: np.ndarray,
    is_blank: list[bool] | np.ndarray,
) -> list[float | None]:
    """Compute sample/blank fold change = median(positive non-blank) / mean(all blanks).

    Returns ``None`` when no verified blanks exist or when a feature is completely
    absent across all blanks (not a blank contaminant).
    """
    n_feat, n_samples = matrix.shape
    blk_mask = np.asarray(is_blank, dtype=np.bool_)
    if n_feat == 0 or n_samples == 0 or not np.any(blk_mask) or np.all(blk_mask):
        return [None] * n_feat
    bio_cols = np.flatnonzero(~blk_mask)
    blk_cols = np.flatnonzero(blk_mask)
    blk = matrix[:, blk_cols]
    mean_blk = np.mean(np.where(np.isfinite(blk) & (blk > 0.0), blk, 0.0), axis=1)
    has_blk = mean_blk > 0.0
    out: list[float | None] = [None] * n_feat
    if not np.any(has_blk):
        return out
    rows_blk = np.flatnonzero(has_blk)
    bio = matrix[rows_blk][:, bio_cols]
    bio_pos_mask = np.isfinite(bio) & (bio > 0.0)
    has_bio = np.any(bio_pos_mask, axis=1)
    med_bio = np.zeros(rows_blk.size, dtype=np.float64)
    if np.any(has_bio):
        b_sub = bio[has_bio]
        med_bio[has_bio] = np.nanmedian(np.where(bio_pos_mask[has_bio], b_sub, np.nan), axis=1)
    fcs = np.round(med_bio / mean_blk[rows_blk], 4)
    for r_idx, fc_val in zip(rows_blk.tolist(), fcs.tolist()):
        out[r_idx] = float(fc_val)
    return out


def refine_cohort_ion_network(
    *,
    polarity: str,
    mz: np.ndarray,
    rt: np.ndarray,
    height_matrix: np.ndarray,
    sf_relations: dict[tuple[int, int], Counter],
    sf_feature_hints: list[dict[str, Any]],
    mz_tol_da: float = 0.005,
    mz_tol_ppm: float = 10.0,
    rt_tol_seconds: float = 3.0,
    ms2_peaks_by_feat: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ms2_tol_da: float = 0.02,
    aligned_feature_ids: np.ndarray | None = None,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Run cross-sample clique adduct/neutral-loss/dimer/isotope/MS2-ISF refinement.

    ``sf_relations`` maps ordered feature pairs ``(u, v)`` (0-based aligned indices)
    to Counters of single-file relation tags aggregated across samples.
    ``sf_feature_hints`` has per-feature consensus single-file labels (``adduct``,
    ``charge``, ``isotope_state``, ``is_isf``).
    ``ms2_peaks_by_feat`` optionally supplies cleaned ``(mz, norm_intensity)`` MS2
    fragment peaks per feature for direct cross-sample MS2-supported ISF verification.

    Returns ``(columns_dict, diagnostics)`` with columns ready for ``aligned_features.parquet``.
    """
    n_feat, n_samples = height_matrix.shape
    ion_group_id: list[int | None] = [None] * n_feat
    adduct_out: list[str | None] = [None] * n_feat
    adduct_evidence_out: list[str | None] = [None] * n_feat
    charge_out: list[int | None] = [None] * n_feat
    neutral_mass_out: list[float | None] = [None] * n_feat
    is_isotope_out: list[bool] = [False] * n_feat
    isotope_state_out: list[str | None] = [None] * n_feat
    is_isf_out: list[bool] = [False] * n_feat
    parent_fid_out: list[int | None] = [None] * n_feat
    ion_relation_out: list[str | None] = [None] * n_feat
    confidence_out: list[float | None] = [None] * n_feat

    if n_feat == 0 or polarity not in {"positive", "negative"}:
        return (
            {
                "ion_group_id": ion_group_id,
                "adduct": adduct_out,
                "adduct_evidence": adduct_evidence_out,
                "charge": charge_out,
                "neutral_mass": neutral_mass_out,
                "is_isotope": is_isotope_out,
                "isotope_state": isotope_state_out,
                "is_in_source_fragment": is_isf_out,
                "parent_aligned_feature_id": parent_fid_out,
                "ion_relation": ion_relation_out,
                "ion_group_confidence": confidence_out,
            },
            {
                "ion_groups": 0,
                "cliques_resolved": 0,
                "adduct_features": 0,
                "isotope_features": 0,
                "isf_features": 0,
                "sf_links_vetoed": 0,
            },
        )

    forms = ALIGN_FORMS_POS if polarity == "positive" else ALIGN_FORMS_NEG
    core_adduct_name = "[M+H]+" if polarity == "positive" else "[M-H]-"
    default_charge = 1

    # Precompute median positive height & detection counts per feature (vectorized, zero warnings)
    H_c = np.ascontiguousarray(height_matrix, dtype=np.float64)
    mz_c = np.ascontiguousarray(mz, dtype=np.float64)
    rt_c = np.ascontiguousarray(rt, dtype=np.float64)
    pos_mask = np.isfinite(H_c) & (H_c > 0.0)
    det_cnt = np.sum(pos_mask, axis=1, dtype=np.int32)
    med_h = np.zeros(n_feat, dtype=np.float64)
    has_pos_row = det_cnt > 0
    if np.any(has_pos_row):
        med_h[has_pos_row] = np.nanmedian(
            np.where(pos_mask[has_pos_row], H_c[has_pos_row], np.nan), axis=1
        )
    med_h = np.ascontiguousarray(med_h, dtype=np.float64)

    ext = _get_native() if native_available() else None
    use_native_ion = (
        ext is not None
        and callable(getattr(ext, "ion_network_isotopes_isf", None))
        and callable(getattr(ext, "ion_network_eval_nm_edges", None))
        and callable(getattr(ext, "ion_network_pair_stats_batch", None))
    )
    n_threads = study_threads()

    # Memoized pair stats (only computed for exact-mass or single-file candidate pairs)
    stats_cache: dict[tuple[int, int], dict[str, float] | None] = {}

    def get_pair_stats(u: int, v: int) -> dict[str, float] | None:
        key = (u, v) if u < v else (v, u)
        if key in stats_cache:
            return stats_cache[key]
        if use_native_ion:
            assert ext is not None
            b_nc, b_rlog, b_mad, b_iqr, b_pab = ext.ion_network_pair_stats_batch(
                H_c,
                med_h,
                np.array([u], dtype=np.int32),
                np.array([v], dtype=np.int32),
                1,
            )
            nc_v = int(b_nc[0])
            st = (
                None
                if nc_v < 2
                else {
                    "n": float(nc_v),
                    "r_log": float(b_rlog[0]),
                    "ratio_mad": float(b_mad[0]),
                    "anchor_iqr": float(b_iqr[0]),
                    "p_a_given_b": float(b_pab[0]),
                }
            )
        else:
            a, b = (u, v) if med_h[u] >= med_h[v] else (v, u)
            st = pair_cross_sample_stats(H_c[a], H_c[b])
        stats_cache[key] = st
        return st

    def sf_rate(u: int, v: int, prefix: str | None = None) -> float:
        key = (u, v) if u < v else (v, u)
        rels = sf_relations.get(key)
        if not rels:
            return 0.0
        co_det = int(np.count_nonzero(pos_mask[u] & pos_mask[v]))
        if co_det <= 0:
            return 0.0
        if prefix is None:
            cnt = sum(rels.values())
        else:
            cnt = sum(c for tag, c in rels.items() if tag.startswith(prefix))
        return min(1.0, cnt / float(co_det))

    # ------------------------------------------------------------------
    # Step 1: Audit single-file isotope & MS2-ISF edges with variance-guarded veto
    # ------------------------------------------------------------------
    sf_vetoed = 0
    vetoed_feats: set[int] = set()
    valid_isotopes: dict[int, tuple[int, str, float]] = {}  # child -> (parent, state, conf)
    valid_isfs: dict[int, tuple[int, float]] = {}  # child -> (parent, conf)

    sf_rt_lim = max(rt_tol_seconds, 4.0)
    sf_items = [
        ((u, v), rels)
        for (u, v), rels in sf_relations.items()
        if abs(float(rt_c[u] - rt_c[v])) <= sf_rt_lim
    ]
    if use_native_ion and sf_items:
        assert ext is not None
        su_arr = np.fromiter((uv[0] for uv, _ in sf_items), dtype=np.int32, count=len(sf_items))
        sv_arr = np.fromiter((uv[1] for uv, _ in sf_items), dtype=np.int32, count=len(sf_items))
        b_nc, b_rlog, b_mad, b_iqr, b_pab = ext.ion_network_pair_stats_batch(
            H_c, med_h, su_arr, sv_arr, n_threads
        )
        for idx_s, ((u, v), _) in enumerate(sf_items):
            key = (u, v) if u < v else (v, u)
            nc_v = int(b_nc[idx_s])
            if nc_v < 2:
                stats_cache[key] = None
            else:
                stats_cache[key] = {
                    "n": float(nc_v),
                    "r_log": float(b_rlog[idx_s]),
                    "ratio_mad": float(b_mad[idx_s]),
                    "anchor_iqr": float(b_iqr[idx_s]),
                    "p_a_given_b": float(b_pab[idx_s]),
                }

    for (u, v), rels in sf_items:
        st = get_pair_stats(u, v)
        if is_cross_sample_vetoed(st):
            sf_vetoed += 1
            vetoed_feats.add(u)
            vetoed_feats.add(v)
            continue
        co_det = int(st["n"]) if st is not None else int(np.count_nonzero(pos_mask[u] & pos_mask[v]))
        if co_det <= 0:
            continue

        iso_cnt = sum(c for t, c in rels.items() if t.startswith("isotope"))
        isf_cnt = sum(c for t, c in rels.items() if t.startswith("in_source_fragment"))

        if iso_cnt > 0 and iso_cnt / float(co_det) >= 0.4:
            # Parent is lower-m/z monoisotopic ion
            parent, child = (u, v) if mz_c[u] < mz_c[v] else (v, u)
            ok, conf = passes_cross_sample_support(
                st, sf_support_rate=iso_cnt / float(co_det), n_samples=n_samples
            )
            if ok:
                # Extract consensus isotope state label if available
                iso_tags = [
                    (c, t.split(":", 1)[1] if ":" in t else "M+1")
                    for t, c in rels.items()
                    if t.startswith("isotope")
                ]
                iso_state = max(iso_tags)[1] if iso_tags else "M+1"
                prev = valid_isotopes.get(child)
                if prev is None or conf > prev[2]:
                    valid_isotopes[child] = (parent, iso_state, conf)
        elif isf_cnt > 0 and isf_cnt / float(co_det) >= 0.4:
            # MS2-supported ISF: fragment MUST have strictly lower m/z than parent
            parent, child = (u, v) if mz_c[u] > mz_c[v] else (v, u)
            ok, conf = passes_cross_sample_support(
                st, sf_support_rate=isf_cnt / float(co_det), n_samples=n_samples
            )
            if ok:
                prev = valid_isfs.get(child)
                if prev is None or conf > prev[1]:
                    valid_isfs[child] = (parent, conf)

    # Pre-build sorted uint64 single-file rate tables once for native C++17 isotope/ISF/NM kernels
    def _build_sf_rate_tables() -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        iso_pairs: list[tuple[int, float]] = []
        isf_pairs: list[tuple[int, float]] = []
        add_pairs: list[tuple[int, float]] = []
        for (u, v), rels in sf_relations.items():
            a, b = (u, v) if u < v else (v, u)
            st_c = stats_cache.get((a, b))
            co_d = int(st_c["n"]) if st_c is not None else int(np.count_nonzero(pos_mask[u] & pos_mask[v]))
            if co_d <= 0:
                continue
            pk = (a << 32) | b
            ic = 0
            fc = 0
            ac = 0
            for tag, cnt in rels.items():
                if tag.startswith("isotope"):
                    ic += cnt
                elif tag.startswith("in_source_fragment"):
                    fc += cnt
                elif tag.startswith("adduct") or tag.startswith("neutral_loss"):
                    ac += cnt
            if ic > 0:
                iso_pairs.append((pk, min(1.0, ic / float(co_d))))
            if fc > 0:
                isf_pairs.append((pk, min(1.0, fc / float(co_d))))
            if ac > 0:
                add_pairs.append((pk, min(1.0, ac / float(co_d))))

        def _pack(lst: list[tuple[int, float]]) -> tuple[np.ndarray, np.ndarray]:
            if not lst:
                return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.float64)
            lst.sort(key=lambda x: x[0])
            return (
                np.fromiter((x[0] for x in lst), dtype=np.uint64, count=len(lst)),
                np.fromiter((x[1] for x in lst), dtype=np.float64, count=len(lst)),
            )

        return (*_pack(iso_pairs), *_pack(isf_pairs), *_pack(add_pairs))

    sf_add_keys = np.empty(0, dtype=np.uint64)
    sf_add_rates = np.empty(0, dtype=np.float64)

    # Also detect missed +13C (M+1), +2/z (37Cl, 81Br, 34S, 13C2 M+2), z=2 isotopes,
    # and direct cross-sample MS2-supported ISFs
    if use_native_ion:
        assert ext is not None
        sf_iso_keys, sf_iso_rates, sf_isf_keys, sf_isf_rates, sf_add_keys, sf_add_rates = (
            _build_sf_rate_tables()
        )
        valid_iso_in = np.zeros(n_feat, dtype=np.uint8)
        for ch_i in valid_isotopes:
            valid_iso_in[ch_i] = 1

        if ms2_peaks_by_feat:
            ms2_offs = np.zeros(n_feat + 1, dtype=np.int64)
            ms2_mz_chunks: list[np.ndarray] = []
            ms2_int_chunks: list[np.ndarray] = []
            cur_m = 0
            for fi_m in range(n_feat):
                pk_m = ms2_peaks_by_feat.get(fi_m)
                if pk_m is not None and pk_m[0].size > 0:
                    ms2_mz_chunks.append(np.ascontiguousarray(pk_m[0], dtype=np.float64))
                    ms2_int_chunks.append(np.ascontiguousarray(pk_m[1], dtype=np.float64))
                    cur_m += pk_m[0].size
                ms2_offs[fi_m + 1] = cur_m
            ms2_mz_all = np.concatenate(ms2_mz_chunks) if cur_m > 0 else np.empty(0, dtype=np.float64)
            ms2_int_all = np.concatenate(ms2_int_chunks) if cur_m > 0 else np.empty(0, dtype=np.float64)
        else:
            ms2_offs = None
            ms2_mz_all = None
            ms2_int_all = None

        iso_p, iso_c, iso_cd, iso_cf, isf_p, isf_c, isf_cf = ext.ion_network_isotopes_isf(
            mz_c,
            rt_c,
            H_c,
            med_h,
            det_cnt,
            valid_iso_in,
            sf_iso_keys,
            sf_iso_rates,
            sf_isf_keys,
            sf_isf_rates,
            ms2_offs,
            ms2_mz_all,
            ms2_int_all,
            float(mz_tol_da),
            float(mz_tol_ppm),
            float(rt_tol_seconds),
            float(ms2_tol_da),
            n_threads,
        )
        _iso_labels = ("M+1", "M+1(z=2)", "M+2")
        for p_v, c_v, code_v, cf_v in zip(
            iso_p.tolist(), iso_c.tolist(), iso_cd.tolist(), iso_cf.tolist()
        ):
            lbl = _iso_labels[code_v] if 0 <= code_v < 3 else "M+1"
            prev = valid_isotopes.get(c_v)
            if prev is None or cf_v > prev[2]:
                valid_isotopes[c_v] = (p_v, lbl, cf_v)
        for p_v, c_v, cf_v in zip(isf_p.tolist(), isf_c.tolist(), isf_cf.tolist()):
            prev = valid_isfs.get(c_v)
            if prev is None or cf_v > prev[1]:
                valid_isfs[c_v] = (p_v, cf_v)
    else:
        ord_rt = np.argsort(rt_c, kind="mergesort")
        srt = rt_c[ord_rt]
        # Collect all candidate isotope edges first and deduplicate in deterministic
        # (mz[child], child, -conf, parent) order, matching the C++17 kernel identically.
        iso_cands: list[tuple[float, int, float, int, str, float]] = []
        for pos_i in range(n_feat):
            u = int(ord_rt[pos_i])
            if u in valid_isotopes or det_cnt[u] < 2:
                continue
            pos_j = pos_i + 1
            while pos_j < n_feat and float(srt[pos_j] - srt[pos_i]) <= rt_tol_seconds:
                v = int(ord_rt[pos_j])
                pos_j += 1
                if v in valid_isotopes or det_cnt[v] < 2:
                    continue
                lo, hi = (u, v) if mz_c[u] < mz_c[v] else (v, u)
                if hi in valid_isotopes or lo in valid_isotopes:
                    continue
                dm = float(mz_c[hi] - mz_c[lo])
                tol = max(mz_tol_da, float(mz_c[hi]) * mz_tol_ppm * 1e-6)
                iso_label = None
                if abs(dm - 1.003355) <= tol:
                    # Physical carbon upper bound: M+1 cannot exceed ~1.1 * (mz/12) * 0.011 + margin
                    max_ratio = min(1.5, max(0.35, 0.013 * float(mz_c[lo]) / 12.0 + 0.15))
                    if med_h[lo] > 0.0 and med_h[hi] / med_h[lo] <= max_ratio:
                        iso_label = "M+1"
                elif abs(dm - 0.501677) <= tol and med_h[lo] > 0.0 and med_h[hi] <= 1.5 * med_h[lo]:
                    iso_label = "M+1(z=2)"
                elif (
                    (abs(dm - 1.995796) <= tol or abs(dm - 1.997050) <= tol or abs(dm - 1.997954) <= tol or abs(dm - 2.006710) <= tol)
                    and med_h[lo] > 0.0
                    and med_h[hi] <= 1.25 * med_h[lo]
                ):
                    # 34S (+1.99580), 37Cl (+1.99705), 81Br (+1.99795), 13C2 (+2.00671); rejects +H2 (+2.01565)
                    if dm <= 2.0110:
                        iso_label = "M+2"
                if iso_label is None:
                    continue
                st = get_pair_stats(lo, hi)
                ok, conf = passes_cross_sample_support(
                    st, sf_support_rate=sf_rate(lo, hi, "isotope"), n_samples=n_samples
                )
                if ok:
                    iso_cands.append((float(mz_c[hi]), hi, -conf, lo, iso_label, conf))
        iso_cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        for _, hi, _, lo, iso_label, conf in iso_cands:
            if hi not in valid_isotopes and lo not in valid_isotopes:
                valid_isotopes[hi] = (lo, iso_label, conf)

        # Direct cross-sample MS2-supported ISF verification (even when include_ion_relations=False!)
        if ms2_peaks_by_feat:
            isf_cands: list[tuple[int, float, int, float]] = []
            for pos_i in range(n_feat):
                u = int(ord_rt[pos_i])
                if u in valid_isotopes or det_cnt[u] < 2:
                    continue
                pos_j = pos_i + 1
                while pos_j < n_feat and float(srt[pos_j] - srt[pos_i]) <= rt_tol_seconds:
                    v = int(ord_rt[pos_j])
                    pos_j += 1
                    if v in valid_isotopes or det_cnt[v] < 2:
                        continue
                    parent, child = (u, v) if mz_c[u] > mz_c[v] else (v, u)
                    if float(mz_c[parent] - mz_c[child]) < 1.6:
                        continue
                    ms2_p = ms2_peaks_by_feat.get(parent)
                    if ms2_p is None or ms2_p[0].size == 0:
                        continue
                    fmz, fint = ms2_p
                    idx_hit = int(np.searchsorted(fmz, float(mz_c[child]) - ms2_tol_da, side="left"))
                    idx_end = int(np.searchsorted(fmz, float(mz_c[child]) + ms2_tol_da, side="right"))
                    if idx_end <= idx_hit:
                        continue
                    max_f = float(np.max(fint))
                    if max_f <= 0.0 or float(np.max(fint[idx_hit:idx_end])) < 0.05 * max_f:
                        continue
                    st = get_pair_stats(parent, child)
                    ok, conf = passes_cross_sample_support(
                        st, sf_support_rate=sf_rate(parent, child, "in_source_fragment"), n_samples=n_samples
                    )
                    if ok:
                        isf_cands.append((child, -conf, parent, conf))
            isf_cands.sort(key=lambda x: (x[0], x[1], x[2]))
            for child, _, parent, conf in isf_cands:
                prev = valid_isfs.get(child)
                if prev is None or conf > prev[1]:
                    valid_isfs[child] = (parent, conf)

    # Confirmed multi-charge hints per feature (from single-file envelope or cross-sample z=2 isotope)
    confirmed_charge: dict[int, int] = {}
    for child, (parent, istate, _) in valid_isotopes.items():
        if "z=2" in istate:
            confirmed_charge[parent] = 2
            confirmed_charge[child] = 2
    for i in range(n_feat):
        hc = sf_feature_hints[i].get("charge")
        if hc is not None and abs(int(hc)) >= 2:
            confirmed_charge[i] = abs(int(hc))

    # ------------------------------------------------------------------
    # Step 2: O(F log F) Exact-Mass Neutral-Mass Hypothesis Clique Voting
    # (Excludes confirmed isotopes so M+1 peaks don't create phantom adduct cliques)
    # ------------------------------------------------------------------
    monoisotopic_ids = np.array(
        [i for i in range(n_feat) if i not in valid_isotopes and det_cnt[i] >= 1],
        dtype=np.int64,
    )
    form_mol = np.array([float(f.molecules) for f in forms], dtype=np.float64)
    form_z = np.array([float(abs(f.charge)) for f in forms], dtype=np.float64)
    form_shift = np.array([float(f.mass_shift) for f in forms], dtype=np.float64)

    if monoisotopic_ids.size > 0:
        mono_mz = mz[monoisotopic_ids]
        # Vectorized neutral-mass generation across all forms: (N_mono, N_forms)
        nm_grid = (mono_mz[:, np.newaxis] * form_z[np.newaxis, :] - form_shift[np.newaxis, :]) / form_mol[np.newaxis, :]
        valid_nm = nm_grid >= 15.0
        # Enforce confirmed multi-charge consistency (z>=2 features only match z>=2 forms)
        if confirmed_charge:
            for row_p, feat_i in enumerate(monoisotopic_ids):
                cz = confirmed_charge.get(int(feat_i))
                if cz is not None:
                    valid_nm[row_p, :] &= (form_z == float(cz))
        row_idx, f_idx = np.nonzero(valid_nm)
        hyp_m = nm_grid[row_idx, f_idx]
        hyp_u = monoisotopic_ids[row_idx]
        hyp_f = f_idx.astype(np.int64)
        ord_h = np.argsort(hyp_m, kind="mergesort")
        hyp_m = np.ascontiguousarray(hyp_m[ord_h], dtype=np.float64)
        hyp_u = np.ascontiguousarray(hyp_u[ord_h], dtype=np.int64)
        hyp_f = np.ascontiguousarray(hyp_f[ord_h], dtype=np.int64)
    else:
        hyp_m = np.empty(0, dtype=np.float64)
        hyp_u = np.empty(0, dtype=np.int64)
        hyp_f = np.empty(0, dtype=np.int64)

    # Build candidate cliques via compiled O(H log H) co-eluting exact-mass edge scan
    max_mz = float(np.max(mz_c)) if n_feat else 1000.0
    scan_dm = 2.0 * max(mz_tol_da, max_mz * mz_tol_ppm * 1e-6) + 0.002

    if use_native_ion:
        assert ext is not None
        edge_a, edge_b, edge_conf = ext.ion_network_eval_nm_edges(
            hyp_m,
            hyp_u,
            hyp_f,
            mz_c,
            rt_c,
            H_c,
            med_h,
            form_mol,
            form_z,
            form_shift,
            sf_add_keys,
            sf_add_rates,
            float(scan_dm),
            float(mz_tol_da),
            float(mz_tol_ppm),
            float(rt_tol_seconds),
            n_threads,
        )
    else:
        edge_a, edge_b = _scan_neutral_mass_edges(
            hyp_m,
            hyp_u,
            hyp_f,
            mz_c,
            rt_c,
            form_mol,
            form_z,
            form_shift,
            float(scan_dm),
            float(mz_tol_da),
            float(mz_tol_ppm),
            float(rt_tol_seconds),
        )
        edge_conf = None

    candidate_cliques: list[tuple[float, float, dict[int, int], float]] = []
    seen_clique_keys: set[tuple[tuple[int, int], ...]] = set()

    n_edges = int(edge_a.size)
    e_pos = 0
    while e_pos < n_edges:
        a_pos = int(edge_a[e_pos])
        m_a = float(hyp_m[a_pos])
        u = int(hyp_u[a_pos])
        fa = int(hyp_f[a_pos])
        members: dict[int, tuple[int, float, float]] = {u: (fa, m_a, 1.0)}
        while e_pos < n_edges and int(edge_a[e_pos]) == a_pos:
            b_pos = int(edge_b[e_pos])
            if edge_conf is not None:
                conf = float(edge_conf[e_pos])
                e_pos += 1
                m_b = float(hyp_m[b_pos])
                v = int(hyp_u[b_pos])
                fb = int(hyp_f[b_pos])
            else:
                e_pos += 1
                m_b = float(hyp_m[b_pos])
                v = int(hyp_u[b_pos])
                fb = int(hyp_f[b_pos])
                # Check cross-sample support between u and v
                st = get_pair_stats(u, v)
                sfr = sf_rate(u, v, "adduct") + sf_rate(u, v, "neutral_loss")
                ok, conf = passes_cross_sample_support(
                    st, sf_support_rate=min(1.0, sfr), n_samples=n_samples
                )
                if not ok:
                    continue
            prev_m = members.get(v)
            if prev_m is None or conf > prev_m[2]:
                members[v] = (fb, m_b, conf)

        if len(members) < 2:
            continue

        # Validate chemical soundness of this clique
        member_forms = [forms[fi_f[0]] for fi_f in members.values()]
        form_names = frozenset(f.name for f in member_forms)
        # Guard 1: forbid solo ([M+HCOO]-, [M+CH3COO]-) CH2 homolog collision
        if len(members) == 2 and form_names in _FORBIDDEN_SOLO_PAIRS:
            continue
        # Guard 2: must contain at least one non-neutral-loss adduct/core ion
        if not any(f.kind in {"core", "adduct"} for f in member_forms):
            continue
        # Guard 3: if only 2 ions and one is multicharge, require the other to be core
        if len(members) == 2 and any(f.kind == "multicharge" for f in member_forms):
            if not any(f.kind == "core" for f in member_forms):
                continue
        # Guard 4: prevent assigning the same form to two different features inside one clique
        by_form: dict[int, tuple[int, float, float]] = {}
        for feat_idx, (f_idx, nm_val, conf) in members.items():
            prev = by_form.get(f_idx)
            if prev is None or (conf, med_h[feat_idx]) > (prev[2], med_h[prev[0]]):
                by_form[f_idx] = (feat_idx, nm_val, conf)
        if len(by_form) < 2:
            continue

        # Guard 4b: All-pairs clique consistency (prune leaves that contradict another member!)
        ordered_items = sorted(
            by_form.items(),
            key=lambda kv: (-kv[1][2], -forms[kv[0]].prior_weight, -float(med_h[kv[1][0]])),
        )
        consistent_forms: dict[int, tuple[int, float, float]] = {}
        for f_idx, (feat_idx, nm_val, conf) in ordered_items:
            conflict = False
            for _, (other_feat, _, _) in consistent_forms.items():
                st_pair = get_pair_stats(feat_idx, other_feat)
                if is_cross_sample_vetoed(st_pair):
                    conflict = True
                    break
                if (
                    st_pair is not None
                    and st_pair["n"] >= 6.0
                    and st_pair["anchor_iqr"] >= 1.5
                    and st_pair["r_log"] < 0.50
                    and st_pair["ratio_mad"] > 1.20
                ):
                    conflict = True
                    break
            if not conflict:
                consistent_forms[f_idx] = (feat_idx, nm_val, conf)
        by_form = consistent_forms
        if len(by_form) < 2:
            continue

        # Guard 4c: Two-tier adduct discipline:
        # Tier-2 exotic solvent clusters & neutral losses require a core ion ([M+H]+/[M-H]-)
        # in the clique; if only 2 members and one is Tier-2, require stronger cross-sample support
        # or direct MS2 confirmation.
        has_core_now = any(forms[f_idx].kind == "core" for f_idx in by_form)
        if not has_core_now:
            by_form = {f_idx: val for f_idx, val in by_form.items() if forms[f_idx].tier == 1}
            if len(by_form) < 2:
                continue
        else:
            core_feat = next(val[0] for f_idx, val in by_form.items() if forms[f_idx].kind == "core")
            pruned: dict[int, tuple[int, float, float]] = {}
            for f_idx, (feat_idx, nm_val, conf) in by_form.items():
                frm = forms[f_idx]
                if frm.tier == 1 or len(by_form) >= 3:
                    pruned[f_idx] = (feat_idx, nm_val, conf)
                else:
                    # 2-ion clique with a Tier-2 ion: require strong correlation or MS2 fragment match
                    st_c = get_pair_stats(core_feat, feat_idx)
                    ms2_ok = False
                    if frm.kind == "neutral_loss" and ms2_peaks_by_feat and core_feat in ms2_peaks_by_feat:
                        fmz_c, fint_c = ms2_peaks_by_feat[core_feat]
                        if fmz_c.size > 0:
                            i0 = int(np.searchsorted(fmz_c, float(mz[feat_idx]) - ms2_tol_da, side="left"))
                            i1 = int(np.searchsorted(fmz_c, float(mz[feat_idx]) + ms2_tol_da, side="right"))
                            if i1 > i0 and float(np.max(fint_c[i0:i1])) >= 0.03 * float(np.max(fint_c)):
                                ms2_ok = True
                    strong_ok = (
                        ms2_ok
                        or sf_rate(core_feat, feat_idx) >= 0.5
                        or (
                            st_c is not None
                            and (
                                (st_c["r_log"] >= 0.85 and st_c["ratio_mad"] <= 0.85)
                                or (st_c["anchor_iqr"] < 1.5 and st_c["ratio_mad"] <= 0.40 and st_c["r_log"] >= 0.60)
                            )
                        )
                    )
                    if strong_ok:
                        pruned[f_idx] = (feat_idx, nm_val, conf)
            by_form = pruned
            if len(by_form) < 2:
                continue

        # Re-check forbidden solo pair after pruning
        final_names = frozenset(forms[f_idx].name for f_idx in by_form)
        if len(by_form) == 2 and final_names in _FORBIDDEN_SOLO_PAIRS:
            continue
        if not any(forms[f_idx].kind in {"core", "adduct"} for f_idx in by_form):
            continue

        assign = {feat_idx: f_idx for f_idx, (feat_idx, _, _) in by_form.items()}
        # Guard 5: ensure pairwise RT envelope across clique members stays bounded
        rts_clique = [float(rt[fi]) for fi in assign]
        if max(rts_clique) - min(rts_clique) > 1.25 * rt_tol_seconds + 1e-9:
            continue
        ckey = tuple(sorted(assign.items()))
        if ckey in seen_clique_keys:
            continue
        seen_clique_keys.add(ckey)

        # Compute neutral-mass hypothesis voting score
        prior_sum = sum(forms[f_idx].prior_weight for f_idx in assign.values())
        has_core = any(forms[f_idx].kind == "core" for f_idx in assign.values())
        confs = [c for (_, _, c) in by_form.values() if c < 1.0]
        mean_conf = float(np.mean(confs)) if confs else 0.85
        tot_log_int = sum(math.log1p(max(0.0, float(med_h[i]))) for i in assign)
        score = (
            prior_sum
            + (1.5 if has_core else 0.0)
            + 2.0 * (len(assign) - 1)
            + 1.0 * mean_conf
            + 0.02 * tot_log_int
        )
        # Intensity-weighted consensus neutral mass
        w_sum = 0.0
        m_sum = 0.0
        for feat_idx, f_idx in assign.items():
            w = math.sqrt(max(1.0, float(med_h[feat_idx])))
            w_sum += w
            m_sum += w * forms[f_idx].neutral_mass(float(mz[feat_idx]))
        cons_m = m_sum / w_sum
        candidate_cliques.append((score, cons_m, assign, mean_conf))

    # Greedily accept highest-scoring disjoint cliques
    candidate_cliques.sort(key=lambda x: (-x[0], x[1]))
    assigned_feats: set[int] = set()
    next_gid = 1
    cliques_resolved = 0

    for _, cons_m, assign, mean_conf in candidate_cliques:
        if any(fi in assigned_feats for fi in assign):
            continue
        gid = next_gid
        next_gid += 1
        cliques_resolved += 1

        # Pick canonical base/parent feature in this clique:
        # prefer core ion ([M+H]+ / [M-H]-), else highest prior_weight + intensity
        base_feat = max(
            assign.keys(),
            key=lambda fi: (
                1 if forms[assign[fi]].kind == "core" else 0,
                1 if forms[assign[fi]].kind == "adduct" else 0,
                forms[assign[fi]].prior_weight,
                float(med_h[fi]),
            ),
        )
        for fi, f_idx in assign.items():
            frm = forms[f_idx]
            assigned_feats.add(fi)
            ion_group_id[fi] = gid
            adduct_out[fi] = frm.name
            adduct_evidence_out[fi] = "clique"
            charge_out[fi] = abs(frm.charge)
            neutral_mass_out[fi] = round(cons_m, 5)
            confidence_out[fi] = round(mean_conf, 4)
            if fi == base_feat:
                ion_relation_out[fi] = "base"
                parent_fid_out[fi] = None
            else:
                ion_relation_out[fi] = (
                    "neutral_loss"
                    if frm.kind == "neutral_loss"
                    else "dimer"
                    if frm.kind == "dimer"
                    else "adduct"
                )
                parent_fid_out[fi] = (
                    int(aligned_feature_ids[base_feat])
                    if aligned_feature_ids is not None
                    else (base_feat + 1)
                )

    def _fid_of(idx: int) -> int:
        return int(aligned_feature_ids[idx]) if aligned_feature_ids is not None else (idx + 1)

    # ------------------------------------------------------------------
    # Step 3: Attach validated isotopes and MS2-supported ISFs to parent groups
    # ------------------------------------------------------------------
    def _ensure_group(parent: int) -> int:
        nonlocal next_gid
        gid = ion_group_id[parent]
        if gid is None:
            gid = next_gid
            next_gid += 1
            ion_group_id[parent] = gid
            if ion_relation_out[parent] is None:
                ion_relation_out[parent] = "base"
            if charge_out[parent] is None:
                hint_c = sf_feature_hints[parent].get("charge")
                charge_out[parent] = abs(int(hint_c)) if hint_c else default_charge
        return gid

    # Resolve transitive isotope chains cleanly (M+2 -> M+1 -> M+0)
    def _root_parent(node: int) -> int:
        cur = node
        visited = {cur}
        while cur in valid_isotopes:
            p = valid_isotopes[cur][0]
            if p in visited:
                break
            visited.add(p)
            cur = p
        return cur

    for child, (parent, iso_state, conf) in sorted(valid_isotopes.items()):
        root = _root_parent(child)
        gid = _ensure_group(root)
        ion_group_id[child] = gid
        is_isotope_out[child] = True
        isotope_state_out[child] = iso_state
        ion_relation_out[child] = "isotope"
        parent_fid_out[child] = _fid_of(root)
        confidence_out[child] = round(conf, 4)
        if charge_out[child] is None:
            charge_out[child] = 2 if "z=2" in iso_state else (
                charge_out[root] or default_charge
            )
        if adduct_out[child] is None and adduct_out[root] is not None:
            adduct_out[child] = adduct_out[root]
            adduct_evidence_out[child] = adduct_evidence_out[root]

    # Resolve transitive ISF cascades (A -> B -> C) to root ancestor so all fragments share one ion_group_id
    def _root_isf_parent(node: int) -> int:
        cur = node
        visited = {cur}
        while cur in valid_isfs and cur not in assigned_feats and not is_isotope_out[cur]:
            p = valid_isfs[cur][0]
            if p in visited:
                break
            visited.add(p)
            cur = p
        return cur

    for child, (parent, conf) in sorted(valid_isfs.items(), key=lambda kv: (-float(mz_c[kv[0]]), kv[0])):
        if child in assigned_feats or is_isotope_out[child]:
            # Already resolved as a stronger exact-mass adduct/neutral-loss or isotope
            continue
        root_p = _root_isf_parent(parent)
        gid = _ensure_group(root_p)
        ion_group_id[child] = gid
        is_isf_out[child] = True
        ion_relation_out[child] = "in_source_fragment"
        parent_fid_out[child] = _fid_of(root_p)
        confidence_out[child] = round(conf, 4)
        if charge_out[child] is None:
            charge_out[child] = default_charge

    # Preserve non-conflicting single-file charge/core-adduct hints on ungrouped standalone features
    # (never propagate orphan/vetoed non-core adduct labels like [M+Na]+ or [M+Na-2H]- without a group)
    for i in range(n_feat):
        hint = sf_feature_hints[i]
        if charge_out[i] is None and hint.get("charge") is not None:
            charge_out[i] = abs(int(hint["charge"]))
        if adduct_out[i] is None and hint.get("adduct") is not None and ion_group_id[i] is None:
            hint_add = str(hint["adduct"])
            if hint_add == core_adduct_name and i not in vetoed_feats:
                adduct_out[i] = hint_add
                adduct_evidence_out[i] = "unconfirmed_default"

    diagnostics = {
        "ion_groups": next_gid - 1,
        "cliques_resolved": cliques_resolved,
        "adduct_features": int(
            sum(1 for r in ion_relation_out if r in {"adduct", "neutral_loss", "dimer"})
        ),
        "isotope_features": int(sum(1 for x in is_isotope_out if x)),
        "isf_features": int(sum(1 for x in is_isf_out if x)),
        "sf_links_vetoed": sf_vetoed,
    }
    return (
        {
            "ion_group_id": ion_group_id,
            "adduct": adduct_out,
            "adduct_evidence": adduct_evidence_out,
            "charge": charge_out,
            "neutral_mass": neutral_mass_out,
            "is_isotope": is_isotope_out,
            "isotope_state": isotope_state_out,
            "is_in_source_fragment": is_isf_out,
            "parent_aligned_feature_id": parent_fid_out,
            "ion_relation": ion_relation_out,
            "ion_group_confidence": confidence_out,
        },
        diagnostics,
    )


@dataclass
class GroupConfig:
    rt_tol_seconds: float = 3.0
    mz_tol_da: float | None = None
    mz_tol_ppm: float | None = None
    quant_field: str = "peak_height"  # peak_height | peak_area
    use_ms2_isf: bool = True
    ms2_tol_da: float = 0.02
    raw_root: Path | None = None
    raw_dir: Path | None = None

    def __post_init__(self):
        if self.rt_tol_seconds <= 0:
            raise ValueError("rt_tol_seconds must be positive")
        if self.quant_field not in {"peak_height", "peak_area"}:
            raise ValueError("quant_field must be 'peak_height' or 'peak_area'")


def _resolve_raw_path(
    source_file: str | None,
    raw_dir: Path | None,
    raw_root: Path | None = None,
) -> str | None:
    resolved = resolve_raw_file(source_file, raw_root=raw_root, raw_dir=raw_dir)
    return str(resolved) if resolved is not None else None


def _collect_sf_grouping_one_sample(
    task: tuple[int, str, str, dict[int, int]],
) -> tuple[
    dict[tuple[int, int], Counter],
    list[tuple[int, str]],
    list[tuple[int, int]],
    list[tuple[int, str]],
]:
    _, ft_str, pol, fmap = task
    sf_rel_local: dict[tuple[int, int], Counter] = defaultdict(Counter)
    add_l: list[tuple[int, str]] = []
    chg_l: list[tuple[int, int]] = []
    iso_l: list[tuple[int, str]] = []
    ft_path = Path(ft_str)
    if not ft_path.is_file():
        return sf_rel_local, add_l, chg_l, iso_l

    pol_low = pol.strip().lower()
    if ft_path.suffix.lower() == ".parquet":
        try:
            pf = pq.ParquetFile(ft_path)
            avail = set(pf.schema_arrow.names)
            want = [
                c
                for c in (
                    "feature_id",
                    "polarity",
                    "mz",
                    "peak_height",
                    "group_id",
                    "adduct",
                    "charge",
                    "isotope_state",
                    "is_in_source_fragment",
                    "ion_relations",
                )
                if c in avail
            ]
            if "feature_id" not in want:
                return sf_rel_local, add_l, chg_l, iso_l
            tbl = pf.read(columns=want)
        except Exception:
            return sf_rel_local, add_l, chg_l, iso_l

        n_r = tbl.num_rows
        if n_r == 0:
            return sf_rel_local, add_l, chg_l, iso_l

        # Fast polarity filter via null-safe Arrow dictionary encoding
        if "polarity" in want:
            pvals, pidx = arrow_dict_encode_safe(tbl["polarity"])
            match_codes = [c for c, pv in enumerate(pvals) if normalize_polarity_str(pv) == pol_low]
            has_null = bool(np.any(pidx == -1))
            if pol_low == "unknown" and has_null:
                match_codes.append(-1)
            if not match_codes:
                return sf_rel_local, add_l, chg_l, iso_l
            all_codes_cnt = len(pvals) + (1 if has_null else 0)
            if len(match_codes) < all_codes_cnt:
                tbl = tbl.filter(pa.array(np.isin(pidx, match_codes)))
                n_r = tbl.num_rows
                if n_r == 0:
                    return sf_rel_local, add_l, chg_l, iso_l

        fids_arr = tbl["feature_id"].to_numpy(zero_copy_only=False)
        # Fast vectorized feature_id -> aligned_row mapping (replaces 300k Python dict lookups)
        if fmap:
            sf_k = np.fromiter(fmap.keys(), dtype=np.int64, count=len(fmap))
            sf_v = np.fromiter(fmap.values(), dtype=np.int32, count=len(fmap))
            max_k = int(np.max(sf_k))
            if max_k >= 0 and max_k <= 2_000_000 and int(np.min(sf_k)) >= 0:
                lut = np.full(max_k + 1, -1, dtype=np.int32)
                lut[sf_k] = sf_v
                fids_i64 = fids_arr.astype(np.int64, copy=False)
                in_b = (fids_i64 >= 0) & (fids_i64 <= max_k)
                u_mapped = np.full(n_r, -1, dtype=np.int32)
                u_mapped[in_b] = lut[fids_i64[in_b]]
            else:
                u_mapped = np.fromiter(
                    (fmap.get(int(v), -1) if v == v else -1 for v in fids_arr),
                    dtype=np.int32,
                    count=n_r,
                )
        else:
            return sf_rel_local, add_l, chg_l, iso_l

        keep_rows = np.flatnonzero(u_mapped >= 0)
        if keep_rows.size == 0:
            return sf_rel_local, add_l, chg_l, iso_l
        u_kept = u_mapped[keep_rows]

        mzs_arr = (
            tbl["mz"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[keep_rows]
            if "mz" in want
            else np.zeros(keep_rows.size, dtype=np.float64)
        )
        hs_arr = (
            np.nan_to_num(
                tbl["peak_height"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[keep_rows],
                nan=0.0,
            )
            if "peak_height" in want
            else np.zeros(keep_rows.size, dtype=np.float64)
        )
        gids_arr = (
            tbl["group_id"].to_numpy(zero_copy_only=False)[keep_rows]
            if "group_id" in want and tbl["group_id"].null_count < n_r
            else None
        )
        chgs_arr = (
            tbl["charge"].to_numpy(zero_copy_only=False)[keep_rows]
            if "charge" in want and tbl["charge"].null_count < n_r
            else None
        )
        isfs_arr = (
            tbl["is_in_source_fragment"].to_numpy(zero_copy_only=False)[keep_rows]
            if "is_in_source_fragment" in want and tbl["is_in_source_fragment"].null_count < n_r
            else None
        )
        sub_keep = tbl.take(keep_rows) if keep_rows.size < n_r else tbl
        adds_list = (
            sub_keep["adduct"].to_pylist()
            if "adduct" in want and sub_keep["adduct"].null_count < keep_rows.size
            else None
        )
        isos_list = (
            sub_keep["isotope_state"].to_pylist()
            if "isotope_state" in want and sub_keep["isotope_state"].null_count < keep_rows.size
            else None
        )
        rels_list = (
            sub_keep["ion_relations"].to_pylist()
            if "ion_relations" in want and sub_keep["ion_relations"].null_count < keep_rows.size
            else None
        )

        # Vectorized charge votes
        if chgs_arr is not None:
            ch_f = chgs_arr.astype(np.float64, copy=False)
            ch_ok = np.flatnonzero(np.isfinite(ch_f) & (ch_f != 0.0))
            if ch_ok.size > 0:
                chg_l = list(zip(u_kept[ch_ok].tolist(), np.abs(ch_f[ch_ok]).astype(np.int32).tolist()))
        if adds_list is not None:
            u_list = u_kept.tolist()
            add_l = [(u_list[i], str(av)) for i, av in enumerate(adds_list) if av]
        if isos_list is not None:
            u_list_iso = u_kept.tolist()
            iso_l = [
                (u_list_iso[i], str(iv))
                for i, iv in enumerate(isos_list)
                if iv and str(iv) != "M+0"
            ]

        has_any_rel = False
        by_gid: dict[int, list[tuple[int, float, float, str | None, bool]]] = defaultdict(list)
        if gids_arr is not None:
            gf = gids_arr.astype(np.float64, copy=False)
            g_ok = np.flatnonzero(np.isfinite(gf) & (gf > 0.0))
            for idx_r in g_ok.tolist():
                raw_ist = str(isos_list[idx_r]) if (isos_list is not None and isos_list[idx_r]) else None
                ist = raw_ist if (raw_ist and raw_ist != "M+0") else None
                isf_v = bool(isfs_arr[idx_r]) if (isfs_arr is not None and isfs_arr[idx_r] is not None) else False
                by_gid[int(gf[idx_r])].append(
                    (int(u_kept[idx_r]), float(mzs_arr[idx_r]), float(hs_arr[idx_r]), ist, isf_v)
                )
        if rels_list is not None:
            for idx_r, rels in enumerate(rels_list):
                if not rels:
                    continue
                has_any_rel = True
                u = int(u_kept[idx_r])
                for rel in rels:
                    if not isinstance(rel, dict):
                        continue
                    pfid = rel.get("partner_feature_id")
                    if pfid is None:
                        continue
                    v = fmap.get(int(pfid))
                    if v is not None and u < v:
                        rtype = str(rel.get("relation") or "")
                        if rtype == "isotope":
                            st_tag = str(rel.get("isotope_state") or "M+1")
                            sf_rel_local[(u, v)][f"isotope:{st_tag}"] += 1
                        elif rtype in {"adduct", "neutral_loss"}:
                            sf_rel_local[(u, v)][rtype] += 1
                        elif rtype == "in_source_fragment" and rel.get("ms2_supported") is not False:
                            sf_rel_local[(u, v)][rtype] += 1
    else:
        try:
            rows_iter = list(iter_feature_rows(ft_path))
        except Exception:
            return sf_rel_local, add_l, chg_l, iso_l
        has_any_rel = False
        by_gid = defaultdict(list)
        for rec in rows_iter:
            rpol = normalize_polarity_str(rec.get("polarity"))
            if rpol != pol_low:
                continue
            lfid = rec.get("feature_id")
            if lfid is None:
                continue
            u = fmap.get(int(lfid))
            if u is None:
                continue
            if rec.get("adduct"):
                add_l.append((u, str(rec["adduct"])))
            if rec.get("charge") is not None and int(rec["charge"]) != 0:
                chg_l.append((u, abs(int(rec["charge"]))))
            raw_istate = rec.get("isotope_state")
            istate = str(raw_istate) if (raw_istate and str(raw_istate) != "M+0") else None
            if istate:
                iso_l.append((u, istate))
            gid = rec.get("group_id")
            if gid is not None and int(gid) > 0:
                h_rec = rec.get("peak_height")
                if h_rec is None or h_rec == "":
                    h_rec = rec.get("peak_area")
                by_gid[int(gid)].append(
                    (
                        u,
                        float(rec.get("mz") or 0.0),
                        float(h_rec or 0.0),
                        istate,
                        bool(rec.get("is_in_source_fragment")),
                    )
                )
            rels = rec.get("ion_relations")
            if rels:
                has_any_rel = True
                for rel in rels:
                    if not isinstance(rel, dict):
                        continue
                    pfid = rel.get("partner_feature_id")
                    if pfid is None:
                        continue
                    v = fmap.get(int(pfid))
                    if v is not None and u < v:
                        rtype = str(rel.get("relation") or "")
                        if rtype == "isotope":
                            st_tag = str(rel.get("isotope_state") or "M+1")
                            sf_rel_local[(u, v)][f"isotope:{st_tag}"] += 1
                        elif rtype in {"adduct", "neutral_loss"}:
                            sf_rel_local[(u, v)][rtype] += 1
                        elif rtype == "in_source_fragment" and rel.get("ms2_supported") is not False:
                            sf_rel_local[(u, v)][rtype] += 1

    if not has_any_rel and by_gid:
        for members in by_gid.values():
            if len(members) < 2:
                continue
            roots = [m for m in members if not m[3] and not m[4]]
            if not roots:
                continue
            for u, m_u, _, ist, is_isf in members:
                if ist:
                    cands = [(abs(m_u - m_p), p) for p, m_p, _, _, _ in roots if m_p < m_u]
                    if cands:
                        _, p = min(cands)
                        pair = (p, u) if p < u else (u, p)
                        sf_rel_local[pair][f"isotope:{ist}"] += 1
                elif is_isf:
                    cands = [(-h_p, p) for p, m_p, h_p, _, _ in roots if m_p > m_u]
                    if cands:
                        _, p = min(cands)
                        pair = (p, u) if p < u else (u, p)
                        sf_rel_local[pair]["in_source_fragment"] += 1
            if len(roots) >= 2:
                for i_r in range(len(roots)):
                    for j_r in range(i_r + 1, len(roots)):
                        u_r, v_r = roots[i_r][0], roots[j_r][0]
                        pair = (u_r, v_r) if u_r < v_r else (v_r, u_r)
                        sf_rel_local[pair]["adduct"] += 1

    return sf_rel_local, add_l, chg_l, iso_l


def _collect_sf_grouping_from_cohort(
    samples_tbl: Any,
    obs_tbl: Any,
    afids: np.ndarray,
    n_features: int,
) -> tuple[dict[tuple[int, int], Counter], list[dict[str, Any]]]:
    """Reconstruct single-file grouping hints & edges from per-file feature tables (parallel columnar)."""
    sf_relations: dict[tuple[int, int], Counter] = defaultdict(Counter)
    adduct_votes: dict[int, dict[str, int]] = {}
    charge_votes: dict[int, dict[int, int]] = {}
    iso_votes: dict[int, dict[str, int]] = {}

    # Group real-detection (sample_index -> {source_feature_id: aligned_row}) without Python full-row scan
    sf_col = obs_tbl["source_feature_id"]
    if sf_col.null_count < obs_tbl.num_rows:
        valid_sf = sf_col.is_valid().to_numpy(zero_copy_only=False)
        obs_afid = obs_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False)[valid_sf].astype(
            np.int64, copy=False
        )
        obs_sidx = obs_tbl["sample_index"].to_numpy(zero_copy_only=False)[valid_sf].astype(
            np.int32, copy=False
        )
        obs_sfid = sf_col.filter(pa.array(valid_sf)).to_numpy(zero_copy_only=False).astype(
            np.int64, copy=False
        )
        contiguous_1based = bool(
            n_features > 0 and afids[0] == 1 and afids[-1] == n_features and np.all(np.diff(afids) == 1)
        )
        if contiguous_1based:
            obs_rows = obs_afid - 1
        else:
            afid_to_row = {int(fid): r for r, fid in enumerate(afids)}
            obs_rows = np.fromiter(
                (afid_to_row.get(int(f), -1) for f in obs_afid), dtype=np.int64, count=obs_afid.size
            )
        in_rng = (obs_rows >= 0) & (obs_rows < n_features)
        obs_rows = obs_rows[in_rng]
        obs_sidx = obs_sidx[in_rng]
        obs_sfid = obs_sfid[in_rng]
        # Sort by sample_index to slice per-sample dicts cleanly
        ord_s = np.argsort(obs_sidx, kind="mergesort")
        s_sorted = obs_sidx[ord_s]
        sf_sorted = obs_sfid[ord_s]
        r_sorted = obs_rows[ord_s]
        uniq_s, starts = np.unique(s_sorted, return_index=True)
        ends = np.append(starts[1:], s_sorted.size)
        by_sample: dict[int, dict[int, int]] = {}
        for su, st_i, en_i in zip(uniq_s.tolist(), starts.tolist(), ends.tolist()):
            by_sample[int(su)] = dict(
                zip(sf_sorted[st_i:en_i].tolist(), r_sorted[st_i:en_i].tolist())
            )
    else:
        by_sample = {}

    sidxs = samples_tbl["sample_index"].to_pylist()
    ftables = samples_tbl["feature_table"].to_pylist()
    pols = samples_tbl["polarity"].to_pylist()

    sample_tasks: list[tuple[int, str, str, dict[int, int]]] = []
    for sidx, ft_str, pol in zip(sidxs, ftables, pols):
        fmap = by_sample.get(int(sidx))
        if fmap and ft_str:
            sample_tasks.append((int(sidx), str(ft_str), str(pol), fmap))

    n_workers = min(study_threads(), len(sample_tasks)) if len(sample_tasks) >= 4 else 1
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            sample_results = list(pool.map(_collect_sf_grouping_one_sample, sample_tasks))
    else:
        sample_results = [_collect_sf_grouping_one_sample(t) for t in sample_tasks]

    for rel_loc, add_l, chg_l, iso_l in sample_results:
        for pair, cnts in rel_loc.items():
            sf_relations[pair].update(cnts)
        for u, av in add_l:
            d = adduct_votes.get(u)
            if d is None:
                adduct_votes[u] = {av: 1}
            else:
                d[av] = d.get(av, 0) + 1
        for u, cv in chg_l:
            d = charge_votes.get(u)
            if d is None:
                charge_votes[u] = {cv: 1}
            else:
                d[cv] = d.get(cv, 0) + 1
        for u, iv in iso_l:
            d = iso_votes.get(u)
            if d is None:
                iso_votes[u] = {iv: 1}
            else:
                d[iv] = d.get(iv, 0) + 1

    def _top(d: dict[Any, int] | None) -> Any:
        if not d:
            return None
        if len(d) == 1:
            return next(iter(d))
        return max(d.items(), key=lambda kv: kv[1])[0]

    sf_hints = [
        {
            "adduct": _top(adduct_votes.get(i)),
            "charge": _top(charge_votes.get(i)),
            "isotope_state": _top(iso_votes.get(i)),
        }
        for i in range(n_features)
    ]
    return sf_relations, sf_hints


def group_cohort(
    cohort_dir: Path | str,
    *,
    config: GroupConfig | None = None,
) -> dict[str, Any]:
    """Run post-gapfill cross-sample ion networking + blank fold-change on one cohort."""
    t0 = time.perf_counter()
    cfg = config or GroupConfig()
    cdir = Path(cohort_dir).resolve()

    samples_tbl = pq.read_table(cdir / "samples.parquet")
    features_tbl = pq.read_table(cdir / "aligned_features.parquet")
    obs_tbl = pq.read_table(cdir / "aligned_observations.parquet")
    meta = read_json(cdir / "workflow_metadata.json")

    n_samples = samples_tbl.num_rows
    n_features = features_tbl.num_rows
    if n_samples == 0 or n_features == 0:
        return {"cohort_dir": str(cdir), "n_samples": n_samples, "n_features": n_features, "ion_groups": 0}

    al_meta = meta.get("alignment") or {}
    mz_da = float(cfg.mz_tol_da if cfg.mz_tol_da is not None else al_meta.get("mz_tol_da", 0.005))
    mz_ppm = float(cfg.mz_tol_ppm if cfg.mz_tol_ppm is not None else al_meta.get("mz_tol_ppm", 10.0))

    afids = features_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    cons_mz = features_tbl["mz"].to_numpy(zero_copy_only=False).astype(np.float64)
    cons_rt = features_tbl["rt_seconds"].to_numpy(zero_copy_only=False).astype(np.float64)
    pol = str(features_tbl["polarity"][0].as_py() or "unknown")

    mat, _ = observations_to_dense_matrix(
        obs_tbl,
        n_features,
        n_samples,
        value_col=cfg.quant_field,
        feature_ids=afids,
    )
    # Exclude unquantified ms2_seeded entries from quantitative blank/ion-network correlations
    if "ms1_quant_status" in obs_tbl.column_names and obs_tbl.num_rows > 0:
        qcol = obs_tbl["ms1_quant_status"]
        if qcol.null_count < obs_tbl.num_rows:
            obs_afids = obs_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            obs_sidxs = obs_tbl["sample_index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            is_contig = (afids.size == n_features) and bool(np.array_equal(afids, np.arange(1, n_features + 1, dtype=np.int64)))
            if is_contig:
                obs_rows = obs_afids - 1
            else:
                afid_to_r = {int(f): r for r, f in enumerate(afids)}
                obs_rows = np.fromiter((afid_to_r.get(int(f), -1) for f in obs_afids), dtype=np.int64, count=obs_afids.size)
            obs_ok = (obs_rows >= 0) & (obs_rows < n_features) & (obs_sidxs >= 0) & (obs_sidxs < n_samples)
            q_bad = np.array([v in UNQUANTIFIED_MS1_STATUSES for v in qcol.to_pylist()], dtype=np.bool_)
            zmask = obs_ok & q_bad
            if np.any(zmask):
                mat[obs_rows[zmask], obs_sidxs[zmask]] = 0.0

    sample_types = samples_tbl["sample_type"].to_pylist()
    is_blank = [st == "blank" for st in sample_types]
    blank_fc = compute_blank_fold_changes(mat, is_blank)

    sf_relations, sf_hints = _collect_sf_grouping_from_cohort(
        samples_tbl, obs_tbl, afids, n_features
    )

    # On-demand prefetch of parent best_ms2 spectra ONLY for features that have a co-eluting lower-m/z neighbor
    ms2_peaks_by_feat: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if cfg.use_ms2_isf and n_features >= 2:
        sid_to_raw: dict[str, str] = {}
        for sid, src in zip(
            samples_tbl["sample_id"].to_pylist(), samples_tbl["source_file"].to_pylist()
        ):
            rp = _resolve_raw_path(src, cfg.raw_dir, cfg.raw_root)
            if rp is not None:
                sid_to_raw[str(sid)] = rp
        if sid_to_raw:
            best_sids = features_tbl["best_ms2_sample_id"].to_pylist()
            best_sidxs = features_tbl["best_ms2_spectrum_index"].to_pylist()
            # O(F log F) exact check: feature i needs MS2 iff min(mz in [rt_i - rt_tol, rt_i + rt_tol]) <= mz_i - 1.6
            ms2_feats = np.fromiter(
                (i for i, v in enumerate(best_sidxs) if v is not None), dtype=np.int64
            )
            need_ms2: list[int] = []
            if ms2_feats.size > 0:
                ord_rt = np.argsort(cons_rt, kind="mergesort")
                srt = cons_rt[ord_rt]
                smz = cons_mz[ord_rt]
                q_rt = cons_rt[ms2_feats]
                lo_w = np.searchsorted(srt, q_rt - cfg.rt_tol_seconds, side="left")
                hi_w = np.searchsorted(srt, q_rt + cfg.rt_tol_seconds, side="right")
                for idx_q, f_idx in enumerate(ms2_feats.tolist()):
                    l0 = int(lo_w[idx_q])
                    r0 = int(hi_w[idx_q])
                    if r0 > l0 and float(np.min(smz[l0:r0])) <= float(cons_mz[f_idx]) - 1.6:
                        need_ms2.append(f_idx)
            if need_ms2:
                reqs: dict[str, set[int]] = defaultdict(set)
                f_reqs: list[tuple[int, str, int]] = []
                for f_idx in need_ms2:
                    rp = sid_to_raw.get(str(best_sids[f_idx]))
                    if rp is not None:
                        sidx = int(best_sidxs[f_idx])
                        reqs[rp].add(sidx)
                        f_reqs.append((f_idx, rp, sidx))
                if reqs:
                    cache = MS2SpectrumCache(max_entries=max(4096, len(f_reqs) + 64))
                    cache.prefetch(reqs)
                    for f_idx, rp, sidx in f_reqs:
                        spec = cache.get(rp, sidx)
                        if spec is not None and spec.mz.size > 0:
                            cmz, cint = clean_ms2_spectrum(
                                spec.mz,
                                spec.intensity,
                                precursor_mz=float(cons_mz[f_idx]),
                                merge_tol_da=cfg.ms2_tol_da,
                            )
                            if cmz.size > 0:
                                ms2_peaks_by_feat[f_idx] = (cmz, cint)

    ion_cols, ion_diag = refine_cohort_ion_network(
        polarity=pol,
        mz=cons_mz,
        rt=cons_rt,
        height_matrix=mat,
        sf_relations=sf_relations,
        sf_feature_hints=sf_hints,
        mz_tol_da=mz_da,
        mz_tol_ppm=mz_ppm,
        rt_tol_seconds=cfg.rt_tol_seconds,
        ms2_peaks_by_feat=ms2_peaks_by_feat or None,
        ms2_tol_da=cfg.ms2_tol_da,
        aligned_feature_ids=afids,
    )

    update_parquet_columns(
        cdir / "aligned_features.parquet",
        {**ion_cols, "blank_fold_change": blank_fc},
        aligned_features_schema(),
        table=features_tbl,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "cohort_dir": str(cdir),
        "n_features": n_features,
        "quant_field": cfg.quant_field,
        "ms2_isf_parents_checked": len(ms2_peaks_by_feat),
        "blank_contaminant_fc_lt_3": int(
            sum(1 for x in blank_fc if x is not None and x < 3.0)
        ),
        **ion_diag,
        "elapsed_seconds": round(elapsed, 4),
    }
    meta["ion_network"] = summary
    write_json_atomic(cdir / "workflow_metadata.json", meta)
    return summary


def group_study(
    study_dir: Path | str,
    *,
    cohort_id: str | None = None,
    config: GroupConfig | None = None,
) -> dict[str, Any]:
    """Run post-gapfill cross-sample ion networking across one or all cohorts."""
    dirs = discover_cohort_dirs(Path(study_dir), cohort_id=cohort_id)
    results = [group_cohort(d, config=config) for d in dirs]
    return {
        "study_dir": str(Path(study_dir).resolve()),
        "cohorts_processed": len(results),
        "results": results,
    }
