"""Pure NumPy/SciPy statistical analysis and SVD PCA (zero scikit-learn dependency).

- SVD PCA runs cleanly without any group labels (label-free public data ready).
- Univariate differential testing runs ONLY when verified group metadata is
  supplied in ``sample_table`` (>= 2 non-blank/non-QC groups with >= 2 samples):
  - 2 groups: log2 Welch's t-test + Mann-Whitney U + BH-FDR q-values + log2_fc.
  - >= 3 groups: log2 one-way ANOVA + Kruskal-Wallis + BH-FDR q-values.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import special as sp_special
from scipy.stats import kruskal, mannwhitneyu, norm as sp_norm, t as sp_t

from .native_pipeline import _get_native, native_available
from .normalization import _apply_sample_table_updates
from .study_io import (
    aligned_features_schema,
    discover_cohort_dirs,
    observations_to_dense_matrix,
    read_json,
    samples_schema,
    study_threads,
    update_parquet_columns,
    write_json_atomic,
)


@dataclass
class StatsConfig:
    intensity_field: str = "auto"  # auto (norm_intensity if present else peak_height) | norm_intensity | peak_height | peak_area
    impute_fraction: float = 0.20  # Replace zeros inside stats/PCA with 0.2 * min_positive per feature
    pca_scaling: str = "auto"  # auto (z-score) | pareto | center
    n_pca_components: int = 5
    control_group: str | None = None
    min_blank_fold_change: float = 0.0
    max_qc_rsd: float | None = None
    exclude_redundant_ions: bool = False
    min_metadata_confidence: float = 0.8

    def __post_init__(self):
        if self.intensity_field not in {"auto", "norm_intensity", "peak_height", "peak_area"}:
            raise ValueError("Invalid intensity_field")
        if not (0.0 < self.impute_fraction <= 1.0):
            raise ValueError("impute_fraction must be in (0, 1]")
        if self.pca_scaling not in {"auto", "pareto", "center"}:
            raise ValueError("pca_scaling must be 'auto', 'pareto', or 'center'")
        if not (1 <= self.n_pca_components <= 5):
            raise ValueError("n_pca_components must be in 1..5")
        if self.min_blank_fold_change < 0:
            raise ValueError("min_blank_fold_change must be nonnegative")
        if self.max_qc_rsd is not None and self.max_qc_rsd <= 0:
            raise ValueError("max_qc_rsd must be positive")


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR q-values, preserving NaN entries cleanly."""
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(p))
    m = finite.size
    if m == 0:
        return q
    pf = np.clip(p[finite], 0.0, 1.0)
    order = np.argsort(pf, kind="mergesort")
    sp = pf[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = sp * (float(m) / ranks)
    # Enforce monotonicity from right to left
    adj = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    inv_order = np.empty(m, dtype=np.int64)
    inv_order[order] = np.arange(m, dtype=np.int64)
    q[finite] = adj[inv_order]
    return q


def _impute_and_log2(matrix: np.ndarray, *, impute_fraction: float = 0.20) -> np.ndarray:
    """Impute non-positive entries for log2 statistics without mutating input matrix (vectorized)."""
    x = np.array(matrix, dtype=np.float64, copy=True)
    if x.size == 0:
        return x
    pos_mask = x > 0.0
    if np.all(pos_mask):
        return np.log2(np.maximum(x, 1e-300))
    if not np.any(pos_mask):
        return np.full_like(x, math.log2(max(1.0, 1e-300)))
    pos_only = np.where(pos_mask, x, np.inf)
    row_min = np.min(pos_only, axis=1)
    global_min = float(np.min(row_min))
    global_floor = global_min * impute_fraction
    fills = np.where(np.isfinite(row_min), row_min * impute_fraction, global_floor)
    x = np.where(pos_mask, x, fills[:, np.newaxis])
    return np.log2(np.maximum(x, 1e-300))


def compute_svd_pca(
    matrix: np.ndarray,
    *,
    include_mask: np.ndarray | None = None,
    impute_fraction: float = 0.20,
    scaling: str = "auto",
    n_components: int = 5,
) -> tuple[np.ndarray, list[float], dict[str, Any]]:
    """Compute sample PCA scores via ``np.linalg.svd`` (zero scikit-learn).

    Returns ``(scores_full [n_samples x 5], explained_variance_ratio, diagnostics)``
    with NaN for excluded samples (e.g. verified blanks) or unused components.
    """
    n_feat, n_samples = matrix.shape
    scores_full = np.full((n_samples, 5), np.nan, dtype=np.float64)
    mask = (
        np.asarray(include_mask, dtype=np.bool_)
        if include_mask is not None
        else np.ones(n_samples, dtype=np.bool_)
    )
    cols = np.flatnonzero(mask)
    if cols.size < 3 or n_feat < 2:
        return scores_full, [], {"ran": False, "reason": "need_at_least_3_samples_and_2_features"}

    sub = matrix[:, cols]
    # Keep features with at least 1 positive value
    has_pos = np.any(sub > 0.0, axis=1)
    if int(np.count_nonzero(has_pos)) < 2:
        return scores_full, [], {"ran": False, "reason": "fewer_than_2_positive_features"}

    x_log = _impute_and_log2(sub[has_pos], impute_fraction=impute_fraction)
    # Transpose to (samples x features)
    X = x_log.T
    mean = np.mean(X, axis=0)
    Xc = X - mean
    std = np.std(Xc, axis=0, ddof=1)
    keep_var = np.isfinite(std) & (std > 1e-12)
    n_var = int(np.count_nonzero(keep_var))
    if n_var < 2:
        return scores_full, [], {"ran": False, "reason": "zero_variance_features"}

    Xc = Xc[:, keep_var]
    std_k = std[keep_var]
    if scaling == "auto":
        Xs = Xc / std_k
    elif scaling == "pareto":
        Xs = Xc / np.sqrt(std_k)
    else:
        Xs = Xc

    U, S, _ = np.linalg.svd(Xs, full_matrices=False)
    total_var = float(np.sum(S**2))
    k = min(n_components, 5, S.size)
    evr = [(float(S[c] ** 2) / total_var) if total_var > 0.0 else 0.0 for c in range(k)]
    scores = U[:, :k] * S[:k]
    scores_full[cols, :k] = scores
    return (
        scores_full,
        [round(v, 6) for v in evr],
        {
            "ran": True,
            "n_samples_included": int(cols.size),
            "n_features_used": n_var,
            "scaling": scaling,
            "n_components": k,
            "explained_variance_ratio": [round(v, 6) for v in evr],
        },
    )


def compute_group_statistics(
    matrix: np.ndarray,
    *,
    groups: list[str | None],
    sample_types: list[str | None],
    impute_fraction: float = 0.20,
    control_group: str | None = None,
    feature_mask: np.ndarray | None = None,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Run Welch t-test + Mann-Whitney U (2 groups) or ANOVA + Kruskal-Wallis (>=3 groups)."""
    n_feat, n_samples = matrix.shape
    feat_keep = (
        np.asarray(feature_mask, dtype=np.bool_)
        if feature_mask is not None
        else np.ones(n_feat, dtype=np.bool_)
    )
    empty_cols = {
        "stats_test": [None] * n_feat,
        "stats_p_value": [None] * n_feat,
        "stats_q_value": [None] * n_feat,
        "stats_nonparam_test": [None] * n_feat,
        "stats_nonparam_p_value": [None] * n_feat,
        "stats_nonparam_q_value": [None] * n_feat,
        "stats_log2_fc": [None] * n_feat,
    }

    # Eligible biological samples: non-null group, not verified qc/blank
    group_cols: dict[str, list[int]] = {}
    for j in range(n_samples):
        st = sample_types[j]
        g = groups[j]
        if st in {"qc", "blank", "standard"} or g is None or not str(g).strip():
            continue
        group_cols.setdefault(str(g).strip(), []).append(j)

    valid_groups = sorted(g for g, cols in group_cols.items() if len(cols) >= 2)
    if len(valid_groups) < 2:
        return empty_cols, {
            "ran": False,
            "reason": "fewer_than_2_verified_groups_with_n>=2",
            "groups_found": {g: len(c) for g, c in sorted(group_cols.items())},
        }

    # Build log2-imputed matrix restricted to eligible group samples
    all_elig = sorted(j for g in valid_groups for j in group_cols[g])
    sub_raw = matrix[:, all_elig]
    col_remap = {orig_j: local_j for local_j, orig_j in enumerate(all_elig)}
    grp_local = {g: np.array([col_remap[j] for j in group_cols[g]], dtype=np.int64) for g in valid_groups}
    sub_log = _impute_and_log2(sub_raw, impute_fraction=impute_fraction)

    p_param = np.full(n_feat, np.nan, dtype=np.float64)
    p_nonparam = np.full(n_feat, np.nan, dtype=np.float64)
    log2_fc_arr = np.full(n_feat, np.nan, dtype=np.float64)

    if len(valid_groups) == 2:
        if control_group is not None:
            if control_group not in valid_groups:
                raise ValueError(
                    f"control_group {control_group!r} not found among verified groups {valid_groups}"
                )
            g_a = control_group
            g_b = valid_groups[1] if valid_groups[0] == control_group else valid_groups[0]
        else:
            g_a, g_b = valid_groups[0], valid_groups[1]
        ia, ib = grp_local[g_a], grp_local[g_b]
        param_name = "welch_t"
        nonparam_name = "mann_whitney_u"

        ra_m = sub_raw[:, ia]
        rb_m = sub_raw[:, ib]
        active = feat_keep & (np.any(ra_m > 0.0, axis=1) | np.any(rb_m > 0.0, axis=1))
        if np.any(active):
            la_m = sub_log[:, ia]
            lb_m = sub_log[:, ib]
            na_g = float(ia.size)
            nb_g = float(ib.size)
            ma = np.mean(la_m, axis=1)
            mb = np.mean(lb_m, axis=1)
            fc_v = mb - ma
            log2_fc_arr[active] = np.round(fc_v[active], 6)

            # Vectorized exact Welch's t-test
            va = np.var(la_m, axis=1, ddof=1)
            vb = np.var(lb_m, axis=1, ddof=1)
            const_a = np.all(la_m == la_m[:, :1], axis=1)
            const_b = np.all(lb_m == lb_m[:, :1], axis=1)
            same_const = active & const_a & const_b & (la_m[:, 0] == lb_m[:, 0])
            p_param[same_const] = 1.0
            p_nonparam[same_const] = 1.0

            do_t = active & (~(const_a & const_b))
            if np.any(do_t):
                sa2 = va[do_t] / na_g
                sb2 = vb[do_t] / nb_g
                se2 = sa2 + sb2
                good_se = se2 > 0.0
                if np.any(good_se):
                    idx_t = np.flatnonzero(do_t)[good_se]
                    sa2g, sb2g, se2g = sa2[good_se], sb2[good_se], se2[good_se]
                    t_stat = (mb[idx_t] - ma[idx_t]) / np.sqrt(se2g)
                    denom_df = (sa2g * sa2g) / (na_g - 1.0) + (sb2g * sb2g) / (nb_g - 1.0)
                    df = np.where(denom_df > 0.0, (se2g * se2g) / np.where(denom_df > 0.0, denom_df, 1.0), np.nan)
                    pv_t = 2.0 * sp_t.sf(np.abs(t_stat), df)
                    p_param[idx_t] = np.where(np.isfinite(pv_t), pv_t, np.nan)

            # Parallel C++17 Mann-Whitney U (asymptotic exact for ties; exact fallback for tiny tie-free)
            do_u = active & (~same_const)
            if np.any(do_u):
                ext = _get_native() if native_available() else None
                if ext is not None and callable(getattr(ext, "mann_whitney_u_batch", None)):
                    _, z_arr, exact_ok = ext.mann_whitney_u_batch(
                        np.ascontiguousarray(ra_m, dtype=np.float64),
                        np.ascontiguousarray(rb_m, dtype=np.float64),
                        np.ascontiguousarray(do_u, dtype=np.uint8),
                        int(study_threads()),
                    )
                    asym = do_u & (exact_ok == 0)
                    if np.any(asym):
                        pv_a = 2.0 * sp_norm.sf(np.abs(z_arr[asym]))
                        p_nonparam[asym] = np.where(np.isfinite(pv_a), np.minimum(1.0, pv_a), 1.0)
                    # Match SciPy mannwhitneyu(method="auto"): exact when min(n1, n2) <= 8 and no ties
                    ex_mask = do_u & (exact_ok != 0)
                    if np.any(ex_mask):
                        if min(ia.size, ib.size) <= 8:
                            for i in np.flatnonzero(ex_mask):
                                try:
                                    pv_np = float(mannwhitneyu(rb_m[i], ra_m[i], alternative="two-sided").pvalue)
                                    p_nonparam[i] = pv_np if math.isfinite(pv_np) else 1.0
                                except Exception:
                                    p_nonparam[i] = 1.0
                        else:
                            pv_e = 2.0 * sp_norm.sf(np.abs(z_arr[ex_mask]))
                            p_nonparam[ex_mask] = np.where(np.isfinite(pv_e), np.minimum(1.0, pv_e), 1.0)
                else:
                    for i in np.flatnonzero(do_u):
                        try:
                            pv_np = float(mannwhitneyu(rb_m[i], ra_m[i], alternative="two-sided").pvalue)
                            p_nonparam[i] = pv_np if math.isfinite(pv_np) else 1.0
                        except Exception:
                            p_nonparam[i] = 1.0
        contrast = {"group_a": g_a, "group_b": g_b, "log2_fc_definition": f"mean_log2({g_b}) - mean_log2({g_a})"}
    else:
        param_name = "anova"
        nonparam_name = "kruskal_wallis"
        idx_list = [grp_local[g] for g in valid_groups]
        k_grp = len(idx_list)
        all_idx = np.concatenate(idx_list)
        g_ids = np.concatenate([np.full(idx.size, gi, dtype=np.int32) for gi, idx in enumerate(idx_list)])
        r_mat = sub_raw[:, all_idx]
        l_mat = sub_log[:, all_idx]

        active = feat_keep & np.any(r_mat > 0.0, axis=1)
        if np.any(active):
            all_same = active & np.all(l_mat == l_mat[:, :1], axis=1)
            p_param[all_same] = 1.0
            p_nonparam[all_same] = 1.0

            # Vectorized exact one-way ANOVA F-test
            n_tot = float(all_idx.size)
            grand_mean = np.mean(l_mat, axis=1)
            ssb = np.zeros(n_feat, dtype=np.float64)
            ssw = np.zeros(n_feat, dtype=np.float64)
            all_const_within = np.ones(n_feat, dtype=np.bool_)
            for idx in idx_list:
                lg = sub_log[:, idx]
                all_const_within &= np.all(lg == lg[:, :1], axis=1)
                mg = np.mean(lg, axis=1)
                ssb += float(idx.size) * (mg - grand_mean) ** 2
                ssw += np.sum((lg - mg[:, np.newaxis]) ** 2, axis=1)

            do_f = active & (~all_same) & (~all_const_within)
            if np.any(do_f):
                df_b = float(k_grp - 1)
                df_w = n_tot - float(k_grp)
                if df_w > 0.0:
                    msb = ssb[do_f] / df_b
                    msw = ssw[do_f] / df_w
                    good = msw > 0.0
                    idx_f = np.flatnonzero(do_f)[good]
                    if idx_f.size > 0:
                        f_stat = msb[good] / msw[good]
                        pv_f = sp_special.fdtrc(df_b, df_w, f_stat)
                        p_param[idx_f] = np.where(np.isfinite(pv_f), pv_f, np.nan)

            # Parallel C++17 Kruskal-Wallis H-test (100% exact match to scipy.stats.kruskal!)
            do_kw = active & (~all_same)
            if np.any(do_kw):
                ext = _get_native() if native_available() else None
                if ext is not None and callable(getattr(ext, "kruskal_wallis_batch", None)):
                    h_arr = ext.kruskal_wallis_batch(
                        np.ascontiguousarray(r_mat, dtype=np.float64),
                        g_ids,
                        np.ascontiguousarray(do_kw, dtype=np.uint8),
                        int(k_grp),
                        int(study_threads()),
                    )
                    fin_h = do_kw & np.isfinite(h_arr)
                    if np.any(fin_h):
                        pv_kw = sp_special.chdtrc(float(k_grp - 1), h_arr[fin_h])
                        p_nonparam[fin_h] = np.where(np.isfinite(pv_kw), pv_kw, 1.0)
                else:
                    for i in np.flatnonzero(do_kw):
                        r_groups = [sub_raw[i, idx] for idx in idx_list]
                        try:
                            pv_np = float(kruskal(*r_groups).pvalue)
                            p_nonparam[i] = pv_np if math.isfinite(pv_np) else 1.0
                        except Exception:
                            p_nonparam[i] = 1.0
        contrast = {"groups": valid_groups}

    q_param = benjamini_hochberg(p_param)
    q_nonparam = benjamini_hochberg(p_nonparam)

    n_sig_param = int(np.count_nonzero(np.isfinite(q_param) & (q_param < 0.05)))
    n_sig_nonparam = int(np.count_nonzero(np.isfinite(q_nonparam) & (q_nonparam < 0.05)))

    return (
        {
            "stats_test": [
                param_name if math.isfinite(float(p_param[i])) else None for i in range(n_feat)
            ],
            "stats_p_value": pa.array(p_param, mask=~np.isfinite(p_param), type=pa.float64()).to_pylist(),
            "stats_q_value": pa.array(q_param, mask=~np.isfinite(q_param), type=pa.float64()).to_pylist(),
            "stats_nonparam_test": [
                nonparam_name if math.isfinite(float(p_nonparam[i])) else None
                for i in range(n_feat)
            ],
            "stats_nonparam_p_value": pa.array(p_nonparam, mask=~np.isfinite(p_nonparam), type=pa.float64()).to_pylist(),
            "stats_nonparam_q_value": pa.array(q_nonparam, mask=~np.isfinite(q_nonparam), type=pa.float64()).to_pylist(),
            "stats_log2_fc": pa.array(log2_fc_arr, mask=~np.isfinite(log2_fc_arr), type=pa.float64()).to_pylist(),
        },
        {
            "ran": True,
            "parametric_test": param_name,
            "nonparametric_test": nonparam_name,
            "group_counts": {g: len(group_cols[g]) for g in valid_groups},
            "contrast": contrast,
            "significant_q_lt_0_05_parametric": n_sig_param,
            "significant_q_lt_0_05_nonparametric": n_sig_nonparam,
        },
    )


def stats_cohort(
    cohort_dir: Path | str,
    *,
    config: StatsConfig | None = None,
    sample_table: Path | str | None = None,
) -> dict[str, Any]:
    """Run SVD PCA and (when verified groups exist) differential group statistics on one cohort."""
    t0 = time.perf_counter()
    cfg = config or StatsConfig()
    cdir = Path(cohort_dir).resolve()

    samples_tbl, _ = _apply_sample_table_updates(cdir, sample_table, cfg.min_metadata_confidence)
    features_tbl = pq.read_table(cdir / "aligned_features.parquet")
    obs_tbl = pq.read_table(cdir / "aligned_observations.parquet")
    meta = read_json(cdir / "workflow_metadata.json")

    n_samples = samples_tbl.num_rows
    n_features = features_tbl.num_rows
    if n_samples == 0 or n_features == 0:
        return {"cohort_dir": str(cdir), "n_samples": n_samples, "n_features": n_features}

    # Resolve intensity column (prefer norm_intensity if populated when mode=="auto")
    if cfg.intensity_field == "auto":
        norm_col = obs_tbl["norm_intensity"] if "norm_intensity" in obs_tbl.column_names else None
        if norm_col is not None and norm_col.null_count < obs_tbl.num_rows:
            val_col = "norm_intensity"
        else:
            val_col = "peak_height"
    else:
        val_col = cfg.intensity_field

    afids = features_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False)
    afid_to_row = {int(fid): r for r, fid in enumerate(afids)}
    mat, _ = observations_to_dense_matrix(
        obs_tbl,
        n_features,
        n_samples,
        value_col=val_col,
        feature_id_to_row=afid_to_row,
    )

    sample_types = samples_tbl["sample_type"].to_pylist()
    groups = samples_tbl["group"].to_pylist()

    # Feature-level quality mask (exclude non-quantifiable qualitative-only rows,
    # blank contaminants, high QC-RSD, and optional redundant isotopes/ISFs)
    feat_keep = np.ones(n_features, dtype=np.bool_)
    if "quant_reliable" in features_tbl.column_names:
        for i, qr in enumerate(features_tbl["quant_reliable"].to_pylist()):
            if qr is False:
                feat_keep[i] = False
    if cfg.min_blank_fold_change > 0.0 and "blank_fold_change" in features_tbl.column_names:
        for i, bfc in enumerate(features_tbl["blank_fold_change"].to_pylist()):
            if bfc is not None and float(bfc) < cfg.min_blank_fold_change:
                feat_keep[i] = False
    if cfg.max_qc_rsd is not None and "qc_rsd_after" in features_tbl.column_names:
        for i, rsd in enumerate(features_tbl["qc_rsd_after"].to_pylist()):
            if rsd is not None and float(rsd) > cfg.max_qc_rsd:
                feat_keep[i] = False
    if cfg.exclude_redundant_ions:
        isos = (
            features_tbl["is_isotope"].to_pylist()
            if "is_isotope" in features_tbl.column_names
            else [False] * n_features
        )
        isfs = (
            features_tbl["is_in_source_fragment"].to_pylist()
            if "is_in_source_fragment" in features_tbl.column_names
            else [False] * n_features
        )
        for i in range(n_features):
            if isos[i] or isfs[i]:
                feat_keep[i] = False

    # PCA includes samples + QCs, excluding verified blanks and neat standards
    pca_include = np.array(
        [(st not in {"blank", "standard"}) for st in sample_types], dtype=np.bool_
    )
    pca_mat = mat[feat_keep] if not np.all(feat_keep) else mat
    pca_scores, _, pca_diag = compute_svd_pca(
        pca_mat,
        include_mask=pca_include,
        impute_fraction=cfg.impute_fraction,
        scaling=cfg.pca_scaling,
        n_components=cfg.n_pca_components,
    )
    pca_updates = {}
    for c in range(5):
        col_vals = [
            None if not math.isfinite(float(pca_scores[j, c])) else round(float(pca_scores[j, c]), 6)
            for j in range(n_samples)
        ]
        pca_updates[f"pca_pc{c + 1}"] = col_vals
    update_parquet_columns(cdir / "samples.parquet", pca_updates, samples_schema(), table=samples_tbl)

    grp_cols, grp_diag = compute_group_statistics(
        mat,
        groups=groups,
        sample_types=sample_types,
        impute_fraction=cfg.impute_fraction,
        control_group=cfg.control_group,
        feature_mask=feat_keep,
    )
    update_parquet_columns(
        cdir / "aligned_features.parquet", grp_cols, aligned_features_schema(), table=features_tbl
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "cohort_dir": str(cdir),
        "intensity_field": val_col,
        "features_total": n_features,
        "features_passing_filters": int(np.count_nonzero(feat_keep)),
        "pca": pca_diag,
        "group_tests": grp_diag,
        "elapsed_seconds": round(elapsed, 4),
    }
    meta["statistics"] = summary
    write_json_atomic(cdir / "workflow_metadata.json", meta)
    return summary


def stats_study(
    study_dir: Path | str,
    *,
    cohort_id: str | None = None,
    config: StatsConfig | None = None,
    sample_table: Path | str | None = None,
) -> dict[str, Any]:
    """Run SVD PCA and optional group statistics across one or all cohorts in a study directory."""
    dirs = discover_cohort_dirs(Path(study_dir), cohort_id=cohort_id)
    results = [stats_cohort(d, config=config, sample_table=sample_table) for d in dirs]
    return {
        "study_dir": str(Path(study_dir).resolve()),
        "cohorts_processed": len(results),
        "results": results,
    }
