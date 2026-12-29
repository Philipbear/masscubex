#pragma once

#include "common.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mcx {

// ============================================================================
// 1. QC-RLSC LOWESS + LOO-CV Batch Kernel (normalization.py)
// ============================================================================

struct QcRlscOut {
    std::vector<double> corrected;     // F * S row-major
    std::vector<int32_t> qc_n;         // F
    std::vector<double> rsd_before;    // F (NaN if None)
    std::vector<double> rsd_after;     // F (NaN if None)
    std::vector<uint8_t> rlsc_applied; // F (0/1)
    int64_t n_applied = 0;
    int64_t n_reverted = 0;
};

QcRlscOut qc_rlsc_batch_cpp(
    const double* matrix,         // F * S
    const uint8_t* reliable_mask, // F * S
    size_t n_feat,
    size_t n_samples,
    const uint8_t* qc_mask,       // S
    const uint8_t* blank_mask,    // S
    const double* orders,         // S (NaN if missing)
    const int32_t* batch_ids,     // S in [0, n_batches)
    int32_t n_batches,
    int32_t min_points_per_batch,
    int n_threads
);

// ============================================================================
// 2. Cohort Shifted Overlap Batch Kernel (cohorting.py)
// ============================================================================

struct OverlapResult {
    std::vector<double> ov;
    std::vector<int32_t> matches;
    std::vector<double> shift0;
};

OverlapResult cohorts_overlap_batch_cpp(
    const double* sig_mz,
    const double* sig_rt,
    const int64_t* sig_offsets,   // N_sigs + 1
    size_t n_sigs,
    const int32_t* pair_a,        // P
    const int32_t* pair_b,        // P
    const double* pair_rt_span,   // P
    size_t n_pairs,
    double mz_tol_da,
    double mz_tol_ppm,
    int n_threads
);

// ============================================================================
// 3. Ion Network Cross-Sample Isotope / ISF / Neutral-Mass Kernels (ion_network.py)
// ============================================================================

struct PairStatsRec {
    int32_t n_c = 0;
    double r_log = 0.0;
    double ratio_mad = 0.0;
    double anchor_iqr = 0.0;
    double p_a_given_b = 0.0;
};

struct IsoEdgeOut {
    int32_t parent;
    int32_t child;
    int8_t iso_code;  // 0="M+1", 1="M+1(z=2)", 2="M+2"
    double conf;
};

struct IsfEdgeOut {
    int32_t parent;
    int32_t child;
    double conf;
};

void ion_network_isotopes_isf_cpp(
    const double* mz,
    const double* rt,
    const double* H,              // F * S
    const double* med_h,          // F
    const int32_t* det_cnt,       // F
    const uint8_t* valid_iso_in,  // F
    size_t n_feat,
    size_t n_samples,
    const uint64_t* sf_iso_keys,  // sorted (u<<32)|v
    const double* sf_iso_rates,
    size_t n_sf_iso,
    const uint64_t* sf_isf_keys,  // sorted (u<<32)|v
    const double* sf_isf_rates,
    size_t n_sf_isf,
    const int64_t* ms2_offsets,   // F + 1 or nullptr
    const double* ms2_mz,
    const double* ms2_int,
    double mz_tol_da,
    double mz_tol_ppm,
    double rt_tol,
    double ms2_tol_da,
    int n_threads,
    std::vector<IsoEdgeOut>& out_isos,
    std::vector<IsfEdgeOut>& out_isfs
);

struct NmEdgeOut {
    int64_t a_pos;
    int64_t b_pos;
    double conf;
};

void ion_network_eval_nm_edges_cpp(
    const double* hyp_m,
    const int64_t* hyp_u,
    const int64_t* hyp_f,
    size_t n_hyp,
    const double* mz,
    const double* rt,
    const double* H,              // F * S
    const double* med_h,          // F
    size_t n_feat,
    size_t n_samples,
    const double* form_mol,
    const double* form_z,
    const double* form_shift,
    const uint64_t* sf_add_keys,  // sorted (u<<32)|v
    const double* sf_add_rates,
    size_t n_sf_add,
    double scan_dm,
    double mz_tol_da,
    double mz_tol_ppm,
    double rt_tol,
    int n_threads,
    std::vector<NmEdgeOut>& out_edges
);

void ion_network_pair_stats_batch_cpp(
    const double* H,
    const double* med_h,
    size_t n_feat,
    size_t n_samples,
    const int32_t* u_arr,
    const int32_t* v_arr,
    size_t n_pairs,
    int n_threads,
    std::vector<int32_t>& out_nc,
    std::vector<double>& out_rlog,
    std::vector<double>& out_mad,
    std::vector<double>& out_iqr,
    std::vector<double>& out_pab
);

// ============================================================================
// 4. Alignment Matching & Observations-to-Dense Kernels (alignment.py, study_io.py)
// ============================================================================

struct AlignCandidatesOut {
    std::vector<int32_t> cand_j;
    std::vector<int32_t> cand_k;
    std::vector<double> cand_dist;
    std::vector<double> cand_drt;
};

AlignCandidatesOut align_find_candidates_cpp(
    const double* smz,            // sorted cluster m/z (C)
    const int32_t* ord_c,         // original cluster indices (C)
    const double* cmz,            // cluster m/z by original id (C)
    const double* crt,            // cluster rt by original id (C)
    const int32_t* c_charge,      // 0 = unknown, else positive z (C)
    size_t n_clusters,
    const double* mz_f,           // file feature m/z (NF)
    const double* rt_f,           // file feature rt (NF)
    const int32_t* ch_f,          // 0 = unknown, else positive z (NF)
    size_t n_f,
    double mz_tol_da,
    double mz_tol_ppm,
    double rt_tol,
    double mz_weight,
    double rt_weight,
    bool compare_charge
);

void align_greedy_1to1_cpp(
    const double* eff_dist,
    const int32_t* cand_j,
    const int32_t* cand_k,
    size_t n_cands,
    size_t n_f,
    size_t n_clusters,
    std::vector<int32_t>& out_j,
    std::vector<int32_t>& out_k
);

struct MergePairsOut {
    std::vector<double> dist;
    std::vector<int32_t> k1;
    std::vector<int32_t> k2;
};

MergePairsOut align_merge_pairs_cpp(
    const double* smz,
    const int32_t* ord_c,
    const double* cmz,
    const double* crt,
    const int32_t* c_charge,
    size_t n_clusters,
    double mz_tol_da,
    double mz_tol_ppm,
    double rt_tol,
    double mz_weight,
    double rt_weight,
    bool compare_charge
);

void observations_to_dense_cpp(
    const int64_t* afid,
    const int32_t* sidx,
    const double* vals,
    const int8_t* status_codes,
    size_t n_obs,
    const int64_t* feat_afids,   // F (arbitrary order; fast-path if 1..F)
    size_t n_feat,
    size_t n_samples,
    double* out_mat,             // F * S zero-initialized
    int8_t* out_status           // F * S zero-initialized
);

// ============================================================================
// 5. MS/MS Cleaning, Similarity, Fast mmap MSP/MGF Parser & Parallel Search
// ============================================================================

void clean_ms2_cpp(
    const double* mz,
    const double* intensity,
    size_t n,
    double precursor_mz,      // NaN if none
    double precursor_removal_da,
    double noise_relative,
    double merge_tol_da,
    int max_peaks,
    std::vector<double>& out_mz,
    std::vector<double>& out_int
);

void spectral_similarity_cpp(
    const double* mz_a, const double* int_a, size_t na,
    const double* mz_b, const double* int_b, size_t nb,
    double tol_da, double tol_ppm,
    bool has_shift, double precursor_shift,
    double& out_ent, double& out_cos, int32_t& out_n_matched
);

struct ParsedLibEntry {
    std::string library_id;
    std::string name;
    std::string polarity;
    double precursor_mz = 0.0;
    std::string adduct;
    std::string formula;
    std::string inchikey;
    std::string smiles;
    std::vector<double> mz;
    std::vector<double> intensity;
    std::vector<double> ent_w;
    std::vector<double> cos_w;
};

struct ParsedLibraryCSR {
    std::vector<std::string> library_id;
    std::vector<std::string> name;
    std::vector<int8_t> polarity;  // 1=pos, -1=neg
    std::vector<double> precursor_mz;
    std::vector<std::string> adduct;
    std::vector<std::string> formula;
    std::vector<std::string> inchikey;
    std::vector<std::string> smiles;
    std::vector<int64_t> offsets;  // L + 1
    std::vector<double> mz;
    std::vector<double> intensity;
    std::vector<double> ent_w;
    std::vector<double> cos_w;
};

ParsedLibraryCSR load_msms_text_library_cpp(
    const std::string& path,
    bool is_mgf,
    double merge_tol_da,
    double precursor_removal_da,
    int n_threads
);

struct IdentitySearchOut {
    std::vector<int32_t> best_lib_idx;   // -1 if no hit
    std::vector<double> best_ent;
    std::vector<double> best_cos;
    std::vector<int32_t> best_n_matched;
    std::vector<double> best_dmz;
};

IdentitySearchOut search_identity_batch_cpp(
    const double* lib_pmz,         // sorted ascending (L)
    const int64_t* lib_offsets,    // L + 1
    const double* lib_mz,
    const double* lib_ent_w,
    const double* lib_cos_w,
    size_t n_lib,
    const double* q_pmz,           // Q
    const int64_t* q_offsets,      // Q + 1
    const double* q_mz,
    const double* q_int,           // cleaned L1-normalized
    size_t n_queries,
    double ms1_tol_da,
    double ms1_tol_ppm,
    double ms2_tol_da,
    double ms2_tol_ppm,
    double entropy_cutoff,
    double cosine_cutoff,
    bool match_all,                // true = AND, false = OR
    int32_t min_matched_peaks,
    int n_threads
);

// ============================================================================
// 6. Vectorized Non-Parametric Rank Statistics (stats.py)
// ============================================================================

void mann_whitney_u_batch_cpp(
    const double* mat_a,    // F * Na
    const double* mat_b,    // F * Nb
    const uint8_t* mask,    // F
    size_t n_feat,
    size_t na,
    size_t nb,
    int n_threads,
    double* out_u,          // F (NaN if skipped)
    double* out_z,          // F (continuity-corrected asymptotic z)
    uint8_t* out_exact_ok   // F (1 if ties==0 and small enough for exact)
);

void kruskal_wallis_batch_cpp(
    const double* mat,           // F * N_tot
    const int32_t* group_ids,    // N_tot in [0, K)
    const uint8_t* mask,         // F
    size_t n_feat,
    size_t n_tot,
    int32_t n_groups,
    int n_threads,
    double* out_h                // F (NaN if skipped or all identical)
);

}  // namespace mcx
