#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.hpp"
#include "xml_reader.hpp"

namespace mcx {

struct PolarityConfigCpp {
    double mz_tolerance_ppm = 0.0;
    double mz_tolerance_da = 0.01;
    double centroid_mz_tolerance_da = 0.002;
    int noise_mode = 1;       // 0=none, 1=adaptive
    int noise_estimator = 0;  // 0=robust, 1=low_tail, 2=clipped
    double noise_fraction = 0.10;
    double noise_window_da = 100.0;
    double noise_sigma = 3.5;
    double noise_clip_sigma = 2.0;
    int noise_iterations = 2;
    int noise_min_neighbors = 5;
    double min_intensity = 0.0;
    int min_scans = 5;
    int max_gap_scans = 3;
    double max_gap_seconds = 0.0;
    bool segment = true;
    bool peak_shape_guard = true;
    double peak_noise_score_limit = 3.0;
    double smoothing_sigma = 0.6;
    double smoothing_seconds = 0.0;
    double peak_prominence = 0.03;
    int peak_distance = 3;
    double peak_distance_seconds = 0.0;
    int segmentation_passes = 2;
    bool profile_centroid = true;
    int profile_min_points = 3;
    double profile_gap_factor = 4.0;
    bool quant_peak_area = false;
    // MS2 / gapfill / grouping params
    double ms2_mz_tolerance_ppm = 0.0;
    double ms2_mz_tolerance_da = 0.1;
    double ms2_rt_tolerance = 0.0;
    double ms2_max_isolation_width = 0.0;
    double ms2_gapfill_rt_window = 5.0;
    double ms2_seed_rt_tolerance = 5.0;
    double gapfill_mz_tolerance_ppm = 10.0;
    double gapfill_mz_tolerance_da = 0.002;
    double gapfill_noise_fraction = 0.1;
    double precursor_max_age_seconds = 15.0;
    double gapfill_max_gap_seconds = 15.0;
    double group_mz_tolerance_ppm = 0.0;
    double group_mz_tolerance_da = 0.01;
    double group_eic_mz_tolerance_da = 0.005;
    double group_rt_tolerance = 3.0;
    double group_min_correlation = 0.85;
    bool is_tuned = false;
    std::vector<MassRegionRec> regions;
};

struct PilotConfigCpp {
    int tuning_max_peaks = 100;
    double tuning_min_gaussian_similarity = 0.8;
    double tuning_search_ppm = 50.0;
    double tuning_search_da = 0.025;
    int tuning_peak_limit = 128;
    int tuning_block_scans = 512;
    double tuning_block_seconds = 120.0;
    double centroid_mz_tolerance_da = 0.002;
    double noise_window_da = 100.0;
    bool profile_centroid = true;
    int profile_min_points = 3;
    double profile_gap_factor = 4.0;
    double max_gap_seconds = 0.0;
    std::vector<double> mz_breaks;  // e.g. {200.0, 500.0}
};

struct RepCandidateCpp {
    double mz, rt, start, end, height, fwhm, width, mass_error_da, mass_error_ppm, gsim;
    int observations;
    int region;
};

struct PilotPolResult {
    int8_t polarity = POL_UNKNOWN;
    std::vector<RepCandidateCpp> candidates;
    std::vector<double> all_intervals;
    int64_t ms1_scans = 0;
    int64_t total_candidates = 0;
    std::map<std::string, int64_t> rejected;
    std::vector<int64_t> selected_centroids;
    std::vector<int64_t> candidate_counts;
    double obs_low = std::numeric_limits<double>::infinity();
    double obs_high = -std::numeric_limits<double>::infinity();
    double acq_low = std::numeric_limits<double>::infinity();
    double acq_high = -std::numeric_limits<double>::infinity();
    int64_t metadata_scans = 0;
    int64_t invalid_scans = 0;
};

struct SortedPt {
    double mz;
    double intensity;
    int32_t scan;
};

// Post-filter MS1 centroids for one polarity, sorted in-place by m/z (24 B/pt peak & resident).
struct PostFilterPol {
    std::vector<double> scan_rts;
    std::vector<SortedPt> pts;
    bool index_built = false;

    void build_mz_index(int n_threads = 1);
    void clear() {
        std::vector<double>().swap(scan_rts);
        std::vector<SortedPt>().swap(pts);
        index_built = false;
    }
};

struct DiscardedSpanCpp {
    double mz;
    double rt_start;
    double rt_end;
    int8_t polarity;
    uint8_t is_bleed = 0;  // 0=poor_shape (peak_shape_guard), 1=persistent_bleed (eic_bleed)
};

// Struct-of-arrays FeatureTable kept in native memory across extraction -> MS2 -> grouping -> Parquet!
struct FeatureRecCpp {
    double mz = 0.0;
    double parent_mz = 0.0;
    double rt_apex = 0.0;
    double rt_start = 0.0;
    double rt_end = 0.0;
    double edge_start_min = 0.0;
    double edge_end_min = 0.0;
    double peak_height = 0.0;
    bool has_peak_height = true;
    double peak_area = 0.0;
    bool has_peak_area = true;
    int32_t scan_count = 0;
    double apex_noise_threshold = 0.0;
    bool has_apex_noise_threshold = true;
    int8_t polarity = POL_UNKNOWN;
    double fwhm_seconds = 0.0;
    bool has_fwhm = true;
    double noise_score = 0.0;
    bool has_noise_score = true;
    int64_t apex_scan_index = -1;
    double gaussian_similarity = 0.0;
    bool has_gsim = true;
    uint8_t feature_origin = 0;   // 0=ms1_detected, 1=ms2_seeded
    uint8_t ms1_quant_status = 0; // 0=detected, 1=gap_filled, 2=no_ms1_signal, 3=no_local_ms1_signal, 4=no_local_peak, 5=imputed_noise, 6=sampling_limit, 7=ambiguous_polarity, 8=no_ms1_scans, 9=poor_ms1_peak, 10=persistent_bleed
    uint8_t gapfill_status = 0;   // 0=None, 1=peak_bounds, 2=single_observation, 3=fixed_window, 4=no_ms1_signal, 5=no_local_ms1_signal, 6=no_local_peak, 7=sampling_limit, 8=ambiguous_polarity, 9=no_ms1_scans, 10=persistent_bleed
    double seed_precursor_mz = 0.0;
    double seed_rt_seconds = 0.0;
    bool has_seed = false;
    // MS2 fields
    int32_t ms2_count = 0;
    int64_t best_ms2_scan_number = -1;
    bool has_best_ms2_scan_number = false;
    int64_t best_ms2_spectrum_index = -1;
    double best_ms2_precursor_mz = 0.0;
    bool has_best_ms2_precursor_mz = false;
    double best_ms2_isolation_width = 0.0;
    bool has_best_ms2_isolation_width = false;
    int32_t best_ms2_peak_count = -1;
    double best_ms2_fragment_intensity = 0.0;
    bool has_best_ms2_fragment_intensity = false;
    double best_ms2_precursor_purity = 0.0;
    bool has_best_ms2_precursor_purity = false;
    double best_ms2_precursor_intensity = 0.0;
    bool has_best_ms2_precursor_intensity = false;
    int32_t best_ms2_record_idx = -1;
    std::vector<int32_t> ms2_rec_indices;
    // Grouping fields
    std::string adduct;
    int32_t charge = 0;  // 0 => None
    int32_t group_id = 0;  // 0 => None
    std::string isotope_state;
    int8_t is_isotope = -1;            // -1=None, 0=False, 1=True
    int8_t is_in_source_fragment = -1; // -1=None, 0=False, 1=True
    // Trace slice into ExtractedState::trace_y / trace_t
    int64_t trace_start = 0;
    int64_t trace_stop = 0;
};

struct IonRelationCpp {
    int32_t partner_id = 0;  // 1-based
    uint8_t kind = 0;        // 0=isotope, 1=adduct, 2=neutral_loss, 3=in_source_fragment
    std::string isotope_state;
    std::string ion;
    std::string partner_ion;
    double neutral_mass = 0.0;
    bool has_neutral_mass = false;
    double mass_error_ppm = 0.0;
    double correlation = 0.0;
    bool has_correlation = false;
    int32_t shared_scans = 0;
    // ISF fields
    int32_t parent_id = 0;
    int32_t fragment_id = 0;
    std::string parent_ion;
    std::string fragment_ion;
    bool role_is_parent = false;
    bool ms2_supported = false;
    int64_t ev_ms2_scan_number = -1;
    bool has_ev_ms2_scan_number = false;
    std::string ev_ms2_native_id;
    int64_t ev_ms2_spectrum_index = -1;
    double fragment_mz = 0.0;
    double fragment_rel_int = 0.0;
};

struct ExtractedState {
    std::vector<FeatureRecCpp> features;
    std::vector<double> trace_y;
    std::vector<double> trace_t;
    std::unordered_map<int8_t, PostFilterPol> post_ms1;
    std::vector<DiscardedSpanCpp> discarded_spans;
    // Ion relations indexed by feature idx (populated only if include_ion_relations)
    std::vector<std::vector<IonRelationCpp>> relations;

    // Stats
    int64_t ms1_scans = 0;
    int64_t input_points = 0;
    int64_t retained_centroids = 0;
    int64_t profile_scans = 0;
    int64_t inferred_profile_scans = 0;
    int64_t inferred_centroid_scans = 0;
    int64_t im_frames = 0;
    int64_t im_source_scans = 0;
    int64_t im_array_spectra = 0;
    int64_t im_profile_inferred_frames = 0;
    int64_t peak_active_traces = 0;
    int64_t peak_live_nodes = 0;
    int64_t discarded_bleed_features = 0;
    int64_t discarded_spans_count = 0;
    std::vector<int8_t> ms1_polarities;
};

// Noise estimation primitives
bool scan_is_dense_cpp(const double* mz, const double* intensity, size_t n, double width);
void estimate_robust_bins_cpp(
    const double* mz, const double* intensity, size_t n,
    double width, double fraction, int minimum, double floor, double sigma,
    std::vector<double>& out_thr, std::vector<double>& scratch
);
void estimate_bins_cpp(
    const double* mz, const double* intensity, size_t n,
    double width, double fraction, int minimum, double floor,
    bool clipped, int iterations, double clip_sigma, double sigma,
    std::vector<double>& out_thr, std::vector<double>& scratch
);
double regional_threshold_query_cpp(
    const double* mz, const double* intensity, size_t n,
    double target, double width, double fraction, int minimum, double floor,
    int mode, int iterations, double clip_sigma, double sigma, bool dense_scan,
    std::vector<double>& scratch
);

std::vector<PilotPolResult> run_pilot_calibration_cpp(
    const DecodedFile& file, const PilotConfigCpp& cfg, int n_threads = 1
);

std::unique_ptr<ExtractedState> extract_features_cpp(
    const DecodedFile& file,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg,
    bool keep_post_ms1,
    bool keep_traces,
    bool do_eic_bleed,
    int n_threads = 1
);

}  // namespace mcx
