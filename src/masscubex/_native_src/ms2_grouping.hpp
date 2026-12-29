#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "core_ops.hpp"

namespace mcx {

struct AdductRuleCpp {
    int32_t id = 0;
    std::string name;
    int32_t charge = 1;       // signed (+1, -1, +2, ...)
    int32_t molecules = 1;
    double mass_shift = 0.0;
    bool is_neutral_loss = false;

    int8_t polarity() const { return charge > 0 ? POL_POSITIVE : POL_NEGATIVE; }
    double neutral_mass(double mz) const {
        return (static_cast<double>(std::abs(charge)) * mz - mass_shift) / static_cast<double>(molecules);
    }
    double target_mz(double neutral) const {
        return (static_cast<double>(molecules) * neutral + mass_shift) / static_cast<double>(std::abs(charge));
    }
};

struct PipelineRunOptions {
    bool associate_ms2 = true;
    bool ms2_seeded_features = true;
    bool group_ions = true;
    bool group_isf = true;
    bool include_ion_relations = false;
    bool quant_peak_area = false;
    int best_ms2_mode = 3;  // 0=fragment_intensity, 1=precursor_intensity, 2=apex, 3=purity_weighted
    double group_min_correlation = 0.85;
    std::vector<AdductRuleCpp> adducts;
    AdductRuleCpp default_pos;
    AdductRuleCpp default_neg;
};

struct UnassignedMS2Rec {
    int64_t spectrum_index = -1;
    std::string native_id;
    int64_t scan_number = -1;
    double rt_seconds = 0.0;
    bool has_rt = false;
    double precursor_mz = 0.0;
    bool has_precursor_mz = false;
    int8_t polarity = POL_UNKNOWN;
    int32_t precursor_count = 0;
    double isolation_width = 0.0;
    bool has_isolation_width = false;
    std::string reason;
    uint8_t polarity_source = 0;
};

struct PolarityInferenceRec {
    int64_t spectrum_index = -1;
    std::string native_id;
    int8_t polarity = POL_UNKNOWN;
    std::string precursor_ref;
};

struct MS2RefFallbackRec {
    int64_t feature_id = 0;
    int32_t ms2_list_index = 0;
    int64_t scan_number = -1;
    std::string native_id;
    int64_t spectrum_index = -1;
};

struct BestMS2FallbackRec {
    int64_t feature_id = 0;
    std::string native_id;
    int64_t spectrum_index = -1;
};

struct PostProcessStats {
    double t_ms2_assoc = 0.0;
    double t_ms2_gapfill = 0.0;
    double t_grouping = 0.0;

    // MS2 association & gapfill stats
    int64_t ms2_scans = 0;
    int64_t ms2_assigned = 0;
    int64_t ms2_unassigned = 0;
    int64_t ms2_skipped_wide_isolation = 0;
    int64_t ms2_skipped_multiprecursor = 0;
    int64_t ms2_missing_metadata = 0;
    int64_t ms2_ambiguous_polarity = 0;
    std::map<std::string, int64_t> ms2_unassigned_reasons;
    std::deque<UnassignedMS2Rec> unassigned_ms2;
    std::vector<PolarityInferenceRec> ms2_polarity_inferences;
    std::vector<int64_t> best_ms2_apex_fallback_feature_ids;
    std::vector<MS2RefFallbackRec> ms2_identifier_fallbacks;
    std::vector<BestMS2FallbackRec> best_ms2_identifier_fallbacks;

    int64_t ms2_matched_detected = 0;
    int64_t ms2_initially_unassigned = 0;
    std::map<std::string, int64_t> ms2_initial_unassigned_reasons;
    int64_t ms2_seeded_scans = 0;
    int64_t ms2_seeded_features = 0;
    int64_t ms2_gapfill_passes = 0;
    int64_t ms2_gapfill_sample_points = 0;
    int64_t ms2_gapfill_peak_retained_values = 0;
    std::map<std::string, int64_t> ms2_gapfill_status_counts;

    // Grouping stats
    int64_t adduct_relations = 0;
    int64_t neutral_loss_relations = 0;
    int64_t isf_relations = 0;
    int64_t isotope_relations = 0;
    int64_t ion_groups = 0;
};

void run_ms2_and_grouping_cpp(
    DecodedFile& file,
    ExtractedState& state,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg,
    const PipelineRunOptions& opts,
    std::vector<MS2RecordRec>& out_ms2_records,
    PostProcessStats& out_stats,
    bool consume_decoded = true,
    int n_threads = 1
);

}  // namespace mcx
