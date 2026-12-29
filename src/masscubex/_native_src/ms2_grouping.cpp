#include "ms2_grouping.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace mcx {

namespace {

constexpr double C13_DELTA = 1.003354835;

static const char* quant_status_str(uint8_t s) {
    switch (s) {
        case 0: return "detected";
        case 1: return "gap_filled";
        case 2: return "no_ms1_signal";
        case 3: return "no_local_ms1_signal";
        case 4: return "no_local_peak";
        case 5: return "imputed_noise";
        case 6: return "sampling_limit";
        case 7: return "ambiguous_polarity";
        case 8: return "no_ms1_scans";
        case 9: return "poor_ms1_peak";
        case 10: return "persistent_bleed";
        default: return "detected";
    }
}

static bool matches_parent_ref(const MS1Store& ms1, int32_t idx, const std::string& ref) {
    if (ms1.native_ids[idx] == ref) return true;
    const auto& coll = ms1.collapsed_native_ids[idx];
    for (const auto& s : coll) {
        if (s == ref) return true;
    }
    return false;
}

static const PolarityConfigCpp& get_pol_cfg(
    int8_t pol,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg
) {
    auto it = cfg_by_pol.find(pol);
    if (it != cfg_by_pol.end()) return it->second;
    if (pol == POL_UNKNOWN && cfg_by_pol.size() == 1) return cfg_by_pol.begin()->second;
    return default_cfg;
}

static double gapfill_radius_cpp(double mass, const PolarityConfigCpp& cfg) {
    double r1 = lookup_radius(mass, cfg.mz_tolerance_da, cfg.mz_tolerance_ppm, cfg.regions, 0);
    double r2 = lookup_radius(mass, cfg.gapfill_mz_tolerance_da, cfg.gapfill_mz_tolerance_ppm, cfg.regions, 2);
    return r1 < r2 ? r1 : r2;
}

static const char* ineligible_reason_cpp(const MS2RecordRec& rec, const PolarityConfigCpp& cfg) {
    if (rec.precursor_count > 1) return "multiple_precursors";
    if (rec.precursor_count < 1 || !std::isfinite(rec.precursor_mz)) return "missing_precursor_mz";
    if (!std::isfinite(rec.rt)) return "missing_retention_time";
    if (cfg.ms2_max_isolation_width > 0.0 && std::isfinite(rec.isolation_width) &&
        rec.isolation_width > cfg.ms2_max_isolation_width) {
        return "isolation_width_limit";
    }
    return nullptr;
}

// ============================================================================
// Step 1: MS2 metadata collection + bracketing MS1 PIF (matches MS2Collector.ms1_stream)
// ============================================================================

static void isolation_window_bounds_cpp(
    const MS2RecordRec& rec, double target_tol, double& win_lo, double& win_hi
) {
    double pmz = rec.precursor_mz;
    double iso_center = (std::isfinite(rec.isolation_target_mz) && rec.isolation_target_mz > 0.0)
                            ? rec.isolation_target_mz
                            : pmz;
    double w_lo = (std::isfinite(rec.isolation_lower_offset) && rec.isolation_lower_offset > 0.0)
                      ? rec.isolation_lower_offset
                      : ((std::isfinite(rec.isolation_width) && rec.isolation_width > 0.0)
                             ? 0.5 * rec.isolation_width
                             : 0.5);
    double w_hi = (std::isfinite(rec.isolation_upper_offset) && rec.isolation_upper_offset > 0.0)
                      ? rec.isolation_upper_offset
                      : ((std::isfinite(rec.isolation_width) && rec.isolation_width > 0.0)
                             ? 0.5 * rec.isolation_width
                             : 0.5);
    if (std::abs(iso_center - pmz) > std::max(10.0, 2.0 * (w_lo + w_hi))) {
        iso_center = pmz;
    }
    win_lo = iso_center - w_lo;
    win_hi = iso_center + w_hi;
}

static void scan_pif_components_cpp(
    const double* mz,
    const double* intensity,
    size_t n,
    bool centroided,
    double target_mz,
    double win_lo,
    double win_hi,
    double target_tol,
    int32_t precursor_charge,
    bool has_charge,
    double& out_i_target,
    double& out_i_contam,
    std::vector<std::pair<double, double>>& peaks_buf
) {
    out_i_target = 0.0;
    out_i_contam = 0.0;
    if (n == 0 || !mz || !intensity) return;
    size_t left = static_cast<size_t>(std::lower_bound(mz, mz + n, win_lo) - mz);
    size_t right = static_cast<size_t>(std::upper_bound(mz + left, mz + n, win_hi) - mz);
    if (right <= left) return;

    peaks_buf.clear();
    if (centroided) {
        for (size_t j = left; j < right; ++j) {
            if (intensity[j] > 0.0) peaks_buf.emplace_back(mz[j], intensity[j]);
        }
    } else {
        size_t i = std::max<size_t>(1, left);
        size_t lim = std::min<size_t>(right, n - 1);
        while (i < lim) {
            if (intensity[i] <= intensity[i - 1]) {
                ++i;
                continue;
            }
            size_t r = i;
            while (r + 1 < n && intensity[r + 1] == intensity[i]) ++r;
            if (r < n - 1 && intensity[r] > intensity[r + 1]) {
                size_t apex = (i + r) / 2;
                double am = mz[apex];
                double ay = intensity[apex];
                if (am >= win_lo && am <= win_hi && ay > 0.0) {
                    peaks_buf.emplace_back(am, ay);
                }
            }
            i = r + 1;
        }
        if (peaks_buf.empty()) {
            size_t best_j = left;
            for (size_t j = left + 1; j < right; ++j) {
                if (intensity[j] > intensity[best_j]) best_j = j;
            }
            if (intensity[best_j] > 0.0) peaks_buf.emplace_back(mz[best_j], intensity[best_j]);
        } else if (peaks_buf.size() > 1) {
            double pmax = 0.0;
            for (const auto& pk : peaks_buf) {
                if (pk.second > pmax) pmax = pk.second;
            }
            double floor_y = 0.01 * pmax;
            size_t w = 0;
            for (size_t k = 0; k < peaks_buf.size(); ++k) {
                if (peaks_buf[k].second >= floor_y) peaks_buf[w++] = peaks_buf[k];
            }
            peaks_buf.resize(w);
        }
    }
    if (peaks_buf.empty()) return;

    double i_target = 0.0;
    for (const auto& pk : peaks_buf) {
        if (std::abs(pk.first - target_mz) <= target_tol) i_target += pk.second;
    }

    int64_t az64 = has_charge ? std::abs(static_cast<int64_t>(precursor_charge)) : 0;
    int z = (az64 >= 1 && az64 <= 3) ? static_cast<int>(az64) : 1;
    double iso_tol = std::max(target_tol, 0.015 / static_cast<double>(z));
    double m1_step = C13_DELTA / static_cast<double>(z);
    double m2_lo = 1.9950 / static_cast<double>(z) - iso_tol;
    double m2_hi = 2.0070 / static_cast<double>(z) + iso_tol;
    double i_contam = 0.0;
    for (const auto& pk : peaks_buf) {
        if (std::abs(pk.first - target_mz) <= target_tol) continue;
        if (i_target > 0.0 && pk.first > target_mz) {
            double dm = pk.first - target_mz;
            if (pk.second <= 1.2 * i_target &&
                (std::abs(dm - m1_step) <= iso_tol || (dm >= m2_lo && dm <= m2_hi))) {
                continue;
            }
        }
        i_contam += pk.second;
    }
    out_i_target = i_target;
    out_i_contam = i_contam;
}

static void collect_ms2_metadata(
    DecodedFile& file,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg,
    std::vector<MS2RecordRec>& records,
    bool consume_decoded
) {
    const auto& ms1 = file.ms1;
    if (consume_decoded) {
        records = std::move(file.ms2);
        std::vector<MS2RecordRec>().swap(file.ms2);
    } else {
        records = file.ms2;
    }

    // Two-slot scan cache avoids repeated disk pread() when computing prev+next bracketing PIF
    struct ScanSlot {
        int32_t idx = -1;
        const double* mz = nullptr;
        const double* y = nullptr;
        size_t n = 0;
        std::vector<double> scratch;
    };
    ScanSlot slots[2];
    int lru = 0;
    auto read_cached = [&](int32_t sidx, const double*& pmz, const double*& py, size_t& n) {
        for (int k = 0; k < 2; ++k) {
            if (slots[k].idx == sidx) {
                pmz = slots[k].mz;
                py = slots[k].y;
                n = slots[k].n;
                lru = 1 - k;
                return;
            }
        }
        int k = lru;
        lru = 1 - k;
        ms1.read_scan(static_cast<size_t>(sidx), slots[k].mz, slots[k].y, slots[k].n, slots[k].scratch);
        slots[k].idx = sidx;
        pmz = slots[k].mz;
        py = slots[k].y;
        n = slots[k].n;
    };
    std::vector<std::pair<double, double>> pif_buf;

    for (auto& rec : records) {
        if (rec.polarity == POL_UNKNOWN) {
            rec.polarity_source = 1;  // "unknown"
            if (!rec.precursor_ref.empty()) {
                int32_t cands[3] = {rec.prev_ms1_pos, rec.prev_ms1_neg, rec.prev_ms1_unk};
                int32_t match_idx = -1;
                int match_cnt = 0;
                for (int k = 0; k < 3; ++k) {
                    if (cands[k] >= 0 && matches_parent_ref(ms1, cands[k], rec.precursor_ref)) {
                        match_idx = cands[k];
                        ++match_cnt;
                    }
                }
                if (match_cnt == 1 && ms1.polarities[match_idx] != POL_UNKNOWN) {
                    rec.polarity = ms1.polarities[match_idx];
                    rec.polarity_source = 2;  // "precursor_reference"
                }
            }
        } else {
            rec.polarity_source = 0;  // "metadata"
        }

        const auto& eff = get_pol_cfg(rec.polarity, cfg_by_pol, default_cfg);

        int32_t parent = -1;
        if (rec.polarity == POL_POSITIVE) parent = rec.prev_ms1_pos;
        else if (rec.polarity == POL_NEGATIVE) parent = rec.prev_ms1_neg;
        else parent = rec.prev_ms1_unk;
        if (parent < 0) {
            int32_t cands[3] = {rec.prev_ms1_pos, rec.prev_ms1_neg, rec.prev_ms1_unk};
            int32_t only = -1;
            int cnt = 0;
            for (int k = 0; k < 3; ++k) {
                if (cands[k] >= 0) { only = cands[k]; ++cnt; }
            }
            if (cnt == 1 && (ms1.polarities[only] == POL_UNKNOWN || rec.polarity == POL_UNKNOWN)) {
                parent = only;
            }
        }
        bool valid_parent = (
            parent >= 0 && std::isfinite(rec.rt) && std::isfinite(rec.precursor_mz) &&
            (rec.rt - ms1.rts[parent]) >= 0.0 &&
            (rec.rt - ms1.rts[parent]) <= eff.precursor_max_age_seconds &&
            (rec.precursor_ref.empty() || matches_parent_ref(ms1, parent, rec.precursor_ref))
        );

        if (std::isfinite(rec.precursor_intensity) && rec.precursor_intensity > 0.0) {
            rec.intensity_source = 1;  // "metadata"
        } else {
            rec.precursor_intensity = std::numeric_limits<double>::quiet_NaN();
            rec.intensity_source = 0;  // "unavailable"
            if (valid_parent) {
                double tol = lookup_radius(
                    rec.precursor_mz, eff.ms2_mz_tolerance_da, eff.ms2_mz_tolerance_ppm, eff.regions, 1
                );
                const double* pmz = nullptr;
                const double* pint = nullptr;
                size_t n = 0;
                read_cached(parent, pmz, pint, n);
                size_t left = static_cast<size_t>(std::lower_bound(pmz, pmz + n, rec.precursor_mz - tol) - pmz);
                size_t right = static_cast<size_t>(std::upper_bound(pmz, pmz + n, rec.precursor_mz + tol) - pmz);
                if (right > left) {
                    double val = 0.0;
                    if (ms1.centroided[parent]) {
                        size_t best_j = left;
                        double best_d = std::abs(pmz[left] - rec.precursor_mz);
                        for (size_t j = left + 1; j < right; ++j) {
                            double d = std::abs(pmz[j] - rec.precursor_mz);
                            if (d < best_d) { best_d = d; best_j = j; }
                        }
                        val = pint[best_j];
                    } else {
                        val = pint[left];
                        for (size_t j = left + 1; j < right; ++j) {
                            if (pint[j] > val) val = pint[j];
                        }
                    }
                    if (val > 0.0) {
                        rec.precursor_intensity = val;
                        rec.intensity_source = 2;  // "preceding_ms1"
                        rec.intensity_polarity = ms1.polarities[parent];
                    }
                }
            }
        }

        // Bracketing MS1 Precursor Ion Fraction (PIF / precursor_purity).
        // Uses the chronologically closest preceding same-polarity MS1 regardless of whether
        // precursor_ref points 1-2 cycles earlier (pipelined Exploris/Tribrid DDA).
        bool valid_pif_prev = (
            parent >= 0 && std::isfinite(rec.rt) && std::isfinite(rec.precursor_mz) &&
            (rec.rt - ms1.rts[parent]) >= 0.0 &&
            (rec.rt - ms1.rts[parent]) <= eff.precursor_max_age_seconds
        );
        rec.precursor_purity = std::numeric_limits<double>::quiet_NaN();
        if (rec.precursor_count == 1 && std::isfinite(rec.precursor_mz) && std::isfinite(rec.rt)) {
            double ms1_rad = lookup_radius(
                rec.precursor_mz, eff.mz_tolerance_da, eff.mz_tolerance_ppm, eff.regions, 0
            );
            double target_tol = std::max(0.01, ms1_rad);
            double win_lo = 0.0, win_hi = 0.0;
            isolation_window_bounds_cpp(rec, target_tol, win_lo, win_hi);

            bool has1 = false, has2 = false;
            double it1 = 0.0, ic1 = 0.0, t1 = 0.0;
            double it2 = 0.0, ic2 = 0.0, t2 = 0.0;
            if (valid_pif_prev) {
                const double* pmz = nullptr;
                const double* pint = nullptr;
                size_t n = 0;
                read_cached(parent, pmz, pint, n);
                scan_pif_components_cpp(
                    pmz, pint, n, ms1.centroided[parent] != 0,
                    rec.precursor_mz, win_lo, win_hi, target_tol,
                    rec.precursor_charge, rec.has_charge,
                    it1, ic1, pif_buf
                );
                t1 = ms1.rts[parent];
                has1 = true;
            }
            int32_t nxt = -1;
            if (rec.polarity == POL_POSITIVE) {
                nxt = rec.next_ms1_pos;
            } else if (rec.polarity == POL_NEGATIVE) {
                nxt = rec.next_ms1_neg;
            } else if (valid_pif_prev) {
                int8_t ep = ms1.polarities[parent];
                if (ep == POL_POSITIVE) nxt = rec.next_ms1_pos;
                else if (ep == POL_NEGATIVE) nxt = rec.next_ms1_neg;
                else nxt = rec.next_ms1_unk;
            } else {
                int32_t nc[3] = {rec.next_ms1_pos, rec.next_ms1_neg, rec.next_ms1_unk};
                for (int k = 0; k < 3; ++k) {
                    if (nc[k] >= 0 && (nxt < 0 || nc[k] < nxt)) nxt = nc[k];
                }
            }
            if (nxt >= 0 && (ms1.rts[nxt] - rec.rt) >= 0.0 &&
                (ms1.rts[nxt] - rec.rt) <= eff.precursor_max_age_seconds) {
                const double* nmz = nullptr;
                const double* nint = nullptr;
                size_t nn = 0;
                read_cached(nxt, nmz, nint, nn);
                scan_pif_components_cpp(
                    nmz, nint, nn, ms1.centroided[nxt] != 0,
                    rec.precursor_mz, win_lo, win_hi, target_tol,
                    rec.precursor_charge, rec.has_charge,
                    it2, ic2, pif_buf
                );
                t2 = ms1.rts[nxt];
                has2 = true;
            }
            double i_t = 0.0, i_c = 0.0;
            bool ok_pif = false;
            if (has1 && has2 && t2 > t1) {
                double alpha = std::max(0.0, std::min(1.0, (rec.rt - t1) / (t2 - t1)));
                i_t = (1.0 - alpha) * it1 + alpha * it2;
                i_c = (1.0 - alpha) * ic1 + alpha * ic2;
                ok_pif = true;
            } else if (has1) {
                i_t = it1;
                i_c = ic1;
                ok_pif = true;
            } else if (has2) {
                i_t = it2;
                i_c = ic2;
                ok_pif = true;
            }
            if (ok_pif) {
                double tot = i_t + i_c;
                if (tot > 0.0 && std::isfinite(tot)) {
                    rec.precursor_purity = std::max(0.0, std::min(1.0, i_t / tot));
                }
            }
        }
    }
}

// ============================================================================
// Step 2: MS2 Association + Apply Assignments
// ============================================================================

struct MS2AssignRec {
    int32_t feature_idx = -1;
    std::string reason;
};

static double instantaneous_intensity_cpp(
    const FeatureRecCpp& feat, const ExtractedState& state, double rt, bool has_traces
) {
    if (has_traces && feat.trace_stop > feat.trace_start) {
        const double* times = state.trace_t.data() + feat.trace_start;
        const double* values = state.trace_y.data() + feat.trace_start;
        size_t n = static_cast<size_t>(feat.trace_stop - feat.trace_start);
        if (n == 1) return values[0];
        if (rt < times[0] || rt > times[n - 1]) return 0.0;
        size_t idx = static_cast<size_t>(std::lower_bound(times, times + n, rt) - times);
        if (idx == 0) return values[0];
        if (idx >= n) return values[n - 1];
        if (times[idx] == rt) return values[idx];
        double t0 = times[idx - 1], t1 = times[idx];
        double frac = (rt - t0) / (t1 - t0);
        return values[idx - 1] + frac * (values[idx] - values[idx - 1]);
    }
    return feat.has_peak_height ? feat.peak_height : 0.0;
}

static void apply_ms2_assignments_cpp(
    const SpillableScanStore& ms2_peaks,
    ExtractedState& state,
    const std::vector<MS2RecordRec>& records,
    const std::vector<MS2AssignRec>& assignments,
    const PipelineRunOptions& opts,
    PostProcessStats& stats
) {
    size_t nf = state.features.size();
    size_t nr = records.size();
    std::vector<std::vector<int32_t>> assigned(nf);
    stats.unassigned_ms2.clear();
    stats.ms2_unassigned_reasons.clear();
    stats.ms2_polarity_inferences.clear();
    stats.best_ms2_apex_fallback_feature_ids.clear();
    stats.ms2_identifier_fallbacks.clear();
    stats.best_ms2_identifier_fallbacks.clear();

    for (size_t i = 0; i < nr; ++i) {
        const auto& rec = records[i];
        const auto& asg = assignments[i];
        if (asg.feature_idx >= 0) {
            assigned[static_cast<size_t>(asg.feature_idx)].push_back(static_cast<int32_t>(i));
        } else {
            stats.ms2_unassigned_reasons[asg.reason] += 1;
            UnassignedMS2Rec u;
            u.spectrum_index = rec.spectrum_index;
            u.native_id = rec.native_id;
            u.scan_number = rec.scan_number;
            u.rt_seconds = rec.rt;
            u.has_rt = std::isfinite(rec.rt);
            u.precursor_mz = rec.precursor_mz;
            u.has_precursor_mz = std::isfinite(rec.precursor_mz);
            u.polarity = rec.polarity;
            u.precursor_count = rec.precursor_count;
            u.isolation_width = rec.isolation_width;
            u.has_isolation_width = std::isfinite(rec.isolation_width);
            u.reason = asg.reason;
            u.polarity_source = rec.polarity_source;
            stats.unassigned_ms2.push_back(std::move(u));
        }
        if (rec.polarity_source == 2) {
            stats.ms2_polarity_inferences.push_back(
                {rec.spectrum_index, rec.native_id, rec.polarity, rec.precursor_ref}
            );
        }
    }

    stats.ms2_scans = static_cast<int64_t>(nr);
    stats.ms2_unassigned = static_cast<int64_t>(stats.unassigned_ms2.size());
    stats.ms2_assigned = stats.ms2_scans - stats.ms2_unassigned;
    auto rc = [&](const char* k) -> int64_t {
        auto it = stats.ms2_unassigned_reasons.find(k);
        return it == stats.ms2_unassigned_reasons.end() ? 0 : it->second;
    };
    stats.ms2_skipped_wide_isolation = rc("isolation_width_limit");
    stats.ms2_skipped_multiprecursor = rc("multiple_precursors");
    stats.ms2_missing_metadata = rc("missing_precursor_mz") + rc("missing_retention_time");
    stats.ms2_ambiguous_polarity = rc("ambiguous_polarity");

    std::unordered_map<int64_t, int64_t> scan_num_counts;
    scan_num_counts.reserve(nr);
    for (const auto& rec : records) {
        if (rec.scan_number >= 0) scan_num_counts[rec.scan_number] += 1;
    }

    for (size_t fi = 0; fi < nf; ++fi) {
        auto& feat = state.features[fi];
        auto& idxs = assigned[fi];
        if (idxs.empty() && feat.ms2_count == 0) continue;
        std::sort(idxs.begin(), idxs.end(), [&](int32_t a, int32_t b) {
            return records[a].spectrum_index < records[b].spectrum_index;
        });
        feat.ms2_rec_indices = idxs;
        feat.ms2_count = static_cast<int32_t>(idxs.size());
        int64_t fid = static_cast<int64_t>(fi + 1);
        for (size_t pos = 0; pos < idxs.size(); ++pos) {
            const auto& rec = records[idxs[pos]];
            if (rec.scan_number < 0 || scan_num_counts[rec.scan_number] > 1) {
                stats.ms2_identifier_fallbacks.push_back(
                    {fid, static_cast<int32_t>(pos), rec.scan_number, rec.native_id, rec.spectrum_index}
                );
            }
        }
        feat.best_ms2_scan_number = -1;
        feat.has_best_ms2_scan_number = false;
        feat.best_ms2_spectrum_index = -1;
        feat.best_ms2_precursor_mz = 0.0;
        feat.has_best_ms2_precursor_mz = false;
        feat.best_ms2_isolation_width = 0.0;
        feat.has_best_ms2_isolation_width = false;
        feat.best_ms2_peak_count = -1;
        feat.best_ms2_fragment_intensity = 0.0;
        feat.has_best_ms2_fragment_intensity = false;
        feat.best_ms2_precursor_purity = 0.0;
        feat.has_best_ms2_precursor_purity = false;
        feat.best_ms2_precursor_intensity = 0.0;
        feat.has_best_ms2_precursor_intensity = false;
        feat.best_ms2_record_idx = -1;
        if (idxs.empty()) continue;

        int32_t best_idx = idxs[0];
        bool has_best_signal = false;

        if (opts.best_ms2_mode == 3) {  // purity_weighted
            size_t nc = idxs.size();
            bool use_clean = false;
            for (size_t k = 0; k < nc; ++k) {
                double cv = records[idxs[k]].clean_fragment_intensity;
                if (std::isfinite(cv) && cv > 0.0) { use_clean = true; break; }
            }
            std::vector<double> eff_pifs(nc, 0.5);
            std::vector<double> s_targets(nc, 0.0);
            std::vector<int32_t> n_effs(nc, 0);
            double s_max = 0.0;
            for (size_t k = 0; k < nc; ++k) {
                const auto& r = records[idxs[k]];
                double pif = std::isfinite(r.precursor_purity)
                                 ? std::max(0.01, std::min(1.0, r.precursor_purity))
                                 : 0.5;
                double f_eff = 0.0;
                int32_t n_eff = 0;
                if (use_clean) {
                    if (std::isfinite(r.clean_fragment_intensity) && r.clean_fragment_intensity > 0.0)
                        f_eff = r.clean_fragment_intensity;
                    if (r.informative_peak_count > 0) n_eff = r.informative_peak_count;
                } else {
                    if (std::isfinite(r.fragment_intensity) && r.fragment_intensity > 0.0)
                        f_eff = r.fragment_intensity;
                    if (r.peak_count > 0) n_eff = r.peak_count;
                    else if (r.has_peaks && r.peak_rec_idx >= 0) {
                        size_t pri = static_cast<size_t>(r.peak_rec_idx);
                        n_eff = static_cast<int32_t>(ms2_peaks.offsets[pri + 1] - ms2_peaks.offsets[pri]);
                    }
                }
                double st = pif * f_eff;
                eff_pifs[k] = pif;
                s_targets[k] = st;
                n_effs[k] = n_eff;
                if (st > s_max) s_max = st;
            }
            has_best_signal = (s_max > 0.0);
            std::vector<double> scores(nc, 0.0);
            if (has_best_signal) {
                for (size_t k = 0; k < nc; ++k) {
                    if (s_targets[k] <= 0.0) continue;
                    double pif = eff_pifs[k];
                    double g_sens = std::max(0.05, std::min(1.0, 1.0 + std::log10(s_targets[k] / s_max) / 3.0));
                    double g_pk = (n_effs[k] > 0)
                                      ? (static_cast<double>(n_effs[k]) / static_cast<double>(n_effs[k] + 2))
                                      : 0.1;
                    scores[k] = (pif * pif) * g_sens * g_pk;
                }
            }
            size_t best_k = 0;
            for (size_t k = 1; k < nc; ++k) {
                const auto& rc1 = records[idxs[k]];
                const auto& rc0 = records[idxs[best_k]];
                double d1 = std::abs(rc1.rt - feat.rt_apex);
                double d0 = std::abs(rc0.rt - feat.rt_apex);
                bool is_better = false;
                if (!has_best_signal) {
                    if (-d1 != -d0) is_better = (-d1) > (-d0);
                    else is_better = rc1.spectrum_index < rc0.spectrum_index;
                } else {
                    if (scores[k] != scores[best_k]) is_better = scores[k] > scores[best_k];
                    else if (-d1 != -d0) is_better = (-d1) > (-d0);
                    else is_better = rc1.spectrum_index < rc0.spectrum_index;
                }
                if (is_better) best_k = k;
            }
            best_idx = idxs[best_k];
        } else {
            auto get_val = [&](const MS2RecordRec& rec, bool& has_v) -> double {
                double v = (opts.best_ms2_mode == 0) ? rec.fragment_intensity : rec.precursor_intensity;
                has_v = std::isfinite(v);
                return has_v ? v : -1.0;
            };
            auto better = [&](int32_t cand, int32_t cur) -> bool {
                const auto& rc1 = records[cand];
                const auto& rc0 = records[cur];
                bool hv1 = false, hv0 = false;
                double v1 = get_val(rc1, hv1), v0 = get_val(rc0, hv0);
                double d1 = std::abs(rc1.rt - feat.rt_apex);
                double d0 = std::abs(rc0.rt - feat.rt_apex);
                if (opts.best_ms2_mode == 2) {  // apex
                    if (-d1 != -d0) return (-d1) > (-d0);
                    if (v1 != v0) return v1 > v0;
                    return rc1.spectrum_index < rc0.spectrum_index;
                } else {
                    if (hv1 != hv0) return hv1;
                    if (v1 != v0) return v1 > v0;
                    if (-d1 != -d0) return (-d1) > (-d0);
                    return rc1.spectrum_index < rc0.spectrum_index;
                }
            };
            for (size_t k = 1; k < idxs.size(); ++k) {
                if (better(idxs[k], best_idx)) best_idx = idxs[k];
            }
            get_val(records[best_idx], has_best_signal);
        }

        const auto& best = records[best_idx];
        feat.best_ms2_record_idx = best_idx;
        feat.best_ms2_scan_number = best.scan_number;
        feat.has_best_ms2_scan_number = (best.scan_number >= 0);
        feat.best_ms2_spectrum_index = best.spectrum_index;
        feat.best_ms2_precursor_mz = best.precursor_mz;
        feat.has_best_ms2_precursor_mz = std::isfinite(best.precursor_mz);
        feat.best_ms2_isolation_width = best.isolation_width;
        feat.has_best_ms2_isolation_width = std::isfinite(best.isolation_width);
        if (best.peak_count >= 0) feat.best_ms2_peak_count = best.peak_count;
        else if (best.has_peaks && best.peak_rec_idx >= 0) {
            size_t pri = static_cast<size_t>(best.peak_rec_idx);
            feat.best_ms2_peak_count = static_cast<int32_t>(ms2_peaks.offsets[pri + 1] - ms2_peaks.offsets[pri]);
        }
        feat.best_ms2_fragment_intensity = best.fragment_intensity;
        feat.has_best_ms2_fragment_intensity = std::isfinite(best.fragment_intensity);
        feat.best_ms2_precursor_purity = best.precursor_purity;
        feat.has_best_ms2_precursor_purity = std::isfinite(best.precursor_purity);
        feat.best_ms2_precursor_intensity = best.precursor_intensity;
        feat.has_best_ms2_precursor_intensity = std::isfinite(best.precursor_intensity);

        if (best.scan_number < 0 || scan_num_counts[best.scan_number] > 1) {
            stats.best_ms2_identifier_fallbacks.push_back({fid, best.native_id, best.spectrum_index});
        }
        if (opts.best_ms2_mode != 2 && !has_best_signal) {
            stats.best_ms2_apex_fallback_feature_ids.push_back(fid);
        }
    }
}

static std::vector<MS2AssignRec> associate_ms2_cpp(
    const SpillableScanStore& ms2_peaks,
    ExtractedState& state,
    std::vector<MS2RecordRec>& records,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg,
    const PipelineRunOptions& opts,
    PostProcessStats& stats
) {
    size_t nr = records.size();
    if (nr == 0) {
        apply_ms2_assignments_cpp(ms2_peaks, state, records, {}, opts, stats);
        return {};
    }
    size_t nf = state.features.size();
    std::vector<size_t> order(nf);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return state.features[a].mz < state.features[b].mz;
    });
    std::vector<double> sorted_masses(nf);
    for (size_t i = 0; i < nf; ++i) sorted_masses[i] = state.features[order[i]].mz;

    std::unordered_set<int8_t> ms1_pols(state.ms1_polarities.begin(), state.ms1_polarities.end());
    std::unordered_set<int8_t> ms2_non_unk;
    for (const auto& r : records) {
        if (r.polarity != POL_UNKNOWN) ms2_non_unk.insert(r.polarity);
    }
    bool mixed = (ms1_pols.size() > 1) || (ms1_pols.count(POL_UNKNOWN) && ms2_non_unk.size() > 1);

    std::vector<MS2AssignRec> assignments;
    assignments.reserve(nr);
    std::vector<size_t> pol_cands, cands;

    for (size_t ri = 0; ri < nr; ++ri) {
        auto& rec = records[ri];
        if (mixed && rec.intensity_source == 2 &&
            (rec.polarity == POL_UNKNOWN || rec.intensity_polarity != rec.polarity)) {
            rec.precursor_intensity = std::numeric_limits<double>::quiet_NaN();
            rec.intensity_source = 0;
        }
        if (mixed && rec.polarity == POL_UNKNOWN) {
            rec.precursor_purity = std::numeric_limits<double>::quiet_NaN();
        }
        const auto& eff = get_pol_cfg(rec.polarity, cfg_by_pol, default_cfg);
        const char* inel = ineligible_reason_cpp(rec, eff);
        if (inel != nullptr) {
            assignments.push_back({-1, inel});
            continue;
        }
        if (rec.polarity == POL_UNKNOWN && mixed) {
            assignments.push_back({-1, "ambiguous_polarity"});
            continue;
        }
        double tol = lookup_radius(
            rec.precursor_mz, eff.ms2_mz_tolerance_da, eff.ms2_mz_tolerance_ppm, eff.regions, 1
        );
        size_t left = static_cast<size_t>(
            std::lower_bound(sorted_masses.begin(), sorted_masses.end(), rec.precursor_mz - tol) - sorted_masses.begin()
        );
        size_t right = static_cast<size_t>(
            std::upper_bound(sorted_masses.begin(), sorted_masses.end(), rec.precursor_mz + tol) - sorted_masses.begin()
        );
        bool any_mass_cand = false;
        pol_cands.clear();
        for (size_t k = left; k < right; ++k) {
            size_t fi = order[k];
            const auto& f = state.features[fi];
            if (!(std::abs(f.mz - rec.precursor_mz) < tol)) continue;
            any_mass_cand = true;
            bool pol_ok = (f.polarity == rec.polarity) ||
                          (!mixed && (rec.polarity == POL_UNKNOWN || f.polarity == POL_UNKNOWN));
            if (pol_ok) {
                pol_cands.push_back(fi);
            }
        }
        double rt_margin = eff.ms2_rt_tolerance;
        cands.clear();
        for (size_t fi : pol_cands) {
            const auto& f = state.features[fi];
            double e0 = f.edge_start_min * 60.0;
            double e1 = f.edge_end_min * 60.0;
            if (rec.rt >= e0 - rt_margin && rec.rt <= e1 + rt_margin) {
                cands.push_back(fi);
            }
        }
        if (rec.polarity == POL_UNKNOWN) {
            std::unordered_set<int8_t> cp;
            for (size_t fi : cands) {
                if (state.features[fi].polarity != POL_UNKNOWN) cp.insert(state.features[fi].polarity);
            }
            if (cp.size() > 1) {
                assignments.push_back({-1, "ambiguous_polarity"});
                continue;
            }
        }
        if (cands.empty()) {
            const char* reason = (!any_mass_cand) ? "no_feature_mz"
                               : pol_cands.empty() ? "no_feature_polarity"
                                                   : "no_feature_rt";
            assignments.push_back({-1, reason});
            continue;
        }
        size_t best = cands[0];
        if (cands.size() > 1) {
            double r_ms1 = lookup_radius(
                rec.precursor_mz, eff.mz_tolerance_da, eff.mz_tolerance_ppm, eff.regions, 0
            );
            double sigma_mz = std::max(0.002, std::min(tol / 3.0, r_ms1));
            auto score_of = [&](size_t fi, double& s0, double& s1, double& s2, double& s3) {
                const auto& f = state.features[fi];
                double dmz = std::abs(f.mz - rec.precursor_mz);
                double inst = instantaneous_intensity_cpp(f, state, rec.rt, opts.group_ions || opts.associate_ms2);
                double h = f.has_peak_height ? f.peak_height : 0.0;
                double eff_int = (inst > 0.0) ? inst : (0.05 * h);
                double z = dmz / sigma_mz;
                double mw = (z < 25.0) ? std::exp(-0.5 * z * z) : 0.0;
                s0 = eff_int * mw;
                s1 = -dmz;
                s2 = -std::abs(rec.rt - f.rt_apex);
                s3 = h;
            };
            double b0, b1, b2, b3;
            score_of(best, b0, b1, b2, b3);
            for (size_t k = 1; k < cands.size(); ++k) {
                size_t fi = cands[k];
                double c0, c1, c2, c3;
                score_of(fi, c0, c1, c2, c3);
                bool win = false;
                if (c0 != b0) win = c0 > b0;
                else if (c1 != b1) win = c1 > b1;
                else if (c2 != b2) win = c2 > b2;
                else if (c3 != b3) win = c3 > b3;
                else win = fi < best;
                if (win) {
                    best = fi;
                    b0 = c0; b1 = c1; b2 = c2; b3 = c3;
                }
            }
        }
        assignments.push_back({static_cast<int32_t>(best), "matched"});
    }
    apply_ms2_assignments_cpp(ms2_peaks, state, records, assignments, opts, stats);
    return assignments;
}

// ============================================================================
// Step 3: MS2 Gapfill, Local Refinement, Dense-Carpet Pruning & Merge
// ============================================================================

static bool is_noisy_guard_local(
    const double* values, size_t n, size_t apex_rel, double noise, double noise_limit,
    std::vector<double>& scratch
) {
    if (noise <= noise_limit) return false;
    if (n < 20) return true;
    double peak = values[apex_rel];
    if (peak <= 0.0) return true;
    scratch.assign(values, values + n);
    double med = median_inplace(scratch.data(), n);
    if (med >= 0.25 * peak) return true;
    scratch.resize(n);
    scratch[0] = 0.5 * values[0] + 0.25 * values[1];
    for (size_t i = 1; i + 1 < n; ++i)
        scratch[i] = 0.25 * values[i - 1] + 0.5 * values[i] + 0.25 * values[i + 1];
    scratch[n - 1] = 0.25 * values[n - 2] + 0.5 * values[n - 1];
    size_t sm_apex = 0;
    for (size_t i = 1; i < n; ++i) if (scratch[i] > scratch[sm_apex]) sm_apex = i;
    double nsc_sm = noise_score_at_apex_f64(scratch.data(), n, sm_apex);
    return std::max(0.0, noise - nsc_sm) >= 1.0;
}

static std::pair<size_t, size_t> local_bounds_cpp(
    const double* t, const double* y, size_t n, double seed_rt, const PolarityConfigCpp& cfg,
    std::vector<double>& smooth, std::vector<double>& sc1, std::vector<double>& sc2, std::vector<double>& wbuf
) {
    if (n < 3) return {0, n > 0 ? (n - 1) : 0};
    double ymax = 0.0;
    for (size_t i = 0; i < n; ++i) if (y[i] > ymax) ymax = y[i];
    if (ymax <= 0.0) return {0, n - 1};

    sc1.resize(n - 1);
    for (size_t i = 0; i + 1 < n; ++i) sc1[i] = t[i + 1] - t[i];
    double step = median_inplace(sc1.data(), n - 1);
    if (step <= 0.0) return {0, n - 1};

    double raw_steps = std::ceil((t[n - 1] - t[0]) / step);
    double max_steps = static_cast<double>(4 * n);
    size_t count = (!std::isfinite(raw_steps) || raw_steps >= max_steps)
                       ? (4 * n)
                       : std::min<size_t>(4 * n, std::max<size_t>(2, static_cast<size_t>(std::max(0.0, raw_steps)) + 1));
    std::vector<double> grid(count), interp_y(count);
    double span = t[n - 1] - t[0];
    double gstep = span / static_cast<double>(count - 1);
    for (size_t i = 0; i < count; ++i) {
        grid[i] = (i + 1 == count) ? t[n - 1] : (t[0] + static_cast<double>(i) * gstep);
    }
    // Linear interp of (t, y) onto grid
    size_t j = 0;
    for (size_t i = 0; i < count; ++i) {
        double g = grid[i];
        while (j + 1 < n && t[j + 1] < g) ++j;
        if (g <= t[0]) interp_y[i] = y[0];
        else if (g >= t[n - 1]) interp_y[i] = y[n - 1];
        else if (j + 1 < n) {
            double frac = (g - t[j]) / (t[j + 1] - t[j]);
            interp_y[i] = y[j] + frac * (y[j + 1] - y[j]);
        } else {
            interp_y[i] = y[n - 1];
        }
    }
    double sigma = (cfg.smoothing_seconds > 0.0) ? (cfg.smoothing_seconds / gstep) : cfg.smoothing_sigma;
    gaussian_smooth_f64(interp_y.data(), count, std::max(sigma, 1e-6), false, smooth, sc1, sc2, wbuf);
    int distance = cfg.peak_distance;
    if (cfg.peak_distance_seconds > 0.0) {
        double dval = std::ceil(cfg.peak_distance_seconds / gstep);
        if (!std::isfinite(dval) || dval > static_cast<double>(count)) dval = static_cast<double>(count);
        distance = std::max(1, static_cast<int>(dval));
    }

    // scipy.signal.find_peaks on [0.0, smooth..., 0.0]
    size_t plen = count + 2;
    sc1.resize(plen);
    sc1[0] = 0.0;
    std::memcpy(sc1.data() + 1, smooth.data(), count * sizeof(double));
    sc1[plen - 1] = 0.0;

    std::vector<size_t> peaks;
    size_t idx = 1;
    while (idx + 1 < plen) {
        if (sc1[idx] > sc1[idx - 1]) {
            size_t end = idx;
            while (end + 1 < plen && sc1[end + 1] == sc1[idx]) ++end;
            if (end + 1 < plen && sc1[end] > sc1[end + 1]) {
                peaks.push_back((idx + end) / 2);
            }
            idx = end;
        }
        ++idx;
    }
    if (peaks.empty()) return {0, n - 1};
    double smax = 0.0;
    for (double v : smooth) if (v > smax) smax = v;
    double min_prom = smax * cfg.peak_prominence;

    std::vector<uint8_t> keep(peaks.size(), 1);
    if (distance > 1 && peaks.size() > 1) {
        std::vector<size_t> ord(peaks.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
            return sc1[peaks[a]] < sc1[peaks[b]];
        });
        for (size_t oi = ord.size(); oi-- > 0;) {
            size_t cand = ord[oi];
            if (!keep[cand]) continue;
            size_t pc = peaks[cand];
            for (size_t nb = cand; nb-- > 0;) {
                if (pc - peaks[nb] >= static_cast<size_t>(distance)) break;
                keep[nb] = 0;
            }
            for (size_t nb = cand + 1; nb < peaks.size(); ++nb) {
                if (peaks[nb] - pc >= static_cast<size_t>(distance)) break;
                keep[nb] = 0;
            }
        }
    }
    std::vector<size_t> kept_peaks;
    for (size_t c = 0; c < peaks.size(); ++c) {
        if (!keep[c]) continue;
        size_t pk = peaks[c];
        double h = sc1[pk];
        double lmin = h, rmin = h;
        for (size_t jj = pk + 1; jj-- > 0;) {
            if (sc1[jj] > h) break;
            if (sc1[jj] < lmin) lmin = sc1[jj];
        }
        for (size_t jj = pk; jj < plen; ++jj) {
            if (sc1[jj] > h) break;
            if (sc1[jj] < rmin) rmin = sc1[jj];
        }
        if (h - std::max(lmin, rmin) >= min_prom) {
            if (pk >= 1 && pk - 1 < count) kept_peaks.push_back(pk - 1);
        }
    }
    if (kept_peaks.empty()) return {0, n - 1};

    std::vector<size_t> valleys;
    valleys.reserve(kept_peaks.size() + 1);
    valleys.push_back(0);
    for (size_t k = 0; k + 1 < kept_peaks.size(); ++k) {
        size_t a = kept_peaks[k], b = kept_peaks[k + 1];
        size_t vmin = a;
        for (size_t jj = a + 1; jj <= b; ++jj) if (smooth[jj] < smooth[vmin]) vmin = jj;
        valleys.push_back(vmin);
    }
    valleys.push_back(count - 1);

    std::vector<size_t> choices;
    for (size_t i = 0; i < kept_peaks.size(); ++i) {
        if (grid[valleys[i]] <= seed_rt && seed_rt <= grid[valleys[i + 1]]) choices.push_back(i);
    }
    if (choices.empty()) {
        choices.resize(kept_peaks.size());
        std::iota(choices.begin(), choices.end(), 0);
    }
    size_t chosen = choices[0];
    for (size_t k = 1; k < choices.size(); ++k) {
        size_t ci = choices[k];
        double dc = std::abs(grid[kept_peaks[ci]] - seed_rt);
        double db = std::abs(grid[kept_peaks[chosen]] - seed_rt);
        if (dc < db || (dc == db && smooth[kept_peaks[ci]] > smooth[kept_peaks[chosen]])) {
            chosen = ci;
        }
    }
    size_t left = valleys[chosen], right = valleys[chosen + 1], apex = kept_peaks[chosen];
    sc2.assign(smooth.data() + left, smooth.data() + right + 1);
    double baseline = quantile_inplace(sc2.data(), sc2.size(), 0.1);
    double level = baseline + 0.05 * (smooth[apex] - baseline);
    if (smooth[apex] > baseline) {
        size_t a = apex, b = apex;
        while (a > left && smooth[a] > level) --a;
        while (b < right && smooth[b] > level) ++b;
        left = a;
        right = b;
    }
    size_t ua = static_cast<size_t>(std::upper_bound(t, t + n, grid[left]) - t);
    size_t a = (ua > 0) ? (ua - 1) : 0;
    size_t b = std::min(n - 1, static_cast<size_t>(std::lower_bound(t, t + n, grid[right]) - t));
    return {a, b};
}

struct NoiseRefItem {
    double dist;
    double rt;
    double thr;
    bool operator<(const NoiseRefItem& o) const {
        if (dist != o.dist) return dist < o.dist;
        if (rt != o.rt) return rt < o.rt;
        return thr < o.thr;
    }
};

static void insert_top3_ref(std::vector<NoiseRefItem>& vec, const NoiseRefItem& item) {
    auto it = std::upper_bound(vec.begin(), vec.end(), item);
    vec.insert(it, item);
    if (vec.size() > 3) vec.resize(3);
}

struct GapMeasurement {
    size_t feat_idx = 0;
    int8_t polarity = POL_UNKNOWN;
    bool has_extraction_pol = true;
    int64_t scans = 0;
    bool has_prev_rt = false;
    double prev_rt = 0.0;
    double prev_int = 0.0;
    double area = 0.0;
    std::vector<double> trace_y;
    std::vector<double> trace_t;
    bool refine = false;
    // Flat sample storage (replaces per-scan heap vectors!)
    std::vector<double> sample_rts;
    std::vector<int64_t> sample_offsets;
    std::vector<double> sample_mz;
    std::vector<double> sample_int;
    int64_t sampled_values = 0;
    bool sampling_limit = false;
    int64_t retained_values = 0;
    bool finalized = false;
    std::vector<NoiseRefItem> noise_refs;
    int64_t dense_scans = 0;
    std::vector<NoiseRefItem> dense_refs;
    bool has_continuity_core = false;
    double core3_level = 0.0;
    bool noisy_guard = false;
    bool jagged_dense = false;
    bool hits_poor_shape = false;
};

static void impute_missing_height_cpp(
    FeatureRecCpp& feat, const GapMeasurement& meas, const PolarityConfigCpp& cfg
) {
    if (feat.ms1_quant_status != 2 && feat.ms1_quant_status != 3) return;
    // 2="no_ms1_signal" -> gapfill 4, 3="no_local_ms1_signal" -> gapfill 5
    feat.gapfill_status = (feat.ms1_quant_status == 2) ? 4 : 5;
    feat.has_peak_height = false;
    feat.has_peak_area = false;
    feat.peak_height = 0.0;
    feat.peak_area = 0.0;
    std::vector<double> thrs;
    for (const auto& r : meas.noise_refs) if (r.thr > 0.0) thrs.push_back(r.thr);
    if (thrs.empty()) return;
    double threshold = median_inplace(thrs.data(), thrs.size());
    feat.apex_noise_threshold = threshold;
    feat.has_apex_noise_threshold = true;
    if (cfg.gapfill_noise_fraction == 0.0) return;
    feat.peak_height = cfg.gapfill_noise_fraction * threshold;
    feat.has_peak_height = true;
    feat.ms1_quant_status = 5;  // "imputed_noise"
}

static void refine_measurement_cpp(
    FeatureRecCpp& feat, GapMeasurement& meas, const PolarityConfigCpp& cfg,
    bool group_ions, ExtractedState& state,
    std::vector<double>& smooth, std::vector<double>& sc1, std::vector<double>& sc2,
    std::vector<double>& wbuf, std::vector<double>& gbuf
) {
    if (meas.sampling_limit) {
        feat.ms1_quant_status = 6;
        feat.gapfill_status = 7;
        return;
    }
    size_t ns = meas.sample_rts.size();
    if (ns == 0) {
        // Mirror ms1_quant_status ("ambiguous_polarity"=7 -> 8, "no_ms1_scans"=8 -> 9)
        if (feat.ms1_quant_status == 7) feat.gapfill_status = 8;
        else if (feat.ms1_quant_status == 8) feat.gapfill_status = 9;
        return;
    }
    double center = feat.seed_precursor_mz;
    double radius = gapfill_radius_cpp(center, cfg);
    if (meas.sample_mz.empty()) {
        feat.ms1_quant_status = 2;
        feat.gapfill_status = 4;
        return;
    }
    std::vector<double> y(ns, 0.0);
    for (size_t s = 0; s < ns; ++s) {
        int64_t o0 = meas.sample_offsets[s], o1 = meas.sample_offsets[s + 1];
        const double* pm = meas.sample_mz.data() + o0;
        const double* py = meas.sample_int.data() + o0;
        size_t len = static_cast<size_t>(o1 - o0);
        size_t l = static_cast<size_t>(std::lower_bound(pm, pm + len, center - radius) - pm);
        size_t r = static_cast<size_t>(std::upper_bound(pm, pm + len, center + radius) - pm);
        double mx = 0.0;
        for (size_t j = l; j < r; ++j) if (py[j] > mx) mx = py[j];
        y[s] = mx;
    }
    double dt = 0.0;
    if (ns > 1) {
        sc1.resize(ns - 1);
        for (size_t i = 0; i + 1 < ns; ++i) sc1[i] = meas.sample_rts[i + 1] - meas.sample_rts[i];
        dt = median_inplace(sc1.data(), ns - 1);
    }
    double loc_pad = std::max(cfg.ms2_rt_tolerance, 2.0 * dt);
    double loc_max = 0.0;
    for (size_t i = 0; i < ns; ++i) {
        if (std::abs(meas.sample_rts[i] - feat.seed_rt_seconds) <= loc_pad && y[i] > loc_max) {
            loc_max = y[i];
        }
    }
    if (loc_max <= 0.0) {
        feat.ms1_quant_status = 3;
        feat.gapfill_status = 5;
        return;
    }
    feat.mz = center;
    auto bounds = local_bounds_cpp(
        meas.sample_rts.data(), y.data(), ns, feat.seed_rt_seconds, cfg, smooth, sc1, sc2, wbuf
    );
    size_t a = bounds.first, b = bounds.second;
    if (!(meas.sample_rts[a] - cfg.ms2_rt_tolerance <= feat.seed_rt_seconds &&
          feat.seed_rt_seconds <= meas.sample_rts[b] + cfg.ms2_rt_tolerance)) {
        feat.ms1_quant_status = 4;
        feat.gapfill_status = 6;
        return;
    }
    size_t m = b - a + 1;
    const double* ts = meas.sample_rts.data() + a;
    const double* ys = y.data() + a;
    double area = 0.0;
    for (size_t i = 1; i < m; ++i) {
        double d = ts[i] - ts[i - 1];
        if (d <= cfg.gapfill_max_gap_seconds) area += d * (ys[i] + ys[i - 1]) * 0.5;
    }
    if (!std::isfinite(area)) throw std::runtime_error("MS2-seeded MS1 peak area overflow");
    size_t apex = 0;
    int pos_cnt = 0;
    for (size_t i = 0; i < m; ++i) {
        if (ys[i] > 0.0) ++pos_cnt;
        if (ys[i] > ys[apex]) apex = i;
    }
    feat.rt_start = ts[0];
    feat.rt_end = ts[m - 1];
    feat.rt_apex = ts[apex];
    feat.peak_height = ys[apex];
    feat.has_peak_height = true;
    feat.peak_area = area;
    feat.has_peak_area = true;
    feat.scan_count = pos_cnt;
    double gsim = 0.0, fwhm = 0.0;
    gaussian_similarity_and_fwhm_f64(ts, ys, m, apex, gsim, fwhm);
    feat.gaussian_similarity = gsim;
    feat.has_gsim = true;
    feat.fwhm_seconds = fwhm;
    feat.has_fwhm = true;
    feat.noise_score = noise_score_at_apex_f64(ys, m, apex);
    feat.has_noise_score = true;
    meas.has_continuity_core = has_continuity_core_f64(ys, m, 3);
    meas.core3_level = core3_level_f64(ys, m);
    meas.noisy_guard = is_noisy_guard_local(ys, m, apex, feat.noise_score, cfg.peak_noise_score_limit, gbuf);
    meas.jagged_dense = is_noisy_guard_local(ys, m, apex, feat.noise_score, 1.5, gbuf);
    feat.ms1_quant_status = (pos_cnt > 0) ? 1 : 2;
    feat.gapfill_status = (pos_cnt > 1) ? 1 : 2;
    if (group_ions) {
        feat.trace_start = static_cast<int64_t>(state.trace_y.size());
        state.trace_y.insert(state.trace_y.end(), ys, ys + m);
        state.trace_t.insert(state.trace_t.end(), ts, ts + m);
        feat.trace_stop = static_cast<int64_t>(state.trace_y.size());
    }
}

static void classify_seeded_ms1_quality_cpp(
    FeatureRecCpp& feat, GapMeasurement& meas, const PolarityConfigCpp& cfg,
    const double* ty, const double* tt, size_t tn, std::vector<double>& gbuf
) {
    bool is_dense = (cfg.noise_mode == 1 && cfg.noise_estimator == 0 &&
                     meas.scans > 0 && meas.dense_scans * 2 >= meas.scans);
    if (feat.scan_count <= 0 || feat.ms1_quant_status != 1) return;
    bool noisy_guard = meas.noisy_guard;
    bool jagged_dense = meas.jagged_dense;
    if (!meas.refine && ty != nullptr && tn > 0) {
        size_t apex = 0;
        for (size_t i = 1; i < tn; ++i) if (ty[i] > ty[apex]) apex = i;
        if (tn >= 2) {
            double gs = 0.0, fw = 0.0;
            gaussian_similarity_and_fwhm_f64(tt, ty, tn, apex, gs, fw);
            feat.gaussian_similarity = gs;
            feat.has_gsim = true;
            feat.fwhm_seconds = fw;
            feat.has_fwhm = true;
        }
        if (tn >= 5) {
            double nsc = noise_score_at_apex_f64(ty, tn, apex);
            feat.noise_score = nsc;
            feat.has_noise_score = true;
            noisy_guard = is_noisy_guard_local(ty, tn, apex, nsc, cfg.peak_noise_score_limit, gbuf);
            jagged_dense = is_noisy_guard_local(ty, tn, apex, nsc, 1.5, gbuf);
        } else {
            feat.noise_score = 0.0;
            feat.has_noise_score = true;
            noisy_guard = false;
            jagged_dense = false;
        }
        meas.core3_level = core3_level_f64(ty, tn);
    }
    if (meas.hits_poor_shape) {
        feat.ms1_quant_status = 9;  // "poor_ms1_peak"
        return;
    }
    double gsim_lim = is_dense ? 0.70 : 0.50;
    if (cfg.peak_shape_guard && feat.scan_count >= 5 && noisy_guard &&
        feat.has_gsim && feat.gaussian_similarity < gsim_lim) {
        feat.ms1_quant_status = 9;
        return;
    }
    if (is_dense) {
        std::vector<double> thrs;
        for (const auto& r : meas.dense_refs) if (r.thr > 0.0) thrs.push_back(r.thr);
        if (thrs.empty()) {
            for (const auto& r : meas.noise_refs) if (r.thr > 0.0) thrs.push_back(r.thr);
        }
        if (!thrs.empty()) {
            double thr = median_inplace(thrs.data(), thrs.size());
            double height = feat.has_peak_height ? feat.peak_height : 0.0;
            double gsim = feat.has_gsim ? feat.gaussian_similarity : 0.0;
            double core3 = meas.core3_level;
            bool sig_core_ok = core3 >= std::max(0.45 * thr, 0.30 * height);
            if (meas.refine) {
                if ((!meas.has_continuity_core && height <= 2.0 * thr) ||
                    (height <= 2.5 * thr && !sig_core_ok) ||
                    (height <= thr && (gsim < 0.50 || (jagged_dense && gsim < 0.75)))) {
                    feat.ms1_quant_status = 9;
                }
            } else if (ty != nullptr && tn > 0) {
                double dt = 0.0;
                if (tn > 1) {
                    gbuf.resize(tn - 1);
                    for (size_t i = 0; i + 1 < tn; ++i) gbuf[i] = tt[i + 1] - tt[i];
                    dt = median_inplace(gbuf.data(), tn - 1);
                }
                double loc_pad = std::max(std::max(cfg.ms2_rt_tolerance, 2.0 * dt), 1.0);
                bool has_local = false;
                for (size_t i = 0; i < tn; ++i) {
                    if (std::abs(tt[i] - feat.seed_rt_seconds) <= loc_pad && ty[i] > 0.0) {
                        has_local = true;
                        break;
                    }
                }
                if (!has_local) {
                    feat.ms1_quant_status = 9;
                    return;
                }
                bool has_core = has_continuity_core_f64(ty, tn, 3);
                if (height <= 2.5 * thr &&
                    (!has_core || !sig_core_ok || gsim < 0.50 || (jagged_dense && gsim < 0.75))) {
                    feat.ms1_quant_status = 9;
                }
            }
        }
    }
}

static void seed_ms2_features_cpp(
    const DecodedFile& file,
    ExtractedState& state,
    const std::vector<MS2RecordRec>& records,
    std::vector<MS2AssignRec>& assignments,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg,
    const PipelineRunOptions& opts,
    PostProcessStats& stats
) {
    stats.ms2_matched_detected = stats.ms2_assigned;
    stats.ms2_initially_unassigned = stats.ms2_unassigned;
    stats.ms2_initial_unassigned_reasons = stats.ms2_unassigned_reasons;
    stats.ms2_seeded_scans = 0;
    stats.ms2_seeded_features = 0;
    stats.ms2_gapfill_passes = 0;
    stats.ms2_gapfill_sample_points = 0;
    stats.ms2_gapfill_peak_retained_values = 0;
    stats.ms2_gapfill_status_counts.clear();
    if (!opts.ms2_seeded_features) return;

    const auto& pols = state.ms1_polarities;
    std::unordered_set<int8_t> ms2_non_unk;
    for (const auto& r : records) if (r.polarity != POL_UNKNOWN) ms2_non_unk.insert(r.polarity);

    // Split discarded spans into poor_shape (peak_shape_guard) and bleed (eic_bleed) by polarity
    struct DiscIdx {
        std::vector<double> mz, r0, r1;
    };
    std::unordered_map<int8_t, DiscIdx> poor_by_pol, bleed_by_pol;
    if (!state.discarded_spans.empty()) {
        std::unordered_map<int8_t, std::vector<DiscardedSpanCpp>> tmp_poor, tmp_bleed;
        for (const auto& d : state.discarded_spans) {
            if (d.is_bleed) tmp_bleed[d.polarity].push_back(d);
            else tmp_poor[d.polarity].push_back(d);
        }
        auto compile_idx = [](std::unordered_map<int8_t, std::vector<DiscardedSpanCpp>>& src,
                              std::unordered_map<int8_t, DiscIdx>& dst) {
            for (auto& kv : src) {
                auto& v = kv.second;
                std::sort(v.begin(), v.end(), [](const DiscardedSpanCpp& a, const DiscardedSpanCpp& b) {
                    return a.mz < b.mz;
                });
                auto& idx = dst[kv.first];
                idx.mz.reserve(v.size());
                idx.r0.reserve(v.size());
                idx.r1.reserve(v.size());
                for (const auto& d : v) {
                    idx.mz.push_back(d.mz);
                    idx.r0.push_back(d.rt_start);
                    idx.r1.push_back(d.rt_end);
                }
            }
        };
        compile_idx(tmp_poor, poor_by_pol);
        compile_idx(tmp_bleed, bleed_by_pol);
    }

    auto hits_span = [&](const MS2RecordRec& rec, int8_t pol, const PolarityConfigCpp& eff,
                         const std::unordered_map<int8_t, DiscIdx>& by_pol) -> bool {
        if (by_pol.empty()) return false;
        auto it = by_pol.find(pol);
        if (it == by_pol.end() && pol == POL_UNKNOWN && by_pol.size() == 1) {
            it = by_pol.begin();
        }
        if (it == by_pol.end()) return false;
        const auto& d = it->second;
        double r1 = lookup_radius(rec.precursor_mz, eff.mz_tolerance_da, eff.mz_tolerance_ppm, eff.regions, 0);
        double r2 = lookup_radius(rec.precursor_mz, eff.ms2_mz_tolerance_da, eff.ms2_mz_tolerance_ppm, eff.regions, 1);
        double tol = std::max(r1, std::min(0.025, r2));
        double rt_pad = std::max(eff.ms2_rt_tolerance, 1.0);
        size_t l = static_cast<size_t>(std::lower_bound(d.mz.begin(), d.mz.end(), rec.precursor_mz - tol) - d.mz.begin());
        size_t r = static_cast<size_t>(std::upper_bound(d.mz.begin(), d.mz.end(), rec.precursor_mz + tol) - d.mz.begin());
        for (size_t i = l; i < r; ++i) {
            if (rec.rt >= d.r0[i] - rt_pad && rec.rt <= d.r1[i] + rt_pad) return true;
        }
        return false;
    };

    size_t nr = records.size();
    std::vector<size_t> rec_order(nr);
    std::iota(rec_order.begin(), rec_order.end(), 0);
    std::stable_sort(rec_order.begin(), rec_order.end(), [&](size_t a, size_t b) {
        return records[a].spectrum_index < records[b].spectrum_index;
    });

    size_t first_feature = state.features.size();
    std::vector<GapMeasurement> measurements;
    std::unordered_map<size_t, size_t> feat_to_meas;
    std::set<std::pair<double, size_t>> seed_index;        // O(log N) sorted (mz, feat_idx)
    std::set<std::pair<double, size_t>> bleed_seed_index;  // O(log N) sorted (mz, feat_idx) for persistent_bleed

    for (size_t ri : rec_order) {
        const auto& rec = records[ri];
        if (assignments[ri].feature_idx >= 0) {
            continue;
        }
        int8_t pol = rec.polarity;
        if (pol == POL_UNKNOWN && pols.size() == 1) pol = pols[0];
        const auto& eff = get_pol_cfg(pol, cfg_by_pol, default_cfg);
        if (ineligible_reason_cpp(rec, eff) != nullptr) {
            continue;
        }
        if (rec.peak_count == 0) {
            assignments[ri] = {-1, "empty_ms2_spectrum"};
            continue;
        }
        int8_t ext_pol = pol;
        bool has_ext_pol = true;
        if (pol == POL_UNKNOWN && pols.size() > 1) {
            has_ext_pol = false;
        } else if (pols.size() == 1 && pols[0] == POL_UNKNOWN) {
            if (ms2_non_unk.size() <= 1) ext_pol = POL_UNKNOWN;
            else has_ext_pol = false;
        }
        double tol = lookup_radius(
            rec.precursor_mz, eff.ms2_mz_tolerance_da, eff.ms2_mz_tolerance_ppm, eff.regions, 1
        );
        if (has_ext_pol && hits_span(rec, ext_pol, eff, bleed_by_pol)) {
            size_t best_bf = std::numeric_limits<size_t>::max();
            if (!bleed_seed_index.empty()) {
                auto lo = bleed_seed_index.lower_bound({rec.precursor_mz - tol, 0});
                auto hi = bleed_seed_index.upper_bound({rec.precursor_mz + tol, std::numeric_limits<size_t>::max()});
                double best_dm = 0.0;
                for (auto it = lo; it != hi; ++it) {
                    size_t j = it->second;
                    const auto& fj = state.features[j];
                    if (fj.polarity == pol && std::abs(fj.mz - rec.precursor_mz) <= tol) {
                        double dm = std::abs(fj.mz - rec.precursor_mz);
                        if (best_bf == std::numeric_limits<size_t>::max() ||
                            dm < best_dm || (dm == best_dm && j < best_bf)) {
                            best_bf = j;
                            best_dm = dm;
                        }
                    }
                }
            }
            if (best_bf != std::numeric_limits<size_t>::max()) {
                auto& bf = state.features[best_bf];
                if (rec.rt < bf.rt_start) bf.rt_start = rec.rt;
                if (rec.rt > bf.rt_end) bf.rt_end = rec.rt;
            } else {
                best_bf = state.features.size();
                FeatureRecCpp f;
                f.mz = rec.precursor_mz;
                f.rt_apex = rec.rt;
                f.rt_start = rec.rt;
                f.rt_end = rec.rt;
                f.has_peak_height = false;
                f.has_peak_area = false;
                f.scan_count = 0;
                f.has_apex_noise_threshold = false;
                f.polarity = pol;
                f.has_fwhm = false;
                f.has_noise_score = false;
                f.apex_scan_index = -1;
                f.has_gsim = false;
                f.feature_origin = 1;      // "ms2_seeded"
                f.ms1_quant_status = 10;   // "persistent_bleed"
                f.gapfill_status = 10;     // "persistent_bleed"
                f.seed_precursor_mz = rec.precursor_mz;
                f.seed_rt_seconds = rec.rt;
                f.has_seed = true;
                state.features.push_back(std::move(f));
                bleed_seed_index.emplace(rec.precursor_mz, best_bf);
            }
            assignments[ri] = {static_cast<int32_t>(best_bf), "seeded"};
            stats.ms2_seeded_scans += 1;
            continue;
        }
        bool hits_poor_shape = has_ext_pol && hits_span(rec, ext_pol, eff, poor_by_pol);
        bool refined = eff.is_tuned;
        size_t best_fi = std::numeric_limits<size_t>::max();
        if (!refined && !seed_index.empty()) {
            auto lo = seed_index.lower_bound({rec.precursor_mz - tol, 0});
            auto hi = seed_index.upper_bound({rec.precursor_mz + tol, std::numeric_limits<size_t>::max()});
            double best_dm = 0.0, best_dt = 0.0;
            for (auto it = lo; it != hi; ++it) {
                size_t j = it->second;
                const auto& fj = state.features[j];
                if (fj.polarity == pol && std::abs(fj.seed_rt_seconds - rec.rt) <= eff.ms2_seed_rt_tolerance) {
                    double dm = std::abs(fj.mz - rec.precursor_mz);
                    double dt = std::abs(fj.rt_apex - rec.rt);
                    if (best_fi == std::numeric_limits<size_t>::max() ||
                        dm < best_dm || (dm == best_dm && (dt < best_dt || (dt == best_dt && j < best_fi)))) {
                        best_fi = j;
                        best_dm = dm;
                        best_dt = dt;
                    }
                }
            }
        }
        if (best_fi != std::numeric_limits<size_t>::max()) {
            if (hits_poor_shape) {
                auto mit = feat_to_meas.find(best_fi);
                if (mit != feat_to_meas.end()) measurements[mit->second].hits_poor_shape = true;
            }
        } else {
            best_fi = state.features.size();
            FeatureRecCpp f;
            f.mz = rec.precursor_mz;
            f.rt_apex = rec.rt;
            f.rt_start = std::max(0.0, rec.rt - eff.ms2_gapfill_rt_window);
            f.rt_end = rec.rt + eff.ms2_gapfill_rt_window;
            f.has_peak_height = false;
            f.has_peak_area = false;
            f.scan_count = 0;
            f.has_apex_noise_threshold = false;
            f.polarity = pol;
            f.has_fwhm = false;
            f.has_noise_score = false;
            f.apex_scan_index = -1;
            f.has_gsim = false;
            f.feature_origin = 1;  // "ms2_seeded"
            f.ms1_quant_status = has_ext_pol ? 8 : 7;  // "no_ms1_scans" : "ambiguous_polarity"
            f.gapfill_status = 3;  // "fixed_window"
            f.seed_precursor_mz = rec.precursor_mz;
            f.seed_rt_seconds = rec.rt;
            f.has_seed = true;
            state.features.push_back(std::move(f));

            GapMeasurement gm;
            gm.feat_idx = best_fi;
            gm.polarity = ext_pol;
            gm.has_extraction_pol = has_ext_pol;
            gm.refine = refined;
            gm.hits_poor_shape = hits_poor_shape;
            gm.sample_offsets.push_back(0);
            feat_to_meas[best_fi] = measurements.size();
            measurements.push_back(std::move(gm));

            seed_index.emplace(rec.precursor_mz, best_fi);
        }
        assignments[ri] = {static_cast<int32_t>(best_fi), "seeded"};
        stats.ms2_seeded_scans += 1;
    }

    // Build per-polarity RT schedules
    struct PolSched {
        std::vector<size_t> ids;
        size_t cursor = 0;
        std::vector<size_t> active_vec;
        std::unordered_map<size_t, size_t> active_pos;  // meas_idx -> pos in active_vec (O(1) erase)
        using EndPair = std::pair<double, size_t>;
        std::priority_queue<EndPair, std::vector<EndPair>, std::greater<EndPair>> ends;
    };
    std::unordered_map<int8_t, PolSched> schedules;
    for (int8_t pol : pols) {
        std::vector<size_t> ids;
        for (size_t i = 0; i < measurements.size(); ++i) {
            if (measurements[i].has_extraction_pol && measurements[i].polarity == pol) {
                ids.push_back(i);
            }
        }
        if (!ids.empty()) {
            std::stable_sort(ids.begin(), ids.end(), [&](size_t a, size_t b) {
                return state.features[measurements[a].feat_idx].rt_start <
                       state.features[measurements[b].feat_idx].rt_start;
            });
            schedules[pol].ids = std::move(ids);
        }
    }

    int64_t retained_values = 0;
    std::vector<double> smooth, sc1, sc2, wbuf, gbuf, scratch;
    std::vector<double> cmz, cy, cthr;

    auto finish_refined = [&](GapMeasurement& meas) {
        if (!meas.refine || meas.finalized) return;
        auto& feat = state.features[meas.feat_idx];
        const auto& eff = get_pol_cfg(feat.polarity, cfg_by_pol, default_cfg);
        refine_measurement_cpp(feat, meas, eff, opts.group_ions, state, smooth, sc1, sc2, wbuf, gbuf);
        impute_missing_height_cpp(feat, meas, eff);
        retained_values -= meas.retained_values;
        meas.retained_values = 0;
        meas.sample_rts.clear();
        meas.sample_offsets.clear();
        meas.sample_mz.clear();
        meas.sample_int.clear();
        meas.finalized = true;
    };

    std::vector<double> seed_radii(measurements.size(), 0.0);
    for (size_t i = 0; i < measurements.size(); ++i) {
        const auto& f = state.features[measurements[i].feat_idx];
        const auto& eff = get_pol_cfg(f.polarity, cfg_by_pol, default_cfg);
        seed_radii[i] = gapfill_radius_cpp(f.mz, eff);
    }

    if (!schedules.empty()) {
        stats.ms2_gapfill_passes = 1;
        const auto& ms1 = file.ms1;
        size_t n_scans = ms1.n_scans();

        std::vector<size_t> refine_ids, fixed_ids, ref_ids, dense_extra_ids;
        std::vector<double> ref_dists, dense_extra_dists;
        std::vector<double> ms1_scan_scratch, pcache_scan_scratch;
        ProfileScratch gap_prof_sc;

        for (size_t s = 0; s < n_scans; ++s) {
            int8_t pol = ms1.polarities[s];
            auto sit = schedules.find(pol);
            if (sit == schedules.end()) continue;
            auto& sch = sit->second;
            double scan_rt = ms1.rts[s];

            while (sch.cursor < sch.ids.size()) {
                size_t mi = sch.ids[sch.cursor];
                const auto& f = state.features[measurements[mi].feat_idx];
                if (f.rt_start > scan_rt) break;
                if (sch.active_pos.find(mi) == sch.active_pos.end()) {
                    sch.active_pos[mi] = sch.active_vec.size();
                    sch.active_vec.push_back(mi);
                }
                sch.ends.push({f.rt_end, mi});
                ++sch.cursor;
            }
            while (!sch.ends.empty() && sch.ends.top().first < scan_rt) {
                size_t exp = sch.ends.top().second;
                sch.ends.pop();
                auto ait = sch.active_pos.find(exp);
                if (ait != sch.active_pos.end()) {
                    size_t pos = ait->second;
                    size_t last = sch.active_vec.back();
                    sch.active_vec[pos] = last;
                    sch.active_pos[last] = pos;
                    sch.active_vec.pop_back();
                    sch.active_pos.erase(ait);
                }
                finish_refined(measurements[exp]);
            }
            if (sch.active_vec.empty()) continue;

            const auto& eff = get_pol_cfg(pol, cfg_by_pol, default_cfg);
            bool use_robust = (eff.noise_mode == 1 && eff.noise_estimator == 0);
            refine_ids.clear();
            fixed_ids.clear();
            for (size_t mi : sch.active_vec) {
                if (measurements[mi].refine) {
                    if (!measurements[mi].sampling_limit) refine_ids.push_back(mi);
                } else {
                    fixed_ids.push_back(mi);
                }
            }

            const double* smz = nullptr;
            const double* sy = nullptr;
            size_t sn = 0;
            ms1.read_scan(s, smz, sy, sn, ms1_scan_scratch);

            const double* raw_mz = smz;
            const double* raw_y = sy;
            size_t raw_n = sn;
            bool is_cent = (ms1.centroided[s] != 0);
            bool need_centroid = !is_cent && (!refine_ids.empty() || use_robust);
            if (need_centroid) {
                if (file.ensure_profile_cache(eff.noise_window_da, eff.profile_min_points, eff.profile_gap_factor)) {
                    const double* dummy_thr = nullptr;
                    file.profile_cache.data.read_record(s, raw_mz, raw_y, dummy_thr, raw_n, pcache_scan_scratch);
                } else {
                    profile_baseline_bins_cpp(smz, sy, sn, eff.noise_window_da,
                                              gap_prof_sc.base_raw, &gap_prof_sc.bin_scratch);
                    centroid_profile_cpp(smz, sy, gap_prof_sc.base_raw.data(), gap_prof_sc.base_raw.data(), sn,
                                         eff.profile_min_points, eff.profile_gap_factor,
                                         cmz, cy, cthr, &gap_prof_sc);
                    raw_mz = cmz.data();
                    raw_y = cy.data();
                    raw_n = cmz.size();
                }
            }

            bool is_dense_cent = (use_robust && (is_cent || need_centroid))
                                     ? scan_is_dense_cpp(raw_mz, raw_y, raw_n, eff.noise_window_da)
                                     : false;

            ref_ids.clear();
            ref_dists.clear();
            dense_extra_ids.clear();
            dense_extra_dists.clear();
            for (size_t mi : sch.active_vec) {
                auto& meas = measurements[mi];
                const auto& feat = state.features[meas.feat_idx];
                meas.scans += 1;
                double dist = std::abs(scan_rt - feat.seed_rt_seconds);
                bool need_ref = (meas.noise_refs.size() < 3 || dist <= meas.noise_refs.back().dist);
                if (need_ref) {
                    ref_ids.push_back(mi);
                    ref_dists.push_back(dist);
                }
                if (is_dense_cent) {
                    meas.dense_scans += 1;
                    if (meas.dense_refs.size() < 3 || dist <= meas.dense_refs.back().dist) {
                        if (!(is_cent && need_ref)) {
                            dense_extra_ids.push_back(mi);
                            dense_extra_dists.push_back(dist);
                        }
                    }
                }
            }

            int mode_code = (eff.noise_mode == 0)
                                ? -1
                                : (eff.noise_estimator == 0 ? 2 : (eff.noise_estimator == 2 ? 1 : 0));
            if (!ref_ids.empty()) {
                bool is_dense_raw_scan = is_cent
                                             ? is_dense_cent
                                             : (use_robust ? scan_is_dense_cpp(smz, sy, sn, eff.noise_window_da) : false);
                constexpr int64_t FAST_BINS = 64;
                double fast_bin_val[FAST_BINS];
                uint8_t fast_bin_ok[FAST_BINS];
                std::memset(fast_bin_ok, 0, sizeof(fast_bin_ok));
                std::unordered_map<int64_t, double> bin_cache;
                for (size_t k = 0; k < ref_ids.size(); ++k) {
                    size_t mi = ref_ids[k];
                    double dist = ref_dists[k];
                    double target = state.features[measurements[mi].feat_idx].mz;
                    double thr = eff.min_intensity;
                    if (mode_code >= 0) {
                        int64_t bkey = static_cast<int64_t>(std::floor(target / eff.noise_window_da));
                        if (bkey >= 0 && bkey < FAST_BINS) {
                            if (fast_bin_ok[bkey]) {
                                thr = fast_bin_val[bkey];
                            } else {
                                thr = regional_threshold_query_cpp(
                                    smz, sy, sn, target, eff.noise_window_da, eff.noise_fraction,
                                    eff.noise_min_neighbors, eff.min_intensity, mode_code,
                                    eff.noise_iterations, eff.noise_clip_sigma, eff.noise_sigma,
                                    is_dense_raw_scan, scratch
                                );
                                fast_bin_val[bkey] = thr;
                                fast_bin_ok[bkey] = 1;
                            }
                        } else {
                            auto bit = bin_cache.find(bkey);
                            if (bit != bin_cache.end()) {
                                thr = bit->second;
                            } else {
                                thr = regional_threshold_query_cpp(
                                    smz, sy, sn, target, eff.noise_window_da, eff.noise_fraction,
                                    eff.noise_min_neighbors, eff.min_intensity, mode_code,
                                    eff.noise_iterations, eff.noise_clip_sigma, eff.noise_sigma,
                                    is_dense_raw_scan, scratch
                                );
                                bin_cache.emplace(bkey, thr);
                            }
                        }
                    }
                    insert_top3_ref(measurements[mi].noise_refs, {dist, scan_rt, thr});
                    if (is_cent && is_dense_cent) {
                        auto& dt_list = measurements[mi].dense_refs;
                        if (dt_list.size() < 3 || dist <= dt_list.back().dist) {
                            insert_top3_ref(dt_list, {dist, scan_rt, thr});
                        }
                    }
                }
            }
            if (!dense_extra_ids.empty()) {
                constexpr int64_t FAST_BINS = 64;
                double fast_bin_val[FAST_BINS];
                uint8_t fast_bin_ok[FAST_BINS];
                std::memset(fast_bin_ok, 0, sizeof(fast_bin_ok));
                std::unordered_map<int64_t, double> bin_cache;
                for (size_t k = 0; k < dense_extra_ids.size(); ++k) {
                    size_t mi = dense_extra_ids[k];
                    double dist = dense_extra_dists[k];
                    double target = state.features[measurements[mi].feat_idx].mz;
                    double dthr = eff.min_intensity;
                    if (mode_code >= 0) {
                        int64_t bkey = static_cast<int64_t>(std::floor(target / eff.noise_window_da));
                        if (bkey >= 0 && bkey < FAST_BINS) {
                            if (fast_bin_ok[bkey]) {
                                dthr = fast_bin_val[bkey];
                            } else {
                                dthr = regional_threshold_query_cpp(
                                    raw_mz, raw_y, raw_n, target, eff.noise_window_da, eff.noise_fraction,
                                    eff.noise_min_neighbors, eff.min_intensity, mode_code,
                                    eff.noise_iterations, eff.noise_clip_sigma, eff.noise_sigma,
                                    true, scratch
                                );
                                fast_bin_val[bkey] = dthr;
                                fast_bin_ok[bkey] = 1;
                            }
                        } else {
                            auto bit = bin_cache.find(bkey);
                            if (bit != bin_cache.end()) {
                                dthr = bit->second;
                            } else {
                                dthr = regional_threshold_query_cpp(
                                    raw_mz, raw_y, raw_n, target, eff.noise_window_da, eff.noise_fraction,
                                    eff.noise_min_neighbors, eff.min_intensity, mode_code,
                                    eff.noise_iterations, eff.noise_clip_sigma, eff.noise_sigma,
                                    true, scratch
                                );
                                bin_cache.emplace(bkey, dthr);
                            }
                        }
                    }
                    insert_top3_ref(measurements[mi].dense_refs, {dist, scan_rt, dthr});
                }
            }

            for (size_t mi : refine_ids) {
                auto& meas = measurements[mi];
                double target = state.features[meas.feat_idx].mz;
                double rad = seed_radii[mi];
                size_t a = static_cast<size_t>(std::lower_bound(raw_mz, raw_mz + raw_n, target - rad) - raw_mz);
                size_t b = static_cast<size_t>(std::upper_bound(raw_mz, raw_mz + raw_n, target + rad) - raw_mz);
                int64_t span = static_cast<int64_t>(b - a);
                meas.sampled_values += span;
                if (span > 64 || meas.sampled_values > 100000 || meas.sample_rts.size() >= 10000) {
                    meas.sampling_limit = true;
                    retained_values -= meas.retained_values;
                    meas.retained_values = 0;
                    meas.sample_rts.clear();
                    meas.sample_offsets.clear();
                    meas.sample_mz.clear();
                    meas.sample_int.clear();
                } else {
                    meas.sample_rts.push_back(scan_rt);
                    meas.sample_mz.insert(meas.sample_mz.end(), raw_mz + a, raw_mz + b);
                    meas.sample_int.insert(meas.sample_int.end(), raw_y + a, raw_y + b);
                    meas.sample_offsets.push_back(static_cast<int64_t>(meas.sample_mz.size()));
                    meas.retained_values += span;
                    retained_values += span;
                    if (retained_values > stats.ms2_gapfill_peak_retained_values) {
                        stats.ms2_gapfill_peak_retained_values = retained_values;
                    }
                }
            }

            for (size_t mi : fixed_ids) {
                auto& meas = measurements[mi];
                auto& feat = state.features[meas.feat_idx];
                double target = feat.mz;
                double rad = seed_radii[mi];
                size_t a = static_cast<size_t>(std::lower_bound(smz, smz + sn, target - rad) - smz);
                size_t b = static_cast<size_t>(std::upper_bound(smz, smz + sn, target + rad) - smz);
                double val = 0.0;
                for (size_t j = a; j < b; ++j) if (sy[j] > val) val = sy[j];
                if (meas.has_prev_rt) {
                    double delta = scan_rt - meas.prev_rt;
                    if (delta <= eff.gapfill_max_gap_seconds) {
                        meas.area += delta * (meas.prev_int + val) * 0.5;
                    }
                }
                meas.has_prev_rt = true;
                meas.prev_rt = scan_rt;
                meas.prev_int = val;
                if (val > 0.0) {
                    feat.scan_count += 1;
                    double cur_h = feat.has_peak_height ? feat.peak_height : 0.0;
                    if (val > cur_h) {
                        feat.peak_height = val;
                        feat.has_peak_height = true;
                        feat.rt_apex = scan_rt;
                    }
                }
                meas.trace_y.push_back(val);
                meas.trace_t.push_back(scan_rt);
            }
        }
    }

    // Finalize measurements and classify MS1 quality (never delete non-empty MS2 features)
    for (auto& meas : measurements) {
        auto& feat = state.features[meas.feat_idx];
        const auto& eff = get_pol_cfg(feat.polarity, cfg_by_pol, default_cfg);
        if (meas.refine) {
            finish_refined(meas);
            classify_seeded_ms1_quality_cpp(feat, meas, eff, nullptr, nullptr, 0, gbuf);
            continue;
        }
        if (meas.scans > 0) {
            if (!std::isfinite(meas.area)) throw std::runtime_error("MS2-seeded MS1 peak area overflow");
            if (!feat.has_peak_height) {
                feat.peak_height = 0.0;
                feat.has_peak_height = true;
            }
            feat.peak_area = meas.area;
            feat.has_peak_area = true;
            feat.ms1_quant_status = (feat.scan_count > 0) ? 1 : 2;
            if (opts.group_ions && !meas.trace_y.empty()) {
                feat.trace_start = static_cast<int64_t>(state.trace_y.size());
                state.trace_y.insert(state.trace_y.end(), meas.trace_y.begin(), meas.trace_y.end());
                state.trace_t.insert(state.trace_t.end(), meas.trace_t.begin(), meas.trace_t.end());
                feat.trace_stop = static_cast<int64_t>(state.trace_y.size());
            }
            impute_missing_height_cpp(feat, meas, eff);
            classify_seeded_ms1_quality_cpp(
                feat, meas, eff,
                meas.trace_y.empty() ? nullptr : meas.trace_y.data(),
                meas.trace_t.empty() ? nullptr : meas.trace_t.data(),
                meas.trace_y.size(), gbuf
            );
        }
    }

    // merge_refined (exact match to gapfill_refinement.merge_refined)
    {
        std::vector<FeatureRecCpp> retained;
        retained.reserve(state.features.size());
        std::vector<int32_t> mapping(state.features.size(), -1);
        for (size_t i = 0; i < first_feature; ++i) {
            mapping[i] = static_cast<int32_t>(i);
            retained.push_back(std::move(state.features[i]));
        }
        std::set<std::pair<double, size_t>> peak_idx, fb_idx;
        for (size_t oi = first_feature; oi < state.features.size(); ++oi) {
            auto& feat = state.features[oi];
            const auto& eff = get_pol_cfg(feat.polarity, cfg_by_pol, default_cfg);
            double rad = gapfill_radius_cpp(feat.mz, eff);
            double apex_tol = std::max(1e-6, eff.ms2_rt_tolerance);
            size_t match_j = std::numeric_limits<size_t>::max();
            if (feat.gapfill_status == 1 && feat.polarity != POL_UNKNOWN) {
                auto lo = peak_idx.lower_bound({feat.mz - rad, 0});
                auto hi = peak_idx.upper_bound({feat.mz + rad, std::numeric_limits<size_t>::max()});
                for (auto it = lo; it != hi; ++it) {
                    size_t j = it->second;
                    const auto& prev = retained[j];
                    if (prev.polarity == feat.polarity &&
                        std::abs(prev.rt_apex - feat.rt_apex) <= apex_tol &&
                        prev.rt_start - eff.ms2_rt_tolerance <= feat.seed_rt_seconds &&
                        feat.seed_rt_seconds <= prev.rt_end + eff.ms2_rt_tolerance &&
                        feat.rt_start - eff.ms2_rt_tolerance <= prev.seed_rt_seconds &&
                        prev.seed_rt_seconds <= feat.rt_end + eff.ms2_rt_tolerance) {
                        if (j < match_j) match_j = j;
                    }
                }
            } else if (feat.gapfill_status != 3 && feat.gapfill_status != 10) {
                double ms2_tol = lookup_radius(
                    feat.mz, eff.ms2_mz_tolerance_da, eff.ms2_mz_tolerance_ppm, eff.regions, 1
                );
                auto lo = fb_idx.lower_bound({feat.mz - ms2_tol, 0});
                auto hi = fb_idx.upper_bound({feat.mz + ms2_tol, std::numeric_limits<size_t>::max()});
                for (auto it = lo; it != hi; ++it) {
                    size_t j = it->second;
                    const auto& prev = retained[j];
                    if (prev.polarity == feat.polarity &&
                        prev.gapfill_status == feat.gapfill_status &&
                        prev.has_seed && feat.has_seed &&
                        std::abs(prev.seed_rt_seconds - feat.seed_rt_seconds) <= eff.ms2_seed_rt_tolerance) {
                        if (j < match_j) match_j = j;
                    }
                }
            }
            if (match_j != std::numeric_limits<size_t>::max()) {
                mapping[oi] = static_cast<int32_t>(match_j);
            } else {
                size_t ni = retained.size();
                mapping[oi] = static_cast<int32_t>(ni);
                if (feat.gapfill_status == 1 && feat.polarity != POL_UNKNOWN) {
                    peak_idx.emplace(feat.mz, ni);
                } else if (feat.gapfill_status != 3 && feat.gapfill_status != 10) {
                    fb_idx.emplace(feat.mz, ni);
                }
                retained.push_back(std::move(feat));
            }
        }
        state.features.swap(retained);
        for (auto& asg : assignments) {
            if (asg.feature_idx >= 0) asg.feature_idx = mapping[static_cast<size_t>(asg.feature_idx)];
        }
    }

    int64_t seeded_scans = 0;
    for (const auto& a : assignments) {
        if (a.feature_idx >= 0 && a.reason == "seeded") ++seeded_scans;
    }
    stats.ms2_seeded_scans = seeded_scans;
    stats.ms2_seeded_features = static_cast<int64_t>(state.features.size() - first_feature);
    int64_t total_sp = 0;
    for (const auto& m : measurements) total_sp += m.scans;
    stats.ms2_gapfill_sample_points = total_sp;
    for (size_t i = first_feature; i < state.features.size(); ++i) {
        stats.ms2_gapfill_status_counts[quant_status_str(state.features[i].ms1_quant_status)] += 1;
    }
    apply_ms2_assignments_cpp(file.ms2_peaks, state, records, assignments, opts, stats);
    if (!bleed_seed_index.empty()) {
        for (size_t i = first_feature; i < state.features.size(); ++i) {
            auto& f = state.features[i];
            if (f.ms1_quant_status == 10 && f.best_ms2_record_idx >= 0) {
                double brt = records[static_cast<size_t>(f.best_ms2_record_idx)].rt;
                if (std::isfinite(brt)) f.rt_apex = brt;
            }
        }
    }
}

// ============================================================================
// Step 4: Dual-Step (+1/z, +2/z) DAG Isotope + Adduct/NL/ISF Grouping
// ============================================================================

struct FastEicQuerier {
    std::unordered_map<int8_t, std::vector<int32_t>> scan_stamp_by_pol;
    std::unordered_map<int8_t, std::vector<int32_t>> scan_pos_by_pol;
    std::unordered_map<int8_t, int32_t> stamp_by_pol;
    int8_t cur_pol = POL_UNKNOWN;
    int32_t cur_stamp = 0;
    size_t cur_anchor_idx = std::numeric_limits<size_t>::max();
    std::vector<int32_t> cur_scan_idxs;  // length m; -1 if trace time not found in post_ms1

    void init_pols(std::unordered_map<int8_t, PostFilterPol>& post_ms1, int n_threads) {
        for (auto& kv : post_ms1) {
            kv.second.build_mz_index(n_threads);
            size_t ns = kv.second.scan_rts.size();
            scan_stamp_by_pol[kv.first].assign(ns, 0);
            scan_pos_by_pol[kv.first].assign(ns, 0);
            stamp_by_pol[kv.first] = 0;
        }
    }

    void prepare_anchor(
        size_t anchor_idx, int8_t pol, const double* times, size_t m,
        const PostFilterPol& pf
    ) {
        if (cur_anchor_idx == anchor_idx && cur_pol == pol) return;
        cur_anchor_idx = anchor_idx;
        cur_pol = pol;
        auto& stamps = scan_stamp_by_pol[pol];
        auto& pos = scan_pos_by_pol[pol];
        int32_t& st = stamp_by_pol[pol];
        if (++st == 0) {
            std::fill(stamps.begin(), stamps.end(), 0);
            st = 1;
        }
        cur_stamp = st;
        cur_scan_idxs.resize(m);
        const auto& rts = pf.scan_rts;
        size_t ns = rts.size();
        for (size_t k = 0; k < m; ++k) {
            auto it = std::lower_bound(rts.begin(), rts.end(), times[k]);
            if (it != rts.end() && *it == times[k]) {
                int32_t sc = static_cast<int32_t>(it - rts.begin());
                cur_scan_idxs[k] = sc;
                if (stamps[sc] != st) {
                    stamps[sc] = st;
                    pos[sc] = static_cast<int32_t>(k);
                }
            } else {
                cur_scan_idxs[k] = -1;
            }
        }
        (void)ns;
    }

    // O(log N + hits) mathematically exact EIC extraction over compact in-place sorted PostFilterPol!
    void query_eic(
        const PostFilterPol& pf, double partner_mz, double eic_tol, size_t m, std::vector<double>& out_y
    ) const {
        out_y.assign(m, 0.0);
        size_t n_pts = pf.pts.size();
        if (n_pts == 0 || m == 0) return;
        const SortedPt* spts = pf.pts.data();
        const SortedPt* it0 = std::lower_bound(
            spts, spts + n_pts, partner_mz - eic_tol, [](const SortedPt& p, double v) { return p.mz < v; }
        );
        const SortedPt* it1 = std::upper_bound(
            it0, spts + n_pts, partner_mz + eic_tol, [](double v, const SortedPt& p) { return v < p.mz; }
        );
        if (it0 >= it1) return;

        const auto& stamps = scan_stamp_by_pol.at(cur_pol);
        const auto& pos = scan_pos_by_pol.at(cur_pol);
        int32_t st = cur_stamp;
        for (const SortedPt* p = it0; p < it1; ++p) {
            int32_t sc = p->scan;
            if (stamps[sc] == st) {
                int32_t slot = pos[sc];
                if (p->intensity > out_y[slot]) out_y[slot] = p->intensity;
            }
        }
    }
};

static std::pair<int, double> trace_correlation_cpp(
    const double* ya, const double* ta, size_t na,
    const double* yb, const double* tb, size_t nb,
    std::vector<double>& buf_x, std::vector<double>& buf_y
) {
    // Intersect sorted unique acquisition times (traces are strictly sorted in time)
    buf_x.clear();
    buf_y.clear();
    size_t ia = 0, ib = 0;
    while (ia < na && ib < nb) {
        if (ta[ia] < tb[ib]) ++ia;
        else if (tb[ib] < ta[ia]) ++ib;
        else {
            buf_x.push_back(ya[ia]);
            buf_y.push_back(yb[ib]);
            ++ia; ++ib;
        }
    }
    int n_pos = 0;
    double r = pearson_pos_f64(buf_x.data(), buf_y.data(), buf_x.size(), n_pos);
    return {n_pos, r};
}

static void group_ions_cpp(
    const DecodedFile& file,
    ExtractedState& state,
    const std::vector<MS2RecordRec>& records,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg,
    const PipelineRunOptions& opts,
    PostProcessStats& stats,
    int n_threads
) {
    stats.adduct_relations = 0;
    stats.neutral_loss_relations = 0;
    stats.isf_relations = 0;
    stats.isotope_relations = 0;
    stats.ion_groups = 0;

    size_t n = state.features.size();
    if (n == 0) return;

    FastEicQuerier querier;
    querier.init_pols(state.post_ms1, n_threads);

    std::vector<double> masses(n), apices(n), heights(n);
    std::vector<int8_t> pols(n);
    std::vector<uint8_t> observed(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& f = state.features[i];
        masses[i] = f.mz;
        apices[i] = f.rt_apex;
        heights[i] = f.has_peak_height ? f.peak_height : 0.0;
        pols[i] = f.polarity;
        observed[i] = (f.scan_count >= 3 && f.ms1_quant_status != 9 && f.ms1_quant_status != 10) ? 1 : 0;
    }

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return heights[a] > heights[b];
    });
    std::vector<size_t> priority(n);
    for (size_t k = 0; k < n; ++k) priority[order[k]] = k;

    std::vector<size_t> sorted_ids(n);
    std::iota(sorted_ids.begin(), sorted_ids.end(), 0);
    std::stable_sort(sorted_ids.begin(), sorted_ids.end(), [&](size_t a, size_t b) {
        return masses[a] < masses[b];
    });
    std::vector<double> sorted_masses(n);
    for (size_t k = 0; k < n; ++k) sorted_masses[k] = masses[sorted_ids[k]];

    auto diff_tolerance = [&](double mz_val, int8_t pol) -> double {
        const auto& eff = get_pol_cfg(pol, cfg_by_pol, default_cfg);
        if (eff.is_tuned) {
            return std::sqrt(2.0) * lookup_radius(mz_val, eff.mz_tolerance_da, eff.mz_tolerance_ppm, eff.regions, 0);
        }
        return std::max(eff.group_mz_tolerance_da, mz_val * eff.group_mz_tolerance_ppm * 1e-6);
    };

    std::vector<double> eic_y, buf_x, buf_y;
    auto eic_corr_pair = [&](size_t u, size_t v, bool include_full) -> std::pair<int, double> {
        const auto& fu = state.features[u];
        const auto& fv = state.features[v];
        size_t nu = static_cast<size_t>(fu.trace_stop - fu.trace_start);
        size_t nv = static_cast<size_t>(fv.trace_stop - fv.trace_start);
        size_t anc = (heights[u] >= heights[v]) ? u : v;
        size_t prt = (anc == u) ? v : u;
        const auto& fa = state.features[anc];
        size_t m = static_cast<size_t>(fa.trace_stop - fa.trace_start);
        if (m < 3) return {0, std::numeric_limits<double>::quiet_NaN()};
        const double* times = state.trace_t.data() + fa.trace_start;
        const double* x = state.trace_y.data() + fa.trace_start;
        auto pit = state.post_ms1.find(fa.polarity);
        int n_pos = 0;
        double r_pos = std::numeric_limits<double>::quiet_NaN();
        double r_full = std::numeric_limits<double>::quiet_NaN();
        if (pit != state.post_ms1.end()) {
            const auto& eff = get_pol_cfg(fa.polarity, cfg_by_pol, default_cfg);
            double eic_tol = std::max(
                eff.group_eic_mz_tolerance_da,
                lookup_radius(masses[prt], eff.mz_tolerance_da, eff.mz_tolerance_ppm, eff.regions, 0)
            );
            querier.prepare_anchor(anc, fa.polarity, times, m, pit->second);
            querier.query_eic(pit->second, masses[prt], eic_tol, m, eic_y);
            r_pos = pearson_pos_f64(x, eic_y.data(), m, n_pos);
            if (include_full && n_pos >= 3) {
                r_full = pearson_full_f64(x, eic_y.data(), m);
            }
        }
        int best_n = n_pos;
        double best_r = (n_pos >= 3 && std::isfinite(r_pos)) ? r_pos : -1.0;
        if (include_full && n_pos >= 3 && std::isfinite(r_full) && r_full > best_r) {
            best_r = r_full;
        }
        if ((fu.feature_origin == 1 || fv.feature_origin == 1) && nu >= 3 && nv >= 3) {
            auto tr = trace_correlation_cpp(
                state.trace_y.data() + fu.trace_start, state.trace_t.data() + fu.trace_start, nu,
                state.trace_y.data() + fv.trace_start, state.trace_t.data() + fv.trace_start, nv,
                buf_x, buf_y
            );
            if (tr.first >= 3 && std::isfinite(tr.second) && (best_n < 3 || tr.second > best_r)) {
                best_n = tr.first;
                best_r = tr.second;
            }
        }
        if (best_n < 3) return {best_n, std::numeric_limits<double>::quiet_NaN()};
        return {best_n, best_r};
    };

    // ---- Stage 1: Dual-step (+1/z, +2/z) DAG isotope discovery ----
    struct EnvMember {
        size_t node;
        int step;
        int charge;
        double corr;
        bool has_corr;
        int n_pos;
        double target_mz;
    };
    std::unordered_map<size_t, std::vector<EnvMember>> envelopes;
    std::unordered_map<size_t, size_t> iso_child_root;
    std::unordered_map<size_t, int> charge_of;

    std::vector<uint8_t> in_rem(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if ((pols[i] == POL_POSITIVE || pols[i] == POL_NEGATIVE) &&
            state.features[i].scan_count >= 3 && heights[i] > 0.0 &&
            state.features[i].ms1_quant_status != 9 && state.features[i].ms1_quant_status != 10) {
            in_rem[i] = 1;
        }
    }

    double iso_corr_z1 = std::min(0.80, opts.group_min_correlation);

    struct DagEdge {
        size_t u, v;
        int step;
        double corr;
        int n_pos;
        double dm_err;
    };

    for (int z : {3, 2, 1}) {
        std::vector<DagEdge> edges;
        double min_neutral = (z == 3) ? 450.0 : (z == 2) ? 200.0 : 0.0;
        double min_corr = (z > 1) ? std::max(0.88, opts.group_min_correlation) : iso_corr_z1;
        double b1_lo = (z == 1) ? 0.9963 : 0.9980;
        double b1_hi = (z == 1) ? 1.0043 : 1.0045;
        double b2_lo = 1.9950, b2_hi = 2.0070;

        for (size_t u = 0; u < n; ++u) {
            if (!in_rem[u]) continue;
            double mz_u = masses[u];
            if (z > 1 && z * mz_u < min_neutral) continue;
            int8_t pol = pols[u];
            const auto& eff = get_pol_cfg(pol, cfg_by_pol, default_cfg);
            double dtol = diff_tolerance(mz_u, pol);
            double eps = (z > 1) ? std::min(dtol / z, 0.006 / z) : dtol;
            double rt_tol = (z > 1) ? std::min(eff.group_rt_tolerance, 1.5) : eff.group_rt_tolerance;
            double max_r1 = std::max(0.0015 * (z * mz_u) + 0.35, (z == 1) ? 1.1 : 0.0);
            double min_r1 = (z > 1) ? 0.02 : 0.0;

            // Step +1/z
            double lo1 = mz_u + b1_lo / z - eps;
            double hi1 = mz_u + b1_hi / z + eps;
            size_t i0 = static_cast<size_t>(std::lower_bound(sorted_masses.begin(), sorted_masses.end(), lo1) - sorted_masses.begin());
            size_t i1 = static_cast<size_t>(std::upper_bound(sorted_masses.begin(), sorted_masses.end(), hi1) - sorted_masses.begin());
            for (size_t idx = i0; idx < i1; ++idx) {
                size_t v = sorted_ids[idx];
                if (v == u || !in_rem[v] || pols[v] != pol) continue;
                if (std::abs(apices[v] - apices[u]) > rt_tol) continue;
                double ratio = heights[v] / heights[u];
                if (!(ratio >= min_r1 && ratio <= max_r1)) continue;
                auto pr = eic_corr_pair(u, v, true);
                if (pr.first >= 3 && std::isfinite(pr.second) && pr.second >= min_corr) {
                    double dm_err = std::abs((masses[v] - mz_u) - C13_DELTA / z);
                    edges.push_back({u, v, 1, pr.second, pr.first, dm_err});
                }
            }

            // Step +2/z
            double lo2 = mz_u + b2_lo / z - eps;
            double hi2 = mz_u + std::min(b2_hi / z + eps, 2.0110 / z);
            size_t j0 = static_cast<size_t>(std::lower_bound(sorted_masses.begin(), sorted_masses.end(), lo2) - sorted_masses.begin());
            size_t j1 = static_cast<size_t>(std::upper_bound(sorted_masses.begin(), sorted_masses.end(), hi2) - sorted_masses.begin());
            for (size_t idx = j0; idx < j1; ++idx) {
                size_t v = sorted_ids[idx];
                if (v == u || !in_rem[v] || pols[v] != pol) continue;
                if (std::abs(apices[v] - apices[u]) > rt_tol) continue;
                double ratio = heights[v] / heights[u];
                if (ratio > 6.0) continue;
                auto pr = eic_corr_pair(u, v, true);
                if (pr.first >= 3 && std::isfinite(pr.second) && pr.second >= min_corr) {
                    double dm = masses[v] - mz_u;
                    double dm_err = std::min(
                        std::min(std::abs(dm - 1.995796 / z), std::abs(dm - 1.997050 / z)),
                        std::min(std::abs(dm - 1.997954 / z),
                                 std::min(std::abs(dm - 2.004245 / z), std::abs(dm - (2.0 * C13_DELTA) / z)))
                    );
                    edges.push_back({u, v, 2, pr.second, pr.first, dm_err});
                }
            }
        }
        if (edges.empty()) continue;

        if (z > 1) {
            std::unordered_set<size_t> step1_nodes;
            for (const auto& e : edges) {
                if (e.step == 1) { step1_nodes.insert(e.u); step1_nodes.insert(e.v); }
            }
            std::vector<DagEdge> filt;
            for (const auto& e : edges) {
                if (step1_nodes.count(e.u) || step1_nodes.count(e.v)) filt.push_back(e);
            }
            edges.swap(filt);
            if (edges.empty()) continue;
        }

        std::unordered_map<size_t, std::vector<size_t>> adj;
        std::unordered_map<size_t, std::vector<const DagEdge*>> out_adj;
        std::vector<size_t> nodes_in_graph;
        std::unordered_set<size_t> node_set;
        for (const auto& e : edges) {
            adj[e.u].push_back(e.v);
            adj[e.v].push_back(e.u);
            out_adj[e.u].push_back(&e);
            if (node_set.insert(e.u).second) nodes_in_graph.push_back(e.u);
            if (node_set.insert(e.v).second) nodes_in_graph.push_back(e.v);
        }
        std::sort(nodes_in_graph.begin(), nodes_in_graph.end(), [&](size_t a, size_t b) {
            if (masses[a] != masses[b]) return masses[a] < masses[b];
            return a < b;
        });

        std::unordered_set<size_t> visited;
        for (size_t start : nodes_in_graph) {
            if (visited.count(start)) continue;
            std::vector<size_t> comp, stk{start};
            visited.insert(start);
            while (!stk.empty()) {
                size_t cur = stk.back();
                stk.pop_back();
                comp.push_back(cur);
                for (size_t nxt : adj[cur]) {
                    if (visited.insert(nxt).second) stk.push_back(nxt);
                }
            }
            std::unordered_set<size_t> uncommitted(comp.begin(), comp.end());
            while (true) {
                std::unordered_map<size_t, int> in_deg;
                std::vector<size_t> has_out;
                std::unordered_set<size_t> has_out_set;
                for (size_t u : uncommitted) {
                    auto oit = out_adj.find(u);
                    if (oit == out_adj.end()) continue;
                    for (const auto* ep : oit->second) {
                        if (uncommitted.count(ep->v)) {
                            if (has_out_set.insert(u).second) has_out.push_back(u);
                            in_deg[ep->v] += 1;
                        }
                    }
                }
                if (has_out.empty()) break;
                std::vector<size_t> root_cands;
                for (size_t u : has_out) if (in_deg[u] == 0) root_cands.push_back(u);
                if (root_cands.empty()) root_cands = has_out;
                size_t root = root_cands[0];
                for (size_t k = 1; k < root_cands.size(); ++k) {
                    size_t c = root_cands[k];
                    bool better = (masses[c] != masses[root]) ? (masses[c] < masses[root])
                                : (heights[c] != heights[root]) ? (heights[c] > heights[root])
                                                                : (c < root);
                    if (better) root = c;
                }

                struct StepBest {
                    double r, neg_rt, neg_dm, h;
                    size_t node;
                    int n_pos;
                    double target_mz;
                    int edge_step;
                };
                std::map<int, size_t> step_node;
                step_node[0] = root;
                std::unordered_set<size_t> committed{root};
                std::map<int, StepBest> best_for_step;
                int step = 0;
                while (true) {
                    if (step > 0) {
                        auto bit = best_for_step.find(step);
                        if (bit != best_for_step.end() && !committed.count(bit->second.node)) {
                            step_node[step] = bit->second.node;
                            committed.insert(bit->second.node);
                        }
                    }
                    auto sit = step_node.find(step);
                    if (sit != step_node.end()) {
                        size_t u = sit->second;
                        auto oit = out_adj.find(u);
                        if (oit != out_adj.end()) {
                            for (const auto* ep : oit->second) {
                                size_t v = ep->v;
                                if (!uncommitted.count(v) || committed.count(v)) continue;
                                int step_v = step + ep->step;
                                if (step_v >= 2) {
                                    if ((masses[v] - masses[root]) > step_v * 1.0055 / z) continue;
                                    auto p2 = step_node.find(step_v - 2);
                                    if (p2 != step_node.end() && (masses[v] - masses[p2->second]) > 2.0110 / z)
                                        continue;
                                }
                                double nr_val = ep->corr;
                                double neg_rt = -std::abs(apices[v] - apices[u]);
                                double neg_dm = -ep->dm_err;
                                double hv = heights[v];
                                auto prev_it = best_for_step.find(step_v);
                                bool win = (prev_it == best_for_step.end());
                                if (!win) {
                                    const auto& p = prev_it->second;
                                    if (nr_val != p.r) win = nr_val > p.r;
                                    else if (neg_rt != p.neg_rt) win = neg_rt > p.neg_rt;
                                    else if (neg_dm != p.neg_dm) win = neg_dm > p.neg_dm;
                                    else if (hv != p.h) win = hv > p.h;
                                    else win = v < p.node;
                                }
                                if (win) {
                                    double tmz = masses[root] + step_v * (C13_DELTA / z);
                                    best_for_step[step_v] = {nr_val, neg_rt, neg_dm, hv, v, ep->n_pos, tmz, ep->step};
                                }
                            }
                        }
                    }
                    ++step;
                    if (!best_for_step.count(step) && !best_for_step.count(step + 1)) break;
                }

                std::vector<EnvMember> members;
                bool has_step1 = false;
                for (const auto& kv : step_node) {
                    if (kv.first > 0) {
                        const auto& bf = best_for_step[kv.first];
                        if (bf.edge_step == 1) has_step1 = true;
                        members.push_back({kv.second, kv.first, z, bf.r, true, bf.n_pos, bf.target_mz});
                    }
                }
                if (members.empty() || (z > 1 && !has_step1)) {
                    uncommitted.erase(root);
                    continue;
                }
                envelopes[root] = members;
                charge_of[root] = z;
                in_rem[root] = 0;
                uncommitted.erase(root);
                for (const auto& mb : members) {
                    iso_child_root[mb.node] = root;
                    charge_of[mb.node] = mb.charge;
                    in_rem[mb.node] = 0;
                    uncommitted.erase(mb.node);
                }
            }
        }
    }

    // ---- Stage 1b: Strictly leaf-only absorption of weak ms2_seeded (scan_count < 3) ----
    struct ParentInfo { size_t root; int step; int z; };
    std::unordered_map<size_t, ParentInfo> parent_info;
    std::map<std::pair<size_t, int>, size_t> root_step_node;
    std::set<std::pair<size_t, int>> occupied_steps;
    for (const auto& kv : envelopes) {
        size_t r = kv.first;
        int zr = charge_of[r];
        parent_info[r] = {r, 0, zr};
        root_step_node[{r, 0}] = r;
        for (const auto& mb : kv.second) {
            parent_info[mb.node] = {r, mb.step, mb.charge};
            root_step_node[{r, mb.step}] = mb.node;
            occupied_steps.insert({r, mb.step});
        }
    }
    for (size_t u = 0; u < n; ++u) {
        if (in_rem[u]) {
            parent_info[u] = {u, 0, 1};
            root_step_node[{u, 0}] = u;
        }
    }
    if (!parent_info.empty()) {
        std::vector<size_t> parent_ids;
        parent_ids.reserve(parent_info.size());
        for (const auto& kv : parent_info) parent_ids.push_back(kv.first);
        std::sort(parent_ids.begin(), parent_ids.end(), [&](size_t a, size_t b) {
            if (masses[a] != masses[b]) return masses[a] < masses[b];
            return a < b;
        });
        std::vector<double> parent_masses(parent_ids.size());
        for (size_t i = 0; i < parent_ids.size(); ++i) parent_masses[i] = masses[parent_ids[i]];

        struct LeafSlot {
            double neg_rt, neg_dm, hu;
            size_t root, v, parent_u;
            int z;
        };
        std::map<std::pair<size_t, int>, LeafSlot> best_leaf_for_slot;
        for (size_t v = 0; v < n; ++v) {
            if (iso_child_root.count(v) || envelopes.count(v)) continue;
            const auto& fv = state.features[v];
            int8_t pol = pols[v];
            if ((pol != POL_POSITIVE && pol != POL_NEGATIVE) ||
                fv.feature_origin != 1 || fv.scan_count >= 3 || fv.ms1_quant_status == 10) {
                continue;
            }
            const auto& eff = get_pol_cfg(pol, cfg_by_pol, default_cfg);
            double v_mz = masses[v], v_rt = apices[v], v_h = heights[v];
            double ms2_tol = std::min(
                0.005, lookup_radius(v_mz, eff.ms2_mz_tolerance_da, eff.ms2_mz_tolerance_ppm, eff.regions, 1)
            );
            double rt_pad = std::max(eff.ms2_rt_tolerance, 1.0);
            size_t i0 = static_cast<size_t>(std::lower_bound(parent_masses.begin(), parent_masses.end(), v_mz - 2.03) - parent_masses.begin());
            size_t i1 = static_cast<size_t>(std::upper_bound(parent_masses.begin(), parent_masses.end(), v_mz - 0.30) - parent_masses.begin());
            bool has_best = false;
            LeafSlot best{};
            int best_step = 0;
            for (size_t idx = i0; idx < i1; ++idx) {
                size_t u = parent_ids[idx];
                if (pols[u] != pol) continue;
                const auto& pi = parent_info[u];
                int z = pi.z;
                double rt_tol = (z > 1) ? std::min(eff.group_rt_tolerance, 1.5) : eff.group_rt_tolerance;
                const auto& fu = state.features[u];
                if (std::abs(v_rt - apices[u]) > rt_tol) continue;
                if (!(fu.rt_start - rt_pad <= v_rt && v_rt <= fu.rt_end + rt_pad)) continue;
                double dtol = diff_tolerance(masses[u], pol);
                double eps = (z > 1) ? std::min(std::max(dtol, ms2_tol) / z, 0.005 / z) : std::max(dtol, ms2_tol);
                double dm = v_mz - masses[u];
                double b1_lo = (z == 1) ? 0.9963 : 0.9980;
                double b1_hi = (z == 1) ? 1.0043 : 1.0045;
                int step_v = 0;
                double dm_err = 0.0;
                if (dm >= b1_lo / z - eps && dm <= std::min(b1_hi / z + eps, 1.0055 / z)) {
                    int cs = pi.step + 1;
                    if (occupied_steps.count({pi.root, cs})) continue;
                    if (cs >= 2) {
                        if ((v_mz - masses[pi.root]) > cs * 1.0055 / z) continue;
                        auto p2 = root_step_node.find({pi.root, cs - 2});
                        if (p2 != root_step_node.end() && (v_mz - masses[p2->second]) > 2.0110 / z) continue;
                    }
                    double max_r1 = std::min(1.0, 0.0015 * (z * masses[u]) + 0.35);
                    if (v_h > 0.0 && v_h > heights[u] * max_r1) continue;
                    step_v = cs;
                    dm_err = std::abs(dm - C13_DELTA / z);
                } else if (dm >= 1.9950 / z - eps && dm <= std::min(2.0070 / z + eps, 2.0110 / z)) {
                    int cs = pi.step + 2;
                    if (occupied_steps.count({pi.root, cs})) continue;
                    if (cs >= 2) {
                        if ((v_mz - masses[pi.root]) > cs * 1.0055 / z) continue;
                        auto p2 = root_step_node.find({pi.root, cs - 2});
                        if (p2 != root_step_node.end() && (v_mz - masses[p2->second]) > 2.0110 / z) continue;
                    }
                    if (v_h > 0.0 && v_h > heights[u]) continue;
                    step_v = cs;
                    dm_err = std::min(
                        std::min(std::abs(dm - 1.995796 / z), std::abs(dm - 1.997050 / z)),
                        std::min(std::abs(dm - 1.997954 / z),
                                 std::min(std::abs(dm - 2.004245 / z), std::abs(dm - (2.0 * C13_DELTA) / z)))
                    );
                } else {
                    continue;
                }
                LeafSlot cand{-std::abs(v_rt - apices[u]), -dm_err, heights[u], pi.root, v, u, z};
                bool win = !has_best;
                if (!win) {
                    if (cand.neg_rt != best.neg_rt) win = cand.neg_rt > best.neg_rt;
                    else if (cand.neg_dm != best.neg_dm) win = cand.neg_dm > best.neg_dm;
                    else if (cand.hu != best.hu) win = cand.hu > best.hu;
                    else win = cand.root < best.root;
                }
                if (win) { best = cand; best_step = step_v; has_best = true; }
            }
            if (!has_best) continue;
            auto slot = std::make_pair(best.root, best_step);
            auto prev_it = best_leaf_for_slot.find(slot);
            bool swin = (prev_it == best_leaf_for_slot.end());
            if (!swin) {
                const auto& p = prev_it->second;
                if (best.neg_rt != p.neg_rt) swin = best.neg_rt > p.neg_rt;
                else if (best.neg_dm != p.neg_dm) swin = best.neg_dm > p.neg_dm;
                else if (best.hu != p.hu) swin = best.hu > p.hu;
                else if (best.root != p.root) swin = best.root < p.root;
                else swin = best.v < p.v;
            }
            if (swin) best_leaf_for_slot[slot] = best;
        }
        for (const auto& kv : best_leaf_for_slot) {
            size_t root_idx = kv.first.first;
            int step_v = kv.first.second;
            const auto& sl = kv.second;
            const auto& fv = state.features[sl.v];
            const auto& fu = state.features[sl.parent_u];
            int n_pos = 0;
            if (fv.scan_count > 0 && fv.trace_stop > fv.trace_start && fu.trace_stop > fu.trace_start) {
                const double* tu = state.trace_t.data() + fu.trace_start;
                const double* yu = state.trace_y.data() + fu.trace_start;
                size_t nu = static_cast<size_t>(fu.trace_stop - fu.trace_start);
                const double* tv = state.trace_t.data() + fv.trace_start;
                const double* yv = state.trace_y.data() + fv.trace_start;
                size_t nv = static_cast<size_t>(fv.trace_stop - fv.trace_start);
                size_t ia = 0, ib = 0;
                while (ia < nu && ib < nv) {
                    if (tu[ia] < tv[ib]) ++ia;
                    else if (tv[ib] < tu[ia]) ++ib;
                    else {
                        if (yu[ia] > 0.0 && yv[ib] > 0.0) ++n_pos;
                        ++ia; ++ib;
                    }
                }
            }
            double tmz = masses[root_idx] + step_v * (C13_DELTA / sl.z);
            envelopes[root_idx].push_back({sl.v, step_v, sl.z, 0.0, false, n_pos, tmz});
            iso_child_root[sl.v] = root_idx;
            charge_of[sl.v] = sl.z;
            if (!charge_of.count(root_idx)) charge_of[root_idx] = sl.z;
        }
    }

    // ---- Stage 2: Adducts, Neutral Losses, and MS2-Supported ISF ----
    std::vector<AdductRuleCpp> rules_pos, rules_neg;
    for (const auto& r : opts.adducts) {
        if (r.polarity() == POL_POSITIVE && r.name != opts.default_pos.name) rules_pos.push_back(r);
        else if (r.polarity() == POL_NEGATIVE && r.name != opts.default_neg.name) rules_neg.push_back(r);
    }

    // Initialize default labels
    for (size_t i = 0; i < n; ++i) {
        auto& f = state.features[i];
        if (f.polarity == POL_POSITIVE || f.polarity == POL_NEGATIVE) {
            const auto& base = (f.polarity == POL_POSITIVE) ? opts.default_pos : opts.default_neg;
            auto cit = charge_of.find(i);
            int z = (cit != charge_of.end()) ? cit->second : std::abs(base.charge);
            f.charge = z;
            if (z > 1) {
                f.adduct = (f.polarity == POL_POSITIVE)
                               ? ("[M+" + std::to_string(z) + "H]" + std::to_string(z) + "+")
                               : ("[M-" + std::to_string(z) + "H]" + std::to_string(z) + "-");
            } else {
                f.adduct = base.name;
            }
            f.group_id = 0;
            f.isotope_state = "M+0";
            f.is_isotope = 0;
            f.is_in_source_fragment = opts.group_isf ? 0 : -1;
        } else {
            f.adduct.clear();
            f.charge = 0;
            f.group_id = 0;
            f.isotope_state.clear();
            f.is_isotope = -1;
            f.is_in_source_fragment = -1;
        }
    }

    std::vector<int64_t> assigned_epoch(n, -1);
    int64_t epoch = 0;
    std::vector<std::vector<IonRelationCpp>> links(n);
    std::vector<int32_t> parent_of(n, -1);
    std::unordered_map<size_t, std::vector<size_t>> children_isotopes;

    auto remove_pair_links = [&](size_t a, size_t b) {
        int32_t bid = static_cast<int32_t>(b + 1);
        int32_t aid = static_cast<int32_t>(a + 1);
        auto& la = links[a];
        la.erase(std::remove_if(la.begin(), la.end(), [&](const IonRelationCpp& lk) { return lk.partner_id == bid; }), la.end());
        auto& lb = links[b];
        lb.erase(std::remove_if(lb.begin(), lb.end(), [&](const IonRelationCpp& lk) { return lk.partner_id == aid; }), lb.end());
    };

    auto attach_envelope = [&](size_t root_idx) {
        auto eit = envelopes.find(root_idx);
        if (eit == envelopes.end()) return;
        const auto& rf = state.features[root_idx];
        auto& cvec = children_isotopes[root_idx];
        cvec.clear();
        for (const auto& mb : eit->second) {
            size_t ci = mb.node;
            if (parent_of[ci] >= 0 && static_cast<size_t>(parent_of[ci]) != root_idx) {
                remove_pair_links(static_cast<size_t>(parent_of[ci]), ci);
            }
            parent_of[ci] = static_cast<int32_t>(root_idx);
            assigned_epoch[ci] = epoch;
            auto& cf = state.features[ci];
            cf.group_id = rf.group_id;
            cf.adduct = rf.adduct;
            cf.charge = mb.charge;
            cf.is_isotope = 1;
            cf.isotope_state = "M+" + std::to_string(mb.step);
            if (opts.group_isf) cf.is_in_source_fragment = 0;
            cvec.push_back(ci);

            int32_t cid = static_cast<int32_t>(ci + 1);
            bool exists = false;
            for (const auto& lk : links[root_idx]) {
                if (lk.partner_id == cid && lk.kind == 0) { exists = true; break; }
            }
            if (!exists) {
                IonRelationCpp rel;
                rel.kind = 0;
                rel.isotope_state = cf.isotope_state;
                rel.has_correlation = mb.has_corr && std::isfinite(mb.corr);
                rel.correlation = rel.has_correlation ? mb.corr : 0.0;
                rel.shared_scans = mb.n_pos;
                rel.mass_error_ppm = (masses[ci] - mb.target_mz) / mb.target_mz * 1e6;
                rel.partner_id = cid;
                links[root_idx].push_back(rel);
                rel.partner_id = static_cast<int32_t>(root_idx + 1);
                links[ci].push_back(std::move(rel));
            }
        }
    };

    auto own = [&](size_t child, size_t parent) {
        if (parent_of[child] >= 0) {
            remove_pair_links(static_cast<size_t>(parent_of[child]), child);
        }
        parent_of[child] = static_cast<int32_t>(parent);
        assigned_epoch[child] = epoch;
        auto& cf = state.features[child];
        cf.group_id = state.features[parent].group_id;
        cf.is_isotope = 0;
        cf.isotope_state = "M+0";
        if (opts.group_isf) cf.is_in_source_fragment = 0;
    };

    std::unordered_set<size_t> anchor_iso_set;
    std::vector<size_t> cands;
    std::vector<double> ms2_pk_scratch;

    for (size_t anchor : order) {
        auto& f = state.features[anchor];
        if (assigned_epoch[anchor] >= 0 || (f.polarity != POL_POSITIVE && f.polarity != POL_NEGATIVE))
            continue;
        if (iso_child_root.count(anchor)) continue;
        ++epoch;
        assigned_epoch[anchor] = epoch;
        stats.ion_groups += 1;
        f.group_id = static_cast<int32_t>(stats.ion_groups);
        f.isotope_state = "M+0";
        f.is_isotope = 0;
        if (!observed[anchor]) continue;

        attach_envelope(anchor);
        anchor_iso_set.clear();
        auto ci_it = children_isotopes.find(anchor);
        if (ci_it != children_isotopes.end()) {
            anchor_iso_set.insert(ci_it->second.begin(), ci_it->second.end());
        }

        const auto& eff = get_pol_cfg(f.polarity, cfg_by_pol, default_cfg);
        const auto& base = (f.polarity == POL_POSITIVE) ? opts.default_pos : opts.default_neg;
        const auto& rules = (f.polarity == POL_POSITIVE) ? rules_pos : rules_neg;
        int anchor_charge = (f.charge > 0) ? f.charge : 1;

        struct IonQuery {
            const AdductRuleCpp* rule;  // nullptr for ISF
            double target;
            size_t frag_idx;            // index into best MS2 peaks
        };
        std::vector<IonQuery> ions;
        double neutral = 0.0;
        bool has_neutral = false;
        if (!(f.charge > 1)) {
            neutral = base.neutral_mass(masses[anchor]);
            has_neutral = true;
            ions.reserve(rules.size());
            for (const auto& r : rules) {
                ions.push_back({&r, r.target_mz(neutral), 0});
            }
        }
        const MS2RecordRec* best_ms2 = (f.best_ms2_record_idx >= 0) ? &records[f.best_ms2_record_idx] : nullptr;
        double best_ms2_max_int = 0.0;
        const double* ms2_pmz = nullptr;
        const double* ms2_pint = nullptr;
        size_t ms2_npk = 0;
        if (opts.group_isf && best_ms2 != nullptr && best_ms2->has_peaks && best_ms2->peak_rec_idx >= 0) {
            const double* dummy_p = nullptr;
            file.ms2_peaks.read_record(
                static_cast<size_t>(best_ms2->peak_rec_idx), ms2_pmz, ms2_pint, dummy_p, ms2_npk, ms2_pk_scratch
            );
            if (ms2_npk > 0) {
                double max_frag_mz = masses[anchor] - std::max(
                    0.5, lookup_radius(masses[anchor], eff.mz_tolerance_da, eff.mz_tolerance_ppm, eff.regions, 0)
                );
                for (size_t k = 0; k < ms2_npk; ++k) {
                    if (ms2_pint[k] > best_ms2_max_int) best_ms2_max_int = ms2_pint[k];
                }
                for (size_t k = 0; k < ms2_npk; ++k) {
                    if (ms2_pmz[k] < max_frag_mz) {
                        ions.push_back({nullptr, ms2_pmz[k], k});
                    }
                }
            }
        }
        if (ions.empty()) continue;

        auto pit = state.post_ms1.find(f.polarity);
        size_t anc_m = static_cast<size_t>(f.trace_stop - f.trace_start);
        const double* anc_t = state.trace_t.data() + f.trace_start;
        const double* anc_y = state.trace_y.data() + f.trace_start;

        for (const auto& iq : ions) {
            if (!(iq.target > 0.0)) continue;
            double tol = std::max(eff.group_mz_tolerance_da, iq.target * eff.group_mz_tolerance_ppm * 1e-6);
            double lo_m = iq.target - tol, hi_m = iq.target + tol;
            if (!std::isfinite(lo_m) || !std::isfinite(hi_m)) continue;

            size_t first = static_cast<size_t>(std::lower_bound(sorted_masses.begin(), sorted_masses.end(), lo_m) - sorted_masses.begin());
            size_t stop = static_cast<size_t>(std::upper_bound(sorted_masses.begin(), sorted_masses.end(), hi_m) - sorted_masses.begin());
            if (stop <= first) continue;

            // Collect all eligible candidates and test in (rt_diff, priority) order
            // so a non-correlating closer-RT feature never shadows the true partner.
            cands.clear();
            for (size_t idx = first; idx < stop; ++idx) {
                size_t c = sorted_ids[idx];
                if (c == anchor || !observed[c] || pols[c] != f.polarity) continue;
                if (!(std::abs(masses[c] - iq.target) < tol)) continue;
                if (!(assigned_epoch[c] < 0 || assigned_epoch[c] == epoch)) continue;
                double rtd = std::abs(apices[c] - apices[anchor]);
                if (!(rtd < eff.group_rt_tolerance)) continue;
                if (anchor_iso_set.count(c) || iso_child_root.count(c)) continue;
                auto cit = charge_of.find(c);
                if (cit != charge_of.end()) {
                    if (iq.rule == nullptr) {
                        if (cit->second > anchor_charge) continue;
                    } else {
                        if (cit->second != std::abs(iq.rule->charge)) continue;
                    }
                }
                cands.push_back(c);
            }
            if (cands.empty()) continue;
            if (cands.size() > 1) {
                std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
                    double da = std::abs(apices[a] - apices[anchor]);
                    double db = std::abs(apices[b] - apices[anchor]);
                    if (da != db) return da < db;
                    return priority[a] < priority[b];
                });
            }

            size_t best_child = std::numeric_limits<size_t>::max();
            int cnt = 0;
            double corr = std::numeric_limits<double>::quiet_NaN();
            for (size_t cand_c : cands) {
                int c_cnt = 0;
                double c_corr = std::numeric_limits<double>::quiet_NaN();
                if (pit != state.post_ms1.end() && anc_m >= 3) {
                    double eic_tol = std::max(
                        eff.group_eic_mz_tolerance_da,
                        lookup_radius(masses[cand_c], eff.mz_tolerance_da, eff.mz_tolerance_ppm, eff.regions, 0)
                    );
                    querier.prepare_anchor(anchor, f.polarity, anc_t, anc_m, pit->second);
                    querier.query_eic(pit->second, masses[cand_c], eic_tol, anc_m, eic_y);
                    c_corr = pearson_pos_f64(anc_y, eic_y.data(), anc_m, c_cnt);
                }
                auto& g_cand = state.features[cand_c];
                size_t cm = static_cast<size_t>(g_cand.trace_stop - g_cand.trace_start);
                if ((f.feature_origin == 1 || g_cand.feature_origin == 1) && cm >= 3 && anc_m >= 3) {
                    auto tr = trace_correlation_cpp(
                        anc_y, anc_t, anc_m,
                        state.trace_y.data() + g_cand.trace_start, state.trace_t.data() + g_cand.trace_start, cm,
                        buf_x, buf_y
                    );
                    if (tr.first >= 3 && std::isfinite(tr.second) &&
                        (c_cnt < 3 || !std::isfinite(c_corr) || tr.second > c_corr)) {
                        c_cnt = tr.first;
                        c_corr = tr.second;
                    }
                }
                if (c_cnt >= 3 && std::isfinite(c_corr) && (c_corr > opts.group_min_correlation)) {
                    best_child = cand_c;
                    cnt = c_cnt;
                    corr = c_corr;
                    break;
                }
            }
            if (best_child == std::numeric_limits<size_t>::max()) continue;

            own(best_child, anchor);
            auto& g = state.features[best_child];
            double err_ppm = (masses[best_child] - iq.target) / iq.target * 1e6;
            if (iq.rule != nullptr) {
                g.adduct = iq.rule->name;
                if (!charge_of.count(best_child)) g.charge = std::abs(iq.rule->charge);
                if (!has_neutral) {
                    neutral = base.neutral_mass(masses[anchor]);
                    has_neutral = true;
                }
                IonRelationCpp ra;
                ra.kind = iq.rule->is_neutral_loss ? 2 : 1;
                ra.partner_id = static_cast<int32_t>(best_child + 1);
                ra.ion = f.adduct;
                ra.partner_ion = iq.rule->name;
                ra.neutral_mass = neutral;
                ra.has_neutral_mass = true;
                ra.mass_error_ppm = err_ppm;
                ra.correlation = corr;
                ra.has_correlation = true;
                ra.shared_scans = cnt;
                links[anchor].push_back(ra);

                IonRelationCpp rc = ra;
                rc.partner_id = static_cast<int32_t>(anchor + 1);
                rc.ion = iq.rule->name;
                rc.partner_ion = f.adduct;
                links[best_child].push_back(std::move(rc));
            } else {
                if (g.charge > 0 && g.charge != anchor_charge) {
                    if (g.charge == 1) {
                        g.adduct = base.name;
                    } else {
                        g.adduct = (f.polarity == POL_POSITIVE)
                                       ? ("[M+" + std::to_string(g.charge) + "H]" + std::to_string(g.charge) + "+")
                                       : ("[M-" + std::to_string(g.charge) + "H]" + std::to_string(g.charge) + "-");
                    }
                } else {
                    g.adduct = f.adduct;
                }
                g.is_in_source_fragment = 1;
                IonRelationCpp ra;
                ra.kind = 3;
                ra.partner_id = static_cast<int32_t>(best_child + 1);
                ra.mass_error_ppm = err_ppm;
                ra.correlation = corr;
                ra.has_correlation = true;
                ra.shared_scans = cnt;
                ra.parent_id = static_cast<int32_t>(anchor + 1);
                ra.fragment_id = static_cast<int32_t>(best_child + 1);
                ra.parent_ion = f.adduct;
                ra.fragment_ion = g.adduct;
                ra.role_is_parent = true;
                ra.ms2_supported = true;
                ra.ev_ms2_scan_number = best_ms2->scan_number;
                ra.has_ev_ms2_scan_number = (best_ms2->scan_number >= 0);
                ra.ev_ms2_native_id = best_ms2->native_id;
                ra.ev_ms2_spectrum_index = best_ms2->spectrum_index;
                ra.fragment_mz = iq.target;
                ra.fragment_rel_int = (best_ms2_max_int > 0.0 && ms2_pint != nullptr)
                                          ? (ms2_pint[iq.frag_idx] / best_ms2_max_int)
                                          : 0.0;
                links[anchor].push_back(ra);

                IonRelationCpp rc = ra;
                rc.partner_id = static_cast<int32_t>(anchor + 1);
                rc.role_is_parent = false;
                links[best_child].push_back(std::move(rc));
            }
            attach_envelope(best_child);
        }
    }

    // Catch any orphan features
    for (size_t i = 0; i < n; ++i) {
        auto& f = state.features[i];
        if (f.group_id == 0 && (f.polarity == POL_POSITIVE || f.polarity == POL_NEGATIVE)) {
            stats.ion_groups += 1;
            f.group_id = static_cast<int32_t>(stats.ion_groups);
        }
    }

    // Count surviving relations (parent < partner)
    for (size_t i = 0; i < n; ++i) {
        int32_t parent_id = static_cast<int32_t>(i + 1);
        for (const auto& lk : links[i]) {
            if (parent_id < lk.partner_id) {
                if (lk.kind == 0) stats.isotope_relations += 1;
                else if (lk.kind == 1) stats.adduct_relations += 1;
                else if (lk.kind == 2) stats.neutral_loss_relations += 1;
                else if (lk.kind == 3) stats.isf_relations += 1;
            }
        }
    }

    if (opts.include_ion_relations) {
        state.relations = std::move(links);
    } else {
        state.relations.clear();
    }
}

}  // namespace

void run_ms2_and_grouping_cpp(
    DecodedFile& file,
    ExtractedState& state,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg,
    const PipelineRunOptions& opts,
    std::vector<MS2RecordRec>& out_ms2_records,
    PostProcessStats& out_stats,
    bool consume_decoded,
    int n_threads
) {
    using clk = std::chrono::steady_clock;
    out_ms2_records.clear();

    if (opts.associate_ms2) {
        auto t0 = clk::now();
        collect_ms2_metadata(file, cfg_by_pol, default_cfg, out_ms2_records, consume_decoded);
        auto assignments = associate_ms2_cpp(
            file.ms2_peaks, state, out_ms2_records, cfg_by_pol, default_cfg, opts, out_stats
        );
        auto t1 = clk::now();
        out_stats.t_ms2_assoc = std::chrono::duration<double>(t1 - t0).count();

        auto t2 = clk::now();
        seed_ms2_features_cpp(file, state, out_ms2_records, assignments, cfg_by_pol, default_cfg, opts, out_stats);
        auto t3 = clk::now();
        out_stats.t_ms2_gapfill = std::chrono::duration<double>(t3 - t2).count();
    }

    // Raw MS1 & profile centroid cache are never needed after MS2 seeding; release before grouping!
    std::vector<DiscardedSpanCpp>().swap(state.discarded_spans);
    if (consume_decoded) {
        file.ms1.release_data();
        file.profile_cache.clear();
        file.preproc_cache.clear();
        file.pilot_cache.clear();
        trim_malloc_heap();
    }

    if (opts.group_ions) {
        auto t0 = clk::now();
        group_ions_cpp(file, state, out_ms2_records, cfg_by_pol, default_cfg, opts, out_stats, n_threads);
        auto t1 = clk::now();
        out_stats.t_grouping = std::chrono::duration<double>(t1 - t0).count();
    }

    // Release EIC index, trace buffers, and MS2 fragment peak store before Python output materialization.
    state.post_ms1.clear();
    std::vector<double>().swap(state.trace_y);
    std::vector<double>().swap(state.trace_t);
    if (consume_decoded) {
        file.ms2_peaks.clear();
    }
    trim_malloc_heap();
}

}  // namespace mcx
