#include "core_ops.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <thread>

namespace mcx {

// ============================================================================
// Noise estimation (exact match to noise_regions.py)
// ============================================================================

static bool robust_region_cpp(
    const double* intensity, size_t n, double width, double fraction,
    int minimum, double floor, double sigma, bool dense_scan,
    double& out_thr, std::vector<double>& scratch, std::vector<double>& lbuf
) {
    // Collect positive values into scratch[0..m)
    scratch.clear();
    if (scratch.capacity() < n) scratch.reserve(n);
    double min_v = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        double v = intensity[i];
        if (v > 0.0) {
            scratch.push_back(v);
            if (v < min_v) min_v = v;
        }
    }
    size_t m = scratch.size();
    if (static_cast<int>(m) < minimum) {
        out_thr = floor;
        return false;
    }
    size_t ties = 0;
    for (size_t i = 0; i < m; ++i) {
        if (scratch[i] == min_v) ++ties;
    }
    double tie_frac = static_cast<double>(ties) / static_cast<double>(m);
    double scale_bins = width / 100.0;
    bool use_full_bg =
        (dense_scan && m >= 25) ||
        (m >= 40 && tie_frac >= 0.25) ||
        (static_cast<double>(m) >= 600.0 * scale_bins && tie_frac >= 0.10) ||
        (static_cast<double>(m) >= 1500.0 * scale_bins);
    if (!use_full_bg && m >= 20) {
        lbuf.resize(m);
        double dummy_med = 0.0;
        double full_sig = 9.9;
        upper_log_mad(scratch.data(), m, lbuf.data(), dummy_med, full_sig);
        use_full_bg =
            (full_sig <= 0.25) ||
            (static_cast<double>(m) >= 100.0 * scale_bins && full_sig <= 0.55) ||
            (static_cast<double>(m) >= 600.0 * scale_bins && full_sig <= 0.85);
    }

    if (use_full_bg) {
        int k0_sig = std::max(10, static_cast<int>(std::llrint(50.0 * scale_bins)));
        double f_bg = 1.0 - static_cast<double>(k0_sig) / static_cast<double>(m);
        if (f_bg < 0.50) f_bg = 0.50;
        else if (f_bg > 0.92) f_bg = 0.92;
        size_t nbg = static_cast<size_t>(std::max<int64_t>(12, static_cast<int64_t>(std::ceil(f_bg * static_cast<double>(m)))));
        if (nbg > m) nbg = m;
        if (nbg < m) std::nth_element(scratch.begin(), scratch.begin() + (nbg - 1), scratch.begin() + m);
        lbuf.resize(nbg);
        double med = 0.0, sig = 0.0;
        upper_log_mad(scratch.data(), nbg, lbuf.data(), med, sig);
        if (sig <= 1e-6) {
            size_t cur_n = nbg;
            double mu = 0.0, sd = 0.0;
            for (int iter = 0; iter < 3; ++iter) {
                if (!moments_centered(scratch.data(), cur_n, sigma, mu, sd))
                    throw std::runtime_error("MS1 intensity range overflows noise-estimation moments");
                if (sd <= 0.0 || cur_n < 10) break;
                double cut = mu + 3.0 * sd;
                size_t nxt_n = 0;
                for (size_t i = 0; i < cur_n; ++i) {
                    if (scratch[i] <= cut) lbuf[nxt_n++] = scratch[i];
                }
                if (nxt_n < 10 || nxt_n == cur_n) break;
                std::memcpy(scratch.data(), lbuf.data(), nxt_n * sizeof(double));
                cur_n = nxt_n;
            }
            if (!moments_centered(scratch.data(), cur_n, sigma, mu, sd))
                throw std::runtime_error("MS1 intensity range overflows noise-estimation moments");
            double thr = mu + sigma * sd;
            if (!std::isfinite(thr))
                throw std::runtime_error("MS1 intensity range overflows noise-estimation moments");
            out_thr = std::max(floor, thr);
            return true;
        }
        double sig_cap = (m >= 1000) ? 1.40 : 1.15;
        if (sig > sig_cap) sig = sig_cap;
        double thr_val = std::exp(med + sigma * sig);
        if (!std::isfinite(thr_val))
            throw std::runtime_error("MS1 intensity range overflows noise-estimation moments");
        out_thr = std::max(floor, thr_val);
        return true;
    }

    size_t count = static_cast<size_t>(std::max<int64_t>(
        minimum, static_cast<int64_t>(std::ceil(fraction * static_cast<double>(m)))
    ));
    if (count > m) count = m;
    if (count < m) std::nth_element(scratch.begin(), scratch.begin() + (count - 1), scratch.begin() + m);
    double mu = 0.0, sd = 0.0;
    if (!moments_centered(scratch.data(), count, sigma, mu, sd))
        throw std::runtime_error("MS1 intensity range overflows noise-estimation moments");
    out_thr = std::max(floor, mu + sigma * sd);
    return true;
}

static bool region_moments_cpp(
    const double* intensity, size_t n, double fraction, int minimum,
    bool clipped, int iterations, double clip_sigma, double sigma,
    double& out_mean, double& out_std, std::vector<double>& scratch
) {
    scratch.clear();
    scratch.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (intensity[i] > 0.0) scratch.push_back(intensity[i]);
    }
    size_t m = scratch.size();
    if (static_cast<int>(m) < minimum) return false;
    if (!clipped) {
        size_t count = static_cast<size_t>(std::max<int64_t>(
            minimum, static_cast<int64_t>(std::ceil(fraction * static_cast<double>(m)))
        ));
        if (count > m) count = m;
        if (count < m) std::nth_element(scratch.begin(), scratch.begin() + (count - 1), scratch.begin() + m);
        if (!moments_centered(scratch.data(), count, sigma, out_mean, out_std))
            throw std::runtime_error("MS1 intensity range overflows noise-estimation moments");
        return true;
    }
    size_t cur_n = m;
    for (int iter = 0; iter < iterations; ++iter) {
        if (!moments_centered(scratch.data(), cur_n, sigma, out_mean, out_std))
            throw std::runtime_error("MS1 intensity range overflows noise-estimation moments");
        double cut = out_mean + clip_sigma * out_std;
        size_t w = 0;
        for (size_t i = 0; i < cur_n; ++i) {
            if (scratch[i] <= cut) scratch[w++] = scratch[i];
        }
        cur_n = w;
        if (static_cast<int>(cur_n) < minimum) return false;
    }
    if (!moments_centered(scratch.data(), cur_n, sigma, out_mean, out_std))
        throw std::runtime_error("MS1 intensity range overflows noise-estimation moments");
    return true;
}

bool scan_is_dense_cpp(const double* mz, const double* intensity, size_t n, double width) {
    if (n < 25) return false;
    size_t total_pos = 0;
    double first_pos = std::numeric_limits<double>::infinity();
    double last_pos = -std::numeric_limits<double>::infinity();
    double stack_counts[64];
    std::vector<double> counts_vec;
    size_t n_bins = 0;
    // Phase 1: pure O(n) bin counting (zero log() or nth_element()!)
    size_t start = 0;
    while (start < n) {
        double key = std::floor(mz[start] / width);
        size_t end = start + 1;
        while (end < n && std::floor(mz[end] / width) == key) ++end;
        size_t c = 0;
        for (size_t i = start; i < end; ++i) {
            if (intensity[i] > 0.0) {
                if (mz[i] < first_pos) first_pos = mz[i];
                if (mz[i] > last_pos) last_pos = mz[i];
                ++c;
            }
        }
        if (c > 0) {
            if (n_bins < 64 && counts_vec.empty()) {
                stack_counts[n_bins++] = static_cast<double>(c);
            } else {
                if (counts_vec.empty()) counts_vec.assign(stack_counts, stack_counts + n_bins);
                counts_vec.push_back(static_cast<double>(c));
                ++n_bins;
            }
            total_pos += c;
        }
        start = end;
    }
    if (n_bins == 0) return false;
    double span = last_pos - first_pos;
    if (span < width) span = width;
    double pts_per_100 = static_cast<double>(total_pos) * (100.0 / span);
    double* cptr = counts_vec.empty() ? stack_counts : counts_vec.data();
    double med_bin_100 = median_inplace(cptr, n_bins) * (100.0 / width);
    if (pts_per_100 >= 1500.0 || med_bin_100 >= 1500.0) return true;
    if (pts_per_100 < 80.0 && med_bin_100 < 80.0) return false;

    // Phase 2: check upper-log-MAD spread so dense wide-dynamic-range FTMS/Orbitrap
    // scans are not misclassified as narrow-spread Q-TOF shot-noise carpets.
    std::vector<double> ualls, pos_bin, lbuf;
    ualls.reserve(n_bins);
    start = 0;
    while (start < n) {
        double key = std::floor(mz[start] / width);
        size_t end = start + 1;
        while (end < n && std::floor(mz[end] / width) == key) ++end;
        pos_bin.clear();
        for (size_t i = start; i < end; ++i) {
            if (intensity[i] > 0.0) pos_bin.push_back(intensity[i]);
        }
        if (pos_bin.size() >= 20) {
            lbuf.resize(pos_bin.size());
            double dm = 0.0, us = 0.0;
            upper_log_mad(pos_bin.data(), pos_bin.size(), lbuf.data(), dm, us);
            ualls.push_back(us);
        }
        start = end;
    }
    if (ualls.empty()) return false;
    double med_u = median_inplace(ualls.data(), ualls.size());
    if (pts_per_100 >= 350.0 || med_bin_100 >= 300.0) {
        return med_u <= 0.85;
    }
    return med_u <= 0.60;
}

void estimate_robust_bins_cpp(
    const double* mz, const double* intensity, size_t n,
    double width, double fraction, int minimum, double floor, double sigma,
    std::vector<double>& out_thr, std::vector<double>& scratch
) {
    out_thr.assign(n, floor);
    if (n == 0) return;
    bool dense = scan_is_dense_cpp(mz, intensity, n, width);
    thread_local std::vector<double> lbuf;
    size_t start = 0;
    while (start < n) {
        double key = std::floor(mz[start] / width);
        size_t end = start + 1;
        while (end < n && std::floor(mz[end] / width) == key) ++end;
        double thr = floor;
        if (robust_region_cpp(intensity + start, end - start, width, fraction, minimum, floor, sigma, dense, thr, scratch, lbuf)) {
            for (size_t i = start; i < end; ++i) out_thr[i] = thr;
        }
        start = end;
    }
}

void estimate_bins_cpp(
    const double* mz, const double* intensity, size_t n,
    double width, double fraction, int minimum, double floor,
    bool clipped, int iterations, double clip_sigma, double sigma,
    std::vector<double>& out_thr, std::vector<double>& scratch
) {
    out_thr.assign(n, floor);
    size_t start = 0;
    while (start < n) {
        double key = std::floor(mz[start] / width);
        size_t end = start + 1;
        while (end < n && std::floor(mz[end] / width) == key) ++end;
        double mu = 0.0, sd = 0.0;
        if (region_moments_cpp(intensity + start, end - start, fraction, minimum, clipped, iterations, clip_sigma, sigma, mu, sd, scratch)) {
            double thr = std::max(floor, mu + sigma * sd);
            for (size_t i = start; i < end; ++i) out_thr[i] = thr;
        }
        start = end;
    }
}

double regional_threshold_query_cpp(
    const double* mz, const double* intensity, size_t n,
    double target, double width, double fraction, int minimum, double floor,
    int mode, int iterations, double clip_sigma, double sigma, bool dense_scan,
    std::vector<double>& scratch
) {
    if (n == 0) return floor;
    double key = std::floor(target / width);
    double lo = key * width;
    double hi = (key + 1.0) * width;
    size_t start = static_cast<size_t>(std::lower_bound(mz, mz + n, lo) - mz);
    size_t end = static_cast<size_t>(std::lower_bound(mz, mz + n, hi) - mz);
    if (end <= start) return floor;
    if (mode == 2) {
        double thr = floor;
        thread_local std::vector<double> lbuf;
        if (robust_region_cpp(intensity + start, end - start, width, fraction, minimum, floor, sigma, dense_scan, thr, scratch, lbuf))
            return thr;
        return floor;
    }
    double mu = 0.0, sd = 0.0;
    if (region_moments_cpp(intensity + start, end - start, fraction, minimum, mode == 1, iterations, clip_sigma, sigma, mu, sd, scratch))
        return std::max(floor, mu + sigma * sd);
    return floor;
}

// ============================================================================
// Shared pilot selection & post-centroid profile noise filtering
// ============================================================================

void prepare_pilot_scan_centroids_cpp(
    const double* cur_mz, const double* cur_y, size_t cur_n,
    const std::vector<double>& mz_breaks, int tuning_peak_limit,
    double tuning_search_da, double tuning_search_ppm,
    std::vector<double>& out_sel_mz, std::vector<double>& out_sel_y,
    std::vector<double>& out_sel_flags, std::vector<int64_t>& out_sel_counts,
    std::vector<size_t>& sel_idx, std::vector<size_t>& cuts,
    std::vector<double>& vbuf
) {
    size_t n_regions = mz_breaks.size() + 1;
    sel_idx.clear();
    cuts.resize(n_regions + 1);
    cuts[0] = 0;
    for (size_t r = 0; r < mz_breaks.size(); ++r) {
        cuts[r + 1] = static_cast<size_t>(std::lower_bound(cur_mz, cur_mz + cur_n, mz_breaks[r]) - cur_mz);
    }
    cuts[n_regions] = cur_n;
    out_sel_counts.assign(n_regions, 0);
    for (size_t r = 0; r < n_regions; ++r) {
        size_t a = cuts[r], b = cuts[r + 1];
        size_t len = b - a;
        if (static_cast<int>(len) <= tuning_peak_limit) {
            for (size_t i = a; i < b; ++i) sel_idx.push_back(i);
            out_sel_counts[r] = static_cast<int64_t>(len);
        } else {
            vbuf.assign(cur_y + a, cur_y + b);
            size_t kth = len - static_cast<size_t>(tuning_peak_limit);
            std::nth_element(vbuf.begin(), vbuf.begin() + kth, vbuf.end());
            double cutoff = vbuf[kth];
            size_t higher_cnt = 0;
            for (size_t i = a; i < b; ++i) if (cur_y[i] > cutoff) ++higher_cnt;
            size_t tied_rem = static_cast<size_t>(tuning_peak_limit) - higher_cnt;
            for (size_t i = a; i < b; ++i) {
                if (cur_y[i] > cutoff) {
                    sel_idx.push_back(i);
                } else if (cur_y[i] == cutoff && tied_rem > 0) {
                    sel_idx.push_back(i);
                    --tied_rem;
                }
            }
            out_sel_counts[r] = tuning_peak_limit;
        }
    }
    size_t ns = sel_idx.size();
    out_sel_mz.resize(ns);
    out_sel_y.resize(ns);
    out_sel_flags.assign(ns, 0.0);
    for (size_t k = 0; k < ns; ++k) {
        size_t i = sel_idx[k];
        double m = cur_mz[i], yi = cur_y[i];
        out_sel_mz[k] = m;
        out_sel_y[k] = yi;
        double tol = std::max(tuning_search_da, m * tuning_search_ppm * 1e-6);
        size_t lo = static_cast<size_t>(std::lower_bound(cur_mz, cur_mz + cur_n, m - tol) - cur_mz);
        size_t hi = static_cast<size_t>(std::upper_bound(cur_mz, cur_mz + cur_n, m + tol) - cur_mz);
        double thresh = yi * 0.2;
        for (size_t j = lo; j < hi; ++j) {
            if (j != i && cur_y[j] >= thresh) {
                out_sel_flags[k] = 1.0;
                break;
            }
        }
    }
}

void filter_profile_centroids_cpp(
    const double* p_cmz, const double* p_cy, const double* p_cthr, size_t p_cn,
    int noise_estimator, double noise_window_da, double noise_fraction,
    int noise_min_neighbors, double min_intensity, double noise_sigma,
    int noise_iterations, double noise_clip_sigma, double centroid_mz_tolerance_da,
    std::vector<double>& out_mmz, std::vector<double>& out_my, std::vector<double>& out_mthr,
    std::vector<double>& thr_scratch, std::vector<double>& est_scratch,
    std::vector<double>& kmz_scratch, std::vector<double>& ky_scratch, std::vector<double>& kthr_scratch
) {
    kmz_scratch.clear();
    ky_scratch.clear();
    kthr_scratch.clear();
    if (noise_estimator == 0) {
        estimate_robust_bins_cpp(p_cmz, p_cy, p_cn, noise_window_da,
                                 noise_fraction, noise_min_neighbors,
                                 min_intensity, noise_sigma, thr_scratch, est_scratch);
    } else {
        estimate_bins_cpp(p_cmz, p_cy, p_cn, noise_window_da,
                          noise_fraction, noise_min_neighbors, min_intensity,
                          noise_estimator == 2, noise_iterations,
                          noise_clip_sigma, noise_sigma, thr_scratch, est_scratch);
    }
    if (kmz_scratch.capacity() < p_cn) {
        kmz_scratch.reserve(p_cn);
        ky_scratch.reserve(p_cn);
        kthr_scratch.reserve(p_cn);
    }
    for (size_t i = 0; i < p_cn; ++i) {
        double t = std::max(thr_scratch[i], p_cthr[i]);
        if (p_cy[i] > t && p_cmz[i] > 0.0 && p_cmz[i] < 100000.0) {
            kmz_scratch.push_back(p_cmz[i]);
            ky_scratch.push_back(p_cy[i]);
            kthr_scratch.push_back(t);
        }
    }
    merge_centroids_cpp(kmz_scratch.data(), ky_scratch.data(), kthr_scratch.data(), kmz_scratch.size(),
                        centroid_mz_tolerance_da, out_mmz, out_my, out_mthr);
}

// ============================================================================
// PostFilterPol O(log N) mz-sorted index (zero-copy in-place American Flag Sort)
// ============================================================================

void PostFilterPol::build_mz_index(int n_threads) {
    if (index_built) return;
    size_t n_pts = pts.size();
    if (n_pts <= 1) {
        index_built = true;
        return;
    }
    auto cmp_mz = [](const SortedPt& a, const SortedPt& b) { return a.mz < b.mz; };
    double min_mz = pts[0].mz, max_mz = pts[0].mz;
    bool all_finite = std::isfinite(min_mz);
    for (size_t i = 1; i < n_pts; ++i) {
        double m = pts[i].mz;
        if (!std::isfinite(m)) {
            all_finite = false;
            break;
        }
        if (m < min_mz) min_mz = m;
        if (m > max_mz) max_mz = m;
    }
    if (!all_finite) {
        auto fin_end = std::partition(pts.begin(), pts.end(), [](const SortedPt& p) {
            return std::isfinite(p.mz);
        });
        std::sort(pts.begin(), fin_end, cmp_mz);
        index_built = true;
        return;
    }
    if (n_pts <= 4096 || max_mz <= min_mz || (max_mz - min_mz) >= 200000.0) {
        std::sort(pts.begin(), pts.end(), cmp_mz);
        index_built = true;
        return;
    }
    constexpr size_t NB = 1024;
    double scale = static_cast<double>(NB - 1) / (max_mz - min_mz);
    auto bucket_of = [&](double m) -> size_t {
        if (m <= min_mz) return 0;
        if (m >= max_mz) return NB - 1;
        size_t b = static_cast<size_t>((m - min_mz) * scale);
        return (b < NB) ? b : (NB - 1);
    };
    size_t counts[NB + 1];
    std::memset(counts, 0, sizeof(counts));
    for (size_t i = 0; i < n_pts; ++i) {
        ++counts[bucket_of(pts[i].mz) + 1];
    }
    for (size_t b = 1; b <= NB; ++b) counts[b] += counts[b - 1];
    size_t cur_pos[NB];
    for (size_t b = 0; b < NB; ++b) cur_pos[b] = counts[b];

    // In-place American Flag Sort: partitions pts into NB sorted buckets with O(1) extra RAM!
    for (size_t b = 0; b < NB; ++b) {
        size_t end_b = counts[b + 1];
        while (cur_pos[b] < end_b) {
            SortedPt cur = pts[cur_pos[b]];
            size_t tb = bucket_of(cur.mz);
            if (tb == b) {
                ++cur_pos[b];
                continue;
            }
            while (tb != b) {
                size_t end_tb = counts[tb + 1];
                while (cur_pos[tb] < end_tb && bucket_of(pts[cur_pos[tb]].mz) == tb) {
                    ++cur_pos[tb];
                }
                if (cur_pos[tb] >= end_tb) break;
                std::swap(cur, pts[cur_pos[tb]++]);
                tb = bucket_of(cur.mz);
            }
            pts[cur_pos[b]++] = cur;
        }
    }

    if (n_threads > 1 && n_pts >= 32768) {
        FixedThreadPool pool(n_threads);
        std::atomic<size_t> next_b{0};
        pool.run(n_threads, [&](int) {
            while (true) {
                size_t b = next_b.fetch_add(1, std::memory_order_relaxed);
                if (b >= NB) break;
                size_t a = counts[b], c = counts[b + 1];
                if (c - a > 1) std::sort(pts.begin() + static_cast<ptrdiff_t>(a),
                                         pts.begin() + static_cast<ptrdiff_t>(c), cmp_mz);
            }
        });
    } else {
        for (size_t b = 0; b < NB; ++b) {
            size_t a = counts[b], c = counts[b + 1];
            if (c - a > 1) std::sort(pts.begin() + static_cast<ptrdiff_t>(a),
                                     pts.begin() + static_cast<ptrdiff_t>(c), cmp_mz);
        }
    }
    index_built = true;
}

// ============================================================================
// Fast Online TraceTracker (16-obs contiguous block pool + 1-Da bucket index +
// zero-alloc stable radix sort; 100% exact match to features.py)
// ============================================================================

struct TracePool {
    static constexpr int BLOCK_CAP = 16;
    static constexpr size_t BKT_MAX = 2048;

    struct Track {
        double weighted_mz = 0.0;
        double total_int = 0.0;
        double last_int = 0.0;
        double last_rt = 0.0;
        int32_t head = -1;
        int32_t tail = -1;
        int32_t node_count = 0;
        int32_t obs_count = 0;
        int32_t missing_scans = 0;
    };
    struct Block {
        double mz[BLOCK_CAP];
        double y[BLOCK_CAP];
        double rt[BLOCK_CAP];
        double thr[BLOCK_CAP];
        int64_t sidx[BLOCK_CAP];
        int32_t next = -1;
        int32_t count = 0;
    };
    struct SortItem {
        uint64_t inv_bits;  // ~double_bits so larger positive double sorts smaller
        int32_t slot;
    };

    std::vector<Track> tracks;
    std::vector<Block> blocks;
    std::vector<int32_t> free_tracks;
    std::vector<int32_t> free_blocks;
    std::vector<int32_t> active;
    std::vector<int32_t> prev_active;
    std::vector<int32_t> finished_buf;
    std::vector<SortItem> pos_sort_a;
    std::vector<SortItem> pos_sort_b;
    std::vector<int32_t> zero_gap_buf;
    std::vector<uint8_t> used;
    uint32_t bkt[BKT_MAX + 1];
    double last_rt = -std::numeric_limits<double>::infinity();
    size_t live_obs = 0;
    size_t peak_active = 0;
    size_t peak_live_nodes = 0;

    TracePool() {
        tracks.reserve(4096);
        blocks.reserve(4096);
        active.reserve(4096);
        pos_sort_a.reserve(4096);
        pos_sort_b.reserve(4096);
        zero_gap_buf.reserve(4096);
    }

    inline int32_t alloc_block() {
        int32_t id;
        if (!free_blocks.empty()) {
            id = free_blocks.back();
            free_blocks.pop_back();
            blocks[id].next = -1;
            blocks[id].count = 0;
        } else {
            id = static_cast<int32_t>(blocks.size());
            blocks.emplace_back();
        }
        return id;
    }

    inline int32_t alloc_track() {
        int32_t id;
        if (!free_tracks.empty()) {
            id = free_tracks.back();
            free_tracks.pop_back();
            tracks[id] = Track{};
        } else {
            id = static_cast<int32_t>(tracks.size());
            tracks.push_back(Track{});
        }
        return id;
    }

    inline void append_obs(int32_t slot, double mz, double y, double rt, double thr, int64_t sidx) {
        auto& tr = tracks[slot];
        int32_t bid = tr.tail;
        if (bid < 0 || blocks[bid].count == BLOCK_CAP) {
            int32_t nbid = alloc_block();
            if (bid < 0) tr.head = nbid;
            else blocks[bid].next = nbid;
            tr.tail = nbid;
            bid = nbid;
        }
        auto& blk = blocks[bid];
        int32_t k = blk.count++;
        blk.mz[k] = mz;
        blk.y[k] = y;
        blk.rt[k] = rt;
        blk.thr[k] = thr;
        blk.sidx[k] = sidx;
        tr.node_count += 1;
        live_obs += 1;
    }

    static inline uint64_t desc_pos_key(double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(uint64_t));
        return ~bits;  // for finite v > 0, smaller ~bits == larger v
    }

    void stable_radix_sort_pos() {
        size_t m = pos_sort_a.size();
        if (m <= 1) return;
        if (m <= 48) {
            for (size_t i = 1; i < m; ++i) {
                SortItem key = pos_sort_a[i];
                size_t j = i;
                while (j > 0 && pos_sort_a[j - 1].inv_bits > key.inv_bits) {
                    pos_sort_a[j] = pos_sort_a[j - 1];
                    --j;
                }
                pos_sort_a[j] = key;
            }
            return;
        }
        pos_sort_b.resize(m);
        SortItem* src = pos_sort_a.data();
        SortItem* dst = pos_sort_b.data();
        // 8-bit LSD radix sort with skip-pass check (1 KB L1 counts, 0 mallocs, 100% stable!)
        uint32_t counts[256];
        for (int shift = 0; shift < 64; shift += 8) {
            uint8_t first_b = static_cast<uint8_t>((src[0].inv_bits >> shift) & 0xFFu);
            bool all_same = true;
            std::memset(counts, 0, sizeof(counts));
            for (size_t i = 0; i < m; ++i) {
                uint8_t b = static_cast<uint8_t>((src[i].inv_bits >> shift) & 0xFFu);
                if (b != first_b) all_same = false;
                ++counts[b];
            }
            if (all_same) continue;
            uint32_t sum = 0;
            for (int c = 0; c < 256; ++c) {
                uint32_t cnt = counts[c];
                counts[c] = sum;
                sum += cnt;
            }
            for (size_t i = 0; i < m; ++i) {
                uint8_t b = static_cast<uint8_t>((src[i].inv_bits >> shift) & 0xFFu);
                dst[counts[b]++] = src[i];
            }
            std::swap(src, dst);
        }
        if (src != pos_sort_a.data()) {
            pos_sort_a.swap(pos_sort_b);
        }
    }

    template <typename EmitTraceFn>
    void advance(
        const double* mz, const double* intensity, const double* threshold, size_t n,
        double rt, int64_t scan_index,
        double ppm, double da, const std::vector<MassRegionRec>& regions,
        int max_gaps, double max_seconds, int min_scans,
        EmitTraceFn&& on_finished
    ) {
        if (rt <= last_rt) {
            throw std::runtime_error(
                "MS1 retention times must increase strictly within each polarity; "
                "sort scans or collapse ion-mobility frames before extraction"
            );
        }
        bool first_scan = !std::isfinite(last_rt);
        last_rt = rt;
        prev_active.swap(active);
        active.clear();
        used.assign(n, 0);
        finished_buf.clear();
        auto& finished = finished_buf;

        // Build exact 1-Da L1 bucket lookup table when scan is non-trivial
        bool use_bkt = (n >= 24 && mz[0] >= 0.0 && mz[n - 1] < static_cast<double>(BKT_MAX));
        if (use_bkt) {
            size_t cur_b = 0;
            for (size_t j = 0; j < n; ++j) {
                size_t bi = static_cast<size_t>(mz[j]);
                while (cur_b <= bi) bkt[cur_b++] = static_cast<uint32_t>(j);
            }
            while (cur_b <= BKT_MAX) bkt[cur_b++] = static_cast<uint32_t>(n);
        }

        for (int32_t slot : prev_active) {
            auto& tr = tracks[slot];
            if (max_seconds > 0.0 && rt - tr.last_rt > max_seconds) {
                finished.push_back(slot);
                continue;
            }
            double target = tr.weighted_mz;
            double tol = lookup_radius(target, da, ppm, regions, 0);
            int64_t best = -1;
            if (n > 0) {
                size_t idx = 0;
                if (use_bkt && target >= 0.0 && target < static_cast<double>(BKT_MAX)) {
                    size_t bi = static_cast<size_t>(target);
                    size_t lo = bkt[bi];
                    size_t hi = bkt[bi + 1];
                    if (hi - lo <= 8) {
                        idx = lo;
                        while (idx < hi && mz[idx] < target) ++idx;
                    } else {
                        idx = static_cast<size_t>(std::lower_bound(mz + lo, mz + hi, target) - mz);
                    }
                } else {
                    idx = static_cast<size_t>(std::lower_bound(mz, mz + n, target) - mz);
                }
                if (idx == 0) {
                    if (mz[0] - target < tol) best = 0;
                } else if (idx == n) {
                    if (target - mz[n - 1] < tol) best = static_cast<int64_t>(n - 1);
                } else {
                    double before = target - mz[idx - 1];
                    double after = mz[idx] - target;
                    if (after < before && after < tol) best = static_cast<int64_t>(idx);
                    else if (before <= after && before < tol) best = static_cast<int64_t>(idx - 1);
                }
            }
            if (best >= 0 && !used[static_cast<size_t>(best)]) {
                size_t b = static_cast<size_t>(best);
                used[b] = 1;
                double w = intensity[b];
                double mv = mz[b];
                double new_total = tr.total_int + w;
                if (std::isfinite(new_total) && new_total > 0.0) {
                    tr.weighted_mz += (mv - tr.weighted_mz) * (w / new_total);
                } else if (w > 0.0) {
                    tr.weighted_mz = 0.5 * (tr.weighted_mz + mv);
                }
                tr.total_int = new_total;
                tr.last_int = w;
                tr.last_rt = rt;
                tr.obs_count += 1;
                tr.missing_scans = 0;
                append_obs(slot, mv, w, rt, threshold[b], scan_index);
            } else {
                tr.last_int = 0.0;
                tr.missing_scans += 1;
                if (tr.missing_scans > max_gaps) {
                    finished.push_back(slot);
                    continue;
                }
                append_obs(slot, target, 0.0, rt, 0.0, -1);
            }
            active.push_back(slot);
        }
        for (size_t j = 0; j < n; ++j) {
            if (used[j]) continue;
            int32_t slot = alloc_track();
            auto& tr = tracks[slot];
            tr.obs_count = 1;
            tr.weighted_mz = mz[j];
            tr.total_int = intensity[j];
            tr.last_int = intensity[j];
            tr.last_rt = rt;
            append_obs(slot, mz[j], intensity[j], rt, threshold[j], scan_index);
            active.push_back(slot);
        }
        if (!first_scan && active.size() > 1) {
            pos_sort_a.clear();
            zero_gap_buf.clear();
            for (int32_t slot : active) {
                double li = tracks[slot].last_int;
                if (li > 0.0) pos_sort_a.push_back({desc_pos_key(li), slot});
                else zero_gap_buf.push_back(slot);
            }
            stable_radix_sort_pos();
            active.clear();
            for (const auto& it : pos_sort_a) active.push_back(it.slot);
            active.insert(active.end(), zero_gap_buf.begin(), zero_gap_buf.end());
        }
        if (active.size() > peak_active) peak_active = active.size();
        if (live_obs > peak_live_nodes) peak_live_nodes = live_obs;

        // Drain finished in reverse order matching features._advance_tracks [::-1]
        for (auto it = finished.rbegin(); it != finished.rend(); ++it) {
            drain_slot(*it, min_scans, on_finished);
        }
    }

    template <typename EmitTraceFn>
    void flush(int min_scans, EmitTraceFn&& on_finished) {
        auto rem = std::move(active);
        active.clear();
        for (int32_t slot : rem) {
            drain_slot(slot, min_scans, on_finished);
        }
    }

    template <typename EmitTraceFn>
    void drain_slot(int32_t slot, int min_scans, EmitTraceFn&& on_finished) {
        auto& tr = tracks[slot];
        bool keep = tr.obs_count >= min_scans;
        int32_t n_nodes = tr.node_count;
        if (keep && n_nodes > 0) {
            on_finished(tr.head, n_nodes, blocks);
        }
        int32_t bid = tr.head;
        while (bid >= 0) {
            int32_t nxt = blocks[bid].next;
            free_blocks.push_back(bid);
            bid = nxt;
        }
        live_obs -= static_cast<size_t>(n_nodes);
        free_tracks.push_back(slot);
    }

    static inline void copy_blocks(
        int32_t head, int32_t n_nodes, const std::vector<Block>& blks,
        double* out_mz, double* out_y, double* out_t, double* out_thr, int64_t* out_sidx
    ) {
        size_t pos = 0;
        int32_t bid = head;
        while (bid >= 0) {
            const auto& blk = blks[bid];
            size_t cnt = static_cast<size_t>(blk.count);
            std::memcpy(out_mz + pos, blk.mz, cnt * sizeof(double));
            std::memcpy(out_y + pos, blk.y, cnt * sizeof(double));
            std::memcpy(out_t + pos, blk.rt, cnt * sizeof(double));
            std::memcpy(out_thr + pos, blk.thr, cnt * sizeof(double));
            if (out_sidx) std::memcpy(out_sidx + pos, blk.sidx, cnt * sizeof(int64_t));
            pos += cnt;
            bid = blk.next;
        }
        (void)n_nodes;
    }
};

// ============================================================================
// Pilot Calibration in C++ (exact match to tuning.py + calibration.py)
// ============================================================================

static std::pair<double, double> crossings_cpp(const double* t, const double* y, size_t n, size_t apex, double level) {
    size_t left = apex, right = apex;
    while (left > 0 && y[left] > level) --left;
    while (right + 1 < n && y[right] > level) ++right;
    if (y[left] > level || y[right] > level || left == apex || right == apex) {
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
    double a = t[left] + (t[left + 1] - t[left]) * (level - y[left]) / (y[left + 1] - y[left]);
    double b = t[right - 1] + (t[right] - t[right - 1]) * (y[right - 1] - level) / (y[right - 1] - y[right]);
    return {a, b};
}

static double pilot_gaussian_sim_cpp(const double* t, const double* y, size_t n) {
    if (n < 5) return 0.0;
    size_t apex = 0;
    double height = y[0];
    for (size_t i = 1; i < n; ++i) {
        if (y[i] > height) { height = y[i]; apex = i; }
    }
    if (height <= 0.0) return 0.0;
    size_t left = apex, right = apex;
    while (left > 0 && y[left] >= height * 0.5) --left;
    while (right + 1 < n && y[right] >= height * 0.5) ++right;
    double sigma = std::max((t[right] - t[left]) / 2.355, 1e-6);
    double inv_h = 1.0 / height;
    double inv_s = 1.0 / sigma;
    double mean_y = 0.0, mean_g = 0.0;
    std::vector<double> model(n);
    for (size_t i = 0; i < n; ++i) {
        double z = (t[i] - t[apex]) * inv_s;
        double g = std::exp(-0.5 * z * z);
        model[i] = g;
        mean_y += y[i] * inv_h;
        mean_g += g;
    }
    mean_y /= static_cast<double>(n);
    mean_g /= static_cast<double>(n);
    double cov = 0.0, vy = 0.0, vg = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dy = y[i] * inv_h - mean_y;
        double dg = model[i] - mean_g;
        cov += dy * dg;
        vy += dy * dy;
        vg += dg * dg;
    }
    double denom = std::sqrt(vy * vg);
    if (denom == 0.0) return 0.0;
    double r = cov / denom;
    return std::min(1.0, std::max(0.0, r));
}

static bool measure_rep_cpp(
    const double* mz, const double* y, const double* t, const double* comp, size_t n,
    double search_da, double search_ppm, double min_sim,
    RepCandidateCpp& out, const char*& reject_reason,
    std::vector<double>& smooth, std::vector<double>& sc1, std::vector<double>& sc2, std::vector<double>& wbuf
) {
    size_t obs = 0;
    double ymax = -std::numeric_limits<double>::infinity();
    size_t raw_apex = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(mz[i]) || !std::isfinite(y[i]) || !std::isfinite(t[i]) || !std::isfinite(comp[i])) {
            reject_reason = "invalid_trace";
            return false;
        }
        if (y[i] > 0.0) ++obs;
        if (y[i] > ymax) { ymax = y[i]; raw_apex = i; }
    }
    if (n < 5 || obs < 5) { reject_reason = "short_trace"; return false; }
    if (ymax <= 0.0) { reject_reason = "invalid_trace"; return false; }

    gaussian_smooth_f64(y, n, 0.6, false, smooth, sc1, sc2, wbuf);
    std::vector<double> qbuf(y, y + n);
    double baseline = quantile_inplace(qbuf.data(), n, 0.1);
    size_t apex = 0;
    for (size_t i = 1; i < n; ++i) if (smooth[i] > smooth[apex]) apex = i;
    double amplitude = smooth[apex] - baseline;
    if (amplitude <= 0.0) { reject_reason = "flat_trace"; return false; }

    size_t max_cnt = 0;
    for (size_t i = 0; i < n; ++i) if (y[i] == ymax) ++max_cnt;
    if (max_cnt >= std::max<size_t>(3, n / 3)) { reject_reason = "plateau"; return false; }

    double half_lvl = baseline + amplitude * 0.5;
    bool left_flank = false, right_flank = false;
    for (size_t i = 0; i < n; ++i) {
        if (y[i] > 0.0 && y[i] <= half_lvl) {
            if (t[i] < t[apex]) left_flank = true;
            if (t[i] > t[apex]) right_flank = true;
        }
    }
    if (!left_flank || !right_flank) { reject_reason = "truncated_peak"; return false; }

    auto half = crossings_cpp(t, smooth.data(), n, apex, half_lvl);
    auto outer = crossings_cpp(t, smooth.data(), n, apex, baseline + amplitude * 0.1);
    if (std::isnan(outer.first)) {
        outer = crossings_cpp(t, y, n, raw_apex, baseline + amplitude * 0.1);
    }
    if (std::isnan(half.first) || std::isnan(outer.first)) { reject_reason = "truncated_peak"; return false; }

    std::vector<double> cmz;
    cmz.reserve(n);
    bool has_comp = false;
    for (size_t i = 0; i < n; ++i) {
        if (y[i] >= half_lvl && t[i] >= half.first && t[i] <= half.second) {
            cmz.push_back(mz[i]);
            if (comp[i] > 0.0) has_comp = true;
        }
    }
    if (cmz.size() < 3) { reject_reason = "undersampled_peak"; return false; }
    if (has_comp) { reject_reason = "competing_mass"; return false; }

    std::vector<double> mcopy = cmz;
    double center = median_inplace(mcopy.data(), mcopy.size());
    for (size_t i = 0; i < cmz.size(); ++i) mcopy[i] = std::abs(cmz[i] - center);
    double err = quantile_inplace(mcopy.data(), mcopy.size(), 0.95);
    double search = std::max(search_da, center * search_ppm * 1e-6);
    if (err > search * 0.4) { reject_reason = "mass_near_search_boundary"; return false; }

    std::vector<double> excess(n);
    for (size_t i = 0; i < n; ++i) excess[i] = std::max(0.0, y[i] - baseline);
    double sim = pilot_gaussian_sim_cpp(t, excess.data(), n);
    if (sim < min_sim) { reject_reason = "poor_gaussian_shape"; return false; }

    out.mz = center;
    out.rt = t[apex];
    out.start = half.first;
    out.end = half.second;
    out.height = ymax;
    out.fwhm = half.second - half.first;
    out.width = outer.second - outer.first;
    out.mass_error_da = err;
    out.mass_error_ppm = err / center * 1e6;
    out.observations = static_cast<int>(cmz.size());
    out.gsim = sim;
    reject_reason = nullptr;
    return true;
}

std::vector<PilotPolResult> run_pilot_calibration_cpp(
    const DecodedFile& file, const PilotConfigCpp& cfg, int n_threads
) {
    const auto& ms1 = file.ms1;
    size_t n_scans = ms1.n_scans();
    size_t n_regions = cfg.mz_breaks.size() + 1;
    size_t heap_cap = static_cast<size_t>(cfg.tuning_max_peaks) * 10;
    if (n_threads < 1) n_threads = 1;

    struct HeapEntry {
        double height;
        int64_t seq;
        RepCandidateCpp rep;
        // min-heap comparator (smallest height at top)
        bool operator>(const HeapEntry& o) const {
            return height > o.height || (height == o.height && seq > o.seq);
        }
    };

    struct PolState {
        TracePool tracker;
        double block_start = 0.0;
        int block_scans = 0;
        bool has_last_rt = false;
        double last_rt = 0.0;
        std::vector<std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>>> heaps;
        PilotPolResult res;
    };

    std::unordered_map<int8_t, PolState> states;
    std::vector<int8_t> pol_order;
    int64_t seq = 0;

    std::vector<double> t_mz, t_y, t_t, t_c, smooth, sc1, sc2, wbuf;
    std::vector<MassRegionRec> empty_regions;

    auto consume_trace = [&](PolState& st, int32_t head, int32_t n_nodes, const std::vector<TracePool::Block>& blks) {
        t_mz.resize(static_cast<size_t>(n_nodes));
        t_y.resize(static_cast<size_t>(n_nodes));
        t_t.resize(static_cast<size_t>(n_nodes));
        t_c.resize(static_cast<size_t>(n_nodes));
        TracePool::copy_blocks(head, n_nodes, blks, t_mz.data(), t_y.data(), t_t.data(), t_c.data(), nullptr);
        RepCandidateCpp rep{};
        const char* rej = nullptr;
        if (!measure_rep_cpp(
                t_mz.data(), t_y.data(), t_t.data(), t_c.data(), static_cast<size_t>(n_nodes),
                cfg.tuning_search_da, cfg.tuning_search_ppm, cfg.tuning_min_gaussian_similarity,
                rep, rej, smooth, sc1, sc2, wbuf)) {
            st.res.rejected[rej] += 1;
            return;
        }
        st.res.total_candidates += 1;
        ++seq;
        size_t reg = static_cast<size_t>(
            std::upper_bound(cfg.mz_breaks.begin(), cfg.mz_breaks.end(), rep.mz) - cfg.mz_breaks.begin()
        );
        rep.region = static_cast<int>(reg);
        st.res.candidate_counts[reg] += 1;
        auto& pool = st.heaps[reg];
        if (pool.size() < heap_cap) {
            pool.push({rep.height, seq, rep});
        } else if (rep.height > pool.top().height || (rep.height == pool.top().height && seq > pool.top().seq)) {
            pool.pop();
            pool.push({rep.height, seq, rep});
        }
    };

    bool pilot_cache_matches =
        cfg.profile_centroid && file.pilot_cache.valid &&
        file.pilot_cache.n_regions == n_regions &&
        file.pilot_cache.has_scan.size() == n_scans &&
        file.pilot_cache.mz_breaks == cfg.mz_breaks &&
        file.pilot_cache.tuning_peak_limit == cfg.tuning_peak_limit &&
        file.pilot_cache.tuning_search_da == cfg.tuning_search_da &&
        file.pilot_cache.tuning_search_ppm == cfg.tuning_search_ppm &&
        file.pilot_cache.noise_window_da == cfg.noise_window_da &&
        file.pilot_cache.profile_min_points == cfg.profile_min_points &&
        file.pilot_cache.profile_gap_factor == cfg.profile_gap_factor;

    auto scan_uses_pilot_cache = [&](size_t s) -> bool {
        return pilot_cache_matches && !ms1.centroided[s] && file.pilot_cache.has_scan[s];
    };

    bool any_uncovered_prof = false;
    if (cfg.profile_centroid) {
        for (size_t s = 0; s < n_scans; ++s) {
            if (!ms1.centroided[s] && !scan_uses_pilot_cache(s)) {
                any_uncovered_prof = true;
                break;
            }
        }
    }
    bool use_pcache = any_uncovered_prof &&
                      file.ensure_profile_cache(
                          cfg.noise_window_da, cfg.profile_min_points, cfg.profile_gap_factor, n_threads
                      );

    struct PilotWorkerScratch {
        ProfileScratch prof_sc;
        std::vector<double> cmz, cy, cthr, mmz, my, mthr, vbuf;
        std::vector<size_t> sel_idx, cuts;
    };

    // Helper for preparing one scan's strongest_per_region + competing_peaks (thread-safe!)
    struct PilotScanPrep {
        std::vector<double> sel_mz, sel_y, sel_flags;
        std::vector<int64_t> sel_counts;
        std::string error;
    };

    std::vector<double> ms1_batch_buf;
    std::vector<double> pcache_batch_buf;
    std::vector<double> pilot_batch_buf;

    auto prep_pilot_scan = [&](size_t s, size_t b0, PilotScanPrep& out, PilotWorkerScratch& ws) {
        try {
            const double* cur_mz = nullptr;
            const double* cur_y = nullptr;
            size_t cur_n = 0;
            if (!ms1.centroided[s]) {
                if (!cfg.profile_centroid)
                    throw std::runtime_error("Profile MS1 spectrum; profile_mode is 'reject'");
                if (use_pcache) {
                    const double* dummy_thr = nullptr;
                    file.profile_cache.data.batch_slice(s, b0, pcache_batch_buf, cur_mz, cur_y, dummy_thr, cur_n);
                } else {
                    const double* smz = nullptr;
                    const double* sy = nullptr;
                    size_t n = 0;
                    ms1.batch_slice(s, b0, ms1_batch_buf, smz, sy, n);
                    profile_baseline_bins_cpp(smz, sy, n, cfg.noise_window_da,
                                              ws.prof_sc.base_raw, &ws.prof_sc.bin_scratch);
                    centroid_profile_cpp(smz, sy, ws.prof_sc.base_raw.data(), ws.prof_sc.base_raw.data(), n,
                                         cfg.profile_min_points, cfg.profile_gap_factor,
                                         ws.cmz, ws.cy, ws.cthr, &ws.prof_sc);
                    cur_mz = ws.cmz.data();
                    cur_y = ws.cy.data();
                    cur_n = ws.cmz.size();
                }
            } else {
                const double* smz = nullptr;
                const double* sy = nullptr;
                size_t n = 0;
                ms1.batch_slice(s, b0, ms1_batch_buf, smz, sy, n);
                if (ms1.im_scans[s] > 1 && cfg.centroid_mz_tolerance_da > 0.0) {
                    merge_centroids_cpp(smz, sy, nullptr, n, cfg.centroid_mz_tolerance_da, ws.mmz, ws.my, ws.mthr);
                    cur_mz = ws.mmz.data();
                    cur_y = ws.my.data();
                    cur_n = ws.mmz.size();
                } else {
                    cur_mz = smz;
                    cur_y = sy;
                    cur_n = n;
                }
            }

            prepare_pilot_scan_centroids_cpp(
                cur_mz, cur_y, cur_n, cfg.mz_breaks, cfg.tuning_peak_limit,
                cfg.tuning_search_da, cfg.tuning_search_ppm,
                out.sel_mz, out.sel_y, out.sel_flags, out.sel_counts,
                ws.sel_idx, ws.cuts, ws.vbuf
            );
        } catch (const std::exception& e) {
            out.error = e.what();
        }
    };

    FixedThreadPool pool(n_threads);
    std::vector<PilotWorkerScratch> worker_sc(static_cast<size_t>(n_threads));
    const size_t BATCH_MAX_SCANS = 128;
    const size_t BATCH_MAX_POINTS =
        std::max<size_t>(2000000ULL, static_cast<size_t>(n_threads) * 500000ULL);
    std::vector<PilotScanPrep> batch_prep;
    PilotScanPrep single_prep;
    const auto& ms1_offs = ms1.offsets();
    const auto& pc_offs = file.profile_cache.data.offsets;
    const auto& plt_offs = file.pilot_cache.data.offsets;

    for (size_t b0 = 0; b0 < n_scans; ) {
        size_t b1 = b0;
        size_t b_ms1_pts = 0;
        size_t b_pc_pts = 0;
        size_t b_plt_pts = 0;
        bool need_ms1 = false;
        bool need_pc = false;
        bool need_plt = false;
        size_t work_scans = 0;
        while (b1 < n_scans && (b1 - b0) < BATCH_MAX_SCANS) {
            bool use_plt = scan_uses_pilot_cache(b1);
            bool use_pc = (!use_plt && !ms1.centroided[b1] && use_pcache);
            size_t m_sp = (!use_plt && !use_pc) ? static_cast<size_t>(ms1_offs[b1 + 1] - ms1_offs[b1]) : 0;
            size_t p_sp = (use_pc && b1 + 1 < pc_offs.size())
                              ? static_cast<size_t>(pc_offs[b1 + 1] - pc_offs[b1])
                              : 0;
            size_t q_sp = (use_plt && b1 + 1 < plt_offs.size())
                              ? static_cast<size_t>(plt_offs[b1 + 1] - plt_offs[b1])
                              : 0;
            size_t next_m = b_ms1_pts + m_sp;
            size_t next_p = b_pc_pts + p_sp;
            size_t next_q = b_plt_pts + q_sp;
            if (b1 > b0 && (next_m > BATCH_MAX_POINTS || next_p > BATCH_MAX_POINTS || next_q > BATCH_MAX_POINTS))
                break;
            b_ms1_pts = next_m;
            b_pc_pts = next_p;
            b_plt_pts = next_q;
            if (use_plt) need_plt = true;
            else if (use_pc) { need_pc = true; ++work_scans; }
            else { need_ms1 = true; ++work_scans; }
            ++b1;
        }
        size_t bsz = b1 - b0;
        if (need_ms1 && ms1.spilled()) ms1.read_batch(b0, b1, ms1_batch_buf);
        if (need_pc && file.profile_cache.data.spilled) file.profile_cache.data.read_batch(b0, b1, pcache_batch_buf);
        if (need_plt && file.pilot_cache.data.spilled) file.pilot_cache.data.read_batch(b0, b1, pilot_batch_buf);

        bool parallel = (n_threads > 1 && work_scans >= 4);
        if (parallel) {
            batch_prep.resize(bsz);
            std::atomic<size_t> nxt{0};
            int nt = std::min<int>(n_threads, static_cast<int>(work_scans));
            pool.run(nt, [&](int wid) {
                auto& ws = worker_sc[static_cast<size_t>(wid)];
                while (true) {
                    size_t k = nxt.fetch_add(1, std::memory_order_relaxed);
                    if (k >= bsz) break;
                    size_t s = b0 + k;
                    if (scan_uses_pilot_cache(s)) continue;
                    batch_prep[k].error.clear();
                    prep_pilot_scan(s, b0, batch_prep[k], ws);
                }
            });
        }
        for (size_t k = 0; k < bsz; ++k) {
            size_t s = b0 + k;
            int8_t pol = ms1.polarities[s];
            double rt = ms1.rts[s];
            auto it = states.find(pol);
            if (it == states.end()) {
                auto& st = states[pol];
                st.block_start = rt;
                st.heaps.resize(n_regions);
                st.res.polarity = pol;
                st.res.selected_centroids.assign(n_regions, 0);
                st.res.candidate_counts.assign(n_regions, 0);
                pol_order.push_back(pol);
                it = states.find(pol);
            }
            auto& st = it->second;
            double obs_lo = (s < ms1.raw_obs_low.size()) ? ms1.raw_obs_low[s] : std::numeric_limits<double>::quiet_NaN();
            double obs_hi = (s < ms1.raw_obs_high.size()) ? ms1.raw_obs_high[s] : std::numeric_limits<double>::quiet_NaN();
            if (std::isfinite(obs_lo) && std::isfinite(obs_hi)) {
                if (obs_lo < st.res.obs_low) st.res.obs_low = obs_lo;
                if (obs_hi > st.res.obs_high) st.res.obs_high = obs_hi;
            }
            if (std::isfinite(ms1.acq_low[s]) && std::isfinite(ms1.acq_high[s])) {
                st.res.metadata_scans += 1;
                if (ms1.acq_low[s] < st.res.acq_low) st.res.acq_low = ms1.acq_low[s];
                if (ms1.acq_high[s] > st.res.acq_high) st.res.acq_high = ms1.acq_high[s];
            }
            st.res.invalid_scans += ms1.invalid_acq_range[s];

            if (st.has_last_rt) {
                double delta = rt - st.last_rt;
                if (delta <= 0.0) throw std::runtime_error("MS1 retention times must increase strictly within each polarity");
                st.res.all_intervals.push_back(delta);
            }
            st.has_last_rt = true;
            st.last_rt = rt;
            st.res.ms1_scans += 1;

            if (rt - st.block_start >= cfg.tuning_block_seconds || st.block_scans >= cfg.tuning_block_scans) {
                st.tracker.flush(5, [&](int32_t h, int32_t nn, const std::vector<TracePool::Block>& blks) {
                    consume_trace(st, h, nn, blks);
                });
                st.block_start = rt;
                st.block_scans = 0;
            }
            st.block_scans += 1;

            const double* smz_p = nullptr;
            const double* sy_p = nullptr;
            const double* sfl_p = nullptr;
            size_t sn = 0;
            if (scan_uses_pilot_cache(s)) {
                file.pilot_cache.data.batch_slice(s, b0, pilot_batch_buf, smz_p, sy_p, sfl_p, sn);
                const int64_t* scnt = file.pilot_cache.sel_counts.data() + s * n_regions;
                for (size_t r = 0; r < n_regions; ++r) st.res.selected_centroids[r] += scnt[r];
            } else {
                PilotScanPrep* pp = nullptr;
                if (parallel) {
                    pp = &batch_prep[k];
                } else {
                    single_prep.error.clear();
                    prep_pilot_scan(s, b0, single_prep, worker_sc[0]);
                    pp = &single_prep;
                }
                if (!pp->error.empty()) throw std::runtime_error(pp->error);
                for (size_t r = 0; r < n_regions; ++r) st.res.selected_centroids[r] += pp->sel_counts[r];
                smz_p = pp->sel_mz.data();
                sy_p = pp->sel_y.data();
                sfl_p = pp->sel_flags.data();
                sn = pp->sel_mz.size();
            }
            st.tracker.advance(
                smz_p, sy_p, sfl_p, sn,
                rt, -1, cfg.tuning_search_ppm, cfg.tuning_search_da, empty_regions,
                1, cfg.max_gap_seconds, 5,
                [&](int32_t h, int32_t nn, const std::vector<TracePool::Block>& blks) {
                    consume_trace(st, h, nn, blks);
                }
            );
        }
        b0 = b1;
    }

    std::vector<PilotPolResult> results;
    for (int8_t pol : pol_order) {
        auto& st = states[pol];
        st.tracker.flush(5, [&](int32_t h, int32_t nn, const std::vector<TracePool::Block>& blks) {
            consume_trace(st, h, nn, blks);
        });
        for (size_t r = 0; r < n_regions; ++r) {
            auto& pool = st.heaps[r];
            while (!pool.empty()) {
                st.res.candidates.push_back(pool.top().rep);
                pool.pop();
            }
        }
        results.push_back(std::move(st.res));
    }
    return results;
}

// ============================================================================
// Feature Segmentation & Summarization in C++ (exact match to summary.py)
// ============================================================================

static void span_state_cpp(const double* y, size_t left, size_t right,
                           size_t& out_l, size_t& out_r, int& out_cnt, size_t& out_apex) {
    while (left < right && y[left] == 0.0) ++left;
    while (right > left && y[right - 1] == 0.0) --right;
    out_l = left;
    out_r = right;
    out_apex = left;
    out_cnt = 0;
    if (left < right) {
        double h = y[left];
        for (size_t i = left; i < right; ++i) {
            double v = y[i];
            if (v > 0.0) ++out_cnt;
            if (v > h || (std::isnan(v) && !std::isnan(h))) {
                out_apex = i;
                h = v;
            }
        }
    }
}

static bool is_noisy_guard_cpp(const double* values, size_t n, size_t apex_rel, double noise, double noise_limit,
                               std::vector<double>& scratch) {
    if (noise <= noise_limit) return false;
    if (n < 20) return true;
    double peak = values[apex_rel];
    if (peak <= 0.0) return true;
    scratch.assign(values, values + n);
    double med = median_inplace(scratch.data(), n);
    if (med >= 0.25 * peak) return true;
    // 3-point binomial filter [0.25, 0.5, 0.25]
    scratch.resize(n);
    scratch[0] = 0.5 * values[0] + 0.25 * values[1];
    for (size_t i = 1; i + 1 < n; ++i) scratch[i] = 0.25 * values[i - 1] + 0.5 * values[i] + 0.25 * values[i + 1];
    scratch[n - 1] = 0.25 * values[n - 2] + 0.5 * values[n - 1];
    size_t sm_apex = 0;
    for (size_t i = 1; i < n; ++i) if (scratch[i] > scratch[sm_apex]) sm_apex = i;
    double nsc_sm = noise_score_at_apex_f64(scratch.data(), n, sm_apex);
    return std::max(0.0, noise - nsc_sm) >= 1.0;
}

static void find_maxima_cpp(
    const double* values, const double* times, size_t n, const PolarityConfigCpp& cfg,
    std::vector<size_t>& out_peaks,
    std::vector<double>& smooth, std::vector<double>& sc1, std::vector<double>& sc2, std::vector<double>& wbuf
) {
    out_peaks.clear();
    if (n == 0) return;
    double sigma = cfg.smoothing_sigma;
    int distance = cfg.peak_distance;
    if (n > 1 && (cfg.smoothing_seconds > 0.0 || cfg.peak_distance_seconds > 0.0)) {
        sc1.resize(n - 1);
        for (size_t i = 0; i + 1 < n; ++i) sc1[i] = times[i + 1] - times[i];
        double dt = median_inplace(sc1.data(), n - 1);
        if (dt > 0.0) {
            if (cfg.smoothing_seconds > 0.0) sigma = std::max(1e-6, cfg.smoothing_seconds / dt);
            if (cfg.peak_distance_seconds > 0.0) {
                double dval = std::ceil(cfg.peak_distance_seconds / dt);
                if (!std::isfinite(dval) || dval > static_cast<double>(n)) dval = static_cast<double>(n);
                distance = std::max(1, static_cast<int>(dval));
            }
        }
    }
    gaussian_smooth_f64(values, n, sigma, true, smooth, sc1, sc2, wbuf);
    size_t slen = smooth.size();
    // Local maxima on padded smooth
    std::vector<size_t> peaks;
    peaks.reserve(slen / 4 + 1);
    size_t idx = 1;
    while (idx + 1 < slen) {
        if (smooth[idx] > smooth[idx - 1]) {
            size_t end = idx;
            while (end + 1 < slen && smooth[end + 1] == smooth[idx]) ++end;
            if (end + 1 < slen && smooth[end] > smooth[end + 1]) {
                peaks.push_back((idx + end) / 2);
            }
            idx = end;
        }
        ++idx;
    }
    if (peaks.empty()) return;
    double smax = 0.0;
    for (double v : smooth) if (v > smax) smax = v;
    double min_prom = smax * cfg.peak_prominence;

    std::vector<uint8_t> keep(peaks.size(), 1);
    if (distance > 1 && peaks.size() > 1) {
        std::vector<size_t> ord(peaks.size());
        std::iota(ord.begin(), ord.end(), 0);
        // Stable descending by smooth[peaks[c]] (matching scipy/select_peaks; ties keep higher index last -> processed first)
        std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
            return smooth[peaks[a]] < smooth[peaks[b]];
        });
        for (size_t oi = ord.size(); oi-- > 0;) {
            size_t cand = ord[oi];
            if (!keep[cand]) continue;
            size_t p_cand = peaks[cand];
            for (size_t nb = cand; nb-- > 0;) {
                if (p_cand - peaks[nb] >= static_cast<size_t>(distance)) break;
                keep[nb] = 0;
            }
            for (size_t nb = cand + 1; nb < peaks.size(); ++nb) {
                if (peaks[nb] - p_cand >= static_cast<size_t>(distance)) break;
                keep[nb] = 0;
            }
        }
    }
    // Prominence check
    for (size_t c = 0; c < peaks.size(); ++c) {
        if (!keep[c]) continue;
        size_t pk = peaks[c];
        double h = smooth[pk];
        double lmin = h, rmin = h;
        for (size_t j = pk + 1; j-- > 0;) {
            if (smooth[j] > h) break;
            if (smooth[j] < lmin) lmin = smooth[j];
        }
        for (size_t j = pk; j < slen; ++j) {
            if (smooth[j] > h) break;
            if (smooth[j] < rmin) rmin = smooth[j];
        }
        if (h - std::max(lmin, rmin) < min_prom) keep[c] = 0;
    }
    // Raw median gate
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(values[i])) return;
    }
    sc1.assign(values, values + n);
    double med = median_inplace(sc1.data(), n);
    std::vector<size_t> raw_peaks;
    for (size_t c = 0; c < peaks.size(); ++c) {
        if (!keep[c]) continue;
        size_t rp = peaks[c] - 1;
        if (rp < n && values[rp] > med) raw_peaks.push_back(rp);
    }
    // _filter_shallow_valleys (valley_ratio = 0.80)
    if (raw_peaks.size() < 2) {
        out_peaks.swap(raw_peaks);
        return;
    }
    out_peaks.push_back(raw_peaks[0]);
    for (size_t i = 1; i < raw_peaks.size(); ++i) {
        size_t pk = raw_peaks[i];
        size_t prev = out_peaks.back();
        double val = values[prev];
        for (size_t j = prev + 1; j <= pk; ++j) if (values[j] < val) val = values[j];
        if (val <= 0.80 * std::min(values[prev], values[pk])) {
            out_peaks.push_back(pk);
        } else if (values[pk] > values[prev]) {
            out_peaks.back() = pk;
        }
    }
}

static size_t nearest_acq_idx(const double* times, size_t n, double target) {
    size_t after = static_cast<size_t>(std::lower_bound(times, times + n, target) - times);
    if (after >= n) after = n - 1;
    size_t before = (after > 0) ? (after - 1) : 0;
    return (std::abs(times[before] - target) < std::abs(times[after] - target)) ? before : after;
}

// O(N_feat * log N_pts) mathematically exact EIC bleed check using mz-sorted PostFilterPol!
static void eval_eic_bleed_indexed(
    PostFilterPol& pf,
    const std::vector<size_t>& feat_idxs,
    const std::vector<FeatureRecCpp>& features,
    const PolarityConfigCpp& eff,
    std::vector<uint8_t>& drop_flags,
    FixedThreadPool& pool
) {
    size_t n_scans = pf.scan_rts.size();
    if (n_scans < 40 || (pf.scan_rts.back() - pf.scan_rts.front()) < 60.0) return;
    int n_threads = pool.size();
    pf.build_mz_index(n_threads);
    double total_rt = pf.scan_rts.back() - pf.scan_rts.front();
    size_t step = std::max<size_t>(1, n_scans / 400);
    const SortedPt* spts = pf.pts.data();
    size_t n_pts = pf.pts.size();

    auto worker = [&](size_t f_begin, size_t f_end) {
        std::vector<int32_t> scan_stamp(n_scans, 0);
        std::vector<double> scan_max(n_scans, 0.0);
        std::vector<int32_t> hit_scans;
        std::vector<double> flank_vals;
        std::vector<double> glob_vals;
        int32_t stamp = 0;

        for (size_t k = f_begin; k < f_end; ++k) {
            size_t fi = feat_idxs[k];
            const auto& f = features[fi];
            double m = f.mz;
            double tol = lookup_radius(m, eff.mz_tolerance_da, eff.mz_tolerance_ppm, eff.regions, 0);
            double r0 = f.rt_start, r1 = f.rt_end, h = f.peak_height;
            double span = std::max(1.0, r1 - r0);
            double w = std::max(60.0, 3.0 * span);

            size_t s_lo = static_cast<size_t>(std::lower_bound(pf.scan_rts.begin(), pf.scan_rts.end(), r0 - w) - pf.scan_rts.begin());
            size_t s_a = static_cast<size_t>(std::lower_bound(pf.scan_rts.begin(), pf.scan_rts.end(), r0) - pf.scan_rts.begin());
            size_t s_b = static_cast<size_t>(std::upper_bound(pf.scan_rts.begin(), pf.scan_rts.end(), r1) - pf.scan_rts.begin());
            size_t s_hi = static_cast<size_t>(std::upper_bound(pf.scan_rts.begin(), pf.scan_rts.end(), r1 + w) - pf.scan_rts.begin());

            const SortedPt* it0 = std::lower_bound(
                spts, spts + n_pts, m - tol, [](const SortedPt& p, double v) { return p.mz < v; }
            );
            const SortedPt* it1 = std::upper_bound(
                it0, spts + n_pts, m + tol, [](double v, const SortedPt& p) { return v < p.mz; }
            );
            if (it0 >= it1) continue;

            if (++stamp == 0) {
                std::fill(scan_stamp.begin(), scan_stamp.end(), 0);
                stamp = 1;
            }
            hit_scans.clear();
            for (const SortedPt* p = it0; p < it1; ++p) {
                int32_t sc = p->scan;
                double v = p->intensity;
                if (v <= 0.0) continue;
                if (scan_stamp[sc] != stamp) {
                    scan_stamp[sc] = stamp;
                    scan_max[sc] = v;
                    hit_scans.push_back(sc);
                } else if (v > scan_max[sc]) {
                    scan_max[sc] = v;
                }
            }

            size_t n_left = s_a - s_lo;
            size_t n_right = s_hi - s_b;
            size_t n_flank = n_left + n_right;
            flank_vals.clear();
            size_t p_left = 0, p_right = 0;

            glob_vals.clear();
            double first_rt = std::numeric_limits<double>::infinity();
            double last_rt = -std::numeric_limits<double>::infinity();

            for (int32_t sc : hit_scans) {
                size_t s = static_cast<size_t>(sc);
                double v = scan_max[sc];
                if (s >= s_lo && s < s_a) {
                    flank_vals.push_back(v);
                    ++p_left;
                } else if (s >= s_b && s < s_hi) {
                    flank_vals.push_back(v);
                    ++p_right;
                }
                if ((s % step) == 0 && !(s >= s_a && s < s_b)) {
                    glob_vals.push_back(v);
                    double rt_s = pf.scan_rts[s];
                    if (rt_s < first_rt) first_rt = rt_s;
                    if (rt_s > last_rt) last_rt = rt_s;
                }
            }

            if (n_flank >= 10 && !flank_vals.empty()) {
                size_t p = flank_vals.size();
                size_t z = n_flank - p;
                size_t mid = n_flank / 2;
                if (mid >= z) {
                    size_t k = mid - z;
                    std::nth_element(flank_vals.begin(), flank_vals.begin() + k, flank_vals.end());
                    double f_med_all = flank_vals[k];
                    if (f_med_all > 0.0 && h < 3.0 * f_med_all) {
                        drop_flags[fi] = 1;
                        continue;
                    }
                }
                if (n_left >= 5 && n_right >= 5) {
                    double l_occ = static_cast<double>(p_left) / static_cast<double>(n_left);
                    double r_occ = static_cast<double>(p_right) / static_cast<double>(n_right);
                    if (std::min(l_occ, r_occ) >= 0.35) {
                        size_t pk = p / 2;
                        std::nth_element(flank_vals.begin(), flank_vals.begin() + pk, flank_vals.end());
                        if (h < 3.0 * flank_vals[pk]) {
                            drop_flags[fi] = 1;
                            continue;
                        }
                    }
                }
            }

            size_t total_strided = (n_scans + step - 1) / step;
            size_t inside_strided = 0;
            if (s_b > s_a) {
                size_t first_in = ((s_a + step - 1) / step) * step;
                if (first_in < s_b) inside_strided = (s_b - 1 - first_in) / step + 1;
            }
            size_t checked = total_strided - inside_strided;
            if (checked >= 20 && !glob_vals.empty()) {
                size_t gp = glob_vals.size();
                size_t z = checked - gp;
                size_t mid = checked / 2;
                if (mid >= z) {
                    size_t k = mid - z;
                    std::nth_element(glob_vals.begin(), glob_vals.begin() + k, glob_vals.end());
                    double g_med_all = glob_vals[k];
                    if (g_med_all > 0.0 && h < 3.0 * g_med_all) {
                        drop_flags[fi] = 1;
                        continue;
                    }
                }
                if (static_cast<double>(gp) / static_cast<double>(checked) >= 0.20 &&
                    (last_rt - first_rt) / total_rt >= 0.40) {
                    size_t pk = gp / 2;
                    std::nth_element(glob_vals.begin(), glob_vals.begin() + pk, glob_vals.end());
                    if (h < 3.0 * glob_vals[pk]) {
                        drop_flags[fi] = 1;
                        continue;
                    }
                }
            }
        }
    };

    size_t nf = feat_idxs.size();
    if (n_threads > 1 && nf >= 256) {
        int nt = std::min<int>(n_threads, static_cast<int>(nf / 64));
        if (nt < 1) nt = 1;
        size_t chunk = (nf + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
        pool.run(nt, [&](int wid) {
            size_t a = static_cast<size_t>(wid) * chunk;
            size_t b = std::min(nf, a + chunk);
            if (a < b) worker(a, b);
        });
    } else {
        worker(0, nf);
    }
}

std::unique_ptr<ExtractedState> extract_features_cpp(
    const DecodedFile& file,
    const std::unordered_map<int8_t, PolarityConfigCpp>& cfg_by_pol,
    const PolarityConfigCpp& default_cfg,
    bool keep_post_ms1,
    bool keep_traces,
    bool do_eic_bleed,
    int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    auto state = std::make_unique<ExtractedState>();
    const auto& ms1 = file.ms1;
    size_t n_scans = ms1.n_scans();

    auto get_cfg = [&](int8_t pol) -> const PolarityConfigCpp& {
        auto it = cfg_by_pol.find(pol);
        if (it != cfg_by_pol.end()) return it->second;
        if (pol == POL_UNKNOWN && cfg_by_pol.size() == 1) return cfg_by_pol.begin()->second;
        return default_cfg;
    };

    struct PolCtx {
        TracePool tracker;
        std::vector<double> acq_times;
    };
    std::unordered_map<int8_t, PolCtx> ctx_by_pol;
    std::vector<int8_t> pol_order;

    // Reusable trace buffers
    std::vector<double> tr_mz, tr_y, tr_t, tr_thr;
    std::vector<int64_t> tr_sidx;

    struct IntervalRec {
        size_t left, right, apex;
        bool split, terminal, has_noise;
        double noise;
        int count;
    };

    struct SumScratch {
        std::vector<double> smooth, sc1, sc2, wbuf, guard_buf;
        std::vector<size_t> peaks, valleys;
        std::vector<IntervalRec> intervals, next_intervals;
    };
    SumScratch main_sum_scratch;

    auto summarize_raw = [&](const double* mz_p, const double* y_p, const double* t_p,
                             const double* thr_p, const int64_t* sidx_p, size_t len,
                             int8_t pol, const PolarityConfigCpp& cfg,
                             const double* acq_p, size_t acq_len,
                             SumScratch& sc,
                             std::vector<FeatureRecCpp>& out_feats,
                             std::vector<double>& out_ty, std::vector<double>& out_tt,
                             std::vector<DiscardedSpanCpp>& out_disc) {
        size_t l0, r0, ap0;
        int cnt0;
        span_state_cpp(y_p, 0, len, l0, r0, cnt0, ap0);
        if (l0 == r0 || cnt0 < cfg.min_scans) return;
        double parent_mass = weighted_central_mz_f64(mz_p + l0, y_p + l0, r0 - l0, ap0 - l0);

        sc.intervals.clear();
        sc.intervals.push_back({l0, r0, ap0, false, false, false, 0.0, cnt0});
        double noise_limit = cfg.peak_shape_guard ? cfg.peak_noise_score_limit : std::numeric_limits<double>::infinity();

        if (cfg.segment) {
            for (int pass = 0; pass < cfg.segmentation_passes; ++pass) {
                sc.next_intervals.clear();
                bool all_term = true;
                for (auto& iv : sc.intervals) {
                    if (iv.terminal) {
                        sc.next_intervals.push_back(iv);
                        continue;
                    }
                    const double* vals = y_p + iv.left;
                    size_t ilen = iv.right - iv.left;
                    double nsc = noise_score_at_apex_f64(vals, ilen, iv.apex - iv.left);
                    if (iv.count < 5 || is_noisy_guard_cpp(vals, ilen, iv.apex - iv.left, nsc, noise_limit, sc.guard_buf)) {
                        iv.terminal = true;
                        iv.has_noise = true;
                        iv.noise = nsc;
                        sc.next_intervals.push_back(iv);
                        continue;
                    }
                    find_maxima_cpp(vals, t_p + iv.left, ilen, cfg, sc.peaks, sc.smooth, sc.sc1, sc.sc2, sc.wbuf);
                    if (sc.peaks.size() < 2) {
                        iv.terminal = true;
                        iv.has_noise = true;
                        iv.noise = nsc;
                        sc.next_intervals.push_back(iv);
                        continue;
                    }
                    auto& valleys = sc.valleys;
                    valleys.clear();
                    if (valleys.capacity() < sc.peaks.size() + 1) valleys.reserve(sc.peaks.size() + 1);
                    valleys.push_back(iv.left);
                    for (size_t pi = 0; pi + 1 < sc.peaks.size(); ++pi) {
                        size_t a = sc.peaks[pi], b = sc.peaks[pi + 1];
                        if (b - a >= 2) {
                            size_t vmin = a + 1;
                            for (size_t j = a + 2; j < b; ++j) if (vals[j] < vals[vmin]) vmin = j;
                            valleys.push_back(iv.left + vmin);
                        } else {
                            valleys.push_back(iv.left + b);
                        }
                    }
                    valleys.push_back(iv.right);
                    for (size_t vi = 0; vi + 1 < valleys.size(); ++vi) {
                        size_t aa, bb, top;
                        int obs;
                        span_state_cpp(y_p, valleys[vi], valleys[vi + 1], aa, bb, obs, top);
                        if (aa < bb) {
                            sc.next_intervals.push_back({aa, bb, top, true, false, false, 0.0, obs});
                            all_term = false;
                        }
                    }
                }
                sc.intervals.swap(sc.next_intervals);
                if (all_term) break;
            }
        }

        for (const auto& iv : sc.intervals) {
            if (iv.count < cfg.min_scans) continue;
            const double* vals = y_p + iv.left;
            const double* times = t_p + iv.left;
            const double* mzs = mz_p + iv.left;
            size_t ilen = iv.right - iv.left;
            if (!has_continuity_core_f64(vals, ilen, cfg.min_scans)) continue;
            size_t apex_rel = iv.apex - iv.left;
            double nsc = iv.has_noise ? iv.noise : noise_score_at_apex_f64(vals, ilen, apex_rel);
            double gsim = 0.0, fwhm = 0.0;
            gaussian_similarity_and_fwhm_f64(times, vals, ilen, apex_rel, gsim, fwhm);
            bool guarded = cfg.peak_shape_guard && is_noisy_guard_cpp(vals, ilen, apex_rel, nsc, noise_limit, sc.guard_buf);
            if (guarded && (gsim < 0.50 || nsc > 6.0)) {
                double dmass = weighted_central_mz_f64(mzs, vals, ilen, apex_rel);
                uint8_t is_long_bleed =
                    ((times[ilen - 1] - times[0]) >= 120.0 && iv.count >= 30) ? 1 : 0;
                out_disc.push_back({dmass, times[0], times[ilen - 1], pol, is_long_bleed});
                continue;
            }
            double height = y_p[iv.apex];
            double area = integrated_area_seconds_f64(times, vals, ilen);
            double threshold = thr_p[iv.apex];
            if (cfg.noise_mode == 1 && cfg.noise_estimator == 0 && cfg.peak_shape_guard &&
                cfg.min_scans >= 5 && threshold > cfg.min_intensity) {
                double snr = height / threshold;
                if (snr < 2.5 && !(snr >= 1.8 && gsim >= 0.80)) continue;
                if (snr < 10.0 && gsim < 0.35) {
                    double span = std::max(1e-6, times[ilen - 1] - times[0]);
                    double flat = (height > 0.0) ? (area / (height * span)) : 0.0;
                    bool is_edge = (apex_rel == 0 || apex_rel == ilen - 1);
                    if (is_edge || flat > 0.78) continue;
                }
            }
            double mass = weighted_central_mz_f64(mzs, vals, ilen, apex_rel);
            FeatureRecCpp feat;
            feat.mz = mass;
            feat.parent_mz = parent_mass;
            feat.rt_apex = t_p[iv.apex];
            feat.rt_start = times[0];
            feat.rt_end = times[ilen - 1];
            size_t el = nearest_acq_idx(acq_p, acq_len, feat.rt_start);
            size_t er = nearest_acq_idx(acq_p, acq_len, feat.rt_end);
            feat.edge_start_min = acq_p[(el > 0) ? (el - 1) : 0] / 60.0;
            feat.edge_end_min = acq_p[std::min(acq_len - 1, er + 1)] / 60.0;
            feat.peak_height = height;
            feat.peak_area = area;
            feat.scan_count = iv.count;
            feat.apex_noise_threshold = threshold;
            feat.polarity = pol;
            feat.fwhm_seconds = fwhm;
            feat.noise_score = nsc;
            feat.apex_scan_index = sidx_p[iv.apex];
            feat.gaussian_similarity = gsim;
            feat.feature_origin = 0;
            feat.ms1_quant_status = 0;
            feat.gapfill_status = 0;
            if (keep_traces) {
                feat.trace_start = static_cast<int64_t>(out_ty.size());
                out_ty.insert(out_ty.end(), vals, vals + ilen);
                out_tt.insert(out_tt.end(), times, times + ilen);
                feat.trace_stop = static_cast<int64_t>(out_ty.size());
            }
            out_feats.push_back(std::move(feat));
        }
    };

    // Persistent thread pool & reusable per-worker scratch across both scan preprocessing & trace summarization
    FixedThreadPool pool(n_threads);
    std::vector<SumScratch> sum_scratches(static_cast<size_t>(n_threads));

    // Batched parallel trace summarization when n_threads > 1
    struct PendingMeta {
        size_t off;
        size_t len;
        int8_t pol;
        size_t acq_len;
    };
    struct PendingBatch {
        std::vector<double> mz, y, t, thr;
        std::vector<int64_t> sidx;
        std::vector<PendingMeta> metas;
        void clear() { mz.clear(); y.clear(); t.clear(); thr.clear(); sidx.clear(); metas.clear(); }
    } pending_traces;

    auto flush_pending_traces = [&]() {
        size_t nm = pending_traces.metas.size();
        if (nm == 0) return;
        if (n_threads <= 1 || nm < 16) {
            for (size_t i = 0; i < nm; ++i) {
                const auto& pm = pending_traces.metas[i];
                const auto& acq = ctx_by_pol.at(pm.pol).acq_times;
                summarize_raw(
                    pending_traces.mz.data() + pm.off, pending_traces.y.data() + pm.off,
                    pending_traces.t.data() + pm.off, pending_traces.thr.data() + pm.off,
                    pending_traces.sidx.data() + pm.off, pm.len,
                    pm.pol, get_cfg(pm.pol), acq.data(), pm.acq_len,
                    main_sum_scratch, state->features, state->trace_y, state->trace_t, state->discarded_spans
                );
            }
            pending_traces.clear();
            return;
        }
        struct LocalRes {
            std::vector<FeatureRecCpp> feats;
            std::vector<double> ty, tt;
            std::vector<DiscardedSpanCpp> disc;
        };
        std::vector<LocalRes> local_out(nm);
        std::atomic<size_t> nxt{0};
        int nt = std::min<int>(n_threads, static_cast<int>(nm));
        pool.run(nt, [&](int wid) {
            auto& sc = sum_scratches[static_cast<size_t>(wid)];
            while (true) {
                size_t i = nxt.fetch_add(1, std::memory_order_relaxed);
                if (i >= nm) break;
                const auto& pm = pending_traces.metas[i];
                const auto& acq = ctx_by_pol.at(pm.pol).acq_times;
                summarize_raw(
                    pending_traces.mz.data() + pm.off, pending_traces.y.data() + pm.off,
                    pending_traces.t.data() + pm.off, pending_traces.thr.data() + pm.off,
                    pending_traces.sidx.data() + pm.off, pm.len,
                    pm.pol, get_cfg(pm.pol), acq.data(), pm.acq_len,
                    sc, local_out[i].feats, local_out[i].ty, local_out[i].tt, local_out[i].disc
                );
            }
        });
        for (size_t i = 0; i < nm; ++i) {
            auto& lr = local_out[i];
            if (!lr.disc.empty()) {
                state->discarded_spans.insert(state->discarded_spans.end(), lr.disc.begin(), lr.disc.end());
            }
            int64_t base_tr = static_cast<int64_t>(state->trace_y.size());
            if (keep_traces && !lr.ty.empty()) {
                state->trace_y.insert(state->trace_y.end(), lr.ty.begin(), lr.ty.end());
                state->trace_t.insert(state->trace_t.end(), lr.tt.begin(), lr.tt.end());
            }
            for (auto& f : lr.feats) {
                if (keep_traces && f.trace_stop > f.trace_start) {
                    f.trace_start += base_tr;
                    f.trace_stop += base_tr;
                }
                state->features.push_back(std::move(f));
            }
        }
        pending_traces.clear();
    };

    auto summarize_one = [&](int8_t pol, const PolarityConfigCpp& cfg,
                             const std::vector<double>& acq_times,
                             int32_t head, int32_t n_nodes, const std::vector<TracePool::Block>& blks) {
        size_t len = static_cast<size_t>(n_nodes);
        if (n_threads <= 1) {
            tr_mz.resize(len);
            tr_y.resize(len);
            tr_t.resize(len);
            tr_thr.resize(len);
            tr_sidx.resize(len);
            TracePool::copy_blocks(head, n_nodes, blks, tr_mz.data(), tr_y.data(), tr_t.data(), tr_thr.data(), tr_sidx.data());
            summarize_raw(
                tr_mz.data(), tr_y.data(), tr_t.data(), tr_thr.data(), tr_sidx.data(), len,
                pol, cfg, acq_times.data(), acq_times.size(),
                main_sum_scratch, state->features, state->trace_y, state->trace_t, state->discarded_spans
            );
            return;
        }
        size_t off = pending_traces.mz.size();
        pending_traces.mz.resize(off + len);
        pending_traces.y.resize(off + len);
        pending_traces.t.resize(off + len);
        pending_traces.thr.resize(off + len);
        pending_traces.sidx.resize(off + len);
        TracePool::copy_blocks(
            head, n_nodes, blks,
            pending_traces.mz.data() + off, pending_traces.y.data() + off,
            pending_traces.t.data() + off, pending_traces.thr.data() + off,
            pending_traces.sidx.data() + off
        );
        pending_traces.metas.push_back({off, len, pol, acq_times.size()});
        if (pending_traces.metas.size() >= 512 || pending_traces.mz.size() >= 262144) {
            flush_pending_traces();
        }
    };

    bool need_pf = keep_post_ms1 || do_eic_bleed;

    auto scan_uses_preproc_cache = [&](size_t s, const PolarityConfigCpp& cfg) -> bool {
        const auto& pc = file.preproc_cache;
        return !ms1.centroided[s] && cfg.profile_centroid && cfg.noise_mode != 0 &&
               cfg.min_intensity == 0.0 && pc.valid &&
               s < pc.has_scan.size() && pc.has_scan[s] != 0 &&
               pc.noise_estimator == cfg.noise_estimator &&
               pc.noise_window_da == cfg.noise_window_da &&
               pc.noise_fraction == cfg.noise_fraction &&
               pc.noise_min_neighbors == cfg.noise_min_neighbors &&
               pc.min_intensity == cfg.min_intensity &&
               pc.noise_sigma == cfg.noise_sigma &&
               pc.noise_iterations == cfg.noise_iterations &&
               pc.noise_clip_sigma == cfg.noise_clip_sigma &&
               pc.centroid_mz_tolerance_da == cfg.centroid_mz_tolerance_da &&
               pc.profile_min_points == cfg.profile_min_points &&
               pc.profile_gap_factor == cfg.profile_gap_factor;
    };

    // Pre-build profile centroid cache ONCE only if any in-range profile scan is not already postfiltered.
    bool pcache_ready = false;
    if (default_cfg.profile_centroid && default_cfg.noise_mode != 0 && default_cfg.min_intensity == 0.0) {
        bool any_uncovered = false;
        for (size_t s = 0; s < n_scans; ++s) {
            double rt = ms1.rts[s];
            if (!(rt >= 0.0 && rt <= 600000.0)) continue;
            if (!ms1.centroided[s] && !scan_uses_preproc_cache(s, get_cfg(ms1.polarities[s]))) {
                any_uncovered = true;
                break;
            }
        }
        if (any_uncovered) {
            pcache_ready = file.ensure_profile_cache(
                default_cfg.noise_window_da, default_cfg.profile_min_points, default_cfg.profile_gap_factor, n_threads
            );
        }
    }

    struct PreprocWorkerScratch {
        ProfileScratch prof_sc;
        std::vector<double> supp, cmz, cy, cthr, thr, scratch, kmz, ky, kthr;
    };
    std::vector<PreprocWorkerScratch> pp_scratches(static_cast<size_t>(n_threads));

    struct PreprocScan {
        std::vector<double> mmz, my, mthr;
        std::string error;
    };

    std::vector<double> ms1_batch_buf;
    std::vector<double> pcache_batch_buf;
    std::vector<double> preproc_batch_buf;

    auto scan_uses_pcache = [&](size_t s, const PolarityConfigCpp& cfg) -> bool {
        return !ms1.centroided[s] && cfg.profile_centroid && cfg.noise_mode != 0 &&
               pcache_ready && cfg.min_intensity == 0.0 && file.profile_cache.valid &&
               file.profile_cache.noise_window_da == cfg.noise_window_da &&
               file.profile_cache.profile_min_points == cfg.profile_min_points &&
               file.profile_cache.profile_gap_factor == cfg.profile_gap_factor;
    };

    auto preprocess_one_scan = [&](size_t s, size_t b0, const PolarityConfigCpp& cfg, PreprocScan& out,
                                   PreprocWorkerScratch& ws) {
        try {
            ws.kmz.clear(); ws.ky.clear(); ws.kthr.clear();
            if (ms1.centroided[s]) {
                const double* smz = nullptr;
                const double* sy = nullptr;
                size_t n = 0;
                ms1.batch_slice(s, b0, ms1_batch_buf, smz, sy, n);
                if (cfg.noise_mode == 0) {
                    ws.thr.assign(n, cfg.min_intensity);
                } else if (cfg.noise_estimator == 0) {
                    estimate_robust_bins_cpp(smz, sy, n, cfg.noise_window_da, cfg.noise_fraction,
                                             cfg.noise_min_neighbors, cfg.min_intensity, cfg.noise_sigma,
                                             ws.thr, ws.scratch);
                } else {
                    estimate_bins_cpp(smz, sy, n, cfg.noise_window_da, cfg.noise_fraction,
                                      cfg.noise_min_neighbors, cfg.min_intensity,
                                      cfg.noise_estimator == 2, cfg.noise_iterations,
                                      cfg.noise_clip_sigma, cfg.noise_sigma, ws.thr, ws.scratch);
                }
                if (ws.kmz.capacity() < n) { ws.kmz.reserve(n); ws.ky.reserve(n); ws.kthr.reserve(n); }
                for (size_t i = 0; i < n; ++i) {
                    if (sy[i] > ws.thr[i] && smz[i] > 0.0 && smz[i] < 100000.0) {
                        ws.kmz.push_back(smz[i]);
                        ws.ky.push_back(sy[i]);
                        ws.kthr.push_back(ws.thr[i]);
                    }
                }
                merge_centroids_cpp(ws.kmz.data(), ws.ky.data(), ws.kthr.data(), ws.kmz.size(),
                                    cfg.centroid_mz_tolerance_da, out.mmz, out.my, out.mthr);
            } else {
                if (!cfg.profile_centroid)
                    throw std::runtime_error("Profile MS1 spectrum; set --profile-mode centroid to process it");
                if (cfg.noise_mode == 0) {
                    const double* smz = nullptr;
                    const double* sy = nullptr;
                    size_t n = 0;
                    ms1.batch_slice(s, b0, ms1_batch_buf, smz, sy, n);
                    ws.prof_sc.base_raw.assign(n, 0.0);
                    ws.supp.assign(n, cfg.min_intensity);
                    centroid_profile_cpp(smz, sy, ws.prof_sc.base_raw.data(), ws.supp.data(), n,
                                         cfg.profile_min_points, cfg.profile_gap_factor,
                                         ws.kmz, ws.ky, ws.kthr, &ws.prof_sc);
                    merge_centroids_cpp(ws.kmz.data(), ws.ky.data(), ws.kthr.data(), ws.kmz.size(),
                                        cfg.centroid_mz_tolerance_da, out.mmz, out.my, out.mthr);
                } else {
                    const double* p_cmz = nullptr;
                    const double* p_cy = nullptr;
                    const double* p_cthr = nullptr;
                    size_t p_cn = 0;
                    if (scan_uses_pcache(s, cfg)) {
                        file.profile_cache.data.batch_slice(s, b0, pcache_batch_buf, p_cmz, p_cy, p_cthr, p_cn);
                    } else {
                        const double* smz = nullptr;
                        const double* sy = nullptr;
                        size_t n = 0;
                        ms1.batch_slice(s, b0, ms1_batch_buf, smz, sy, n);
                        profile_baseline_bins_cpp(smz, sy, n, cfg.noise_window_da,
                                                  ws.prof_sc.base_raw, &ws.prof_sc.bin_scratch);
                        ws.supp.resize(n);
                        for (size_t i = 0; i < n; ++i) ws.supp[i] = std::max(ws.prof_sc.base_raw[i], cfg.min_intensity);
                        centroid_profile_cpp(smz, sy, ws.prof_sc.base_raw.data(), ws.supp.data(), n,
                                             cfg.profile_min_points, cfg.profile_gap_factor,
                                             ws.cmz, ws.cy, ws.cthr, &ws.prof_sc);
                        p_cmz = ws.cmz.data();
                        p_cy = ws.cy.data();
                        p_cthr = ws.cthr.data();
                        p_cn = ws.cmz.size();
                    }
                    filter_profile_centroids_cpp(
                        p_cmz, p_cy, p_cthr, p_cn,
                        cfg.noise_estimator, cfg.noise_window_da, cfg.noise_fraction,
                        cfg.noise_min_neighbors, cfg.min_intensity, cfg.noise_sigma,
                        cfg.noise_iterations, cfg.noise_clip_sigma, cfg.centroid_mz_tolerance_da,
                        out.mmz, out.my, out.mthr,
                        ws.thr, ws.scratch, ws.kmz, ws.ky, ws.kthr
                    );
                }
            }
        } catch (const std::exception& e) {
            out.error = e.what();
        }
    };

    const size_t BATCH_MAX_SCANS = 128;
    const size_t BATCH_MAX_POINTS =
        std::max<size_t>(2000000ULL, static_cast<size_t>(n_threads) * 500000ULL);
    std::vector<PreprocScan> batch_pp;
    PreprocScan single_pp;
    const auto& ms1_offs = ms1.offsets();
    const auto& pc_offs = file.profile_cache.data.offsets;
    const auto& pre_offs = file.preproc_cache.data.offsets;

    for (size_t b0 = 0; b0 < n_scans; ) {
        size_t b1 = b0;
        size_t b_ms1_pts = 0;
        size_t b_pc_pts = 0;
        size_t b_pre_pts = 0;
        bool need_ms1 = false;
        bool need_pc = false;
        bool need_pre = false;
        size_t work_scans = 0;
        while (b1 < n_scans && (b1 - b0) < BATCH_MAX_SCANS) {
            const auto& cfg_b1 = get_cfg(ms1.polarities[b1]);
            bool in_rt = (ms1.rts[b1] >= 0.0 && ms1.rts[b1] <= 600000.0);
            bool use_pre = in_rt && scan_uses_preproc_cache(b1, cfg_b1);
            bool use_pc = in_rt && !use_pre && scan_uses_pcache(b1, cfg_b1);
            size_t m_sp = (in_rt && !use_pre && !use_pc) ? static_cast<size_t>(ms1_offs[b1 + 1] - ms1_offs[b1]) : 0;
            size_t p_sp = (use_pc && b1 + 1 < pc_offs.size())
                              ? static_cast<size_t>(pc_offs[b1 + 1] - pc_offs[b1])
                              : 0;
            size_t r_sp = (use_pre && b1 + 1 < pre_offs.size())
                              ? static_cast<size_t>(pre_offs[b1 + 1] - pre_offs[b1])
                              : 0;
            size_t next_m = b_ms1_pts + m_sp;
            size_t next_p = b_pc_pts + p_sp;
            size_t next_r = b_pre_pts + r_sp;
            if (b1 > b0 && (next_m > BATCH_MAX_POINTS || next_p > BATCH_MAX_POINTS || next_r > BATCH_MAX_POINTS))
                break;
            b_ms1_pts = next_m;
            b_pc_pts = next_p;
            b_pre_pts = next_r;
            if (in_rt) {
                if (use_pre) need_pre = true;
                else if (use_pc) { need_pc = true; ++work_scans; }
                else { need_ms1 = true; ++work_scans; }
            }
            ++b1;
        }
        size_t bsz = b1 - b0;
        if (need_ms1 && ms1.spilled()) ms1.read_batch(b0, b1, ms1_batch_buf);
        if (need_pc && file.profile_cache.data.spilled) file.profile_cache.data.read_batch(b0, b1, pcache_batch_buf);
        if (need_pre && file.preproc_cache.data.spilled) file.preproc_cache.data.read_batch(b0, b1, preproc_batch_buf);

        bool parallel = (n_threads > 1 && work_scans >= 4);
        if (parallel) {
            batch_pp.resize(bsz);
            std::atomic<size_t> nxt{0};
            int nt = std::min<int>(n_threads, static_cast<int>(work_scans));
            pool.run(nt, [&](int wid) {
                auto& ws = pp_scratches[static_cast<size_t>(wid)];
                while (true) {
                    size_t k = nxt.fetch_add(1, std::memory_order_relaxed);
                    if (k >= bsz) break;
                    size_t s = b0 + k;
                    batch_pp[k].error.clear();
                    double rt = ms1.rts[s];
                    if (!(rt >= 0.0 && rt <= 600000.0)) continue;
                    const auto& cfg_s = get_cfg(ms1.polarities[s]);
                    if (scan_uses_preproc_cache(s, cfg_s)) continue;
                    preprocess_one_scan(s, b0, cfg_s, batch_pp[k], ws);
                }
            });
        }

        for (size_t k = 0; k < bsz; ++k) {
            size_t s = b0 + k;
            double rt = ms1.rts[s];
            if (!(rt >= 0.0 && rt <= 600000.0)) continue;
            int8_t pol = ms1.polarities[s];
            const auto& cfg = get_cfg(pol);
            auto it = ctx_by_pol.find(pol);
            if (it == ctx_by_pol.end()) {
                pol_order.push_back(pol);
                it = ctx_by_pol.emplace(pol, PolCtx{}).first;
            }
            auto& ctx = it->second;
            ctx.acq_times.push_back(rt);

            size_t raw_n = (s < ms1.raw_point_counts.size())
                               ? ms1.raw_point_counts[s]
                               : static_cast<size_t>(ms1_offs[s + 1] - ms1_offs[s]);
            state->ms1_scans += 1;
            state->input_points += static_cast<int64_t>(raw_n);
            if (!ms1.centroided[s]) state->profile_scans += 1;
            if (ms1.inferred_repr[s]) {
                if (ms1.centroided[s]) state->inferred_centroid_scans += 1;
                else state->inferred_profile_scans += 1;
            }
            if (ms1.im_scans[s] > 0) {
                state->im_frames += 1;
                state->im_source_scans += ms1.im_scans[s];
            }
            if (ms1.im_array_collapsed[s]) state->im_array_spectra += 1;
            if (ms1.im_profile_inferred[s]) state->im_profile_inferred_frames += 1;

            const double* mmz_p = nullptr;
            const double* my_p = nullptr;
            const double* mthr_p = nullptr;
            size_t m = 0;
            if (scan_uses_preproc_cache(s, cfg)) {
                file.preproc_cache.data.batch_slice(s, b0, preproc_batch_buf, mmz_p, my_p, mthr_p, m);
            } else {
                PreprocScan* pp = nullptr;
                if (parallel) {
                    pp = &batch_pp[k];
                } else {
                    single_pp.error.clear();
                    preprocess_one_scan(s, b0, cfg, single_pp, pp_scratches[0]);
                    pp = &single_pp;
                }
                if (!pp->error.empty()) throw std::runtime_error(pp->error);
                mmz_p = pp->mmz.data();
                my_p = pp->my.data();
                mthr_p = pp->mthr.data();
                m = pp->mmz.size();
            }
            state->retained_centroids += static_cast<int64_t>(m);

            if (need_pf) {
                auto& pf = state->post_ms1[pol];
                int32_t sc_idx = static_cast<int32_t>(pf.scan_rts.size());
                pf.scan_rts.push_back(rt);
                if (m > 0) {
                    size_t old_sz = pf.pts.size();
                    pf.pts.resize(old_sz + m);
                    SortedPt* dst = pf.pts.data() + old_sz;
                    for (size_t i = 0; i < m; ++i) {
                        dst[i] = {mmz_p[i], my_p[i], sc_idx};
                    }
                }
            }

            ctx.tracker.advance(
                mmz_p, my_p, mthr_p, m,
                rt, ms1.spectrum_index[s],
                cfg.mz_tolerance_ppm, cfg.mz_tolerance_da, cfg.regions,
                cfg.max_gap_scans, cfg.max_gap_seconds, cfg.min_scans,
                [&](int32_t h, int32_t nn, const std::vector<TracePool::Block>& blks) {
                    summarize_one(pol, cfg, ctx.acq_times, h, nn, blks);
                }
            );
        }
        b0 = b1;
    }

    // Release transient batch buffers before sorting PostFilterPol & EIC bleed check
    std::vector<double>().swap(ms1_batch_buf);
    std::vector<double>().swap(pcache_batch_buf);
    std::vector<double>().swap(preproc_batch_buf);
    std::vector<PreprocScan>().swap(batch_pp);
    std::vector<PreprocWorkerScratch>().swap(pp_scratches);

    for (int8_t pol : pol_order) {
        auto& ctx = ctx_by_pol[pol];
        const auto& cfg = get_cfg(pol);
        ctx.tracker.flush(cfg.min_scans, [&](int32_t h, int32_t nn, const std::vector<TracePool::Block>& blks) {
            summarize_one(pol, cfg, ctx.acq_times, h, nn, blks);
        });
        state->peak_active_traces += static_cast<int64_t>(ctx.tracker.peak_active);
        state->peak_live_nodes += static_cast<int64_t>(ctx.tracker.peak_live_nodes);
    }
    flush_pending_traces();
    ctx_by_pol.clear();
    state->ms1_polarities = pol_order;
    std::sort(state->ms1_polarities.begin(), state->ms1_polarities.end(), [](int8_t a, int8_t b) {
        return std::strcmp(polarity_to_str(a), polarity_to_str(b)) < 0;
    });

    // 2D EIC background bleed filter (using O(N log N) mz-sorted PostFilterPol!)
    if (do_eic_bleed && !state->features.empty()) {
        std::unordered_map<int8_t, std::vector<size_t>> idxs_by_pol;
        for (size_t i = 0; i < state->features.size(); ++i) {
            idxs_by_pol[state->features[i].polarity].push_back(i);
        }
        std::vector<uint8_t> drop(state->features.size(), 0);
        for (auto& kv : idxs_by_pol) {
            auto pit = state->post_ms1.find(kv.first);
            if (pit == state->post_ms1.end()) continue;
            eval_eic_bleed_indexed(pit->second, kv.second, state->features, get_cfg(kv.first), drop, pool);
        }
        size_t dropped = 0;
        std::vector<FeatureRecCpp> kept;
        kept.reserve(state->features.size());
        for (size_t i = 0; i < state->features.size(); ++i) {
            if (drop[i]) {
                ++dropped;
                const auto& f = state->features[i];
                state->discarded_spans.push_back({f.mz, f.rt_start, f.rt_end, f.polarity, 1});
            } else {
                kept.push_back(std::move(state->features[i]));
            }
        }
        if (dropped > 0) {
            state->features.swap(kept);
            state->discarded_bleed_features = static_cast<int64_t>(dropped);
        }
    }
    state->discarded_spans_count = static_cast<int64_t>(state->discarded_spans.size());

    // Sort by (mz, parent_mz) matching pipeline.py
    std::stable_sort(state->features.begin(), state->features.end(), [](const FeatureRecCpp& a, const FeatureRecCpp& b) {
        if (a.mz != b.mz) return a.mz < b.mz;
        return a.parent_mz < b.parent_mz;
    });

    if (!keep_post_ms1) {
        state->post_ms1.clear();
        trim_malloc_heap();
    }
    return state;
}

}  // namespace mcx
