#pragma once

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace mcx {

inline void trim_malloc_heap() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

// Persistent low-overhead worker pool (caller executes worker 0; spawns n_threads - 1 threads once).
class FixedThreadPool {
public:
    explicit FixedThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        if (n_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(n_threads_ - 1));
            worker_excs_.resize(static_cast<size_t>(n_threads_));
            try {
                for (int t = 1; t < n_threads_; ++t) {
                    workers_.emplace_back([this, t]() { worker_loop(t); });
                }
            } catch (...) {
                shutdown_workers();
                throw;
            }
        }
    }

    ~FixedThreadPool() {
        shutdown_workers();
    }

    FixedThreadPool(const FixedThreadPool&) = delete;
    FixedThreadPool& operator=(const FixedThreadPool&) = delete;

    int size() const { return n_threads_; }

    template <typename Fn>
    void run(int n_active, Fn&& fn) {
        int active = std::max(1, std::min(n_active, n_threads_));
        if (active == 1) {
            fn(0);
            return;
        }
        std::function<void(int)> task_ref = std::ref(fn);
        std::fill(worker_excs_.begin(), worker_excs_.end(), nullptr);
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &task_ref;
            active_workers_ = active;
            done_count_ = 0;
            ++epoch_;
        }
        cv_start_.notify_all();
        std::exception_ptr main_exc = nullptr;
        try {
            fn(0);
        } catch (...) {
            main_exc = std::current_exception();
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return done_count_ == active - 1; });
            task_ = nullptr;
        }
        if (main_exc) std::rethrow_exception(main_exc);
        for (int t = 1; t < active; ++t) {
            if (worker_excs_[static_cast<size_t>(t)]) {
                std::rethrow_exception(worker_excs_[static_cast<size_t>(t)]);
            }
        }
    }

private:
    void shutdown_workers() noexcept {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++epoch_;
            }
            cv_start_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            workers_.clear();
        }
    }

    void worker_loop(int wid) {
        uint64_t my_epoch = 0;
        while (true) {
            std::function<void(int)>* cur_task = nullptr;
            int active = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return epoch_ != my_epoch; });
                my_epoch = epoch_;
                if (stop_) return;
                cur_task = task_;
                active = active_workers_;
            }
            if (wid < active && cur_task) {
                try {
                    (*cur_task)(wid);
                } catch (...) {
                    worker_excs_[static_cast<size_t>(wid)] = std::current_exception();
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_count_ == active - 1) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::vector<std::exception_ptr> worker_excs_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int)>* task_ = nullptr;
    int active_workers_ = 0;
    int done_count_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
};

// Polarity codes matching grouping.py
constexpr int8_t POL_UNKNOWN = 0;
constexpr int8_t POL_POSITIVE = 1;
constexpr int8_t POL_NEGATIVE = -1;

inline int8_t polarity_from_str(const char* s, size_t n) {
    if (n == 8 && std::memcmp(s, "positive", 8) == 0) return POL_POSITIVE;
    if (n == 8 && std::memcmp(s, "negative", 8) == 0) return POL_NEGATIVE;
    return POL_UNKNOWN;
}

inline const char* polarity_to_str(int8_t p) {
    if (p == POL_POSITIVE) return "positive";
    if (p == POL_NEGATIVE) return "negative";
    return "unknown";
}

struct MassRegionRec {
    double lower;
    double upper;  // +inf for unbounded
    double ms1_da;
    double ms1_ppm;
    double ms2_da;
    double ms2_ppm;
    double gap_da;
    double gap_ppm;
};

inline double lookup_radius(
    double mz,
    double fallback_da,
    double fallback_ppm,
    const std::vector<MassRegionRec>& regions,
    int kind  // 0=ms1, 1=ms2, 2=gapfill
) {
    double da = fallback_da;
    double ppm = fallback_ppm;
    for (size_t i = 0; i < regions.size(); ++i) {
        const auto& r = regions[i];
        if (mz >= r.lower && (mz < r.upper || (i + 1 == regions.size() && mz == r.upper))) {
            if (kind == 0) {
                da = r.ms1_da;
                ppm = r.ms1_ppm;
            } else if (kind == 1) {
                da = r.ms2_da;
                ppm = r.ms2_ppm;
            } else {
                da = r.gap_da;
                ppm = r.gap_ppm;
            }
            break;
        }
    }
    double p = mz * ppm * 1e-6;
    return da > p ? da : p;
}

// Fast exact median via nth_element (modifies buf in place).
inline double median_inplace(double* buf, size_t n) {
    if (n == 0) return 0.0;
    size_t mid = n / 2;
    std::nth_element(buf, buf + mid, buf + n);
    double hi = buf[mid];
    if (n & 1) return hi;
    double lo = *std::max_element(buf, buf + mid);
    return 0.5 * (lo + hi);
}

// NumPy-compatible linear quantile (modifies buf in place).
inline double quantile_inplace(double* buf, size_t n, double q) {
    if (n == 0) return 0.0;
    if (n == 1) return buf[0];
    double pos = q * static_cast<double>(n - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = static_cast<size_t>(std::ceil(pos));
    double frac = pos - static_cast<double>(lo);
    std::nth_element(buf, buf + lo, buf + n);
    double v_lo = buf[lo];
    if (hi == lo) return v_lo;
    double v_hi = *std::min_element(buf + lo + 1, buf + n);
    return v_lo + frac * (v_hi - v_lo);
}

inline void upper_log_mad(const double* values, size_t m, double* scratch, double& out_med, double& out_sig) {
    if (m == 0) {
        out_med = 0.0;
        out_sig = 0.0;
        return;
    }
    for (size_t i = 0; i < m; ++i) scratch[i] = std::log(values[i]);
    double med = median_inplace(scratch, m);
    size_t u = 0;
    for (size_t i = 0; i < m; ++i) {
        if (scratch[i] >= med) {
            scratch[u++] = scratch[i] - med;
        }
    }
    out_med = med;
    out_sig = (u > 0) ? (1.4826 * median_inplace(scratch, u)) : 0.0;
}

inline bool moments_centered(const double* values, size_t n, double sigma, double& out_mean, double& out_std) {
    if (n == 0) {
        out_mean = 0.0;
        out_std = 0.0;
        return true;
    }
    double origin = values[0];
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += (values[i] - origin);
    double center = sum / static_cast<double>(n);
    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (values[i] - origin) - center;
        var += d * d;
    }
    var /= static_cast<double>(n);
    out_mean = origin + center;
    out_std = std::sqrt(var);
    return std::isfinite(out_mean + sigma * out_std);
}

// Reflected index matching chromatograms.reflected_index
inline int64_t reflected_index(int64_t index, int64_t length) {
    int64_t period = 2 * length;
    int64_t folded = index % period;
    if (folded < 0) folded += period;
    return (folded < length) ? folded : (period - 1 - folded);
}

// Order-zero Gaussian smooth matching scipy.ndimage.gaussian_filter1d / chromatograms.gaussian_smooth
inline void gaussian_smooth_f64(
    const double* values,
    size_t n,
    double sigma,
    bool pad,
    std::vector<double>& out,
    std::vector<double>& scratch_sig,
    std::vector<double>& scratch_ext,
    std::vector<double>& weights
) {
    int64_t radius = static_cast<int64_t>(4.0 * sigma + 0.5);
    size_t klen = static_cast<size_t>(2 * radius + 1);
    weights.resize(klen);
    double inv2s2 = -0.5 / (sigma * sigma);
    double wsum = 0.0;
    for (int64_t k = -radius; k <= radius; ++k) {
        double w = std::exp(inv2s2 * static_cast<double>(k * k));
        weights[static_cast<size_t>(k + radius)] = w;
        wsum += w;
    }
    for (size_t i = 0; i < klen; ++i) weights[i] /= wsum;

    const double* sig = values;
    size_t slen = n;
    if (pad) {
        slen = n + 2;
        scratch_sig.resize(slen);
        scratch_sig[0] = 0.0;
        scratch_sig[slen - 1] = 0.0;
        if (n > 0) std::memcpy(scratch_sig.data() + 1, values, n * sizeof(double));
        sig = scratch_sig.data();
    }
    out.resize(slen);
    if (slen == 0) return;

    size_t ext_len = slen + static_cast<size_t>(2 * radius);
    scratch_ext.resize(ext_len);
    int64_t slen_i = static_cast<int64_t>(slen);
    for (size_t i = 0; i < ext_len; ++i) {
        scratch_ext[i] = sig[reflected_index(static_cast<int64_t>(i) - radius, slen_i)];
    }
    double w_center = weights[static_cast<size_t>(radius)];
    for (size_t i = 0; i < slen; ++i) {
        double val = sig[i] * w_center;
        for (int64_t off = radius; off > 0; --off) {
            size_t left = i + static_cast<size_t>(radius - off);
            size_t right = i + static_cast<size_t>(radius + off);
            val += (scratch_ext[left] + scratch_ext[right]) * weights[static_cast<size_t>(radius - off)];
        }
        out[i] = val;
    }
}

// Total-variation noise score matching measurements.noise_score_at_apex
inline double noise_score_at_apex_f64(const double* y, size_t n, size_t apex) {
    if (n < 5) return 0.0;
    double maximum = y[apex];
    if (maximum <= 0.0) return 0.0;
    double cut = 0.05 * maximum;
    double prev = (y[0] >= cut) ? y[0] : 0.0;
    double variation = prev;
    for (size_t i = 1; i < n; ++i) {
        double cur = (y[i] >= cut) ? y[i] : 0.0;
        variation += std::abs(cur - prev);
        prev = cur;
    }
    variation += prev;
    double res = variation / (2.0 * maximum) - 1.0;
    return res > 0.0 ? res : 0.0;
}

// Gaussian similarity & FWHM matching measurements.gaussian_similarity_and_fwhm
inline void gaussian_similarity_and_fwhm_f64(
    const double* x, const double* y, size_t n, size_t apex,
    double& out_gsim, double& out_fwhm
) {
    if (n < 2) {
        out_gsim = 0.0;
        out_fwhm = 0.0;
        return;
    }
    double amplitude = y[apex];
    if (amplitude <= 0.0) {
        out_gsim = 0.0;
        out_fwhm = 0.0;
        return;
    }
    double center = x[apex];
    double half = amplitude * 0.5;
    double right_w = x[n - 1] - center;
    for (size_t i = apex; i < n; ++i) {
        if (y[i] < half) {
            right_w = x[i] - center;
            break;
        }
    }
    double left_w = center - x[0];
    for (size_t i = apex; i > 0; --i) {
        if (y[i - 1] < half) {
            left_w = center - x[i - 1];
            break;
        }
    }
    double fwhm = right_w + left_w;
    if (fwhm < 0.0) fwhm = 0.0;
    out_fwhm = fwhm;
    if (n < 5) {
        out_gsim = 0.0;
        return;
    }
    double width = (fwhm > 0.0) ? (fwhm / 2.355) : 1e-6;
    double inv_w = 1.0 / width;
    double mean_y = 0.0;
    double mean_f = 0.0;
    // Stack buffer for typical peak lengths; vector fallback for long traces
    double stack_f[256];
    std::vector<double> heap_f;
    double* fitted = stack_f;
    if (n > 256) {
        heap_f.resize(n);
        fitted = heap_f.data();
    }
    for (size_t i = 0; i < n; ++i) {
        double z = (x[i] - center) * inv_w;
        double f = amplitude * std::exp(-0.5 * z * z);
        fitted[i] = f;
        mean_y += y[i];
        mean_f += f;
    }
    mean_y /= static_cast<double>(n);
    mean_f /= static_cast<double>(n);
    double dot = 0.0, ny = 0.0, nf = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dy = y[i] - mean_y;
        double df = fitted[i] - mean_f;
        dot += dy * df;
        ny += dy * dy;
        nf += df * df;
    }
    double denom = std::sqrt(ny) * std::sqrt(nf) + 1e-12;
    double sim = dot / denom;
    if (sim < 0.0) sim = 0.0;
    if (sim > 1.0) sim = 1.0;
    out_gsim = sim;
}

inline double core3_level_f64(const double* y, size_t n) {
    if (n < 3) return 0.0;
    if (n == 3) return std::min(y[0], std::min(y[1], y[2]));
    double best = 0.0;
    for (size_t i = 0; i + 3 < n; ++i) {
        double a = y[i], b = y[i + 1], c = y[i + 2], d = y[i + 3];
        if (a > b) std::swap(a, b);
        if (c > d) std::swap(c, d);
        if (a > c) std::swap(a, c);
        if (b > d) std::swap(b, d);
        double second_min = (b < c) ? b : c;
        if (second_min > best) best = second_min;
    }
    return best;
}

inline bool has_continuity_core_f64(const double* y, size_t n, int min_scans) {
    if (min_scans < 3) return true;
    if (n < 3) return false;
    int win = 0;
    for (size_t i = 0; i < n; ++i) {
        if (y[i] > 0.0) win += 1;
        if (i >= 4 && y[i - 4] > 0.0) win -= 1;
        if (win >= 3) return true;
    }
    return false;
}

// Pairwise summation matching NumPy's pairwise_sum_DOUBLE (PW_BLOCKSIZE=128, 8-way base).
inline double pairwise_sum_f64(const double* a, size_t n) {
    if (n < 8) {
        double res = 0.0;
        for (size_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
        double r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
        size_t i = 8;
        for (; i + 7 < n; i += 8) {
            r0 += a[i];     r1 += a[i + 1]; r2 += a[i + 2]; r3 += a[i + 3];
            r4 += a[i + 4]; r5 += a[i + 5]; r6 += a[i + 6]; r7 += a[i + 7];
        }
        double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = (n / 2) - ((n / 2) % 8);
    return pairwise_sum_f64(a, n2) + pairwise_sum_f64(a + n2, n - n2);
}

inline double weighted_central_mz_f64(const double* mz, const double* y, size_t n, size_t apex) {
    double h = y[apex];
    if (h <= 0.0 || !std::isfinite(h)) return mz[apex];
    double half = 0.5 * h;
    double stack_w[256], stack_mw[256];
    std::vector<double> heap_w, heap_mw;
    double* wbuf = stack_w;
    double* mwbuf = stack_mw;
    if (n > 256) {
        heap_w.resize(n);
        heap_mw.resize(n);
        wbuf = heap_w.data();
        mwbuf = heap_mw.data();
    }
    size_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (y[i] >= half) {
            double w = y[i] / h;
            wbuf[cnt] = w;
            mwbuf[cnt] = mz[i] * w;
            ++cnt;
        }
    }
    if (cnt == 0) return mz[apex];
    double wsum = pairwise_sum_f64(wbuf, cnt);
    if (wsum > 0.0 && std::isfinite(wsum)) {
        return pairwise_sum_f64(mwbuf, cnt) / wsum;
    }
    return mz[apex];
}

inline double integrated_area_seconds_f64(const double* t, const double* y, size_t n) {
    if (n < 2) return 0.0;
    size_t m = n - 1;
    double stack_terms[256];
    std::vector<double> heap_terms;
    double* terms = stack_terms;
    if (m > 256) {
        heap_terms.resize(m);
        terms = heap_terms.data();
    }
    for (size_t i = 0; i < m; ++i) {
        terms[i] = (t[i + 1] - t[i]) * (y[i + 1] + y[i]) * 0.5;
    }
    return pairwise_sum_f64(terms, m);
}

inline double pearson_pos_f64(const double* x, const double* y, size_t n, int& out_n_pos) {
    int cnt = 0;
    double sx = 0.0, sy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (x[i] > 0.0 && y[i] > 0.0) {
            sx += x[i];
            sy += y[i];
            ++cnt;
        }
    }
    out_n_pos = cnt;
    if (cnt < 3) return std::numeric_limits<double>::quiet_NaN();
    double mx = sx / static_cast<double>(cnt);
    double my = sy / static_cast<double>(cnt);
    double cov = 0.0, vx = 0.0, vy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (x[i] > 0.0 && y[i] > 0.0) {
            double dx = x[i] - mx;
            double dy = y[i] - my;
            cov += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
    }
    double denom = std::sqrt(vx) * std::sqrt(vy);
    if (denom == 0.0 || !std::isfinite(denom)) return std::numeric_limits<double>::quiet_NaN();
    double r = cov / denom;
    if (r > 1.0) r = 1.0;
    if (r < -1.0) r = -1.0;
    return r;
}

inline double pearson_full_f64(const double* x, const double* y, size_t n) {
    if (n < 3) return std::numeric_limits<double>::quiet_NaN();
    double sx = 0.0, sy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sx += x[i];
        sy += y[i];
    }
    double mx = sx / static_cast<double>(n);
    double my = sy / static_cast<double>(n);
    double cov = 0.0, vx = 0.0, vy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dx = x[i] - mx;
        double dy = y[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    double denom = std::sqrt(vx) * std::sqrt(vy);
    if (denom == 0.0 || !std::isfinite(denom)) return std::numeric_limits<double>::quiet_NaN();
    double r = cov / denom;
    if (r > 1.0) r = 1.0;
    if (r < -1.0) r = -1.0;
    return r;
}

}  // namespace mcx
