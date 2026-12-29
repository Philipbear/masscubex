#include "study_ops.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace mcx {

namespace {

constexpr double LN4 = 1.386294361119890618834464242916353136;

// ============================================================================
// 1. QC-RLSC LOWESS helpers (exact match to normalization.py)
// ============================================================================

static double lowess_bandwidth(double* d_buf, size_t n, size_t k) {
    // k in [1, n]
    std::nth_element(d_buf, d_buf + (k - 1), d_buf + n);
    double d_kth = d_buf[k - 1];
    if (k < n) {
        double d_next = *std::min_element(d_buf + k, d_buf + n);
        double a = d_kth * 1.15;
        double m = (d_next > a) ? d_next : a;
        return (m > 1e-9) ? m : 1e-9;
    }
    double a = d_kth * 1.25;
    return (a > 1e-9) ? a : 1e-9;
}

static void lowess_1d_eval_cpp(
    const double* x, const double* y, size_t n,
    const double* x_eval, size_t ne,
    double span,
    double* out,
    double* scratch  // needs >= 5 * n doubles
) {
    if (n == 0) {
        for (size_t i = 0; i < ne; ++i) out[i] = 0.0;
        return;
    }
    if (n == 1) {
        for (size_t i = 0; i < ne; ++i) out[i] = y[0];
        return;
    }
    double xmin = x[0], xmax = x[0];
    for (size_t i = 1; i < n; ++i) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    size_t min4 = (n < 4) ? n : 4;
    size_t k_raw = static_cast<size_t>(std::ceil(span * static_cast<double>(n)));
    size_t k = std::max(min4, std::min(n, k_raw));

    double* rob_w = scratch;
    double* fit_self = scratch + n;
    double* d_buf = scratch + 2 * n;
    double* w_buf = scratch + 3 * n;
    double* tmp_buf = scratch + 4 * n;

    // Precompute median(y) once for fallback
    std::memcpy(tmp_buf, y, n * sizeof(double));
    double med_y = median_inplace(tmp_buf, n);

    for (size_t i = 0; i < n; ++i) rob_w[i] = 1.0;

    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < n; ++i) {
            double xi = x[i];
            for (size_t j = 0; j < n; ++j) d_buf[j] = std::abs(x[j] - xi);
            std::memcpy(tmp_buf, d_buf, n * sizeof(double));
            double h = lowess_bandwidth(tmp_buf, n, k);
            double inv_h = 1.0 / h;
            double sw = 0.0;
            for (size_t j = 0; j < n; ++j) {
                double u = d_buf[j] * inv_h;
                if (u > 1.0) u = 1.0;
                double t = 1.0 - u * u * u;
                double w = (t * t * t) * rob_w[j];
                w_buf[j] = w;
                sw += w;
            }
            if (sw <= 1e-12) {
                fit_self[i] = med_y;
                continue;
            }
            double wx = 0.0, wy = 0.0;
            for (size_t j = 0; j < n; ++j) {
                wx += w_buf[j] * x[j];
                wy += w_buf[j] * y[j];
            }
            double mx = wx / sw;
            double my = wy / sw;
            double denom = 0.0, numer = 0.0;
            for (size_t j = 0; j < n; ++j) {
                double dx = x[j] - mx;
                double wdx = w_buf[j] * dx;
                denom += wdx * dx;
                numer += wdx * (y[j] - my);
            }
            double slope = (denom > 1e-12) ? (numer / denom) : 0.0;
            fit_self[i] = my + slope * (xi - mx);
        }
        for (size_t i = 0; i < n; ++i) tmp_buf[i] = std::abs(y[i] - fit_self[i]);
        double s = median_inplace(tmp_buf, n);
        if (s <= 1e-12) break;
        double inv_6s = 1.0 / (6.0 * s);
        for (size_t i = 0; i < n; ++i) {
            double u = std::abs(y[i] - fit_self[i]) * inv_6s;
            if (u > 1.0) u = 1.0;
            double t = 1.0 - u * u;
            rob_w[i] = t * t;
        }
    }

    for (size_t gi = 0; gi < ne; ++gi) {
        double x0 = x_eval[gi];
        if (x0 < xmin) x0 = xmin;
        else if (x0 > xmax) x0 = xmax;
        for (size_t j = 0; j < n; ++j) d_buf[j] = std::abs(x[j] - x0);
        std::memcpy(tmp_buf, d_buf, n * sizeof(double));
        double h = lowess_bandwidth(tmp_buf, n, k);
        double inv_h = 1.0 / h;
        double sw = 0.0;
        for (size_t j = 0; j < n; ++j) {
            double u = d_buf[j] * inv_h;
            if (u > 1.0) u = 1.0;
            double t = 1.0 - u * u * u;
            double w = (t * t * t) * rob_w[j];
            w_buf[j] = w;
            sw += w;
        }
        if (sw <= 1e-12) {
            out[gi] = med_y;
            continue;
        }
        double wx = 0.0, wy = 0.0;
        for (size_t j = 0; j < n; ++j) {
            wx += w_buf[j] * x[j];
            wy += w_buf[j] * y[j];
        }
        double mx = wx / sw;
        double my = wy / sw;
        double denom = 0.0, numer = 0.0;
        for (size_t j = 0; j < n; ++j) {
            double dx = x[j] - mx;
            double wdx = w_buf[j] * dx;
            denom += wdx * dx;
            numer += wdx * (y[j] - my);
        }
        double slope = (denom > 1e-12) ? (numer / denom) : 0.0;
        out[gi] = my + slope * (x0 - mx);
    }
}

static double rsd_pos_cpp(const double* vals, size_t n) {
    size_t cnt = 0;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = vals[i];
        if (std::isfinite(v) && v > 0.0) {
            sum += v;
            ++cnt;
        }
    }
    if (cnt < 2) return std::numeric_limits<double>::quiet_NaN();
    double mean = sum / static_cast<double>(cnt);
    if (mean <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = vals[i];
        if (std::isfinite(v) && v > 0.0) {
            double d = v - mean;
            ss += d * d;
        }
    }
    return std::sqrt(ss / static_cast<double>(cnt - 1)) / mean;
}

// ============================================================================
// 3. Ion Network exact cross-sample pair statistics helpers
// ============================================================================

static inline PairStatsRec pair_stats_raw_cpp(
    const double* x, const double* y, size_t n_samples,
    double* lx, double* ly, double* lr, double* dev
) {
    PairStatsRec out{};
    size_t n_c = 0;
    size_t n_y = 0;
    double sx = 0.0, sy = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        double xi = x[i];
        double yi = y[i];
        if (std::isfinite(yi) && yi > 0.0) {
            ++n_y;
            if (std::isfinite(xi) && xi > 0.0) {
                double a = std::log2(xi);
                double b = std::log2(yi);
                lx[n_c] = a;
                ly[n_c] = b;
                lr[n_c] = a - b;
                sx += a;
                sy += b;
                ++n_c;
            }
        }
    }
    out.n_c = static_cast<int32_t>(n_c);
    if (n_c < 2) return out;

    double r_log = 0.0;
    if (n_c >= 3) {
        double mx = sx / static_cast<double>(n_c);
        double my = sy / static_cast<double>(n_c);
        double vx = 0.0, vy = 0.0, cov = 0.0;
        for (size_t i = 0; i < n_c; ++i) {
            double dx = lx[i] - mx;
            double dy = ly[i] - my;
            vx += dx * dx;
            vy += dy * dy;
            cov += dx * dy;
        }
        if (vx > 1e-18 && vy > 1e-18) {
            r_log = cov / std::sqrt(vx * vy);
            if (!std::isfinite(r_log)) r_log = 0.0;
        }
    }
    out.r_log = r_log;

    double med_r = median_inplace(lr, n_c);
    for (size_t i = 0; i < n_c; ++i) dev[i] = std::abs(lr[i] - med_r);
    out.ratio_mad = 1.4826 * median_inplace(dev, n_c);

    double anchor_iqr = 0.0;
    if (n_c >= 4) {
        std::sort(lx, lx + n_c);
        double p25 = 0.25 * static_cast<double>(n_c - 1);
        size_t i25 = static_cast<size_t>(p25);
        double f25 = p25 - static_cast<double>(i25);
        double q25 = lx[i25] * (1.0 - f25) + lx[std::min(i25 + 1, n_c - 1)] * f25;
        double p75 = 0.75 * static_cast<double>(n_c - 1);
        size_t i75 = static_cast<size_t>(p75);
        double f75 = p75 - static_cast<double>(i75);
        double q75 = lx[i75] * (1.0 - f75) + lx[std::min(i75 + 1, n_c - 1)] * f75;
        anchor_iqr = q75 - q25;
    }
    out.anchor_iqr = anchor_iqr;
    out.p_a_given_b = static_cast<double>(n_c) / static_cast<double>(n_y > 0 ? n_y : 1);
    return out;
}

static inline bool is_vetoed_cpp(const PairStatsRec& st) {
    if (st.n_c < 2) return false;
    return st.n_c >= 8 && st.anchor_iqr >= 1.5 && st.r_log < 0.50 && st.ratio_mad > 1.5;
}

static inline bool passes_support_cpp(
    const PairStatsRec& st, double sf_support_rate, size_t n_samples, double& out_conf
) {
    out_conf = 0.0;
    if (st.n_c < 2) {
        if (n_samples <= 2 && sf_support_rate >= 0.5) {
            out_conf = std::min(0.9, 0.5 + 0.4 * sf_support_rate);
            return true;
        }
        return false;
    }
    if (is_vetoed_cpp(st)) return false;

    double n_c = static_cast<double>(st.n_c);
    double r_log = st.r_log;
    double mad = st.ratio_mad;
    double iqr = st.anchor_iqr;
    double pab = st.p_a_given_b;

    if (sf_support_rate >= 0.5 && n_c >= 2.0) {
        if (n_c < 6.0 || (r_log >= 0.50 && mad <= 1.5) || (iqr < 1.5 && mad <= 0.80)) {
            double score = 0.5 * std::max(0.0, r_log) + 0.3 * std::max(0.0, 1.0 - mad / 2.0) + 0.2 * sf_support_rate;
            out_conf = std::max(0.5, std::min(1.0, score));
            return true;
        }
    }
    if (n_c >= 6.0) {
        if (iqr >= 1.5) {
            if (r_log >= 0.80 && mad <= 1.20 && pab >= 0.70) {
                double score = 0.6 * r_log + 0.3 * std::max(0.0, 1.0 - mad / 1.5) + 0.1 * pab;
                out_conf = std::max(0.5, std::min(1.0, score));
                return true;
            }
        } else {
            if ((r_log >= 0.55 && mad <= 0.45 && pab >= 0.85) ||
                (r_log >= 0.80 && mad <= 1.0 && pab >= 0.75)) {
                double score = 0.45 * std::max(0.0, r_log) + 0.45 * std::max(0.0, 1.0 - mad / 0.8) + 0.1 * pab;
                out_conf = std::max(0.5, std::min(1.0, score));
                return true;
            }
        }
    } else if (n_c >= 3.0) {
        if (r_log >= 0.85 && mad <= 0.60 && pab >= 0.75) {
            double score = 0.6 * r_log + 0.4 * std::max(0.0, 1.0 - mad);
            out_conf = std::max(0.5, std::min(1.0, score));
            return true;
        }
    } else if (n_samples <= 3 && n_c >= 2.0 && sf_support_rate >= 0.5) {
        out_conf = 0.7;
        return true;
    }
    return false;
}

static inline double lookup_sorted_rate(
    const uint64_t* keys, const double* rates, size_t n, int32_t u, int32_t v
) {
    if (n == 0) return 0.0;
    uint32_t a = static_cast<uint32_t>(u < v ? u : v);
    uint32_t b = static_cast<uint32_t>(u < v ? v : u);
    uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    const uint64_t* it = std::lower_bound(keys, keys + n, key);
    if (it != keys + n && *it == key) return rates[it - keys];
    return 0.0;
}

// ============================================================================
// 5. MS/MS entropy weighting & 1-to-1 matching helpers
// ============================================================================

static void entropy_weight_cpp(const double* probs, size_t n, std::vector<double>& out_w) {
    out_w.resize(n);
    if (n == 0) return;
    double ent = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = probs[i];
        if (p > 0.0) ent -= p * std::log(p);
    }
    if (ent >= 3.0) {
        std::memcpy(out_w.data(), probs, n * sizeof(double));
        return;
    }
    double weight = 0.25 + 0.25 * ent;
    double tot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = probs[i];
        double v = (p > 0.0) ? std::pow(p, weight) : 0.0;
        out_w[i] = v;
        tot += v;
    }
    if (tot > 0.0) {
        double inv = 1.0 / tot;
        for (size_t i = 0; i < n; ++i) out_w[i] *= inv;
    } else {
        std::memcpy(out_w.data(), probs, n * sizeof(double));
    }
}

struct MatchEdge {
    double score;
    double neg_dmz;
    int32_t i;
    int32_t j;
};

static inline void spectral_sim_preweighted(
    const double* mz_a, const double* wa, const double* ca, size_t na,
    const double* mz_b, const double* wb, const double* cb, size_t nb,
    double tol_da, double tol_ppm,
    bool has_shift, double precursor_shift,
    std::vector<MatchEdge>& edges,
    std::vector<uint8_t>& used_a,
    std::vector<uint8_t>& used_b,
    double& out_ent, double& out_cos, int32_t& out_n_matched
) {
    out_ent = 0.0;
    out_cos = 0.0;
    out_n_matched = 0;
    if (na == 0 || nb == 0) return;

    edges.clear();
    auto add_shift = [&](double shift) {
        // Two-pointer sweep since both mz_a and mz_b are sorted ascending!
        size_t j_lo = 0;
        for (size_t i = 0; i < na; ++i) {
            double ma = mz_a[i];
            double target = ma - shift;
            double t = tol_da;
            if (tol_ppm > 0.0) {
                double tp = ma * tol_ppm * 1e-6;
                if (tp > t) t = tp;
            }
            double lo_v = target - t;
            double hi_v = target + t;
            while (j_lo < nb && mz_b[j_lo] < lo_v) ++j_lo;
            if (j_lo >= nb) break;
            for (size_t j = j_lo; j < nb && mz_b[j] <= hi_v; ++j) {
                double dmz = std::abs(mz_b[j] - target);
                if (dmz <= t) {
                    edges.push_back({wa[i] * wb[j], -dmz, static_cast<int32_t>(i), static_cast<int32_t>(j)});
                }
            }
        }
    };

    add_shift(0.0);
    if (has_shift && std::abs(precursor_shift) > 1e-6) {
        add_shift(precursor_shift);
        // Deduplicate (i, j) keeping max (score, -dmz)
        if (edges.size() > 1) {
            std::sort(edges.begin(), edges.end(), [](const MatchEdge& a, const MatchEdge& b) {
                if (a.i != b.i) return a.i < b.i;
                if (a.j != b.j) return a.j < b.j;
                if (a.score != b.score) return a.score > b.score;
                return a.neg_dmz > b.neg_dmz;
            });
            size_t w = 0;
            for (size_t k = 0; k < edges.size(); ++k) {
                if (w == 0 || edges[k].i != edges[w - 1].i || edges[k].j != edges[w - 1].j) {
                    edges[w++] = edges[k];
                }
            }
            edges.resize(w);
        }
    }

    if (edges.empty()) return;

    std::sort(edges.begin(), edges.end(), [](const MatchEdge& a, const MatchEdge& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.neg_dmz != b.neg_dmz) return a.neg_dmz > b.neg_dmz;
        if (a.i != b.i) return a.i < b.i;
        return a.j < b.j;
    });

    used_a.assign(na, 0);
    used_b.assign(nb, 0);
    double ent_sum = 0.0;
    double cos_sum = 0.0;
    int32_t n_m = 0;
    for (const auto& e : edges) {
        if (!used_a[static_cast<size_t>(e.i)] && !used_b[static_cast<size_t>(e.j)]) {
            used_a[static_cast<size_t>(e.i)] = 1;
            used_b[static_cast<size_t>(e.j)] = 1;
            double p = wa[e.i];
            double q = wb[e.j];
            if (p > 0.0 && q > 0.0) {
                double pq = p + q;
                ent_sum += pq * std::log(pq) - p * std::log(p) - q * std::log(q);
            }
            cos_sum += ca[e.i] * cb[e.j];
            ++n_m;
        }
    }
    double es = ent_sum / LN4;
    if (es < 0.0) es = 0.0;
    else if (es > 1.0) es = 1.0;
    if (cos_sum < 0.0) cos_sum = 0.0;
    else if (cos_sum > 1.0) cos_sum = 1.0;
    out_ent = es;
    out_cos = cos_sum;
    out_n_matched = n_m;
}

static inline std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

static std::string norm_key_sv(std::string_view key) {
    // Match Python _KEY_NORM_RE = re.compile(r"[\s_\-/]+") on trimmed lowercase key.
    std::string out;
    out.reserve(key.size());
    for (unsigned char c : key) {
        if (std::isspace(c) || c == '_' || c == '-' || c == '/') continue;
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

static bool is_null_sentinel_sv(std::string_view sv) {
    sv = trim_sv(sv);
    if (sv.empty()) return true;
    if (sv.size() > 4) return false;
    char low[5];
    for (size_t i = 0; i < sv.size(); ++i) {
        low[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    }
    std::string_view lv(low, sv.size());
    return lv == "none" || lv == "null" || lv == "nan" || lv == "n/a";
}

static int8_t normalize_pol_sv(std::string_view raw, std::string_view adduct) {
    std::string low;
    low.reserve(raw.size());
    for (unsigned char c : raw) low.push_back(static_cast<char>(std::tolower(c)));
    std::string_view lv = trim_sv(low);
    if (!lv.empty() && !is_null_sentinel_sv(lv)) {
        auto all_digits = [](std::string_view s) {
            if (s.empty()) return false;
            for (unsigned char c : s) {
                if (!std::isdigit(c)) return false;
            }
            return true;
        };
        if (lv == "p" || lv == "pos" || lv == "positive" || lv == "+" || lv == "1" || lv == "+1" || lv == "1+" ||
            lv.rfind("pos", 0) == 0 || lv.back() == '+' ||
            (lv.front() == '+' && all_digits(lv.substr(1)))) {
            return 1;
        }
        if (lv == "n" || lv == "neg" || lv == "negative" || lv == "-" || lv == "-1" || lv == "1-" ||
            lv.rfind("neg", 0) == 0 || lv.back() == '-' ||
            (lv.front() == '-' && all_digits(lv.substr(1)))) {
            return -1;
        }
    }
    if (!adduct.empty()) {
        std::string_view a = trim_sv(adduct);
        if (!a.empty() && a.back() == '+') return 1;
        if (!a.empty() && a.back() == '-') return -1;
    }
    return 0;
}

static bool strtod_exact_bounded(const char* tok, size_t len, double& out) {
    if (len == 0) return false;
    char stack_buf[64];
    std::string heap_buf;
    const char* ptr = nullptr;
    if (len < sizeof(stack_buf)) {
        std::memcpy(stack_buf, tok, len);
        stack_buf[len] = '\0';
        ptr = stack_buf;
    } else {
        heap_buf.assign(tok, len);
        ptr = heap_buf.c_str();
    }
    char* endp = nullptr;
    double v = std::strtod(ptr, &endp);
    if (endp != ptr + len || !std::isfinite(v)) return false;
    out = v;
    return true;
}

static double parse_first_double(std::string_view sv) {
    sv = trim_sv(sv);
    if (sv.empty()) return std::numeric_limits<double>::quiet_NaN();
    // Handle "123.45 67.8" -> first whitespace token; must parse the full token like Python float()
    size_t sp = 0;
    while (sp < sv.size() && !std::isspace(static_cast<unsigned char>(sv[sp]))) ++sp;
    double v = 0.0;
    return strtod_exact_bounded(sv.data(), sp, v) ? v : std::numeric_limits<double>::quiet_NaN();
}

static inline bool parse_bounded_double(const char*& cp, const char* cend, double& out) {
    while (cp < cend && std::isspace(static_cast<unsigned char>(*cp))) ++cp;
    if (cp >= cend) return false;
    const char* tok0 = cp;
    while (cp < cend && !std::isspace(static_cast<unsigned char>(*cp)) && *cp != ';' && *cp != '"') ++cp;
    size_t len = static_cast<size_t>(cp - tok0);
    return strtod_exact_bounded(tok0, len, out);
}

static inline void skip_spaces_and_quotes(const char*& cp, const char* cend) {
    while (cp < cend) {
        if (std::isspace(static_cast<unsigned char>(*cp))) {
            ++cp;
        } else if (*cp == '"') {
            ++cp;
            while (cp < cend && *cp != '"') ++cp;
            if (cp < cend) ++cp;
        } else {
            break;
        }
    }
}

static bool msp_line_has_peak_pair(std::string_view line) {
    const char* cp = line.data();
    const char* cend = cp + line.size();
    while (cp < cend) {
        while (cp < cend && (std::isspace(static_cast<unsigned char>(*cp)) || *cp == ';')) ++cp;
        if (cp >= cend) break;
        if (*cp == '"') {
            ++cp;
            while (cp < cend && *cp != '"') ++cp;
            if (cp < cend) ++cp;
            continue;
        }
        double mv = 0.0, yv = 0.0;
        if (parse_bounded_double(cp, cend, mv)) {
            skip_spaces_and_quotes(cp, cend);
            if (parse_bounded_double(cp, cend, yv)) return true;
        }
        while (cp < cend && *cp != ';') {
            if (*cp == '"') {
                ++cp;
                while (cp < cend && *cp != '"') ++cp;
                if (cp < cend) ++cp;
            } else {
                ++cp;
            }
        }
    }
    return false;
}

static void parse_comments_kv_cpp(
    std::string_view comments,
    std::vector<std::pair<std::string, std::string>>& out_kv
) {
    // Match Python _COMMENT_KV_RE = re.compile(r'"([^"=]+)=([^"]*)"|"[^"]*"|\b([A-Za-z][A-Za-z0-9_\-]*)=([^\s"]+)')
    // First occurrence of each normalized key wins; non-KV quoted notes are skipped intact.
    out_kv.clear();
    if (comments.empty()) return;
    auto has_key = [&](const std::string& kn) {
        for (const auto& kv : out_kv) {
            if (kv.first == kn) return true;
        }
        return false;
    };
    auto is_word_char = [](unsigned char c) -> bool {
        return std::isalnum(c) || c == '_';
    };
    size_t n = comments.size();
    size_t i = 0;
    while (i < n) {
        if (comments[i] == '"') {
            size_t j = i + 1;
            size_t eq = std::string_view::npos;
            while (j < n && comments[j] != '"') {
                if (comments[j] == '=' && eq == std::string_view::npos) eq = j;
                ++j;
            }
            if (j < n) {
                if (eq != std::string_view::npos && eq > i + 1) {
                    std::string_view k_sv = comments.substr(i + 1, eq - (i + 1));
                    std::string_view v_sv = trim_sv(comments.substr(eq + 1, j - (eq + 1)));
                    if (!k_sv.empty() && !v_sv.empty()) {
                        std::string kn = norm_key_sv(k_sv);
                        if (!kn.empty() && !has_key(kn)) {
                            out_kv.emplace_back(std::move(kn), std::string(v_sv));
                        }
                    }
                }
                i = j + 1;
                continue;
            }
            ++i;
            continue;
        }
        unsigned char c = static_cast<unsigned char>(comments[i]);
        bool at_boundary = (i == 0) || !is_word_char(static_cast<unsigned char>(comments[i - 1]));
        if (at_boundary && std::isalpha(c)) {
            size_t k1 = i + 1;
            while (k1 < n) {
                unsigned char kc = static_cast<unsigned char>(comments[k1]);
                if (std::isalnum(kc) || kc == '_' || kc == '-') ++k1;
                else break;
            }
            if (k1 < n && comments[k1] == '=') {
                size_t v0 = k1 + 1;
                size_t v1 = v0;
                while (v1 < n && !std::isspace(static_cast<unsigned char>(comments[v1])) && comments[v1] != '"') {
                    ++v1;
                }
                if (v1 > v0) {
                    std::string kn = norm_key_sv(comments.substr(i, k1 - i));
                    std::string_view v_sv = trim_sv(comments.substr(v0, v1 - v0));
                    if (!kn.empty() && !v_sv.empty() && !has_key(kn)) {
                        out_kv.emplace_back(std::move(kn), std::string(v_sv));
                    }
                    i = v1;
                    continue;
                }
            }
        }
        ++i;
    }
}

}  // namespace

// ============================================================================
// 1. QC-RLSC Batch Implementation
// ============================================================================

QcRlscOut qc_rlsc_batch_cpp(
    const double* matrix,
    const uint8_t* reliable_mask,
    size_t n_feat,
    size_t n_samples,
    const uint8_t* qc_mask,
    const uint8_t* blank_mask,
    const double* orders,
    const int32_t* batch_ids,
    int32_t n_batches,
    int32_t min_points_per_batch,
    int n_threads
) {
    QcRlscOut out;
    out.corrected.assign(matrix, matrix + n_feat * n_samples);
    out.qc_n.assign(n_feat, 0);
    out.rsd_before.assign(n_feat, std::numeric_limits<double>::quiet_NaN());
    out.rsd_after.assign(n_feat, std::numeric_limits<double>::quiet_NaN());
    out.rlsc_applied.assign(n_feat, 0);

    if (n_feat == 0 || n_samples == 0 || n_batches <= 0) return out;

    // Pre-group sample columns per batch
    std::vector<std::vector<size_t>> batch_cols(static_cast<size_t>(n_batches));
    for (size_t j = 0; j < n_samples; ++j) {
        int32_t b = batch_ids[j];
        if (b >= 0 && b < n_batches) batch_cols[static_cast<size_t>(b)].push_back(j);
    }

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_feat / 32 + 1)));
    FixedThreadPool pool(nt);
    std::vector<int64_t> local_app(static_cast<size_t>(nt), 0);
    std::vector<int64_t> local_rev(static_cast<size_t>(nt), 0);
    std::atomic<size_t> next_f{0};

    auto worker = [&](int wid) {
        std::vector<double> qc_vals;
        std::vector<double> qc_log2;
        std::vector<double> cand_row(n_samples);
        std::vector<double> loo_qc_row(n_samples);
        std::vector<double> bx, by, eval_x, fit_out, loo_x, loo_y, loo_preds, best_loo;
        std::vector<size_t> b_qc_cols, eval_cols;
        std::vector<double> lowess_scratch(5 * std::max<size_t>(n_samples, 16));
        std::vector<double> tmp_med(n_samples);
        std::vector<uint8_t> qc_fit(n_samples);
        qc_vals.reserve(n_samples);
        qc_log2.reserve(n_samples);
        bx.reserve(n_samples);
        by.reserve(n_samples);
        eval_x.reserve(n_samples);
        fit_out.reserve(n_samples);
        loo_x.reserve(n_samples);
        loo_y.reserve(n_samples);
        loo_preds.reserve(n_samples);
        best_loo.reserve(n_samples);
        b_qc_cols.reserve(n_samples);
        eval_cols.reserve(n_samples);

        int64_t app = 0, rev = 0;

        while (true) {
            size_t f0 = next_f.fetch_add(64, std::memory_order_relaxed);
            if (f0 >= n_feat) break;
            size_t f1 = std::min(n_feat, f0 + 64);

            for (size_t i = f0; i < f1; ++i) {
                const double* row = matrix + i * n_samples;
                const uint8_t* rel = reliable_mask + i * n_samples;
                qc_vals.clear();
                qc_log2.clear();
                for (size_t j = 0; j < n_samples; ++j) {
                    uint8_t ok = (qc_mask[j] && rel[j] && std::isfinite(orders[j]) &&
                                  row[j] > 0.0 && std::isfinite(row[j])) ? 1 : 0;
                    qc_fit[j] = ok;
                    if (ok) {
                        qc_vals.push_back(row[j]);
                        qc_log2.push_back(std::log2(row[j]));
                    }
                }
                int32_t qn = static_cast<int32_t>(qc_vals.size());
                out.qc_n[i] = qn;
                double rsd0 = rsd_pos_cpp(qc_vals.data(), qc_vals.size());
                out.rsd_before[i] = rsd0;
                if (!std::isfinite(rsd0) || qn < min_points_per_batch) {
                    out.rsd_after[i] = rsd0;
                    out.rlsc_applied[i] = 0;
                    continue;
                }

                double target_log2 = median_inplace(qc_log2.data(), qc_log2.size());
                std::memcpy(cand_row.data(), row, n_samples * sizeof(double));
                std::memcpy(loo_qc_row.data(), row, n_samples * sizeof(double));
                bool any_batch_fit = false;

                for (int32_t b = 0; b < n_batches; ++b) {
                    const auto& cols = batch_cols[static_cast<size_t>(b)];
                    b_qc_cols.clear();
                    for (size_t c : cols) {
                        if (qc_fit[c]) b_qc_cols.push_back(c);
                    }
                    size_t nbq = b_qc_cols.size();
                    if (nbq < 2) continue;

                    eval_cols.clear();
                    eval_x.clear();
                    for (size_t c : cols) {
                        if (!blank_mask[c] && row[c] > 0.0 && std::isfinite(row[c]) && std::isfinite(orders[c])) {
                            eval_cols.push_back(c);
                            eval_x.push_back(orders[c]);
                        }
                    }
                    if (eval_cols.empty()) continue;

                    bx.resize(nbq);
                    by.resize(nbq);
                    for (size_t k = 0; k < nbq; ++k) {
                        bx[k] = orders[b_qc_cols[k]];
                        by[k] = std::log2(row[b_qc_cols[k]]);
                    }

                    fit_out.resize(eval_cols.size());
                    best_loo.resize(nbq);

                    if (static_cast<int32_t>(nbq) >= min_points_per_batch) {
                        double spans[3] = {0.50, 0.75, 1.00};
                        int n_sp = (nbq <= 4) ? 1 : 3;
                        int sp_start = (nbq <= 4) ? 2 : 0;
                        double best_span = 1.00;
                        double best_err = std::numeric_limits<double>::infinity();

                        loo_x.resize(nbq - 1);
                        loo_y.resize(nbq - 1);
                        loo_preds.resize(nbq);
                        for (int si = sp_start; si < sp_start + n_sp; ++si) {
                            double sp = spans[si];
                            double sq_err = 0.0;
                            for (size_t leave = 0; leave < nbq; ++leave) {
                                size_t w = 0;
                                for (size_t k = 0; k < nbq; ++k) {
                                    if (k == leave) continue;
                                    loo_x[w] = bx[k];
                                    loo_y[w] = by[k];
                                    ++w;
                                }
                                double pred = 0.0;
                                double x_one = bx[leave];
                                lowess_1d_eval_cpp(
                                    loo_x.data(), loo_y.data(), nbq - 1, &x_one, 1, sp, &pred, lowess_scratch.data()
                                );
                                loo_preds[leave] = pred;
                                double diff = pred - by[leave];
                                sq_err += diff * diff;
                            }
                            if (sq_err < best_err) {
                                best_err = sq_err;
                                best_span = sp;
                                best_loo = loo_preds;
                            }
                        }
                        lowess_1d_eval_cpp(
                            bx.data(), by.data(), nbq, eval_x.data(), eval_cols.size(), best_span,
                            fit_out.data(), lowess_scratch.data()
                        );
                        any_batch_fit = true;
                    } else if (n_batches > 1) {
                        std::memcpy(tmp_med.data(), by.data(), nbq * sizeof(double));
                        double mb = median_inplace(tmp_med.data(), nbq);
                        for (size_t k = 0; k < eval_cols.size(); ++k) fit_out[k] = mb;
                        for (size_t leave = 0; leave < nbq; ++leave) {
                            size_t w = 0;
                            for (size_t k = 0; k < nbq; ++k) {
                                if (k != leave) tmp_med[w++] = by[k];
                            }
                            best_loo[leave] = median_inplace(tmp_med.data(), w);
                        }
                        any_batch_fit = true;
                    } else {
                        continue;
                    }

                    for (size_t k = 0; k < eval_cols.size(); ++k) {
                        double ex = target_log2 - fit_out[k];
                        if (ex < -10.0) ex = -10.0;
                        else if (ex > 10.0) ex = 10.0;
                        cand_row[eval_cols[k]] = row[eval_cols[k]] * std::exp2(ex);
                    }
                    for (size_t k = 0; k < nbq; ++k) {
                        double ex = target_log2 - best_loo[k];
                        if (ex < -10.0) ex = -10.0;
                        else if (ex > 10.0) ex = 10.0;
                        loo_qc_row[b_qc_cols[k]] = row[b_qc_cols[k]] * std::exp2(ex);
                    }
                }

                if (!any_batch_fit) {
                    out.rsd_after[i] = rsd0;
                    out.rlsc_applied[i] = 0;
                    continue;
                }

                // Compute rsd1 and cv_rsd on qc_fit columns
                qc_vals.clear();
                for (size_t j = 0; j < n_samples; ++j) {
                    if (qc_fit[j]) qc_vals.push_back(cand_row[j]);
                }
                double rsd1 = rsd_pos_cpp(qc_vals.data(), qc_vals.size());

                qc_vals.clear();
                for (size_t j = 0; j < n_samples; ++j) {
                    if (qc_fit[j]) qc_vals.push_back(loo_qc_row[j]);
                }
                double cv_rsd = rsd_pos_cpp(qc_vals.data(), qc_vals.size());

                if (std::isfinite(rsd1) && std::isfinite(cv_rsd) && cv_rsd < 0.95 * rsd0 && rsd1 < rsd0) {
                    std::memcpy(out.corrected.data() + i * n_samples, cand_row.data(), n_samples * sizeof(double));
                    out.rsd_after[i] = rsd1;
                    out.rlsc_applied[i] = 1;
                    ++app;
                } else {
                    out.rsd_after[i] = rsd0;
                    out.rlsc_applied[i] = 0;
                    ++rev;
                }
            }
        }
        local_app[static_cast<size_t>(wid)] = app;
        local_rev[static_cast<size_t>(wid)] = rev;
    };

    if (nt <= 1) {
        worker(0);
    } else {
        pool.run(nt, worker);
    }
    for (int w = 0; w < nt; ++w) {
        out.n_applied += local_app[static_cast<size_t>(w)];
        out.n_reverted += local_rev[static_cast<size_t>(w)];
    }
    return out;
}

// ============================================================================
// 2. Cohort Shifted Overlap Batch Implementation
// ============================================================================

OverlapResult cohorts_overlap_batch_cpp(
    const double* sig_mz,
    const double* sig_rt,
    const int64_t* sig_offsets,
    size_t n_sigs,
    const int32_t* pair_a,
    const int32_t* pair_b,
    const double* pair_rt_span,
    size_t n_pairs,
    double mz_tol_da,
    double mz_tol_ppm,
    int n_threads
) {
    OverlapResult res;
    res.ov.assign(n_pairs, 0.0);
    res.matches.assign(n_pairs, 0);
    res.shift0.assign(n_pairs, 0.0);
    if (n_pairs == 0 || n_sigs == 0) return res;

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_pairs / 8 + 1)));
    FixedThreadPool pool(nt);
    std::atomic<size_t> nxt{0};

    struct CandTriple {
        int32_t i;
        int32_t j;
        double drt;
    };
    struct BandRec {
        double adiff;
        int32_t i;
        int32_t j;
    };

    auto worker = [&](int) {
        std::vector<CandTriple> cands;
        std::vector<double> diffs;
        std::vector<BandRec> in_band;
        std::vector<uint8_t> used_i, used_j;

        while (true) {
            size_t p0 = nxt.fetch_add(16, std::memory_order_relaxed);
            if (p0 >= n_pairs) break;
            size_t p1 = std::min(n_pairs, p0 + 16);
            for (size_t p = p0; p < p1; ++p) {
                int32_t ia = pair_a[p], ib = pair_b[p];
                if (ia < 0 || ib < 0 || static_cast<size_t>(ia) >= n_sigs || static_cast<size_t>(ib) >= n_sigs)
                    continue;
                const double* mz_a = sig_mz + sig_offsets[ia];
                const double* rt_a = sig_rt + sig_offsets[ia];
                size_t na = static_cast<size_t>(sig_offsets[ia + 1] - sig_offsets[ia]);
                const double* mz_b = sig_mz + sig_offsets[ib];
                const double* rt_b = sig_rt + sig_offsets[ib];
                size_t nb = static_cast<size_t>(sig_offsets[ib + 1] - sig_offsets[ib]);
                if (na == 0 || nb == 0) continue;

                if (na > nb) {
                    std::swap(mz_a, mz_b);
                    std::swap(rt_a, rt_b);
                    std::swap(na, nb);
                }

                double span = std::max(pair_rt_span[p], 60.0);
                double max_shift = std::min(120.0, std::max(60.0, 0.15 * span));
                double win = std::min(40.0, std::max(15.0, 0.04 * span));

                cands.clear();
                diffs.clear();
                // Two-pointer sweep over sorted mz_a and mz_b!
                size_t j_lo = 0;
                for (size_t i = 0; i < na; ++i) {
                    double m = mz_a[i];
                    double tol = std::max(mz_tol_da, m * mz_tol_ppm * 1e-6);
                    double lo_m = m - tol;
                    double hi_m = m + tol;
                    while (j_lo < nb && mz_b[j_lo] < lo_m) ++j_lo;
                    if (j_lo >= nb) break;
                    for (size_t j = j_lo; j < nb && mz_b[j] <= hi_m; ++j) {
                        double drt = rt_b[j] - rt_a[i];
                        if (std::abs(drt) <= max_shift) {
                            cands.push_back({static_cast<int32_t>(i), static_cast<int32_t>(j), drt});
                            diffs.push_back(drt);
                        }
                    }
                }
                if (cands.empty()) continue;

                std::sort(diffs.begin(), diffs.end());
                size_t nd = diffs.size();
                size_t best_cnt = 0, best_lo = 0, best_hi = 0, right = 0;
                double width = 2.0 * win;
                for (size_t left = 0; left < nd; ++left) {
                    double lim = diffs[left] + width;
                    while (right < nd && diffs[right] <= lim) ++right;
                    size_t c = right - left;
                    if (c > best_cnt) {
                        best_cnt = c;
                        best_lo = left;
                        best_hi = right;
                    }
                }
                double shift0 = 0.0;
                if (best_hi > best_lo) {
                    size_t mid = best_lo + (best_hi - best_lo) / 2;
                    shift0 = ((best_hi - best_lo) & 1) ? diffs[mid] : 0.5 * (diffs[mid - 1] + diffs[mid]);
                }

                in_band.clear();
                for (const auto& c : cands) {
                    double ad = std::abs(c.drt - shift0);
                    if (ad <= win) in_band.push_back({ad, c.i, c.j});
                }
                std::sort(in_band.begin(), in_band.end(), [](const BandRec& a, const BandRec& b) {
                    if (a.adiff != b.adiff) return a.adiff < b.adiff;
                    if (a.i != b.i) return a.i < b.i;
                    return a.j < b.j;
                });

                used_i.assign(na, 0);
                used_j.assign(nb, 0);
                int32_t matches = 0;
                for (const auto& b : in_band) {
                    if (!used_i[static_cast<size_t>(b.i)] && !used_j[static_cast<size_t>(b.j)]) {
                        used_i[static_cast<size_t>(b.i)] = 1;
                        used_j[static_cast<size_t>(b.j)] = 1;
                        ++matches;
                    }
                }
                res.matches[p] = matches;
                res.ov[p] = static_cast<double>(matches) / static_cast<double>(na);
                res.shift0[p] = shift0;
            }
        }
    };

    if (nt <= 1) worker(0);
    else pool.run(nt, worker);
    return res;
}

// ============================================================================
// 3. Ion Network Cross-Sample Isotope / ISF / Neutral-Mass Kernels
// ============================================================================

void ion_network_isotopes_isf_cpp(
    const double* mz,
    const double* rt,
    const double* H,
    const double* med_h,
    const int32_t* det_cnt,
    const uint8_t* valid_iso_in,
    size_t n_feat,
    size_t n_samples,
    const uint64_t* sf_iso_keys,
    const double* sf_iso_rates,
    size_t n_sf_iso,
    const uint64_t* sf_isf_keys,
    const double* sf_isf_rates,
    size_t n_sf_isf,
    const int64_t* ms2_offsets,
    const double* ms2_mz,
    const double* ms2_int,
    double mz_tol_da,
    double mz_tol_ppm,
    double rt_tol,
    double ms2_tol_da,
    int n_threads,
    std::vector<IsoEdgeOut>& out_isos,
    std::vector<IsfEdgeOut>& out_isfs
) {
    out_isos.clear();
    out_isfs.clear();
    if (n_feat < 2) return;

    std::vector<int32_t> ord_rt(n_feat);
    std::iota(ord_rt.begin(), ord_rt.end(), 0);
    std::stable_sort(ord_rt.begin(), ord_rt.end(), [&](int32_t a, int32_t b) {
        return rt[a] < rt[b];
    });
    std::vector<double> srt(n_feat);
    for (size_t i = 0; i < n_feat; ++i) srt[i] = rt[ord_rt[i]];

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_feat / 256 + 1)));
    FixedThreadPool pool(nt);

    // Phase A: Isotope (+1, +1(z=2), +2) co-eluting scan (parallel across pos_i)
    std::vector<std::vector<IsoEdgeOut>> local_isos(static_cast<size_t>(nt));
    std::atomic<size_t> nxt_iso{0};
    auto iso_worker = [&](int wid) {
        auto& out_v = local_isos[static_cast<size_t>(wid)];
        std::vector<double> lx(n_samples), ly(n_samples), lr(n_samples), dev(n_samples);
        while (true) {
            size_t p0 = nxt_iso.fetch_add(128, std::memory_order_relaxed);
            if (p0 >= n_feat) break;
            size_t p1 = std::min(n_feat, p0 + 128);
            for (size_t pos_i = p0; pos_i < p1; ++pos_i) {
                int32_t u = ord_rt[pos_i];
                if (valid_iso_in[u] || det_cnt[u] < 2) continue;
                double rt_u = srt[pos_i];
                double mz_u = mz[u];
                double mh_u = med_h[u];
                for (size_t pos_j = pos_i + 1; pos_j < n_feat && (srt[pos_j] - rt_u) <= rt_tol; ++pos_j) {
                    int32_t v = ord_rt[pos_j];
                    if (valid_iso_in[v] || det_cnt[v] < 2) continue;
                    int32_t lo = (mz_u < mz[v]) ? u : v;
                    int32_t hi = (mz_u < mz[v]) ? v : u;
                    double mz_lo = mz[lo], mz_hi = mz[hi];
                    double dm = mz_hi - mz_lo;
                    if (dm < 0.45 || dm > 2.02) continue;
                    double tol = std::max(mz_tol_da, mz_hi * mz_tol_ppm * 1e-6);
                    int8_t iso_code = -1;
                    double mh_lo = (lo == u) ? mh_u : med_h[lo];
                    double mh_hi = (hi == u) ? mh_u : med_h[hi];
                    if (mh_lo <= 0.0) continue;
                    if (std::abs(dm - 1.003355) <= tol) {
                        double max_ratio = std::min(1.5, std::max(0.35, 0.013 * mz_lo / 12.0 + 0.15));
                        if (mh_hi / mh_lo <= max_ratio) iso_code = 0;
                    } else if (std::abs(dm - 0.501677) <= tol && mh_hi <= 1.5 * mh_lo) {
                        iso_code = 1;
                    } else if (
                        dm <= 2.0110 &&
                        (std::abs(dm - 1.995796) <= tol || std::abs(dm - 1.997050) <= tol ||
                         std::abs(dm - 1.997954) <= tol || std::abs(dm - 2.006710) <= tol) &&
                        mh_hi <= 1.25 * mh_lo
                    ) {
                        iso_code = 2;
                    }
                    if (iso_code < 0) continue;
                    int32_t a = (mh_lo >= mh_hi) ? lo : hi;
                    int32_t b = (mh_lo >= mh_hi) ? hi : lo;
                    PairStatsRec st = pair_stats_raw_cpp(
                        H + static_cast<size_t>(a) * n_samples,
                        H + static_cast<size_t>(b) * n_samples,
                        n_samples, lx.data(), ly.data(), lr.data(), dev.data()
                    );
                    double sfr = lookup_sorted_rate(sf_iso_keys, sf_iso_rates, n_sf_iso, lo, hi);
                    double conf = 0.0;
                    if (passes_support_cpp(st, sfr, n_samples, conf)) {
                        out_v.push_back({lo, hi, iso_code, conf});
                    }
                }
            }
        }
    };
    if (nt <= 1) iso_worker(0);
    else pool.run(nt, iso_worker);

    for (auto& lv : local_isos) {
        out_isos.insert(out_isos.end(), lv.begin(), lv.end());
    }
    // Deterministically keep best parent per child, preferring non-isotope parents
    // (matches Python's invariant that confirmed isotopes never spawn new children)
    std::vector<uint8_t> iso_mask(valid_iso_in, valid_iso_in + n_feat);
    std::sort(out_isos.begin(), out_isos.end(), [&](const IsoEdgeOut& a, const IsoEdgeOut& b) {
        if (mz[a.child] != mz[b.child]) return mz[a.child] < mz[b.child];
        if (a.child != b.child) return a.child < b.child;
        if (a.conf != b.conf) return a.conf > b.conf;
        return a.parent < b.parent;
    });
    {
        std::vector<IsoEdgeOut> dedup;
        dedup.reserve(out_isos.size());
        for (const auto& e : out_isos) {
            if (!iso_mask[static_cast<size_t>(e.child)] && !iso_mask[static_cast<size_t>(e.parent)]) {
                iso_mask[static_cast<size_t>(e.child)] = 1;
                dedup.push_back(e);
            }
        }
        out_isos.swap(dedup);
    }

    // Phase B: Direct MS2-supported ISF scan (parallel across pos_i)
    if (ms2_offsets != nullptr && ms2_mz != nullptr && ms2_int != nullptr) {
        std::vector<double> ms2_max_int(n_feat, 0.0);
        for (size_t i = 0; i < n_feat; ++i) {
            int64_t o0 = ms2_offsets[i], o1 = ms2_offsets[i + 1];
            double mx = 0.0;
            for (int64_t k = o0; k < o1; ++k) {
                if (ms2_int[k] > mx) mx = ms2_int[k];
            }
            ms2_max_int[i] = mx;
        }
        std::vector<std::vector<IsfEdgeOut>> local_isfs(static_cast<size_t>(nt));
        std::atomic<size_t> nxt_isf{0};
        auto isf_worker = [&](int wid) {
            auto& out_v = local_isfs[static_cast<size_t>(wid)];
            std::vector<double> lx(n_samples), ly(n_samples), lr(n_samples), dev(n_samples);
            while (true) {
                size_t p0 = nxt_isf.fetch_add(128, std::memory_order_relaxed);
                if (p0 >= n_feat) break;
                size_t p1 = std::min(n_feat, p0 + 128);
                for (size_t pos_i = p0; pos_i < p1; ++pos_i) {
                    int32_t u = ord_rt[pos_i];
                    if (iso_mask[static_cast<size_t>(u)] || det_cnt[u] < 2) continue;
                    double rt_u = srt[pos_i];
                    double mz_u = mz[u];
                    for (size_t pos_j = pos_i + 1; pos_j < n_feat && (srt[pos_j] - rt_u) <= rt_tol; ++pos_j) {
                        int32_t v = ord_rt[pos_j];
                        if (iso_mask[static_cast<size_t>(v)] || det_cnt[v] < 2) continue;
                        int32_t parent = (mz_u > mz[v]) ? u : v;
                        int32_t child = (mz_u > mz[v]) ? v : u;
                        if (mz[parent] - mz[child] < 1.6) continue;
                        double max_f = ms2_max_int[static_cast<size_t>(parent)];
                        if (max_f <= 0.0) continue;
                        int64_t o0 = ms2_offsets[parent], o1 = ms2_offsets[parent + 1];
                        const double* fmz = ms2_mz + o0;
                        const double* fint = ms2_int + o0;
                        size_t fn = static_cast<size_t>(o1 - o0);
                        double target = mz[child];
                        size_t i0 = static_cast<size_t>(std::lower_bound(fmz, fmz + fn, target - ms2_tol_da) - fmz);
                        size_t i1 = static_cast<size_t>(std::upper_bound(fmz + i0, fmz + fn, target + ms2_tol_da) - fmz);
                        if (i1 <= i0) continue;
                        double hit_max = 0.0;
                        for (size_t k = i0; k < i1; ++k) {
                            if (fint[k] > hit_max) hit_max = fint[k];
                        }
                        if (hit_max < 0.05 * max_f) continue;

                        int32_t a = (med_h[parent] >= med_h[child]) ? parent : child;
                        int32_t b = (med_h[parent] >= med_h[child]) ? child : parent;
                        PairStatsRec st = pair_stats_raw_cpp(
                            H + static_cast<size_t>(a) * n_samples,
                            H + static_cast<size_t>(b) * n_samples,
                            n_samples, lx.data(), ly.data(), lr.data(), dev.data()
                        );
                        double sfr = lookup_sorted_rate(sf_isf_keys, sf_isf_rates, n_sf_isf, parent, child);
                        double conf = 0.0;
                        if (passes_support_cpp(st, sfr, n_samples, conf)) {
                            out_v.push_back({parent, child, conf});
                        }
                    }
                }
            }
        };
        if (nt <= 1) isf_worker(0);
        else pool.run(nt, isf_worker);
        for (auto& lv : local_isfs) {
            out_isfs.insert(out_isfs.end(), lv.begin(), lv.end());
        }
        // Deterministic ordering independent of thread count: (child, -conf, parent)
        std::sort(out_isfs.begin(), out_isfs.end(), [](const IsfEdgeOut& a, const IsfEdgeOut& b) {
            if (a.child != b.child) return a.child < b.child;
            if (a.conf != b.conf) return a.conf > b.conf;
            return a.parent < b.parent;
        });
    }
}

void ion_network_eval_nm_edges_cpp(
    const double* hyp_m,
    const int64_t* hyp_u,
    const int64_t* hyp_f,
    size_t n_hyp,
    const double* mz,
    const double* rt,
    const double* H,
    const double* med_h,
    size_t n_feat,
    size_t n_samples,
    const double* form_mol,
    const double* form_z,
    const double* form_shift,
    const uint64_t* sf_add_keys,
    const double* sf_add_rates,
    size_t n_sf_add,
    double scan_dm,
    double mz_tol_da,
    double mz_tol_ppm,
    double rt_tol,
    int n_threads,
    std::vector<NmEdgeOut>& out_edges
) {
    out_edges.clear();
    if (n_hyp < 2 || n_feat == 0) return;

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_hyp / 2048 + 1)));
    FixedThreadPool pool(nt);
    std::vector<std::vector<NmEdgeOut>> local_edges(static_cast<size_t>(nt));
    std::atomic<size_t> nxt{0};

    auto worker = [&](int wid) {
        auto& out_v = local_edges[static_cast<size_t>(wid)];
        std::vector<double> lx(n_samples), ly(n_samples), lr(n_samples), dev(n_samples);
        // Thread-local bounded memo cache for (u,v) -> (passed, conf)
        std::unordered_map<uint64_t, double> memo;
        memo.reserve(4096);

        while (true) {
            size_t a0 = nxt.fetch_add(256, std::memory_order_relaxed);
            if (a0 >= n_hyp) break;
            size_t a1 = std::min(n_hyp, a0 + 256);
            for (size_t a = a0; a < a1; ++a) {
                double m_a = hyp_m[a];
                int32_t u = static_cast<int32_t>(hyp_u[a]);
                int64_t fa = hyp_f[a];
                double rt_u = rt[u];
                double mz_u = mz[u];
                double tol_u = std::max(mz_tol_da, mz_u * mz_tol_ppm * 1e-6);
                double mol_a = form_mol[fa];
                double z_a = form_z[fa];
                if (!std::isfinite(z_a) || z_a <= 0.0) continue;
                double sh_a = form_shift[fa];
                double limit = m_a + scan_dm;

                for (size_t b = a + 1; b < n_hyp && hyp_m[b] <= limit; ++b) {
                    int32_t v = static_cast<int32_t>(hyp_u[b]);
                    int64_t fb = hyp_f[b];
                    if (v == u || fb == fa) continue;
                    double z_b = form_z[fb];
                    if (!std::isfinite(z_b) || z_b <= 0.0) continue;
                    if (std::abs(rt[v] - rt_u) > rt_tol) continue;
                    double mz_v = mz[v];
                    double tol_v = std::max(mz_tol_da, mz_v * mz_tol_ppm * 1e-6);
                    double pred_v = (form_mol[fb] * m_a + form_shift[fb]) / z_b;
                    if (std::abs(pred_v - mz_v) > tol_v) continue;
                    double pred_u = (mol_a * hyp_m[b] + sh_a) / z_a;
                    if (std::abs(pred_u - mz_u) > tol_u) continue;

                    uint32_t p1 = static_cast<uint32_t>(u < v ? u : v);
                    uint32_t p2 = static_cast<uint32_t>(u < v ? v : u);
                    uint64_t pkey = (static_cast<uint64_t>(p1) << 32) | static_cast<uint64_t>(p2);
                    double conf = -1.0;
                    auto mit = memo.find(pkey);
                    if (mit != memo.end()) {
                        conf = mit->second;
                    } else {
                        int32_t hi = (med_h[u] >= med_h[v]) ? u : v;
                        int32_t lo = (med_h[u] >= med_h[v]) ? v : u;
                        PairStatsRec st = pair_stats_raw_cpp(
                            H + static_cast<size_t>(hi) * n_samples,
                            H + static_cast<size_t>(lo) * n_samples,
                            n_samples, lx.data(), ly.data(), lr.data(), dev.data()
                        );
                        double sfr = lookup_sorted_rate(sf_add_keys, sf_add_rates, n_sf_add, u, v);
                        double c_val = 0.0;
                        conf = passes_support_cpp(st, sfr, n_samples, c_val) ? c_val : -1.0;
                        if (memo.size() < 65536) memo.emplace(pkey, conf);
                    }
                    if (conf >= 0.0) {
                        out_v.push_back({static_cast<int64_t>(a), static_cast<int64_t>(b), conf});
                    }
                }
            }
        }
    };

    if (nt <= 1) worker(0);
    else pool.run(nt, worker);

    size_t total = 0;
    for (const auto& lv : local_edges) total += lv.size();
    out_edges.reserve(total);
    for (auto& lv : local_edges) {
        out_edges.insert(out_edges.end(), lv.begin(), lv.end());
    }
    std::sort(out_edges.begin(), out_edges.end(), [](const NmEdgeOut& a, const NmEdgeOut& b) {
        if (a.a_pos != b.a_pos) return a.a_pos < b.a_pos;
        return a.b_pos < b.b_pos;
    });
}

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
) {
    out_nc.assign(n_pairs, 0);
    out_rlog.assign(n_pairs, 0.0);
    out_mad.assign(n_pairs, 0.0);
    out_iqr.assign(n_pairs, 0.0);
    out_pab.assign(n_pairs, 0.0);
    if (n_pairs == 0 || n_feat == 0) return;

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_pairs / 512 + 1)));
    FixedThreadPool pool(nt);
    std::atomic<size_t> nxt{0};
    auto worker = [&](int) {
        std::vector<double> lx(n_samples), ly(n_samples), lr(n_samples), dev(n_samples);
        while (true) {
            size_t p0 = nxt.fetch_add(256, std::memory_order_relaxed);
            if (p0 >= n_pairs) break;
            size_t p1 = std::min(n_pairs, p0 + 256);
            for (size_t p = p0; p < p1; ++p) {
                int32_t u = u_arr[p], v = v_arr[p];
                int32_t a = (med_h[u] >= med_h[v]) ? u : v;
                int32_t b = (med_h[u] >= med_h[v]) ? v : u;
                PairStatsRec st = pair_stats_raw_cpp(
                    H + static_cast<size_t>(a) * n_samples,
                    H + static_cast<size_t>(b) * n_samples,
                    n_samples, lx.data(), ly.data(), lr.data(), dev.data()
                );
                out_nc[p] = st.n_c;
                out_rlog[p] = st.r_log;
                out_mad[p] = st.ratio_mad;
                out_iqr[p] = st.anchor_iqr;
                out_pab[p] = st.p_a_given_b;
            }
        }
    };
    if (nt <= 1) worker(0);
    else pool.run(nt, worker);
}

// ============================================================================
// 4. Alignment Matching & Observations-to-Dense Kernels
// ============================================================================

AlignCandidatesOut align_find_candidates_cpp(
    const double* smz,
    const int32_t* ord_c,
    const double* cmz,
    const double* crt,
    const int32_t* c_charge,
    size_t n_clusters,
    const double* mz_f,
    const double* rt_f,
    const int32_t* ch_f,
    size_t n_f,
    double mz_tol_da,
    double mz_tol_ppm,
    double rt_tol,
    double mz_weight,
    double rt_weight,
    bool compare_charge
) {
    AlignCandidatesOut out;
    if (n_clusters == 0 || n_f == 0 || !std::isfinite(rt_tol) || rt_tol <= 0.0) return out;
    out.cand_j.reserve(n_f * 2);
    out.cand_k.reserve(n_f * 2);
    out.cand_dist.reserve(n_f * 2);
    out.cand_drt.reserve(n_f * 2);

    double inv_rt = 1.0 / rt_tol;
    for (size_t j = 0; j < n_f; ++j) {
        double mval = mz_f[j];
        double rval = rt_f[j];
        if (!std::isfinite(mval) || !std::isfinite(rval)) continue;
        int32_t j_ch = ch_f ? ch_f[j] : 0;
        double mtol = std::max(mz_tol_da, mval * mz_tol_ppm * 1e-6);
        if (!std::isfinite(mtol) || mtol <= 0.0) continue;
        double inv_m = 1.0 / mtol;
        size_t lo = static_cast<size_t>(std::lower_bound(smz, smz + n_clusters, mval - mtol) - smz);
        size_t hi = static_cast<size_t>(std::upper_bound(smz + lo, smz + n_clusters, mval + mtol) - smz);
        for (size_t pos = lo; pos < hi; ++pos) {
            int32_t k = ord_c[pos];
            if (compare_charge && j_ch != 0 && c_charge[k] != 0 && j_ch != c_charge[k]) continue;
            double drt = std::abs(rval - crt[k]);
            if (drt <= rt_tol) {
                double dmz = std::abs(mval - cmz[k]);
                double rm = dmz * inv_m;
                double rr = drt * inv_rt;
                double dist = mz_weight * rm * rm + rt_weight * rr * rr;
                if (!std::isfinite(dist)) continue;
                out.cand_j.push_back(static_cast<int32_t>(j));
                out.cand_k.push_back(k);
                out.cand_dist.push_back(dist);
                out.cand_drt.push_back(drt);
            }
        }
    }
    return out;
}

void align_greedy_1to1_cpp(
    const double* eff_dist,
    const int32_t* cand_j,
    const int32_t* cand_k,
    size_t n_cands,
    size_t n_f,
    size_t n_clusters,
    std::vector<int32_t>& out_j,
    std::vector<int32_t>& out_k
) {
    out_j.clear();
    out_k.clear();
    if (n_cands == 0) return;

    struct CandItem {
        double d;
        int32_t j;
        int32_t k;
    };
    std::vector<CandItem> items;
    items.reserve(n_cands);
    for (size_t i = 0; i < n_cands; ++i) {
        if (std::isfinite(eff_dist[i])) {
            items.push_back({eff_dist[i], cand_j[i], cand_k[i]});
        }
    }
    std::sort(items.begin(), items.end(), [](const CandItem& a, const CandItem& b) {
        if (a.d != b.d) return a.d < b.d;
        if (a.j != b.j) return a.j < b.j;
        return a.k < b.k;
    });

    std::vector<uint8_t> used_j(n_f, 0);
    std::vector<uint8_t> used_k(n_clusters, 0);
    out_j.reserve(std::min(n_f, n_clusters));
    out_k.reserve(std::min(n_f, n_clusters));
    for (const auto& it : items) {
        if (!used_j[static_cast<size_t>(it.j)] && !used_k[static_cast<size_t>(it.k)]) {
            used_j[static_cast<size_t>(it.j)] = 1;
            used_k[static_cast<size_t>(it.k)] = 1;
            out_j.push_back(it.j);
            out_k.push_back(it.k);
        }
    }
}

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
) {
    MergePairsOut out;
    if (n_clusters < 2 || !std::isfinite(rt_tol) || rt_tol <= 0.0) return out;
    double rt_lim = 0.75 * rt_tol;
    double inv_rt = 1.0 / rt_tol;
    struct MP {
        double d;
        int32_t k1;
        int32_t k2;
    };
    std::vector<MP> pairs;
    for (size_t pos_i = 0; pos_i < n_clusters; ++pos_i) {
        int32_t k1 = ord_c[pos_i];
        double m1 = cmz[k1];
        if (!std::isfinite(m1) || !std::isfinite(crt[k1])) continue;
        double mtol = std::max(mz_tol_da, m1 * mz_tol_ppm * 1e-6);
        if (!std::isfinite(mtol) || mtol <= 0.0) continue;
        double inv_m = 1.0 / mtol;
        double limit = smz[pos_i] + mtol;
        for (size_t pos_j = pos_i + 1; pos_j < n_clusters && smz[pos_j] <= limit; ++pos_j) {
            int32_t k2 = ord_c[pos_j];
            if (compare_charge && c_charge[k1] != 0 && c_charge[k2] != 0 && c_charge[k1] != c_charge[k2])
                continue;
            double drt = std::abs(crt[k1] - crt[k2]);
            if (drt <= rt_lim) {
                double dmz = std::abs(m1 - cmz[k2]);
                double rm = dmz * inv_m;
                double rr = drt * inv_rt;
                double d = mz_weight * rm * rm + rt_weight * rr * rr;
                if (std::isfinite(d)) pairs.push_back({d, k1, k2});
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const MP& a, const MP& b) {
        if (a.d != b.d) return a.d < b.d;
        if (a.k1 != b.k1) return a.k1 < b.k1;
        return a.k2 < b.k2;
    });
    out.dist.resize(pairs.size());
    out.k1.resize(pairs.size());
    out.k2.resize(pairs.size());
    for (size_t i = 0; i < pairs.size(); ++i) {
        out.dist[i] = pairs[i].d;
        out.k1[i] = pairs[i].k1;
        out.k2[i] = pairs[i].k2;
    }
    return out;
}

void observations_to_dense_cpp(
    const int64_t* afid,
    const int32_t* sidx,
    const double* vals,
    const int8_t* status_codes,
    size_t n_obs,
    const int64_t* feat_afids,
    size_t n_feat,
    size_t n_samples,
    double* out_mat,
    int8_t* out_status
) {
    if (n_obs == 0 || n_feat == 0 || n_samples == 0) return;
    bool contiguous_1based = true;
    for (size_t i = 0; i < n_feat; ++i) {
        if (feat_afids[i] != static_cast<int64_t>(i + 1)) {
            contiguous_1based = false;
            break;
        }
    }
    if (contiguous_1based) {
        for (size_t i = 0; i < n_obs; ++i) {
            int64_t r = afid[i] - 1;
            int32_t c = sidx[i];
            if (r >= 0 && static_cast<size_t>(r) < n_feat && c >= 0 && static_cast<size_t>(c) < n_samples) {
                size_t idx = static_cast<size_t>(r) * n_samples + static_cast<size_t>(c);
                double v = vals[i];
                if (std::isfinite(v) && v > 0.0) out_mat[idx] = v;
                out_status[idx] = status_codes[i];
            }
        }
        return;
    }
    std::unordered_map<int64_t, size_t> id_map;
    id_map.reserve(n_feat * 2);
    for (size_t i = 0; i < n_feat; ++i) id_map.emplace(feat_afids[i], i);
    for (size_t i = 0; i < n_obs; ++i) {
        auto it = id_map.find(afid[i]);
        int32_t c = sidx[i];
        if (it != id_map.end() && c >= 0 && static_cast<size_t>(c) < n_samples) {
            size_t idx = it->second * n_samples + static_cast<size_t>(c);
            double v = vals[i];
            if (std::isfinite(v) && v > 0.0) out_mat[idx] = v;
            out_status[idx] = status_codes[i];
        }
    }
}

// ============================================================================
// 5. MS/MS Clean, Similarity, Fast mmap MSP/MGF Parser & Parallel Search
// ============================================================================

void clean_ms2_cpp(
    const double* mz,
    const double* intensity,
    size_t n,
    double precursor_mz,
    double precursor_removal_da,
    double noise_relative,
    double merge_tol_da,
    int max_peaks,
    std::vector<double>& out_mz,
    std::vector<double>& out_int
) {
    out_mz.clear();
    out_int.clear();
    if (n == 0) return;

    bool cut_prec = std::isfinite(precursor_mz) && precursor_removal_da >= 0.0;
    double prec_lim = cut_prec ? (precursor_mz - precursor_removal_da) : std::numeric_limits<double>::infinity();

    struct Pk {
        double m;
        double y;
    };
    std::vector<Pk> pks;
    pks.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        double mv = mz[i], yv = intensity[i];
        if (std::isfinite(mv) && std::isfinite(yv) && mv > 0.0 && yv > 0.0 && (!cut_prec || mv < prec_lim)) {
            pks.push_back({mv, yv});
        }
    }
    if (pks.empty()) return;

    std::stable_sort(pks.begin(), pks.end(), [](const Pk& a, const Pk& b) { return a.m < b.m; });

    if (merge_tol_da > 0.0 && pks.size() > 1) {
        size_t m = pks.size();
        std::vector<size_t> by_int(m);
        std::iota(by_int.begin(), by_int.end(), 0);
        std::stable_sort(by_int.begin(), by_int.end(), [&](size_t a, size_t b) {
            return pks[a].y > pks[b].y;
        });
        std::vector<uint8_t> used(m, 0);
        std::vector<Pk> merged;
        merged.reserve(m);
        for (size_t idx : by_int) {
            if (used[idx]) continue;
            double center = pks[idx].m;
            double lo_m = center - merge_tol_da;
            double hi_m = center + merge_tol_da;
            size_t lo = idx;
            while (lo > 0 && pks[lo - 1].m >= lo_m) --lo;
            size_t hi = idx + 1;
            while (hi < m && pks[hi].m <= hi_m) ++hi;
            double sum_i = 0.0, sum_mi = 0.0;
            for (size_t j = lo; j < hi; ++j) {
                if (!used[j]) {
                    used[j] = 1;
                    sum_i += pks[j].y;
                    sum_mi += pks[j].m * pks[j].y;
                }
            }
            if (sum_i > 0.0) merged.push_back({sum_mi / sum_i, sum_i});
        }
        std::stable_sort(merged.begin(), merged.end(), [](const Pk& a, const Pk& b) { return a.m < b.m; });
        pks.swap(merged);
    }

    if (noise_relative > 0.0 && !pks.empty()) {
        double mx = 0.0;
        for (const auto& p : pks) if (p.y > mx) mx = p.y;
        double cut = mx * noise_relative;
        size_t w = 0;
        for (size_t i = 0; i < pks.size(); ++i) {
            if (pks[i].y >= cut) pks[w++] = pks[i];
        }
        pks.resize(w);
    }

    if (max_peaks > 0 && pks.size() > static_cast<size_t>(max_peaks)) {
        size_t m = pks.size();
        std::vector<size_t> by_int(m);
        std::iota(by_int.begin(), by_int.end(), 0);
        std::stable_sort(by_int.begin(), by_int.end(), [&](size_t a, size_t b) {
            return pks[a].y > pks[b].y;
        });
        by_int.resize(static_cast<size_t>(max_peaks));
        std::sort(by_int.begin(), by_int.end());
        std::vector<Pk> top(by_int.size());
        for (size_t i = 0; i < by_int.size(); ++i) top[i] = pks[by_int[i]];
        pks.swap(top);
    }

    double tot = 0.0;
    for (const auto& p : pks) tot += p.y;
    if (tot <= 0.0 || !std::isfinite(tot)) return;

    double inv = 1.0 / tot;
    out_mz.resize(pks.size());
    out_int.resize(pks.size());
    for (size_t i = 0; i < pks.size(); ++i) {
        out_mz[i] = pks[i].m;
        out_int[i] = pks[i].y * inv;
    }
}

void spectral_similarity_cpp(
    const double* mz_a, const double* int_a, size_t na,
    const double* mz_b, const double* int_b, size_t nb,
    double tol_da, double tol_ppm,
    bool has_shift, double precursor_shift,
    double& out_ent, double& out_cos, int32_t& out_n_matched
) {
    out_ent = 0.0;
    out_cos = 0.0;
    out_n_matched = 0;
    if (na == 0 || nb == 0) return;

    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < na; ++i) {
        if (std::isfinite(int_a[i]) && int_a[i] > 0.0) sa += int_a[i];
    }
    for (size_t i = 0; i < nb; ++i) {
        if (std::isfinite(int_b[i]) && int_b[i] > 0.0) sb += int_b[i];
    }
    if (!std::isfinite(sa) || sa <= 0.0 || !std::isfinite(sb) || sb <= 0.0) return;

    std::vector<double> pa(na), pb(nb), wa, wb, ca(na), cb(nb);
    double inv_a = 1.0 / sa, inv_b = 1.0 / sb;
    for (size_t i = 0; i < na; ++i) {
        double v = (std::isfinite(int_a[i]) && int_a[i] > 0.0) ? (int_a[i] * inv_a) : 0.0;
        pa[i] = v;
        ca[i] = (v > 0.0) ? std::sqrt(v) : 0.0;
    }
    for (size_t i = 0; i < nb; ++i) {
        double v = (std::isfinite(int_b[i]) && int_b[i] > 0.0) ? (int_b[i] * inv_b) : 0.0;
        pb[i] = v;
        cb[i] = (v > 0.0) ? std::sqrt(v) : 0.0;
    }
    entropy_weight_cpp(pa.data(), na, wa);
    entropy_weight_cpp(pb.data(), nb, wb);

    std::vector<MatchEdge> edges;
    std::vector<uint8_t> ua, ub;
    spectral_sim_preweighted(
        mz_a, wa.data(), ca.data(), na,
        mz_b, wb.data(), cb.data(), nb,
        tol_da, tol_ppm, has_shift, precursor_shift,
        edges, ua, ub, out_ent, out_cos, out_n_matched
    );
}

ParsedLibraryCSR load_msms_text_library_cpp(
    const std::string& path,
    bool is_mgf,
    double merge_tol_da,
    double precursor_removal_da,
    int n_threads
) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open MS/MS library: " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        throw std::runtime_error("Cannot stat MS/MS library: " + path);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    if (fsize == 0) {
        ::close(fd);
        ParsedLibraryCSR empty_csr;
        empty_csr.offsets.push_back(0);
        return empty_csr;
    }
    void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed on MS/MS library: " + path);
    struct MmapGuard {
        void* ptr;
        size_t len;
        ~MmapGuard() { if (ptr) ::munmap(ptr, len); }
    } mmap_guard{mapped, fsize};
    ::madvise(mapped, fsize, MADV_SEQUENTIAL);

    const char* data = static_cast<const char*>(mapped);
    size_t start_off = (fsize >= 3 && static_cast<unsigned char>(data[0]) == 0xEF &&
                        static_cast<unsigned char>(data[1]) == 0xBB &&
                        static_cast<unsigned char>(data[2]) == 0xBF)
                           ? 3
                           : 0;

    // Step 1: Fast zero-copy scan to split record byte ranges [r0, r1) matching Python _load_msp/_load_mgf
    std::vector<std::pair<size_t, size_t>> records;
    records.reserve(32768);
    if (!is_mgf) {
        size_t rec_start = std::string::npos;
        bool reading_peaks = false;
        bool has_peaks = false;
        bool has_meta = false;
        size_t pos = start_off;
        while (pos < fsize) {
            size_t nl = pos;
            while (nl < fsize && data[nl] != '\n') ++nl;
            size_t lend = (nl > pos && data[nl - 1] == '\r') ? (nl - 1) : nl;
            std::string_view line = trim_sv(std::string_view(data + pos, lend - pos));
            size_t next_pos = (nl < fsize) ? (nl + 1) : fsize;
            if (line.empty()) {
                if (rec_start != std::string::npos && (reading_peaks || has_peaks)) {
                    records.emplace_back(rec_start, pos);
                    rec_start = std::string::npos;
                    reading_peaks = false;
                    has_peaks = false;
                    has_meta = false;
                }
                pos = next_pos;
                continue;
            }
            if (reading_peaks) {
                // Fast path: 95%+ of lines in large MSP libraries are numeric peak lines
                unsigned char c0 = static_cast<unsigned char>(line[0]);
                if (std::isdigit(c0) || c0 == '.' || c0 == '"') {
                    has_peaks = true;
                    pos = next_pos;
                    continue;
                }
                size_t colon = line.find(':');
                if (colon != std::string_view::npos && !msp_line_has_peak_pair(line)) {
                    if (rec_start != std::string::npos) {
                        records.emplace_back(rec_start, pos);
                    }
                    rec_start = pos;
                    std::string kn = norm_key_sv(line.substr(0, colon));
                    reading_peaks = (kn == "numpeaks");
                    has_peaks = false;
                    has_meta = true;
                    pos = next_pos;
                    continue;
                }
                has_peaks = true;
                pos = next_pos;
                continue;
            }
            size_t colon = line.find(':');
            if (colon != std::string_view::npos) {
                std::string kn = norm_key_sv(line.substr(0, colon));
                if (kn == "name" && (has_meta || has_peaks) && rec_start != std::string::npos) {
                    records.emplace_back(rec_start, pos);
                    rec_start = pos;
                    has_peaks = false;
                    has_meta = true;
                    reading_peaks = false;
                } else {
                    if (rec_start == std::string::npos) rec_start = pos;
                    has_meta = true;
                    if (kn == "numpeaks") reading_peaks = true;
                }
            } else {
                if (rec_start == std::string::npos) rec_start = pos;
                if (msp_line_has_peak_pair(line)) has_peaks = true;
            }
            pos = next_pos;
        }
        if (rec_start != std::string::npos) records.emplace_back(rec_start, fsize);
    } else {
        size_t rec_start = std::string::npos;
        size_t pos = start_off;
        auto ieq = [](std::string_view a, const char* b) {
            size_t n = std::strlen(b);
            if (a.size() != n) return false;
            for (size_t k = 0; k < n; ++k) {
                if (std::toupper(static_cast<unsigned char>(a[k])) != b[k]) return false;
            }
            return true;
        };
        while (pos < fsize) {
            size_t nl = pos;
            while (nl < fsize && data[nl] != '\n') ++nl;
            size_t lend = (nl > pos && data[nl - 1] == '\r') ? (nl - 1) : nl;
            std::string_view line = trim_sv(std::string_view(data + pos, lend - pos));
            if (!line.empty() && line[0] != '#') {
                if (ieq(line, "BEGIN IONS")) {
                    rec_start = (nl < fsize) ? (nl + 1) : fsize;
                } else if (ieq(line, "END IONS") && rec_start != std::string::npos) {
                    records.emplace_back(rec_start, pos);
                    rec_start = std::string::npos;
                }
            }
            pos = (nl < fsize) ? (nl + 1) : fsize;
        }
    }

    size_t n_rec = records.size();
    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_rec / 256 + 1)));
    std::vector<std::vector<ParsedLibEntry>> chunks(static_cast<size_t>(nt));

    auto parse_chunk = [&](int wid) {
        size_t r0 = (n_rec * static_cast<size_t>(wid)) / static_cast<size_t>(nt);
        size_t r1 = (n_rec * static_cast<size_t>(wid + 1)) / static_cast<size_t>(nt);
        auto& out_vec = chunks[static_cast<size_t>(wid)];
        out_vec.reserve((r1 - r0));
        std::vector<double> raw_mz, raw_int;
        raw_mz.reserve(256);
        raw_int.reserve(256);
        std::vector<std::pair<std::string, std::string>> cm_kv;
        cm_kv.reserve(16);

        for (size_t ri = r0; ri < r1; ++ri) {
            size_t p = records[ri].first;
            size_t end = records[ri].second;
            raw_mz.clear();
            raw_int.clear();

            std::string name, adduct, formula, inchikey, smiles, lib_id, comments, pol_raw, pmz_raw;
            int name_p = 99, pmz_p = 99, pol_p = 99, add_p = 99, form_p = 99, ik_p = 99, sm_p = 99, id_p = 99, cm_p = 99;
            bool reading_peaks = false;

            auto assign_meta = [&](const std::string& kn, std::string_view val, int prio_offset) {
                val = trim_sv(val);
                if (is_null_sentinel_sv(val)) return;
                auto set_if = [&](std::string& dst, int& cur_p, int p_rank) {
                    int r = p_rank + prio_offset;
                    if (prio_offset == 0 ? (r <= cur_p) : (r < cur_p)) {
                        cur_p = r;
                        dst.assign(val.data(), val.size());
                    }
                };
                if (kn == "name") set_if(name, name_p, 0);
                else if (kn == "compoundname") set_if(name, name_p, 1);
                else if (kn == "title") set_if(name, name_p, 2);
                else if (kn == "synon") set_if(name, name_p, 3);
                else if (kn == "precursormz") set_if(pmz_raw, pmz_p, 0);
                else if (kn == "pepmass") set_if(pmz_raw, pmz_p, 1);
                else if (kn == "parentmass") set_if(pmz_raw, pmz_p, 2);
                else if (kn == "ionmode") set_if(pol_raw, pol_p, 0);
                else if (kn == "polarity") set_if(pol_raw, pol_p, 1);
                else if (kn == "ionpolarity") set_if(pol_raw, pol_p, 2);
                else if (kn == "charge") set_if(pol_raw, pol_p, 3);
                else if (kn == "precursortype") set_if(adduct, add_p, 0);
                else if (kn == "adduct") set_if(adduct, add_p, 1);
                else if (kn == "iontype") set_if(adduct, add_p, 2);
                else if (kn == "formula") set_if(formula, form_p, 0);
                else if (kn == "molecularformula") set_if(formula, form_p, 1);
                else if (kn == "inchikey") set_if(inchikey, ik_p, 0);
                else if (kn == "smiles") set_if(smiles, sm_p, 0);
                else if (kn == "isomericsmiles") set_if(smiles, sm_p, 1);
                else if (kn == "canonicalsmiles") set_if(smiles, sm_p, 2);
                else if (kn == "db#") set_if(lib_id, id_p, 0);
                else if (kn == "db") set_if(lib_id, id_p, 1);
                else if (kn == "spectrumid") set_if(lib_id, id_p, 2);
                else if (kn == "libraryid") set_if(lib_id, id_p, 3);
                else if (kn == "id") set_if(lib_id, id_p, 4);
                else if (kn == "nist#") set_if(lib_id, id_p, 5);
                else if (kn == "nistno") set_if(lib_id, id_p, 6);
                else if (kn == "accession") set_if(lib_id, id_p, 7);
                else if (prio_offset == 0 && kn == "comments") set_if(comments, cm_p, 0);
                else if (prio_offset == 0 && kn == "comment") set_if(comments, cm_p, 1);
            };

            while (p < end) {
                size_t nl = p;
                while (nl < end && data[nl] != '\n') ++nl;
                size_t lend = (nl > p && data[nl - 1] == '\r') ? (nl - 1) : nl;
                std::string_view line = trim_sv(std::string_view(data + p, lend - p));
                p = (nl < end) ? (nl + 1) : end;
                if (line.empty()) continue;

                if (!is_mgf) {
                    if (!reading_peaks) {
                        size_t colon = line.find(':');
                        if (colon != std::string_view::npos) {
                            std::string kn = norm_key_sv(line.substr(0, colon));
                            std::string_view val = trim_sv(line.substr(colon + 1));
                            if (kn == "numpeaks") {
                                reading_peaks = true;
                            } else {
                                assign_meta(kn, val, 0);
                            }
                            continue;
                        }
                    }
                    // Parse peak line bounded strictly to [cp, cend) (safe on non-NUL-terminated mmap)
                    const char* cp = line.data();
                    const char* cend = cp + line.size();
                    while (cp < cend) {
                        while (cp < cend && (std::isspace(static_cast<unsigned char>(*cp)) || *cp == ';')) ++cp;
                        if (cp >= cend) break;
                        if (*cp == '"') {
                            ++cp;
                            while (cp < cend && *cp != '"') ++cp;
                            if (cp < cend) ++cp;
                            continue;
                        }
                        double mv = 0.0, yv = 0.0;
                        if (!parse_bounded_double(cp, cend, mv)) {
                            while (cp < cend && *cp != ';') {
                                if (*cp == '"') {
                                    ++cp;
                                    while (cp < cend && *cp != '"') ++cp;
                                    if (cp < cend) ++cp;
                                } else {
                                    ++cp;
                                }
                            }
                            continue;
                        }
                        skip_spaces_and_quotes(cp, cend);
                        if (!parse_bounded_double(cp, cend, yv)) {
                            while (cp < cend && *cp != ';') {
                                if (*cp == '"') {
                                    ++cp;
                                    while (cp < cend && *cp != '"') ++cp;
                                    if (cp < cend) ++cp;
                                } else {
                                    ++cp;
                                }
                            }
                            continue;
                        }
                        raw_mz.push_back(mv);
                        raw_int.push_back(yv);
                        while (cp < cend && *cp != ';') {
                            if (*cp == '"') {
                                ++cp;
                                while (cp < cend && *cp != '"') ++cp;
                                if (cp < cend) ++cp;
                            } else {
                                ++cp;
                            }
                        }
                    }
                } else {
                    if (line[0] == '#') continue;
                    size_t eq = line.find('=');
                    if (eq != std::string_view::npos && !std::isdigit(static_cast<unsigned char>(line[0]))) {
                        std::string kn = norm_key_sv(line.substr(0, eq));
                        std::string_view val = trim_sv(line.substr(eq + 1));
                        assign_meta(kn, val, 0);
                    } else {
                        const char* cp = line.data();
                        const char* cend = cp + line.size();
                        double mv = 0.0, yv = 0.0;
                        if (parse_bounded_double(cp, cend, mv) && parse_bounded_double(cp, cend, yv)) {
                            raw_mz.push_back(mv);
                            raw_int.push_back(yv);
                        }
                    }
                }
            }

            if (!comments.empty()) {
                parse_comments_kv_cpp(comments, cm_kv);
                for (const auto& kv : cm_kv) {
                    assign_meta(kv.first, kv.second, 50);
                }
            }

            double pmz = parse_first_double(pmz_raw);
            if (!std::isfinite(pmz) || pmz <= 0.0 || raw_mz.empty()) continue;
            int8_t pol = normalize_pol_sv(pol_raw, adduct);

            ParsedLibEntry ent;
            clean_ms2_cpp(
                raw_mz.data(), raw_int.data(), raw_mz.size(),
                pmz, precursor_removal_da, 0.01, merge_tol_da, 200,
                ent.mz, ent.intensity
            );
            if (ent.mz.empty()) continue;
            entropy_weight_cpp(ent.intensity.data(), ent.intensity.size(), ent.ent_w);
            ent.cos_w.resize(ent.intensity.size());
            for (size_t k = 0; k < ent.intensity.size(); ++k) {
                ent.cos_w[k] = std::sqrt(std::max(0.0, ent.intensity[k]));
            }
            ent.library_id = std::move(lib_id);
            ent.name = std::move(name);
            ent.polarity = (pol > 0) ? "positive" : ((pol < 0) ? "negative" : "unknown");
            ent.precursor_mz = pmz;
            ent.adduct = std::move(adduct);
            ent.formula = std::move(formula);
            ent.inchikey = std::move(inchikey);
            ent.smiles = std::move(smiles);
            out_vec.push_back(std::move(ent));
        }
    };

    if (nt <= 1) {
        parse_chunk(0);
    } else {
        FixedThreadPool pool(nt);
        pool.run(nt, parse_chunk);
    }
    // Release mmap early before building final CSR (MmapGuard also guarantees unmap on exception)
    ::munmap(mmap_guard.ptr, mmap_guard.len);
    mmap_guard.ptr = nullptr;

    size_t total_e = 0, total_p = 0;
    size_t valid_seq = 0;
    for (auto& cv : chunks) {
        total_e += cv.size();
        for (auto& e : cv) {
            ++valid_seq;
            if (e.library_id.empty()) {
                e.library_id = "lib_" + std::to_string(valid_seq);
            }
            if (e.name.empty()) {
                e.name = e.library_id;
            }
            total_p += e.mz.size();
        }
    }

    // Stable-sort all entries in C++ by (polarity_code, precursor_mz, library_id) matching Python Timsort
    std::vector<ParsedLibEntry*> ptrs;
    ptrs.reserve(total_e);
    for (auto& cv : chunks) {
        for (auto& e : cv) ptrs.push_back(&e);
    }
    auto pol_rank = [](const std::string& p) -> int8_t {
        return (p == "positive") ? 1 : ((p == "negative") ? -1 : 0);
    };
    std::stable_sort(ptrs.begin(), ptrs.end(), [&](const ParsedLibEntry* a, const ParsedLibEntry* b) {
        int8_t pa = pol_rank(a->polarity), pb = pol_rank(b->polarity);
        if (pa != pb) return pa < pb;
        if (a->precursor_mz != b->precursor_mz) return a->precursor_mz < b->precursor_mz;
        return a->library_id < b->library_id;
    });

    ParsedLibraryCSR csr;
    csr.library_id.reserve(total_e);
    csr.name.reserve(total_e);
    csr.polarity.reserve(total_e);
    csr.precursor_mz.reserve(total_e);
    csr.adduct.reserve(total_e);
    csr.formula.reserve(total_e);
    csr.inchikey.reserve(total_e);
    csr.smiles.reserve(total_e);
    csr.offsets.reserve(total_e + 1);
    csr.mz.reserve(total_p);
    csr.intensity.reserve(total_p);
    csr.ent_w.reserve(total_p);
    csr.cos_w.reserve(total_p);
    csr.offsets.push_back(0);

    for (ParsedLibEntry* ep : ptrs) {
        auto& e = *ep;
        csr.library_id.push_back(std::move(e.library_id));
        csr.name.push_back(std::move(e.name));
        csr.polarity.push_back(pol_rank(e.polarity));
        csr.precursor_mz.push_back(e.precursor_mz);
        csr.adduct.push_back(std::move(e.adduct));
        csr.formula.push_back(std::move(e.formula));
        csr.inchikey.push_back(std::move(e.inchikey));
        csr.smiles.push_back(std::move(e.smiles));
        csr.mz.insert(csr.mz.end(), e.mz.begin(), e.mz.end());
        csr.intensity.insert(csr.intensity.end(), e.intensity.begin(), e.intensity.end());
        csr.ent_w.insert(csr.ent_w.end(), e.ent_w.begin(), e.ent_w.end());
        csr.cos_w.insert(csr.cos_w.end(), e.cos_w.begin(), e.cos_w.end());
        csr.offsets.push_back(static_cast<int64_t>(csr.mz.size()));
    }
    return csr;
}

IdentitySearchOut search_identity_batch_cpp(
    const double* lib_pmz,
    const int64_t* lib_offsets,
    const double* lib_mz,
    const double* lib_ent_w,
    const double* lib_cos_w,
    size_t n_lib,
    const double* q_pmz,
    const int64_t* q_offsets,
    const double* q_mz,
    const double* q_int,
    size_t n_queries,
    double ms1_tol_da,
    double ms1_tol_ppm,
    double ms2_tol_da,
    double ms2_tol_ppm,
    double entropy_cutoff,
    double cosine_cutoff,
    bool match_all,
    int32_t min_matched_peaks,
    int n_threads
) {
    IdentitySearchOut out;
    out.best_lib_idx.assign(n_queries, -1);
    out.best_ent.assign(n_queries, 0.0);
    out.best_cos.assign(n_queries, 0.0);
    out.best_n_matched.assign(n_queries, 0);
    out.best_dmz.assign(n_queries, 0.0);
    if (n_queries == 0 || n_lib == 0) return out;

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_queries / 32 + 1)));
    FixedThreadPool pool(nt);
    std::atomic<size_t> nxt{0};

    auto worker = [&](int) {
        std::vector<double> q_pa, q_wa, q_ca;
        std::vector<MatchEdge> edges;
        std::vector<uint8_t> ua, ub;
        while (true) {
            size_t q0 = nxt.fetch_add(32, std::memory_order_relaxed);
            if (q0 >= n_queries) break;
            size_t q1 = std::min(n_queries, q0 + 32);
            for (size_t qi = q0; qi < q1; ++qi) {
                int64_t qo0 = q_offsets[qi], qo1 = q_offsets[qi + 1];
                size_t qn = static_cast<size_t>(qo1 - qo0);
                if (static_cast<int32_t>(qn) < min_matched_peaks) continue;
                double pmz = q_pmz[qi];
                double ms1_tol = std::max(ms1_tol_da, pmz * ms1_tol_ppm * 1e-6);
                size_t lo = static_cast<size_t>(std::lower_bound(lib_pmz, lib_pmz + n_lib, pmz - ms1_tol) - lib_pmz);
                size_t hi = static_cast<size_t>(std::upper_bound(lib_pmz + lo, lib_pmz + n_lib, pmz + ms1_tol) - lib_pmz);
                if (hi <= lo) continue;

                // Precompute query weights ONCE across all library candidates!
                const double* qm = q_mz + qo0;
                const double* qy = q_int + qo0;
                double sq = 0.0;
                for (size_t k = 0; k < qn; ++k) {
                    if (std::isfinite(qy[k]) && qy[k] > 0.0) sq += qy[k];
                }
                if (!std::isfinite(sq) || sq <= 0.0) continue;
                q_pa.resize(qn);
                q_ca.resize(qn);
                double inv_sq = 1.0 / sq;
                for (size_t k = 0; k < qn; ++k) {
                    double v = (std::isfinite(qy[k]) && qy[k] > 0.0) ? (qy[k] * inv_sq) : 0.0;
                    q_pa[k] = v;
                    q_ca[k] = (v > 0.0) ? std::sqrt(v) : 0.0;
                }
                entropy_weight_cpp(q_pa.data(), qn, q_wa);

                int32_t best_li = -1;
                double best_r0 = -1.0, best_r1 = -1.0, best_r3 = -1e18;
                int32_t best_r2 = -1;
                double b_ent = 0.0, b_cos = 0.0, b_dmz = 0.0;

                for (size_t li = lo; li < hi; ++li) {
                    int64_t lo0 = lib_offsets[li], lo1 = lib_offsets[li + 1];
                    size_t ln = static_cast<size_t>(lo1 - lo0);
                    if (static_cast<int32_t>(ln) < min_matched_peaks) continue;

                    double ent_s = 0.0, cos_s = 0.0;
                    int32_t n_pk = 0;
                    spectral_sim_preweighted(
                        qm, q_wa.data(), q_ca.data(), qn,
                        lib_mz + lo0, lib_ent_w + lo0, lib_cos_w + lo0, ln,
                        ms2_tol_da, ms2_tol_ppm, false, 0.0,
                        edges, ua, ub, ent_s, cos_s, n_pk
                    );
                    if (n_pk < min_matched_peaks) continue;
                    bool e_ok = ent_s >= entropy_cutoff;
                    bool c_ok = cos_s >= cosine_cutoff;
                    if (match_all ? !(e_ok && c_ok) : !(e_ok || c_ok)) continue;

                    double dmz = pmz - lib_pmz[li];
                    double r0 = 0.5 * (ent_s + cos_s);
                    double r1 = std::min(ent_s, cos_s);
                    int32_t r2 = n_pk;
                    double r3 = -std::abs(dmz);
                    bool better = (best_li < 0) ||
                                  (r0 != best_r0 ? r0 > best_r0 :
                                   (r1 != best_r1 ? r1 > best_r1 :
                                    (r2 != best_r2 ? r2 > best_r2 : r3 > best_r3)));
                    if (better) {
                        best_li = static_cast<int32_t>(li);
                        best_r0 = r0; best_r1 = r1; best_r2 = r2; best_r3 = r3;
                        b_ent = ent_s; b_cos = cos_s; b_dmz = dmz;
                    }
                }
                if (best_li >= 0) {
                    out.best_lib_idx[qi] = best_li;
                    out.best_ent[qi] = b_ent;
                    out.best_cos[qi] = b_cos;
                    out.best_n_matched[qi] = best_r2;
                    out.best_dmz[qi] = b_dmz;
                }
            }
        }
    };

    if (nt <= 1) worker(0);
    else pool.run(nt, worker);
    return out;
}

// ============================================================================
// 6. Vectorized Non-Parametric Rank Statistics (Mann-Whitney U & Kruskal-Wallis)
// ============================================================================

void mann_whitney_u_batch_cpp(
    const double* mat_a,
    const double* mat_b,
    const uint8_t* mask,
    size_t n_feat,
    size_t na,
    size_t nb,
    int n_threads,
    double* out_u,
    double* out_z,
    uint8_t* out_exact_ok
) {
    for (size_t i = 0; i < n_feat; ++i) {
        out_u[i] = std::numeric_limits<double>::quiet_NaN();
        out_z[i] = std::numeric_limits<double>::quiet_NaN();
        out_exact_ok[i] = 0;
    }
    if (n_feat == 0 || na == 0 || nb == 0) return;
    size_t n_tot = na + nb;
    double n1 = static_cast<double>(na);
    double n2 = static_cast<double>(nb);
    double N = static_cast<double>(n_tot);
    double mu_u = 0.5 * n1 * n2;
    double n1n2_div12 = (n1 * n2) / 12.0;

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_feat / 256 + 1)));
    FixedThreadPool pool(nt);
    std::atomic<size_t> nxt{0};

    struct ValGrp {
        double v;
        uint8_t is_b;
    };

    auto worker = [&](int) {
        std::vector<ValGrp> buf(n_tot);
        while (true) {
            size_t f0 = nxt.fetch_add(128, std::memory_order_relaxed);
            if (f0 >= n_feat) break;
            size_t f1 = std::min(n_feat, f0 + 128);
            for (size_t i = f0; i < f1; ++i) {
                if (!mask[i]) continue;
                const double* ra = mat_a + i * na;
                const double* rb = mat_b + i * nb;
                bool all_fin = true;
                for (size_t k = 0; k < na; ++k) {
                    if (!std::isfinite(ra[k])) { all_fin = false; break; }
                    buf[k] = {ra[k], 0};
                }
                if (all_fin) {
                    for (size_t k = 0; k < nb; ++k) {
                        if (!std::isfinite(rb[k])) { all_fin = false; break; }
                        buf[na + k] = {rb[k], 1};
                    }
                }
                if (!all_fin) {
                    out_u[i] = std::numeric_limits<double>::quiet_NaN();
                    out_z[i] = std::numeric_limits<double>::quiet_NaN();
                    out_exact_ok[i] = 0;
                    continue;
                }
                std::sort(buf.begin(), buf.end(), [](const ValGrp& x, const ValGrp& y) {
                    return x.v < y.v;
                });
                if (buf.front().v == buf.back().v) {
                    out_u[i] = mu_u;
                    out_z[i] = 0.0;
                    out_exact_ok[i] = 0;
                    continue;
                }
                double r_b = 0.0;
                double tie_sum = 0.0;
                bool has_ties = false;
                size_t p = 0;
                while (p < n_tot) {
                    size_t q = p + 1;
                    while (q < n_tot && buf[q].v == buf[p].v) ++q;
                    size_t t = q - p;
                    if (t > 1) {
                        has_ties = true;
                        double td = static_cast<double>(t);
                        tie_sum += td * (td * td - 1.0);
                    }
                    double avg_rank = 0.5 * static_cast<double>(p + 1 + q);
                    size_t cnt_b = 0;
                    for (size_t j = p; j < q; ++j) cnt_b += buf[j].is_b;
                    r_b += static_cast<double>(cnt_b) * avg_rank;
                    p = q;
                }
                double u_b = r_b - 0.5 * n2 * (n2 + 1.0);
                double u_max = std::max(u_b, n1 * n2 - u_b);
                out_u[i] = u_b;
                // Match SciPy mannwhitneyu(method="auto"): tie-free flag independent of total N
                out_exact_ok[i] = (!has_ties) ? 1 : 0;
                double var_u = n1n2_div12 * ((N + 1.0) - tie_sum / (N * (N - 1.0)));
                if (var_u > 0.0) {
                    double diff = std::abs(u_max - mu_u) - 0.5;
                    if (diff < 0.0) diff = 0.0;
                    out_z[i] = diff / std::sqrt(var_u);
                } else {
                    out_z[i] = 0.0;
                }
            }
        }
    };
    if (nt <= 1) worker(0);
    else pool.run(nt, worker);
}

void kruskal_wallis_batch_cpp(
    const double* mat,
    const int32_t* group_ids,
    const uint8_t* mask,
    size_t n_feat,
    size_t n_tot,
    int32_t n_groups,
    int n_threads,
    double* out_h
) {
    for (size_t i = 0; i < n_feat; ++i) out_h[i] = std::numeric_limits<double>::quiet_NaN();
    if (n_feat == 0 || n_tot < 2 || n_groups < 2) return;

    std::vector<double> g_cnt(static_cast<size_t>(n_groups), 0.0);
    for (size_t j = 0; j < n_tot; ++j) g_cnt[static_cast<size_t>(group_ids[j])] += 1.0;

    double N = static_cast<double>(n_tot);
    double c1 = 12.0 / (N * (N + 1.0));
    double c2 = 3.0 * (N + 1.0);
    double denom_tie = N * (N * N - 1.0);

    int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_feat / 256 + 1)));
    FixedThreadPool pool(nt);
    std::atomic<size_t> nxt{0};

    struct ValG {
        double v;
        int32_t g;
    };

    auto worker = [&](int) {
        std::vector<ValG> buf(n_tot);
        std::vector<double> rsum(static_cast<size_t>(n_groups));
        while (true) {
            size_t f0 = nxt.fetch_add(128, std::memory_order_relaxed);
            if (f0 >= n_feat) break;
            size_t f1 = std::min(n_feat, f0 + 128);
            for (size_t i = f0; i < f1; ++i) {
                if (!mask[i]) continue;
                const double* row = mat + i * n_tot;
                bool all_fin = true;
                for (size_t j = 0; j < n_tot; ++j) {
                    if (!std::isfinite(row[j])) { all_fin = false; break; }
                    buf[j] = {row[j], group_ids[j]};
                }
                if (!all_fin) continue;
                std::sort(buf.begin(), buf.end(), [](const ValG& x, const ValG& y) {
                    return x.v < y.v;
                });
                if (buf.front().v == buf.back().v) {
                    out_h[i] = 0.0;
                    continue;
                }
                std::fill(rsum.begin(), rsum.end(), 0.0);
                double tie_sum = 0.0;
                size_t p = 0;
                while (p < n_tot) {
                    size_t q = p + 1;
                    while (q < n_tot && buf[q].v == buf[p].v) ++q;
                    size_t t = q - p;
                    if (t > 1) {
                        double td = static_cast<double>(t);
                        tie_sum += td * (td * td - 1.0);
                    }
                    double avg_rank = 0.5 * static_cast<double>(p + 1 + q);
                    for (size_t j = p; j < q; ++j) rsum[static_cast<size_t>(buf[j].g)] += avg_rank;
                    p = q;
                }
                double tie_corr = 1.0 - tie_sum / denom_tie;
                if (tie_corr <= 0.0) {
                    out_h[i] = 0.0;
                    continue;
                }
                double ss = 0.0;
                for (int32_t g = 0; g < n_groups; ++g) {
                    double ng = g_cnt[static_cast<size_t>(g)];
                    if (ng > 0.0) ss += (rsum[static_cast<size_t>(g)] * rsum[static_cast<size_t>(g)]) / ng;
                }
                double h = (c1 * ss - c2) / tie_corr;
                out_h[i] = (h > 0.0) ? h : 0.0;
            }
        }
    };
    if (nt <= 1) worker(0);
    else pool.run(nt, worker);
}

}  // namespace mcx
