#include "xml_reader.hpp"

#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <limits>
#include <regex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace mcx {

// ============================================================================
// Optional runtime libdeflate loader (zero hard dependency; seamless zlib fallback)
// ============================================================================

struct LibdeflateAPI {
    using alloc_fn = void* (*)();
    using free_fn = void (*)(void*);
    using zlib_decomp_fn = int (*)(void*, const void*, size_t, void*, size_t, size_t*);
    alloc_fn alloc_decompressor = nullptr;
    free_fn free_decompressor = nullptr;
    zlib_decomp_fn zlib_decompress = nullptr;
    bool available = false;

    static const LibdeflateAPI& get() {
        static const LibdeflateAPI inst = []() {
            LibdeflateAPI api;
#if defined(__linux__) || defined(__APPLE__)
            const char* candidates[] = {
#if defined(__APPLE__)
                "libdeflate.0.dylib",
                "libdeflate.dylib",
#else
                "libdeflate.so.0",
                "libdeflate.so",
#endif
            };
            for (const char* name : candidates) {
                void* handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
                if (!handle) continue;
                auto f_alloc = reinterpret_cast<alloc_fn>(dlsym(handle, "libdeflate_alloc_decompressor"));
                auto f_free = reinterpret_cast<free_fn>(dlsym(handle, "libdeflate_free_decompressor"));
                auto f_decomp = reinterpret_cast<zlib_decomp_fn>(dlsym(handle, "libdeflate_zlib_decompress"));
                if (f_alloc && f_free && f_decomp) {
                    api.alloc_decompressor = f_alloc;
                    api.free_decompressor = f_free;
                    api.zlib_decompress = f_decomp;
                    api.available = true;
                    break;
                }
                dlclose(handle);
            }
#endif
            return api;
        }();
        return inst;
    }
};

// ============================================================================
// Shared profile centroiding & bounded centroid merging
// ============================================================================

void profile_baseline_bins_cpp(
    const double* mz, const double* intensity, size_t n, double width,
    std::vector<double>& out, std::vector<double>* bin_scratch
) {
    out.assign(n, 0.0);
    std::vector<double> local_scratch;
    std::vector<double>& scratch = bin_scratch ? *bin_scratch : local_scratch;
    size_t start = 0;
    while (start < n) {
        double key = std::floor(mz[start] / width);
        size_t end = start + 1;
        while (end < n && std::floor(mz[end] / width) == key) ++end;
        size_t len = end - start;
        if (len >= 20) {
            size_t zeros = 0;
            for (size_t i = start; i < end; ++i) {
                if (intensity[i] <= 0.0) ++zeros;
            }
            if (static_cast<double>(zeros) / static_cast<double>(len) < 0.20) {
                scratch.assign(intensity + start, intensity + end);
                size_t k = static_cast<size_t>(0.25 * static_cast<double>(len - 1));
                std::nth_element(scratch.begin(), scratch.begin() + k, scratch.end());
                double q25 = scratch[k];
                if (q25 > 0.0) {
                    for (size_t i = start; i < end; ++i) out[i] = q25;
                }
            }
        }
        start = end;
    }
}

void centroid_profile_cpp(
    const double* mz, const double* intensity, const double* baseline, const double* threshold,
    size_t n, int min_points, double gap_factor,
    std::vector<double>& out_mz, std::vector<double>& out_int, std::vector<double>& out_thr,
    ProfileScratch* sc
) {
    out_mz.clear();
    out_int.clear();
    out_thr.clear();
    if (n < 3) return;
    ProfileScratch local_sc;
    ProfileScratch& buf = sc ? *sc : local_sc;
    auto& peaks = buf.peaks;
    auto& starts = buf.starts;
    auto& ends = buf.ends;
    auto& valleys = buf.valleys;
    peaks.clear();
    starts.clear();
    ends.clear();
    size_t est = n / 4 + 1;
    if (peaks.capacity() < est) peaks.reserve(est);
    if (starts.capacity() < est) starts.reserve(est);
    if (ends.capacity() < est) ends.reserve(est);
    size_t i = 1;
    while (i + 1 < n) {
        if (intensity[i] <= intensity[i - 1]) {
            ++i;
            continue;
        }
        size_t right = i;
        while (right + 1 < n && intensity[right + 1] == intensity[i]) ++right;
        if (right + 1 < n && intensity[right] > intensity[right + 1]) {
            peaks.push_back((i + right) / 2);
            starts.push_back(i);
            ends.push_back(right);
        }
        i = right + 1;
    }
    size_t count = peaks.size();
    if (count == 0) return;
    valleys.resize(count + 1);
    valleys[0] = 0;
    valleys[count] = n - 1;
    for (size_t k = 1; k < count; ++k) {
        size_t a = ends[k - 1], b = starts[k];
        size_t valley = a;
        for (size_t j = a + 1; j <= b; ++j) {
            if (intensity[j] < intensity[valley]) valley = j;
        }
        valleys[k] = valley;
    }
    if (out_mz.capacity() < count) out_mz.reserve(count);
    if (out_int.capacity() < count) out_int.reserve(count);
    if (out_thr.capacity() < count) out_thr.reserve(count);
    for (size_t k = 0; k < count; ++k) {
        size_t apex = peaks[k];
        double apex_limit = threshold[apex];
        if (intensity[apex] <= apex_limit) continue;
        double spacing = std::min(mz[starts[k]] - mz[starts[k] - 1], mz[ends[k] + 1] - mz[ends[k]]);
        double max_gap = gap_factor * spacing;
        size_t left = apex, right = apex;
        while (left > valleys[k]) {
            if (intensity[left - 1] <= threshold[left - 1] || mz[left] - mz[left - 1] > max_gap)
                break;
            --left;
        }
        while (right < valleys[k + 1]) {
            if (intensity[right + 1] <= threshold[right + 1] || mz[right + 1] - mz[right] > max_gap)
                break;
            ++right;
        }
        if (static_cast<int>(right - left + 1) < min_points) continue;
        double origin = mz[apex];
        double area = 0.0, moment = 0.0;
        for (size_t j = left; j < right; ++j) {
            double x0 = mz[j] - origin, x1 = mz[j + 1] - origin;
            double y0 = std::max(0.0, intensity[j] - baseline[j]);
            double y1 = std::max(0.0, intensity[j + 1] - baseline[j + 1]);
            double dx = x1 - x0;
            area += dx * (y0 + y1) * 0.5;
            moment += dx * (x0 * (2.0 * y0 + y1) + x1 * (y0 + 2.0 * y1)) / 6.0;
        }
        if (area <= 0.0) continue;
        out_mz.push_back(origin + moment / area);
        out_int.push_back(intensity[apex]);
        out_thr.push_back(apex_limit);
    }
}

void merge_centroids_cpp(
    const double* mz, const double* intensity, const double* threshold, size_t n, double tol,
    std::vector<double>& out_mz, std::vector<double>& out_int, std::vector<double>& out_thr
) {
    out_mz.clear();
    out_int.clear();
    if (threshold) out_thr.clear();
    if (n == 0) return;
    if (tol <= 0.0 || n == 1) {
        out_mz.assign(mz, mz + n);
        out_int.assign(intensity, intensity + n);
        if (threshold) out_thr.assign(threshold, threshold + n);
        return;
    }
    bool need_merge = false;
    bool need_sort = false;
    for (size_t i = 1; i < n; ++i) {
        if (mz[i] < mz[i - 1]) need_sort = true;
        if (mz[i] - mz[i - 1] < tol) need_merge = true;
    }
    if (!need_merge && !need_sort) {
        out_mz.assign(mz, mz + n);
        out_int.assign(intensity, intensity + n);
        if (threshold) out_thr.assign(threshold, threshold + n);
        return;
    }
    std::vector<double> smz, sy, sthr;
    if (need_sort) {
        std::vector<size_t> ord(n);
        for (size_t i = 0; i < n; ++i) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return mz[a] < mz[b]; });
        smz.resize(n); sy.resize(n);
        if (threshold) sthr.resize(n);
        for (size_t i = 0; i < n; ++i) {
            smz[i] = mz[ord[i]]; sy[i] = intensity[ord[i]];
            if (threshold) sthr[i] = threshold[ord[i]];
        }
        mz = smz.data(); intensity = sy.data();
        if (threshold) threshold = sthr.data();
        need_merge = false;
        for (size_t i = 1; i < n; ++i) {
            if (mz[i] - mz[i - 1] < tol) { need_merge = true; break; }
        }
        if (!need_merge) {
            out_mz.swap(smz); out_int.swap(sy);
            if (threshold) out_thr.swap(sthr);
            return;
        }
    }
    if (out_mz.capacity() < n) out_mz.reserve(n);
    if (out_int.capacity() < n) out_int.reserve(n);
    if (threshold && out_thr.capacity() < n) out_thr.reserve(n);
    size_t i = 0;
    while (i < n) {
        double anchor = mz[i];
        double total_y = intensity[i];
        double weighted_mz = mz[i] * intensity[i];
        double max_t = threshold ? threshold[i] : 0.0;
        size_t j = i + 1;
        while (j < n && mz[j] - anchor < tol) {
            double yj = intensity[j];
            total_y += yj;
            weighted_mz += mz[j] * yj;
            if (threshold && threshold[j] > max_t) max_t = threshold[j];
            ++j;
        }
        out_mz.push_back(total_y > 0.0 ? (weighted_mz / total_y) : anchor);
        out_int.push_back(total_y);
        if (threshold) out_thr.push_back(max_t);
        i = j;
    }
}

// ============================================================================
// SpillableScanStore & MS1Store (bounded RAM + zero-mmap pread() streaming)
// ============================================================================

static int make_unlinked_temp(const std::string& temp_dir, const std::string& prefix) {
    std::string base = temp_dir;
    if (base.empty()) {
        const char* env_tmp = std::getenv("TMPDIR");
        base = (env_tmp && env_tmp[0] != '\0') ? std::string(env_tmp) : std::string("/tmp");
    }
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    std::string tmpl = base + "/." + prefix + "XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd < 0) {
        int err = errno;
        throw std::runtime_error(
            "Failed to create temporary backing file in " + base + ": " + std::strerror(err)
        );
    }
    unlink(buf.data());
    return fd;
}

static constexpr size_t IO_CHUNK_LIMIT = 1ULL << 30;  // 1 GiB (< INT_MAX for macOS read/write/pread)

static void write_all(int fd, const void* data, size_t bytes) {
    const char* p = static_cast<const char*>(data);
    size_t left = bytes;
    while (left > 0) {
        size_t chunk = std::min(left, IO_CHUNK_LIMIT);
        ssize_t w = 0;
        do {
            w = write(fd, p, chunk);
        } while (w < 0 && errno == EINTR);
        if (w <= 0) {
            int err = (w < 0) ? errno : EIO;
            throw std::runtime_error(
                std::string("Failed writing temporary backing file: ") + std::strerror(err)
            );
        }
        p += w;
        left -= static_cast<size_t>(w);
    }
}

static void pread_all(int fd, void* data, size_t bytes, off_t offset) {
    if (fd < 0) throw std::runtime_error("Temporary backing file has been released");
    char* p = static_cast<char*>(data);
    size_t left = bytes;
    off_t cur_off = offset;
    while (left > 0) {
        size_t chunk = std::min(left, IO_CHUNK_LIMIT);
        ssize_t r = 0;
        do {
            r = pread(fd, p, chunk, cur_off);
        } while (r < 0 && errno == EINTR);
        if (r <= 0) {
            int err = (r < 0) ? errno : EIO;
            throw std::runtime_error(
                std::string("Failed reading temporary backing file: ") + std::strerror(err)
            );
        }
        p += r;
        cur_off += r;
        left -= static_cast<size_t>(r);
    }
}

static constexpr size_t SPILL_WBUF_BYTES = 1ULL << 20;  // 1 MiB sequential write buffer

SpillableScanStore::~SpillableScanStore() {
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
}

SpillableScanStore::SpillableScanStore(SpillableScanStore&& other) noexcept
    : n_cols(other.n_cols),
      spill_threshold(other.spill_threshold),
      temp_dir(std::move(other.temp_dir)),
      temp_prefix(std::move(other.temp_prefix)),
      col0(std::move(other.col0)),
      col1(std::move(other.col1)),
      col2(std::move(other.col2)),
      fd(other.fd),
      wbuf(std::move(other.wbuf)),
      spilled(other.spilled),
      total_points(other.total_points),
      offsets(std::move(other.offsets)) {
    other.fd = -1;
    other.spilled = false;
    other.total_points = 0;
}

SpillableScanStore& SpillableScanStore::operator=(SpillableScanStore&& other) noexcept {
    if (this != &other) {
        if (fd >= 0) close(fd);
        n_cols = other.n_cols;
        spill_threshold = other.spill_threshold;
        temp_dir = std::move(other.temp_dir);
        temp_prefix = std::move(other.temp_prefix);
        col0 = std::move(other.col0);
        col1 = std::move(other.col1);
        col2 = std::move(other.col2);
        fd = other.fd;
        wbuf = std::move(other.wbuf);
        spilled = other.spilled;
        total_points = other.total_points;
        offsets = std::move(other.offsets);
        other.fd = -1;
        other.spilled = false;
        other.total_points = 0;
    }
    return *this;
}

void SpillableScanStore::configure(size_t cols, size_t threshold, const std::string& tdir, const char* prefix) {
    n_cols = cols;
    spill_threshold = threshold;
    temp_dir = tdir;
    if (prefix) temp_prefix = prefix;
}

void SpillableScanStore::write_buffered(const void* data, size_t bytes) {
    if (bytes == 0) return;
    if (bytes >= SPILL_WBUF_BYTES) {
        flush_wbuf();
        write_all(fd, data, bytes);
        return;
    }
    if (wbuf.size() + bytes > SPILL_WBUF_BYTES) {
        flush_wbuf();
    }
    const char* p = static_cast<const char*>(data);
    wbuf.insert(wbuf.end(), p, p + bytes);
}

void SpillableScanStore::flush_wbuf() {
    if (!wbuf.empty()) {
        write_all(fd, wbuf.data(), wbuf.size());
        wbuf.clear();
    }
}

void SpillableScanStore::append(const double* c0, const double* c1, const double* c2, size_t n) {
    if (offsets.empty()) offsets.push_back(0);
    size_t new_total = total_points + n;
    if (!spilled && spill_threshold > 0 && new_total * n_cols * sizeof(double) > spill_threshold) {
        int new_fd = make_unlinked_temp(temp_dir, temp_prefix);
        fd = new_fd;
        try {
            wbuf.reserve(SPILL_WBUF_BYTES);
            size_t n_prev = offsets.size() - 1;
            for (size_t r = 0; r < n_prev; ++r) {
                int64_t o0 = offsets[r];
                int64_t o1 = offsets[r + 1];
                size_t rn = static_cast<size_t>(o1 - o0);
                if (rn > 0) {
                    write_buffered(col0.data() + o0, rn * sizeof(double));
                    write_buffered(col1.data() + o0, rn * sizeof(double));
                    if (n_cols == 3) write_buffered(col2.data() + o0, rn * sizeof(double));
                }
            }
        } catch (...) {
            wbuf.clear();
            close(fd);
            fd = -1;
            throw;
        }
        std::vector<double>().swap(col0);
        std::vector<double>().swap(col1);
        std::vector<double>().swap(col2);
        spilled = true;
    }
    if (spilled) {
        if (n > 0) {
            write_buffered(c0, n * sizeof(double));
            write_buffered(c1, n * sizeof(double));
            if (n_cols == 3) write_buffered(c2, n * sizeof(double));
        }
    } else if (n > 0) {
        col0.insert(col0.end(), c0, c0 + n);
        col1.insert(col1.end(), c1, c1 + n);
        if (n_cols == 3) col2.insert(col2.end(), c2, c2 + n);
    }
    total_points = new_total;
    offsets.push_back(static_cast<int64_t>(total_points));
}

void SpillableScanStore::finalize() {
    if (offsets.empty()) offsets.push_back(0);
    if (spilled) {
        flush_wbuf();
        std::vector<char>().swap(wbuf);
    }
}

void SpillableScanStore::release_data() {
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
    std::vector<char>().swap(wbuf);
    std::vector<double>().swap(col0);
    std::vector<double>().swap(col1);
    std::vector<double>().swap(col2);
}

void SpillableScanStore::clear() {
    release_data();
    std::vector<int64_t>().swap(offsets);
    total_points = 0;
    spilled = false;
}

void SpillableScanStore::read_record(
    size_t r,
    const double*& p0, const double*& p1, const double*& p2, size_t& n,
    std::vector<double>& scratch
) const {
    int64_t o0 = offsets[r];
    int64_t o1 = offsets[r + 1];
    n = static_cast<size_t>(o1 - o0);
    if (n == 0) {
        p0 = p1 = p2 = nullptr;
        return;
    }
    if (!spilled) {
        p0 = col0.data() + o0;
        p1 = col1.data() + o0;
        p2 = (n_cols == 3) ? (col2.data() + o0) : nullptr;
        return;
    }
    scratch.resize(n * n_cols);
    off_t byte_off = static_cast<off_t>(o0) * static_cast<off_t>(n_cols * sizeof(double));
    pread_all(fd, scratch.data(), n * n_cols * sizeof(double), byte_off);
    p0 = scratch.data();
    p1 = p0 + n;
    p2 = (n_cols == 3) ? (p1 + n) : nullptr;
}

void SpillableScanStore::read_batch(size_t r_begin, size_t r_end, std::vector<double>& batch_buf) const {
    if (!spilled || r_begin >= r_end) return;
    int64_t o_base = offsets[r_begin];
    int64_t o_end = offsets[r_end];
    size_t total_n = static_cast<size_t>(o_end - o_base);
    batch_buf.resize(total_n * n_cols);
    if (total_n > 0) {
        off_t byte_off = static_cast<off_t>(o_base) * static_cast<off_t>(n_cols * sizeof(double));
        pread_all(fd, batch_buf.data(), total_n * n_cols * sizeof(double), byte_off);
    }
}

void MS1Store::append_scan(
    const double* mz, const double* intensity, size_t n,
    double rt, int8_t polarity, bool is_centroided, int64_t spec_idx,
    double alo, double ahi, bool inv_acq,
    int32_t im_sc, bool im_arr, bool im_prof_inf, bool inf_rep,
    std::string native_id, std::vector<std::string> collapsed_ids,
    size_t spill_threshold, const std::string& temp_dir,
    bool raw_dropped, size_t raw_n_pts, double raw_lo, double raw_hi
) {
    if (rts.empty()) {
        data.configure(2, spill_threshold, temp_dir, "mcx_ms1_");
    }
    data.append(mz, intensity, nullptr, n);
    rts.push_back(rt);
    polarities.push_back(polarity);
    centroided.push_back(is_centroided ? 1 : 0);
    spectrum_index.push_back(spec_idx);
    acq_low.push_back(alo);
    acq_high.push_back(ahi);
    invalid_acq_range.push_back(inv_acq ? 1 : 0);
    im_scans.push_back(im_sc);
    im_array_collapsed.push_back(im_arr ? 1 : 0);
    im_profile_inferred.push_back(im_prof_inf ? 1 : 0);
    inferred_repr.push_back(inf_rep ? 1 : 0);
    native_ids.push_back(std::move(native_id));
    collapsed_native_ids.push_back(std::move(collapsed_ids));
    if (raw_dropped) {
        raw_point_counts.push_back(raw_n_pts);
        raw_obs_low.push_back(raw_lo);
        raw_obs_high.push_back(raw_hi);
    } else {
        raw_point_counts.push_back(n);
        raw_obs_low.push_back(n > 0 ? mz[0] : std::numeric_limits<double>::quiet_NaN());
        raw_obs_high.push_back(n > 0 ? mz[n - 1] : std::numeric_limits<double>::quiet_NaN());
    }
}

// ============================================================================
// Low-level Base64, Zlib, MS-Numpress, Endian decoders
// ============================================================================

static const int8_t B64_LUT[256] = {
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
    52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
    -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
    15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
    -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
    41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
};

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2")))
static bool decode_base64_avx2_prefix(
    const char* p, size_t blocks, uint8_t* out, size_t& out_blocks_done
) {
    // Process 8 base64 blocks (32 chars -> 24 bytes) per iteration, keeping >= 2 blocks tail
    // so 16-byte unaligned stores never write past the exact output buffer end.
    const __m256i lut_lo = _mm256_setr_epi8(
        0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x11, 0x11, 0x13, 0x1A, 0x1B, 0x1B, 0x1B, 0x1A,
        0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x11, 0x11, 0x13, 0x1A, 0x1B, 0x1B, 0x1B, 0x1A
    );
    const __m256i lut_hi = _mm256_setr_epi8(
        0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08,
        0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
        0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08,
        0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10
    );
    const __m256i lut_roll = _mm256_setr_epi8(
        0, 0, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 16, 0, 0,
        0, 0, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 16, 0, 0
    );
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i c_2f = _mm256_set1_epi8(0x2F);
    const __m256i c_11 = _mm256_set1_epi8(11);
    const __m256i mult1 = _mm256_set1_epi32(0x01400140);
    const __m256i mult2 = _mm256_set1_epi32(0x00011000);
    const __m256i shuf = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1,
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1
    );
    size_t b = 0;
    uint8_t* dst = out;
    while (b + 10 <= blocks) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4 * b));
        __m256i hi = _mm256_and_si256(_mm256_srli_epi32(v, 4), mask_0f);
        __m256i lo = _mm256_and_si256(v, mask_0f);
        __m256i err = _mm256_and_si256(
            _mm256_shuffle_epi8(lut_lo, lo),
            _mm256_shuffle_epi8(lut_hi, hi)
        );
        if (!_mm256_testz_si256(err, err)) {
            out_blocks_done = b;
            return false;
        }
        __m256i eq2f = _mm256_cmpeq_epi8(v, c_2f);
        __m256i roll_idx = _mm256_add_epi8(hi, _mm256_and_si256(eq2f, c_11));
        __m256i vals = _mm256_add_epi8(v, _mm256_shuffle_epi8(lut_roll, roll_idx));
        __m256i m1 = _mm256_maddubs_epi16(vals, mult1);
        __m256i m2 = _mm256_madd_epi16(m1, mult2);
        __m256i packed = _mm256_shuffle_epi8(m2, shuf);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm256_castsi256_si128(packed));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 12), _mm256_extracti128_si256(packed, 1));
        b += 8;
        dst += 24;
    }
    out_blocks_done = b;
    return true;
}

static inline bool has_avx2_runtime() {
    static const bool supported = []() -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return supported;
}
#endif

static bool decode_base64_clean(const char* src, size_t n, std::vector<uint8_t>& out, std::string& clean_buf) {
    auto decode_strict = [&](const char* p, size_t m) -> bool {
        if ((m & 3) != 0) return false;
        size_t pad = 0;
        if (m >= 1 && p[m - 1] == '=') ++pad;
        if (m >= 2 && p[m - 2] == '=') ++pad;
        out.resize((m / 4) * 3 - pad);
        size_t oi = 0;
        size_t blocks = m / 4;
        size_t b = 0;
#if defined(__x86_64__) && defined(__GNUC__)
        if (blocks >= 16 && has_avx2_runtime()) {
            size_t done_b = 0;
            if (!decode_base64_avx2_prefix(p, blocks, out.data(), done_b)) return false;
            b = done_b;
            oi = b * 3;
        }
#endif
        for (; b < blocks; ++b) {
            const char* q = p + 4 * b;
            int8_t v0 = B64_LUT[static_cast<unsigned char>(q[0])];
            int8_t v1 = B64_LUT[static_cast<unsigned char>(q[1])];
            int8_t v2 = B64_LUT[static_cast<unsigned char>(q[2])];
            int8_t v3 = B64_LUT[static_cast<unsigned char>(q[3])];
            if (v0 < 0 || v1 < 0) return false;
            if (b + 1 < blocks) {
                if (v2 < 0 || v3 < 0) return false;
                uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                                  (static_cast<uint32_t>(v1) << 12) |
                                  (static_cast<uint32_t>(v2) << 6) |
                                  static_cast<uint32_t>(v3);
                out[oi++] = static_cast<uint8_t>((triple >> 16) & 0xFF);
                out[oi++] = static_cast<uint8_t>((triple >> 8) & 0xFF);
                out[oi++] = static_cast<uint8_t>(triple & 0xFF);
            } else {
                if (q[2] == '=' && q[3] == '=') {
                    uint32_t triple = (static_cast<uint32_t>(v0) << 18) | (static_cast<uint32_t>(v1) << 12);
                    out[oi++] = static_cast<uint8_t>((triple >> 16) & 0xFF);
                } else if (q[3] == '=') {
                    if (v2 < 0) return false;
                    uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                                      (static_cast<uint32_t>(v1) << 12) |
                                      (static_cast<uint32_t>(v2) << 6);
                    out[oi++] = static_cast<uint8_t>((triple >> 16) & 0xFF);
                    out[oi++] = static_cast<uint8_t>((triple >> 8) & 0xFF);
                } else {
                    if (v2 < 0 || v3 < 0) return false;
                    uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                                      (static_cast<uint32_t>(v1) << 12) |
                                      (static_cast<uint32_t>(v2) << 6) |
                                      static_cast<uint32_t>(v3);
                    out[oi++] = static_cast<uint8_t>((triple >> 16) & 0xFF);
                    out[oi++] = static_cast<uint8_t>((triple >> 8) & 0xFF);
                    out[oi++] = static_cast<uint8_t>(triple & 0xFF);
                }
            }
        }
        return true;
    };

    out.clear();
    if (n == 0) return true;
    // Fast path: 99.9% of mzML/mzXML binary payloads have no embedded whitespace
    // and valid 4-char blocks — decode directly from src without copying!
    if ((n & 3) == 0 && decode_strict(src, n)) {
        return true;
    }

    clean_buf.clear();
    clean_buf.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = static_cast<unsigned char>(src[i]);
        int8_t v = B64_LUT[c];
        if (v == -2) continue;  // whitespace
        if (v == -1) return false;
        clean_buf.push_back(static_cast<char>(c));
    }
    size_t len = clean_buf.size();
    out.clear();
    if (len == 0) return true;

    if (decode_strict(clean_buf.data(), len)) return true;
    // Excess trailing '=' tolerance matching readers._base64
    size_t stripped = len;
    while (stripped > 0 && clean_buf[stripped - 1] == '=') --stripped;
    if (stripped < len && (stripped % 4) != 1) {
        size_t need_pad = (4 - (stripped % 4)) % 4;
        clean_buf.resize(stripped + need_pad, '=');
        return decode_strict(clean_buf.data(), clean_buf.size());
    }
    return false;
}

static void zlib_inflate_reuse(
    z_stream& zs, void* ld_decomp, const uint8_t* src, size_t n, size_t expected_bytes, std::vector<uint8_t>& out
) {
    if (n == 0) throw std::runtime_error("Corrupt zlib binary payload");
    // Deflate max theoretical compression ratio is 1032:1; cap initial pre-allocation from untrusted
    // XML metadata so a tiny corrupt payload cannot force multi-GB allocation per thread.
    constexpr size_t MAX_INFLATE_BYTES = static_cast<size_t>(2ULL) << 30;  // 2 GiB safety ceiling
    size_t ratio_cap = (n <= (MAX_INFLATE_BYTES / 1032ULL)) ? std::max<size_t>(n * 1032ULL + 1024ULL, 65536ULL) : MAX_INFLATE_BYTES;
    size_t init_cap = (expected_bytes > 0) ? std::min(expected_bytes, ratio_cap) : std::min<size_t>(std::max<size_t>(n * 3, 256), MAX_INFLATE_BYTES);

    if (ld_decomp != nullptr) {
        const auto& ld = LibdeflateAPI::get();
        size_t cap = init_cap;
        out.resize(cap);
        for (int attempt = 0; attempt < 4; ++attempt) {
            size_t actual = 0;
            int res = ld.zlib_decompress(ld_decomp, src, n, out.data(), out.size(), &actual);
            if (res == 0) {  // LIBDEFLATE_SUCCESS
                out.resize(actual);
                return;
            }
            if (res == 3) {  // LIBDEFLATE_INSUFFICIENT_SPACE
                if (out.size() >= MAX_INFLATE_BYTES) throw std::runtime_error("zlib payload exceeds maximum size");
                cap = (out.size() <= MAX_INFLATE_BYTES / 2) ? (out.size() * 2) : MAX_INFLATE_BYTES;
                out.resize(cap);
                continue;
            }
            break;  // Fall back to standard zlib for edge-case/error diagnostics
        }
    }
    out.clear();
    if (inflateReset(&zs) != Z_OK) throw std::runtime_error("zlib inflateReset failed");
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
    zs.avail_in = static_cast<uInt>(n);
    size_t cap = init_cap;
    out.resize(cap);
    size_t total = 0;
    while (true) {
        if (total == out.size()) {
            if (out.size() >= MAX_INFLATE_BYTES) throw std::runtime_error("zlib payload exceeds maximum size");
            cap = (out.size() <= MAX_INFLATE_BYTES / 2) ? (out.size() * 2) : MAX_INFLATE_BYTES;
            out.resize(cap);
        }
        zs.next_out = reinterpret_cast<Bytef*>(out.data() + total);
        zs.avail_out = static_cast<uInt>(out.size() - total);
        int ret = inflate(&zs, Z_NO_FLUSH);
        total = out.size() - zs.avail_out;
        if (ret == Z_STREAM_END) {
            out.resize(total);
            return;
        }
        if (ret == Z_OK) continue;
        throw std::runtime_error("Corrupt zlib binary payload");
    }
}

static inline uint32_t bswap32(uint32_t x) {
    return ((x & 0x000000FFu) << 24) | ((x & 0x0000FF00u) << 8) |
           ((x & 0x00FF0000u) >> 8) | ((x & 0xFF000000u) >> 24);
}

static inline uint64_t bswap64(uint64_t x) {
    return ((x & 0x00000000000000FFull) << 56) | ((x & 0x000000000000FF00ull) << 40) |
           ((x & 0x0000000000FF0000ull) << 24) | ((x & 0x00000000FF000000ull) << 8) |
           ((x & 0x000000FF00000000ull) >> 8) | ((x & 0x0000FF0000000000ull) >> 24) |
           ((x & 0x00FF000000000000ull) >> 40) | ((x & 0xFF00000000000000ull) >> 56);
}

static double unpack_be_f64(const uint8_t* p) {
    uint64_t u;
    std::memcpy(&u, p, 8);
    u = bswap64(u);
    double d;
    std::memcpy(&d, &u, 8);
    return d;
}

static void decode_numpress_cpp(
    int mode, const uint8_t* raw, size_t n, int64_t expected_len, std::vector<double>& out
) {
    // mode: 1=linear, 2=pic, 3=slof
    out.clear();
    if (n == 0) {
        if (expected_len == 0) return;
        throw std::runtime_error("Empty MS-Numpress payload");
    }
    if (mode == 3) {
        if (n < 8 || ((n - 8) & 1) != 0) throw std::runtime_error("Corrupt MS-Numpress slof payload length");
        if (n == 8) return;
        double fp = unpack_be_f64(raw);
        if (!std::isfinite(fp) || fp == 0.0) throw std::runtime_error("Invalid MS-Numpress slof fixed point");
        size_t count = (n - 8) / 2;
        out.resize(count);
        for (size_t i = 0; i < count; ++i) {
            uint16_t enc = static_cast<uint16_t>(raw[8 + 2 * i]) |
                           (static_cast<uint16_t>(raw[8 + 2 * i + 1]) << 8);
            out[i] = std::exp(static_cast<double>(enc) / fp) - 1.0;
        }
        return;
    }
    if (mode == 2) {
        out.reserve(2 * n);
        size_t ri = 0;
        bool half = false;
        while (ri < n) {
            if (ri == n - 1 && half && (raw[ri] & 0x0F) == 0) break;
            uint8_t head;
            if (!half) {
                head = (raw[ri] >> 4) & 0x0F;
                half = true;
            } else {
                head = raw[ri] & 0x0F;
                ++ri;
                half = false;
            }
            if (head > 8) throw std::runtime_error("Corrupt MS-Numpress pic payload");
            if (head == 8) {
                out.push_back(0.0);
                continue;
            }
            int k = 8 - head;
            uint64_t val = 0;
            for (int j = 0; j < k; ++j) {
                if (ri >= n) throw std::runtime_error("Corrupt MS-Numpress pic payload");
                uint8_t nib;
                if (!half) {
                    nib = (raw[ri] >> 4) & 0x0F;
                    half = true;
                } else {
                    nib = raw[ri] & 0x0F;
                    ++ri;
                    half = false;
                }
                val |= (static_cast<uint64_t>(nib) << (4 * j));
            }
            out.push_back(static_cast<double>(val));
        }
        return;
    }
    if (mode == 1) {
        if (n < 8) throw std::runtime_error("Corrupt MS-Numpress linear payload");
        if (n == 8) return;
        double fp = unpack_be_f64(raw);
        if (!std::isfinite(fp) || fp == 0.0) throw std::runtime_error("Invalid MS-Numpress linear fixed point");
        if (n < 12 || (n > 12 && n < 16)) throw std::runtime_error("Corrupt MS-Numpress linear payload");
        std::vector<int64_t> iv;
        iv.reserve(2 * (n > 16 ? (n - 16) : 1) + 2);
        int64_t v0 = static_cast<int64_t>(raw[8]) | (static_cast<int64_t>(raw[9]) << 8) |
                     (static_cast<int64_t>(raw[10]) << 16) | (static_cast<int64_t>(raw[11]) << 24);
        iv.push_back(v0);
        if (n == 12) {
            out.push_back(static_cast<double>(v0) / fp);
            return;
        }
        int64_t v1 = static_cast<int64_t>(raw[12]) | (static_cast<int64_t>(raw[13]) << 8) |
                     (static_cast<int64_t>(raw[14]) << 16) | (static_cast<int64_t>(raw[15]) << 24);
        iv.push_back(v1);
        size_t ri = 16;
        bool half = false;
        while (ri < n) {
            if (ri == n - 1 && half && (raw[ri] & 0x0F) == 0) break;
            uint8_t head;
            if (!half) {
                head = (raw[ri] >> 4) & 0x0F;
                half = true;
            } else {
                head = raw[ri] & 0x0F;
                ++ri;
                half = false;
            }
            int k;
            uint32_t val;
            if (head > 8) {
                k = 16 - head;
                val = 0xFFFFFFFFu << (4 * k);
            } else if (head == 8) {
                k = 0;
                val = 0;
            } else {
                k = 8 - head;
                val = 0;
            }
            for (int j = 0; j < k; ++j) {
                if (ri >= n) throw std::runtime_error("Corrupt MS-Numpress linear payload");
                uint8_t nib;
                if (!half) {
                    nib = (raw[ri] >> 4) & 0x0F;
                    half = true;
                } else {
                    nib = raw[ri] & 0x0F;
                    ++ri;
                    half = false;
                }
                val |= (static_cast<uint32_t>(nib) << (4 * j));
            }
            int64_t diff = static_cast<int64_t>(static_cast<int32_t>(val));
            int64_t prev1 = iv[iv.size() - 1];
            int64_t prev2 = iv[iv.size() - 2];
            iv.push_back(prev1 + (prev1 - prev2) + diff);
        }
        out.resize(iv.size());
        for (size_t i = 0; i < iv.size(); ++i) out[i] = static_cast<double>(iv[i]) / fp;
        return;
    }
    throw std::runtime_error("Unsupported MS-Numpress mode");
}

static void normalize_arrays_cpp(std::vector<double>& mz, std::vector<double>& intensity, bool profile) {
    size_t n = mz.size();
    if (n != intensity.size()) throw std::runtime_error("Mismatched m/z and intensity arrays");
    // Fast path: check already normalized
    bool ok = true;
    double prev = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double m = mz[i], v = intensity[i];
        if (!std::isfinite(m) || !std::isfinite(v) || m <= 0.0 || v < 0.0 ||
            (!profile && v == 0.0) || m <= prev) {
            ok = false;
            break;
        }
        prev = m;
    }
    if (ok) return;

    bool has_zero_mz = false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(mz[i]) || !std::isfinite(intensity[i]))
            throw std::runtime_error("Non-finite m/z or intensity");
        // Exact (mz == 0.0, intensity == 0.0) entries are dummy empty-scan placeholders
        // emitted by some vendor/ProteoWizard converters (e.g. Agilent Q-TOF empty MS2).
        if (mz[i] < 0.0 || (mz[i] == 0.0 && intensity[i] != 0.0) || (!profile && intensity[i] < 0.0))
            throw std::runtime_error("m/z must be positive and intensity must be nonnegative");
        if (mz[i] == 0.0) has_zero_mz = true;
        if (profile && intensity[i] < 0.0) intensity[i] = 0.0;
    }
    if (!profile) {
        size_t w = 0;
        for (size_t i = 0; i < n; ++i) {
            if (intensity[i] > 0.0) {
                mz[w] = mz[i];
                intensity[w] = intensity[i];
                ++w;
            }
        }
        mz.resize(w);
        intensity.resize(w);
        n = w;
    } else if (has_zero_mz) {
        size_t w = 0;
        for (size_t i = 0; i < n; ++i) {
            if (mz[i] > 0.0) {
                mz[w] = mz[i];
                intensity[w] = intensity[i];
                ++w;
            }
        }
        mz.resize(w);
        intensity.resize(w);
        n = w;
    }
    bool unsorted = false;
    for (size_t i = 1; i < n; ++i) {
        if (mz[i] < mz[i - 1]) {
            unsorted = true;
            break;
        }
    }
    if (unsorted) {
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return mz[a] < mz[b]; });
        std::vector<double> sm(n), sy(n);
        for (size_t i = 0; i < n; ++i) {
            sm[i] = mz[order[i]];
            sy[i] = intensity[order[i]];
        }
        mz.swap(sm);
        intensity.swap(sy);
    }
    if (profile && n > 1) {
        bool has_dup = false;
        for (size_t i = 1; i < n; ++i) {
            if (mz[i] == mz[i - 1]) {
                has_dup = true;
                break;
            }
        }
        if (has_dup) {
            size_t w = 0;
            for (size_t i = 0; i < n; ++i) {
                if (w > 0 && mz[i] == mz[w - 1]) {
                    intensity[w - 1] += intensity[i];
                    if (!std::isfinite(intensity[w - 1]))
                        throw std::runtime_error("Intensity overflow while merging duplicate centroids");
                } else {
                    mz[w] = mz[i];
                    intensity[w] = intensity[i];
                    ++w;
                }
            }
            mz.resize(w);
            intensity.resize(w);
        }
    }
}

static void collapse_duplicate_mz_cpp(std::vector<double>& mz, std::vector<double>& intensity) {
    size_t n = mz.size();
    if (n <= 1) return;
    bool has_dup = false;
    for (size_t i = 1; i < n; ++i) {
        if (mz[i] == mz[i - 1]) {
            has_dup = true;
            break;
        }
    }
    if (!has_dup) return;
    size_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        if (w > 0 && mz[i] == mz[w - 1]) {
            intensity[w - 1] += intensity[i];
            if (!std::isfinite(intensity[w - 1]))
                throw std::runtime_error("Intensity overflow while collapsing ion-mobility frame");
        } else {
            mz[w] = mz[i];
            intensity[w] = intensity[i];
            ++w;
        }
    }
    mz.resize(w);
    intensity.resize(w);
}

// ============================================================================
// Streaming Chunked XML Scanner (gzip + plain, zero DOM)
// ============================================================================

struct XmlAttr {
    std::string_view key;
    std::string_view val;  // raw (unescaped on demand)
};

static std::string unescape_xml(std::string_view s) {
    if (s.find('&') == std::string_view::npos) return std::string(s);
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            size_t semi = s.find(';', i + 1);
            if (semi != std::string_view::npos && semi - i <= 10) {
                std::string_view ent = s.substr(i + 1, semi - i - 1);
                if (ent == "amp") { out.push_back('&'); i = semi; continue; }
                if (ent == "lt") { out.push_back('<'); i = semi; continue; }
                if (ent == "gt") { out.push_back('>'); i = semi; continue; }
                if (ent == "quot") { out.push_back('"'); i = semi; continue; }
                if (ent == "apos") { out.push_back('\''); i = semi; continue; }
                if (!ent.empty() && ent[0] == '#') {
                    unsigned long cp = 0;
                    if (ent.size() >= 2 && (ent[1] == 'x' || ent[1] == 'X')) {
                        cp = std::strtoul(std::string(ent.substr(2)).c_str(), nullptr, 16);
                    } else {
                        cp = std::strtoul(std::string(ent.substr(1)).c_str(), nullptr, 10);
                    }
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else if (cp <= 0x10FFFF) {
                        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    i = semi;
                    continue;
                }
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

static inline bool is_xml_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

struct SmallTag {
    char s[32];
    uint8_t n = 0;
    std::string big;
    SmallTag() = default;
    explicit SmallTag(std::string_view sv) { assign(sv); }
    void assign(std::string_view sv) {
        if (sv.size() <= 32) {
            n = static_cast<uint8_t>(sv.size());
            std::memcpy(s, sv.data(), n);
            big.clear();
        } else {
            n = 255;
            big.assign(sv.data(), sv.size());
        }
    }
    std::string_view view() const {
        return (n == 255) ? std::string_view(big) : std::string_view(s, n);
    }
    bool operator==(std::string_view o) const { return view() == o; }
    bool operator!=(std::string_view o) const { return view() != o; }
};

class XmlStream {
public:
    explicit XmlStream(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open file: " + path);
        struct stat st{};
        bool is_reg = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
        unsigned char magic[2] = {0, 0};
        ssize_t r = (is_reg && st.st_size >= 2) ? pread(fd, magic, 2, 0) : 0;
        bool has_gz_magic = (r == 2 && magic[0] == 0x1f && magic[1] == 0x8b);
        if (has_gz_magic) {
            raw_fd_ = fd;
            is_gzip_ = true;
            gz_in_.resize(1 << 20);
            if (inflateInit2(&gz_zs_, 16 + MAX_WBITS) != Z_OK) {
                close(fd);
                raw_fd_ = -1;
                throw std::runtime_error("zlib inflateInit2 failed");
            }
            gz_zs_init_ = true;
            buf_.reserve(8 << 20);
            data_ = buf_.data();
            len_ = 0;
            return;
        }
        if (is_reg && st.st_size > 0) {
            void* p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
            if (p != MAP_FAILED) {
                madvise(p, static_cast<size_t>(st.st_size), MADV_SEQUENTIAL);
                mmap_ptr_ = static_cast<const char*>(p);
                mmap_len_ = static_cast<size_t>(st.st_size);
                long pg = sysconf(_SC_PAGESIZE);
                page_size_ = (pg > 0) ? static_cast<size_t>(pg) : 4096ULL;
                released_pos_ = 0;
                data_ = mmap_ptr_;
                len_ = mmap_len_;
                is_mmap_ = true;
                eof_reached = true;
                close(fd);
                return;
            }
        }
        raw_fd_ = fd;
        is_gzip_ = false;
        buf_.reserve(64 << 10);
        data_ = buf_.data();
        len_ = 0;
    }
    ~XmlStream() {
        if (mmap_ptr_ && released_pos_ < mmap_len_) {
            munmap(const_cast<char*>(mmap_ptr_ + released_pos_), mmap_len_ - released_pos_);
        }
        if (gz_zs_init_) inflateEnd(&gz_zs_);
        if (raw_fd_ >= 0) close(raw_fd_);
    }

    bool fallback = false;
    bool eof_reached = false;
    bool is_mmap() const { return is_mmap_; }
    size_t pos() const { return pos_; }
    const char* base_ptr() const { return mmap_ptr_; }
    size_t pending_unmap_bytes() const {
        return (is_mmap_ && pos_ > released_pos_) ? (pos_ - released_pos_) : 0;
    }

    // Unmap consumed page-aligned prefix of file-backed mmap in >= 8 MiB chunks
    // so multi-GB XML scans keep VmRSS / MM_FILEPAGES strictly bounded on Linux & macOS.
    void release_up_to(size_t safe_pos) {
        if (!is_mmap_ || safe_pos <= released_pos_) return;
        size_t clamped = std::min(safe_pos, pos_);
        size_t aligned = clamped & ~(page_size_ - 1);
        if (aligned <= released_pos_ || (aligned - released_pos_) < (8ULL << 20)) return;
        munmap(const_cast<char*>(mmap_ptr_ + released_pos_), aligned - released_pos_);
        released_pos_ = aligned;
    }

    inline bool ensure(size_t need) {
        if (len_ - pos_ >= need) return true;
        if (eof_reached) return false;
        compact();
        while (len_ - pos_ < need) {
            if (!refill_append()) return (len_ - pos_) >= need;
        }
        return true;
    }

    // Advance to next '<' (returning false at EOF; sets text before '<' if requested)
    inline bool next_lt(std::string* captured_text = nullptr) {
        while (true) {
            const char* data = data_ + pos_;
            size_t avail = len_ - pos_;
            const char* p = static_cast<const char*>(std::memchr(data, '<', avail));
            if (p) {
                size_t delta = static_cast<size_t>(p - data);
                if (captured_text && delta > 0) captured_text->append(data, delta);
                pos_ += delta;
                return true;
            }
            if (captured_text && avail > 0) captured_text->append(data, avail);
            pos_ = len_;
            if (!refill()) return false;
        }
    }

    // Skip directly to matching closing tag </tag> (handling optional namespace prefix) without copying payload.
    bool skip_element_content(std::string_view local_name) {
        if (is_mmap_) {
            const char* p = static_cast<const char*>(std::memchr(data_ + pos_, '<', len_ - pos_));
            if (p && static_cast<size_t>(p - data_) + 1 < len_ && p[1] == '/') {
                size_t lt = static_cast<size_t>(p - data_);
                const char* g = static_cast<const char*>(std::memchr(p + 2, '>', len_ - (lt + 2)));
                if (g) {
                    size_t gt = static_cast<size_t>(g - data_);
                    std::string_view inner(data_ + lt + 2, gt - (lt + 2));
                    while (!inner.empty() && is_xml_ws(inner.back())) inner.remove_suffix(1);
                    size_t colon = inner.rfind(':');
                    if (colon != std::string_view::npos) inner.remove_prefix(colon + 1);
                    pos_ = gt + 1;
                    if (inner == local_name) return true;
                    throw std::runtime_error("Mismatched closing tag inside binary/peaks element");
                }
            }
        }
        while (true) {
            if (!next_lt(nullptr)) return false;
            if (!ensure(2)) return false;
            if (data_[pos_ + 1] == '/') {
                size_t gt = find_gt_from(pos_);
                if (gt == std::string::npos) return false;
                size_t tag_start = pos_;
                std::string_view inner(data_ + tag_start + 2, gt - (tag_start + 2));
                while (!inner.empty() && is_xml_ws(inner.back())) inner.remove_suffix(1);
                size_t colon = inner.rfind(':');
                if (colon != std::string_view::npos) inner.remove_prefix(colon + 1);
                pos_ = gt + 1;
                if (inner == local_name) return true;
                throw std::runtime_error("Mismatched closing tag inside binary/peaks element");
            } else {
                if (ensure(9) && std::memcmp(data_ + pos_, "<![CDATA[", 9) == 0) {
                    fallback = true;
                    return false;
                }
                if (ensure(4) && std::memcmp(data_ + pos_, "<!--", 4) == 0) {
                    skip_comment();
                    continue;
                }
                throw std::runtime_error("Unexpected markup inside binary/peaks element");
            }
        }
    }

    // Zero-copy binary/peaks capture when mmap-backed (returns view into mmap!);
    // falls back to copy into fallback_out for gzip or comments inside payload.
    bool capture_element_view(std::string_view local_name, const char*& out_ptr, size_t& out_len, std::string& fallback_out) {
        out_ptr = nullptr;
        out_len = 0;
        if (is_mmap_) {
            size_t start = pos_;
            const char* p = static_cast<const char*>(std::memchr(data_ + start, '<', len_ - start));
            if (p && static_cast<size_t>(p - data_) + 1 < len_ && p[1] == '/') {
                size_t lt = static_cast<size_t>(p - data_);
                const char* g = static_cast<const char*>(std::memchr(p + 2, '>', len_ - (lt + 2)));
                if (g) {
                    size_t gt = static_cast<size_t>(g - data_);
                    std::string_view inner(data_ + lt + 2, gt - (lt + 2));
                    while (!inner.empty() && is_xml_ws(inner.back())) inner.remove_suffix(1);
                    size_t colon = inner.rfind(':');
                    if (colon != std::string_view::npos) inner.remove_prefix(colon + 1);
                    pos_ = gt + 1;
                    if (inner == local_name) {
                        out_ptr = data_ + start;
                        out_len = lt - start;
                        return true;
                    }
                    throw std::runtime_error("Mismatched closing tag");
                }
            }
        }
        return capture_element_text(local_name, fallback_out);
    }

    // Capture raw text up to </local_name> (used for <binary>, <peaks>, <precursorMz>).
    bool capture_element_text(std::string_view local_name, std::string& out, size_t max_bytes = 0) {
        out.clear();
        while (true) {
            if (!next_lt(&out)) return false;
            if (max_bytes > 0 && out.size() > max_bytes)
                throw std::runtime_error("XML text element exceeds maximum allowed length");
            if (!ensure(2)) return false;
            if (data_[pos_ + 1] == '/') {
                size_t gt = find_gt_from(pos_);
                if (gt == std::string::npos) return false;
                size_t tag_start = pos_;
                std::string_view inner(data_ + tag_start + 2, gt - (tag_start + 2));
                while (!inner.empty() && is_xml_ws(inner.back())) inner.remove_suffix(1);
                size_t colon = inner.rfind(':');
                if (colon != std::string_view::npos) inner.remove_prefix(colon + 1);
                pos_ = gt + 1;
                if (inner == local_name) return true;
                throw std::runtime_error("Mismatched closing tag");
            } else if (ensure(4) && std::memcmp(data_ + pos_, "<!--", 4) == 0) {
                skip_comment();
            } else if (ensure(9) && std::memcmp(data_ + pos_, "<![CDATA[", 9) == 0) {
                fallback = true;
                return false;
            } else {
                throw std::runtime_error("Unexpected child element inside text element");
            }
        }
    }

    // Parse next XML tag starting at '<'.
    // tag_type: 1=open, 2=close, 3=self-closing, 0=EOF/fallback
    int next_tag(std::string_view& local_name, std::vector<XmlAttr>& attrs) {
        attrs.clear();
        while (true) {
            if (is_mmap_) {
                const char* p_lt = static_cast<const char*>(std::memchr(data_ + pos_, '<', len_ - pos_));
                if (!p_lt) {
                    pos_ = len_;
                    return 0;
                }
                pos_ = static_cast<size_t>(p_lt - data_);
                const char* lim = data_ + len_;
                const char* p = p_lt + 1;
                if (p >= lim) throw std::runtime_error("Premature end of XML tag");
                char c1 = *p;
                if (c1 == '?') {
                    ++p;
                    while (true) {
                        const char* g = static_cast<const char*>(std::memchr(p, '>', static_cast<size_t>(lim - p)));
                        if (!g) throw std::runtime_error("Unterminated XML processing instruction");
                        if (g > p_lt + 2 && *(g - 1) == '?') {
                            pos_ = static_cast<size_t>(g - data_) + 1;
                            break;
                        }
                        p = g + 1;
                    }
                    continue;
                }
                if (c1 == '!') {
                    if (static_cast<size_t>(lim - p_lt) >= 4 && std::memcmp(p_lt, "<!--", 4) == 0) {
                        skip_comment();
                        continue;
                    }
                    fallback = true;
                    return 0;
                }
                if (c1 == '/') {
                    ++p;
                    const char* g = static_cast<const char*>(std::memchr(p, '>', static_cast<size_t>(lim - p)));
                    if (!g) throw std::runtime_error("Premature end of XML tag");
                    pos_ = static_cast<size_t>(g - data_) + 1;
                    const char* end = g;
                    while (end > p && is_xml_ws(*(end - 1))) --end;
                    std::string_view full(p, static_cast<size_t>(end - p));
                    size_t colon = full.rfind(':');
                    local_name = (colon != std::string_view::npos) ? full.substr(colon + 1) : full;
                    return 2;
                }
                const char* start = p;
                while (p < lim && !is_xml_ws(*p) && *p != '>' && *p != '/' && *p != '<') ++p;
                if (p >= lim) throw std::runtime_error("Premature end of XML tag");
                if (*p == '<') throw std::runtime_error("Unescaped '<' inside XML tag");
                if (p == start) throw std::runtime_error("Empty XML element name");
                std::string_view full(start, static_cast<size_t>(p - start));
                size_t colon = full.rfind(':');
                local_name = (colon != std::string_view::npos) ? full.substr(colon + 1) : full;

                while (true) {
                    while (p < lim && is_xml_ws(*p)) ++p;
                    if (p >= lim) throw std::runtime_error("Premature end of XML tag");
                    char c = *p;
                    if (c == '>') {
                        pos_ = static_cast<size_t>(p - data_) + 1;
                        return 1;
                    }
                    if (c == '/') {
                        ++p;
                        if (p >= lim || *p != '>') throw std::runtime_error("Malformed XML self-closing tag");
                        pos_ = static_cast<size_t>(p - data_) + 1;
                        return 3;
                    }
                    if (c == '<') throw std::runtime_error("Unescaped '<' inside XML tag");
                    const char* ks = p;
                    while (p < lim && *p != '=' && !is_xml_ws(*p) && *p != '>' && *p != '<') ++p;
                    std::string_view key(ks, static_cast<size_t>(p - ks));
                    while (p < lim && is_xml_ws(*p)) ++p;
                    if (p >= lim || *p != '=') throw std::runtime_error("Malformed XML attribute");
                    ++p;
                    while (p < lim && is_xml_ws(*p)) ++p;
                    if (p >= lim || (*p != '"' && *p != '\'')) throw std::runtime_error("Malformed XML attribute quote");
                    char q = *p++;
                    const char* vs = p;
                    const char* ve = static_cast<const char*>(std::memchr(p, q, static_cast<size_t>(lim - p)));
                    if (!ve) throw std::runtime_error("Unterminated XML attribute value");
                    attrs.push_back({key, std::string_view(vs, static_cast<size_t>(ve - vs))});
                    p = ve + 1;
                }
            }

            if (!next_lt(nullptr)) return 0;
            if (!ensure(2)) throw std::runtime_error("Premature end of XML tag");
            char c1 = data_[pos_ + 1];
            if (c1 == '?') {
                size_t cur = pos_ + 2;
                while (true) {
                    const char* p = static_cast<const char*>(
                        std::memchr(data_ + cur, '>', len_ - cur)
                    );
                    if (p) {
                        size_t idx = static_cast<size_t>(p - data_);
                        if (idx > pos_ + 2 && data_[idx - 1] == '?') {
                            pos_ = idx + 1;
                            break;
                        }
                        cur = idx + 1;
                    } else {
                        if (!refill()) throw std::runtime_error("Unterminated XML processing instruction");
                        cur = pos_ + 2;
                    }
                }
                continue;
            }
            if (c1 == '!') {
                if (ensure(4) && std::memcmp(data_ + pos_, "<!--", 4) == 0) {
                    skip_comment();
                    continue;
                }
                fallback = true;
                return 0;
            }
            size_t gt = find_tag_gt();
            if (gt == std::string::npos) throw std::runtime_error("Premature end of XML tag");
            const char* start = data_ + pos_ + 1;
            const char* end = data_ + gt;
            pos_ = gt + 1;

            if (start == end) throw std::runtime_error("Empty XML tag");
            if (*start == '/') {
                ++start;
                while (end > start && is_xml_ws(*(end - 1))) --end;
                std::string_view full(start, static_cast<size_t>(end - start));
                size_t colon = full.rfind(':');
                local_name = (colon != std::string_view::npos) ? full.substr(colon + 1) : full;
                return 2;
            }
            bool self_close = false;
            if (end > start && *(end - 1) == '/') {
                self_close = true;
                --end;
            }
            const char* p = start;
            while (p < end && !is_xml_ws(*p)) ++p;
            std::string_view full(start, static_cast<size_t>(p - start));
            if (full.empty()) throw std::runtime_error("Empty XML element name");
            size_t colon = full.rfind(':');
            local_name = (colon != std::string_view::npos) ? full.substr(colon + 1) : full;

            while (p < end) {
                while (p < end && is_xml_ws(*p)) ++p;
                if (p >= end) break;
                const char* ks = p;
                while (p < end && *p != '=' && !is_xml_ws(*p)) ++p;
                std::string_view key(ks, static_cast<size_t>(p - ks));
                while (p < end && is_xml_ws(*p)) ++p;
                if (p >= end || *p != '=') throw std::runtime_error("Malformed XML attribute");
                ++p;
                while (p < end && is_xml_ws(*p)) ++p;
                if (p >= end || (*p != '"' && *p != '\'')) throw std::runtime_error("Malformed XML attribute quote");
                char q = *p++;
                const char* vs = p;
                const char* ve = static_cast<const char*>(std::memchr(p, q, static_cast<size_t>(end - p)));
                if (!ve) throw std::runtime_error("Unterminated XML attribute value");
                attrs.push_back({key, std::string_view(vs, static_cast<size_t>(ve - vs))});
                p = ve + 1;
            }
            return self_close ? 3 : 1;
        }
    }

private:
    const char* mmap_ptr_ = nullptr;
    size_t mmap_len_ = 0;
    size_t released_pos_ = 0;
    size_t page_size_ = 4096;
    bool is_mmap_ = false;
    int raw_fd_ = -1;
    bool is_gzip_ = false;
    z_stream gz_zs_{};
    bool gz_zs_init_ = false;
    bool gz_member_done_ = false;
    bool raw_eof_ = false;
    std::vector<uint8_t> gz_in_;
    std::vector<char> buf_;
    const char* data_ = nullptr;
    size_t len_ = 0;
    size_t pos_ = 0;

    void compact() {
        if (is_mmap_) return;
        if (pos_ > 0) {
            size_t rem = buf_.size() - pos_;
            if (rem > 0) std::memmove(buf_.data(), buf_.data() + pos_, rem);
            buf_.resize(rem);
            data_ = buf_.data();
            len_ = buf_.size();
            pos_ = 0;
        }
    }

    size_t read_stream_chunk(char* dst, size_t max_bytes) {
        if (!is_gzip_) {
            ssize_t r = 0;
            do {
                r = read(raw_fd_, dst, max_bytes);
            } while (r < 0 && errno == EINTR);
            if (r < 0) throw StreamEOFError("Error reading XML stream");
            return static_cast<size_t>(r);
        }
        size_t produced = 0;
        gz_zs_.next_out = reinterpret_cast<Bytef*>(dst);
        gz_zs_.avail_out = static_cast<uInt>(max_bytes);
        while (gz_zs_.avail_out > 0) {
            if (gz_zs_.avail_in == 0 && !raw_eof_) {
                ssize_t r = 0;
                do {
                    r = read(raw_fd_, gz_in_.data(), gz_in_.size());
                } while (r < 0 && errno == EINTR);
                if (r < 0) throw StreamEOFError("Error reading compressed XML stream");
                if (r == 0) {
                    raw_eof_ = true;
                } else {
                    gz_zs_.next_in = gz_in_.data();
                    gz_zs_.avail_in = static_cast<uInt>(r);
                }
            }
            if (gz_zs_.avail_in == 0 && raw_eof_) {
                if (!gz_member_done_) {
                    throw StreamEOFError(
                        "Compressed file ended before the end-of-stream marker was reached"
                    );
                }
                break;
            }
            if (gz_member_done_) {
                if (inflateReset(&gz_zs_) != Z_OK) {
                    throw StreamEOFError("zlib inflateReset failed");
                }
                gz_member_done_ = false;
            }
            int ret = inflate(&gz_zs_, Z_NO_FLUSH);
            produced = max_bytes - static_cast<size_t>(gz_zs_.avail_out);
            if (ret == Z_STREAM_END) {
                gz_member_done_ = true;
                continue;
            }
            if (ret == Z_OK) {
                if (produced > 0 && gz_zs_.avail_out == 0) break;
                continue;
            }
            if (ret == Z_BUF_ERROR) {
                if (gz_zs_.avail_out == 0) break;
                continue;
            }
            if (ret == Z_DATA_ERROR) {
                throw StreamBadGzipError("Corrupt gzip stream");
            }
            throw StreamEOFError("Corrupt gzip stream");
        }
        return produced;
    }

    bool refill_append() {
        if (eof_reached) return false;
        size_t old_sz = buf_.size();
        size_t chunk = 4 << 20;
        buf_.resize(old_sz + chunk);
        size_t got = read_stream_chunk(buf_.data() + old_sz, chunk);
        if (got == 0) {
            buf_.resize(old_sz);
            data_ = buf_.data();
            len_ = buf_.size();
            eof_reached = true;
            return false;
        }
        buf_.resize(old_sz + got);
        data_ = buf_.data();
        len_ = buf_.size();
        return true;
    }

    bool refill() {
        if (eof_reached) return false;
        compact();
        return refill_append();
    }

    size_t find_gt_from(size_t from) {
        size_t rel = from - pos_;
        while (true) {
            const char* p = static_cast<const char*>(
                std::memchr(data_ + pos_ + rel, '>', len_ - (pos_ + rel))
            );
            if (p) return static_cast<size_t>(p - data_);
            rel = len_ - pos_;
            if (!refill()) return std::string::npos;
        }
    }

    size_t find_tag_gt() {
        size_t rel = 1;
        char in_quote = 0;
        while (true) {
            size_t avail = len_ - pos_;
            const char* base = data_ + pos_;
            while (rel < avail) {
                char c = base[rel];
                if (in_quote) {
                    if (c == in_quote) in_quote = 0;
                } else {
                    if (c == '"' || c == '\'') in_quote = c;
                    else if (c == '>') return pos_ + rel;
                    else if (c == '<') throw std::runtime_error("Unescaped '<' inside XML tag");
                }
                ++rel;
            }
            if (!refill()) return std::string::npos;
        }
    }

    void skip_comment() {
        size_t rel = 4;
        while (true) {
            size_t avail = len_ - pos_;
            const char* base = data_ + pos_;
            while (rel + 2 < avail) {
                if (base[rel] == '-' && base[rel + 1] == '-' && base[rel + 2] == '>') {
                    pos_ += rel + 3;
                    return;
                }
                ++rel;
            }
            if (!refill()) throw std::runtime_error("Unterminated XML comment");
        }
    }
};

static inline std::string_view get_attr(const std::vector<XmlAttr>& attrs, std::string_view name) {
    for (const auto& a : attrs) {
        if (a.key == name) return a.val;
    }
    return {};
}

static inline bool has_attr(const std::vector<XmlAttr>& attrs, std::string_view name) {
    for (const auto& a : attrs) {
        if (a.key == name) return true;
    }
    return false;
}

static bool parse_double_strict(std::string_view s, double& out) {
    if (s.empty()) return false;
    char tmp[64];
    size_t n = s.size();
    const char* p;
    std::string heap;
    if (n < sizeof(tmp)) {
        std::memcpy(tmp, s.data(), n);
        tmp[n] = '\0';
        p = tmp;
    } else {
        heap.assign(s);
        p = heap.c_str();
    }
    char* endp = nullptr;
    out = std::strtod(p, &endp);
    if (endp == p) return false;
    while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    if (*endp != '\0') return false;
    return true;
}

static bool parse_int64_strict(std::string_view s, int64_t& out) {
    if (s.empty()) return false;
    char tmp[64];
    size_t n = s.size();
    const char* p;
    std::string heap;
    if (n < sizeof(tmp)) {
        std::memcpy(tmp, s.data(), n);
        tmp[n] = '\0';
        p = tmp;
    } else {
        heap.assign(s);
        p = heap.c_str();
    }
    char* endp = nullptr;
    out = std::strtoll(p, &endp, 10);
    if (endp == p) return false;
    while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    return *endp == '\0';
}

static int64_t extract_scan_number(const std::string& native_id) {
    if (native_id.empty()) return -1;
    bool all_digit = true;
    for (char c : native_id) {
        if (c < '0' || c > '9') { all_digit = false; break; }
    }
    if (all_digit) {
        int64_t v = 0;
        if (parse_int64_strict(native_id, v)) return v;
    }
    if (native_id.size() > 7 && std::memcmp(native_id.data(), "scanId=", 7) == 0) {
        int64_t v = 0;
        bool ok = true;
        for (size_t i = 7; i < native_id.size(); ++i) {
            if (native_id[i] < '0' || native_id[i] > '9') { ok = false; break; }
        }
        if (ok && parse_int64_strict(std::string_view(native_id).substr(7), v)) return v;
    }
    // (?:^|\s)scan=(\d+)(?:\s|$)
    size_t pos = 0;
    while ((pos = native_id.find("scan=", pos)) != std::string::npos) {
        if (pos == 0 || std::isspace(static_cast<unsigned char>(native_id[pos - 1]))) {
            size_t d0 = pos + 5;
            size_t d1 = d0;
            while (d1 < native_id.size() && native_id[d1] >= '0' && native_id[d1] <= '9') ++d1;
            if (d1 > d0 && (d1 == native_id.size() || std::isspace(static_cast<unsigned char>(native_id[d1])))) {
                int64_t v = 0;
                if (parse_int64_strict(std::string_view(native_id).substr(d0, d1 - d0), v)) return v;
            }
        }
        pos += 5;
    }
    return -1;
}

static double parse_mzxml_duration(std::string_view s) {
    // P(?:(\d+(?:\.\d+)?)D)?(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?
    if (s.size() < 2 || s[0] != 'P' || s.back() == 'T')
        throw std::runtime_error("Invalid mzXML retentionTime: " + std::string(s));
    size_t i = 1;
    bool in_time = false;
    bool any_val = false;
    double seconds = 0.0;
    int stage = 0;  // 0=D, 1=H, 2=M, 3=S
    while (i < s.size()) {
        if (s[i] == 'T') {
            if (in_time) throw std::runtime_error("Invalid mzXML retentionTime: " + std::string(s));
            in_time = true;
            stage = 1;
            ++i;
            continue;
        }
        size_t ns = i;
        bool dot = false;
        while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || (s[i] == '.' && !dot))) {
            if (s[i] == '.') dot = true;
            ++i;
        }
        if (i == ns || i >= s.size() || s[ns] == '.' || s[i - 1] == '.')
            throw std::runtime_error("Invalid mzXML retentionTime: " + std::string(s));
        double val = 0.0;
        if (!parse_double_strict(s.substr(ns, i - ns), val))
            throw std::runtime_error("Invalid mzXML retentionTime: " + std::string(s));
        char unit = s[i++];
        if (!in_time && unit == 'D' && stage == 0) {
            seconds += val * 86400.0;
            stage = 1;
        } else if (in_time && unit == 'H' && stage <= 1) {
            seconds += val * 3600.0;
            stage = 2;
        } else if (in_time && unit == 'M' && stage <= 2) {
            seconds += val * 60.0;
            stage = 3;
        } else if (in_time && unit == 'S' && stage <= 3) {
            seconds += val;
            stage = 4;
        } else {
            throw std::runtime_error("Invalid mzXML retentionTime: " + std::string(s));
        }
        any_val = true;
    }
    if (!any_val) throw std::runtime_error("Invalid mzXML retentionTime: " + std::string(s));
    return seconds;
}

static bool optional_number(
    std::string_view s, bool positive, bool allow_sentinel_neg, double& out, bool& has_val
) {
    has_val = false;
    if (s.empty()) return true;
    double num = 0.0;
    if (!parse_double_strict(s, num) || !std::isfinite(num))
        throw std::runtime_error("Invalid spectrum metadata number: " + std::string(s));
    if (num < 0.0 || (positive && num == 0.0)) {
        if (allow_sentinel_neg) return true;
        throw std::runtime_error("Invalid spectrum metadata number: " + std::string(s));
    }
    out = num;
    has_val = true;
    return true;
}

// ============================================================================
// Acquisition Inspection (native C++ matching acquisition.py)
// ============================================================================

struct WinPair {
    int64_t lo;  // quantized * 100 (0.01 Da)
    int64_t hi;
    bool operator==(const WinPair& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const WinPair& o) const { return lo != o.lo || hi != o.hi; }
    bool operator<(const WinPair& o) const { return lo < o.lo || (lo == o.lo && hi < o.hi); }
};

static bool tiled_windows(const std::vector<WinPair>& wins, bool has_survey, double s_lo, double s_hi) {
    std::vector<WinPair> uniq = wins;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (uniq.size() < 2) return false;
    double first = uniq[0].lo * 0.01;
    double last = first;
    for (const auto& w : uniq) {
        double r = w.hi * 0.01;
        if (r > last) last = r;
    }
    if (last - first < 100.0) return false;
    double covered = 0.0, end = first;
    for (const auto& w : uniq) {
        double l = w.lo * 0.01, r = w.hi * 0.01;
        double d = r - std::max(l, end);
        if (d > 0.0) covered += d;
        if (r > end) end = r;
    }
    if (covered / (last - first) < 0.90) return false;
    if (uniq.size() >= 6) return true;
    if (!has_survey) return false;
    double ov = std::max(0.0, std::min(last, s_hi) - std::max(first, s_lo));
    return (ov / (s_hi - s_lo)) >= 0.90;
}

struct WindowCyclesCpp {
    std::vector<WinPair> current;
    bool invalid = false;
    std::deque<std::vector<WinPair>> cycles;
    std::vector<WinPair> recent;
    size_t seen = 0;
    bool has_survey = false;
    double survey_lo = 0.0, survey_hi = 0.0;

    bool boundary() {
        if (invalid) {
            cycles.clear();
        } else if (!current.empty()) {
            if (cycles.size() == 3) cycles.pop_front();
            cycles.push_back(current);
        }
        current.clear();
        invalid = false;
        if (cycles.size() == 3 && cycles[0] == cycles[1] && cycles[1] == cycles[2]) {
            return tiled_windows(cycles[0], has_survey, survey_lo, survey_hi);
        }
        return false;
    }

    bool add(WinPair w) {
        if (!invalid && current.size() < 1024) {
            current.push_back(w);
        } else if (!invalid) {
            current.clear();
            cycles.clear();
            invalid = true;
        }
        recent.push_back(w);
        ++seen;
        if (recent.size() > 3072) {
            recent.erase(recent.begin(), recent.end() - 1536);
        }
        size_t count = std::min<size_t>(recent.size(), 1536);
        if (count < 6 || (seen % 3) != 0) return false;
        size_t n = recent.size();
        WinPair last = recent[n - 1];
        size_t max_sz = std::min<size_t>(512, count / 3);
        for (size_t sz = 2; sz <= max_sz; ++sz) {
            if (recent[n - 1 - sz] != last || recent[n - 1 - 2 * sz] != last) continue;
            if (recent[n - sz] != recent[n - 2 * sz] || recent[n - sz] != recent[n - 3 * sz]) continue;
            bool eq = true;
            for (size_t k = 0; k < sz; ++k) {
                if (recent[n - 3 * sz + k] != recent[n - 2 * sz + k] ||
                    recent[n - 2 * sz + k] != recent[n - sz + k]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                std::vector<WinPair> block(recent.end() - static_cast<ptrdiff_t>(sz), recent.end());
                if (tiled_windows(block, has_survey, survey_lo, survey_hi)) return true;
            }
        }
        return false;
    }

    void interrupt() {
        invalid = true;
        current.clear();
        cycles.clear();
        recent.clear();
        seen = 0;
    }
};

static std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i)
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    return out;
}

static inline int fast_ms_acc(std::string_view acc) {
    if (acc.size() == 10 && acc[0] == 'M' && acc[1] == 'S' && acc[2] == ':') {
        int n = 0;
        for (size_t i = 3; i < 10; ++i) {
            unsigned d = static_cast<unsigned>(acc[i] - '0');
            if (d > 9u) return -1;
            n = n * 10 + static_cast<int>(d);
        }
        return n;
    }
    return -1;
}

static inline bool is_false_sv(std::string_view val) {
    size_t a = 0, b = val.size();
    while (a < b && std::isspace(static_cast<unsigned char>(val[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(val[b - 1]))) --b;
    size_t len = b - a;
    if (len == 0 || len > 5) return false;
    auto eq_ci = [&](const char* lit, size_t n) {
        if (len != n) return false;
        for (size_t i = 0; i < n; ++i) {
            if (std::tolower(static_cast<unsigned char>(val[a + i])) != lit[i]) return false;
        }
        return true;
    };
    return eq_ci("0", 1) || eq_ci("no", 2) || eq_ci("off", 3) || eq_ci("false", 5);
}

static inline bool has_mode_name_hint_sv(std::string_view name) {
    // Zero-alloc ASCII substring check for "acq", "type", or exact "dia"
    size_t n = name.size();
    if (n == 3 &&
        std::tolower(static_cast<unsigned char>(name[0])) == 'd' &&
        std::tolower(static_cast<unsigned char>(name[1])) == 'i' &&
        std::tolower(static_cast<unsigned char>(name[2])) == 'a') {
        return true;
    }
    for (size_t i = 0; i + 2 < n; ++i) {
        int c0 = std::tolower(static_cast<unsigned char>(name[i]));
        if (c0 == 'a' &&
            std::tolower(static_cast<unsigned char>(name[i + 1])) == 'c' &&
            std::tolower(static_cast<unsigned char>(name[i + 2])) == 'q') {
            return true;
        }
        if (c0 == 't' && i + 3 < n &&
            std::tolower(static_cast<unsigned char>(name[i + 1])) == 'y' &&
            std::tolower(static_cast<unsigned char>(name[i + 2])) == 'p' &&
            std::tolower(static_cast<unsigned char>(name[i + 3])) == 'e') {
            return true;
        }
    }
    return false;
}

static bool has_non_ascii(std::string_view s) {
    for (unsigned char c : s) {
        if (c >= 0x80) return true;
    }
    return false;
}

static inline bool is_ascii_word(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static inline bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// Zero-regex fast matcher for \b(?:full\s+)?ms2\s+0+(?:\.0+)?\s*@ (case-insensitive).
// Because (?:full\s+)? is optional and \s+ ensures a word boundary before ms2,
// matching \bms2\s+0+(?:\.0+)?\s*@ is 100% equivalent on ASCII strings.
static bool is_all_ion_filter_sv(std::string_view sv) {
    if (sv.find('@') == std::string_view::npos) return false;
    if (has_non_ascii(sv)) {
        static const std::regex re_all_ion_filter(
            "\\b(?:full\\s+)?ms2\\s+0+(?:\\.0+)?\\s*@",
            std::regex::icase | std::regex::optimize
        );
        return std::regex_search(std::string(sv), re_all_ion_filter);
    }
    size_t n = sv.size();
    for (size_t i = 0; i + 5 < n; ++i) {
        unsigned char c0 = static_cast<unsigned char>(sv[i]);
        if (c0 != 'm' && c0 != 'M') continue;
        if (i > 0 && is_ascii_word(static_cast<unsigned char>(sv[i - 1]))) continue;
        unsigned char c1 = static_cast<unsigned char>(sv[i + 1]);
        if ((c1 != 's' && c1 != 'S') || sv[i + 2] != '2') continue;
        size_t p = i + 3;
        if (p >= n || !is_ascii_space(static_cast<unsigned char>(sv[p]))) continue;
        while (p < n && is_ascii_space(static_cast<unsigned char>(sv[p]))) ++p;
        if (p >= n || sv[p] != '0') continue;
        while (p < n && sv[p] == '0') ++p;
        if (p < n && sv[p] == '.') {
            ++p;
            if (p >= n || sv[p] != '0') continue;
            while (p < n && sv[p] == '0') ++p;
        }
        while (p < n && is_ascii_space(static_cast<unsigned char>(sv[p]))) ++p;
        if (p < n && sv[p] == '@') return true;
    }
    return false;
}

struct AcqSpectrum {
    int level = 0;
    std::string level_str;
    bool has_level_str = false;
    int8_t polarity = POL_UNKNOWN;
    std::vector<double> targets;
    std::vector<double> selected_ions;
    int precursor_count = 0;
    bool has_lower = false, has_upper = false, has_width = false;
    double lower = 0.0, upper = 0.0, width = 0.0;
    bool has_scan_lo = false, has_scan_hi = false;
    double scan_lo = 0.0, scan_hi = 0.0;
    bool has_obs_lo = false, has_obs_hi = false;
    double obs_lo = 0.0, obs_hi = 0.0;
    std::vector<std::pair<double, double>> scan_ranges;
    std::string rt_str;
    bool has_rt = false;
    bool has_im = false;
    bool emitted = false;
    bool non_ms = false;
};

struct RawParam {
    std::string accession;
    std::string name;
    std::string value;
};

struct AcqTracker {
    AcquisitionResult res;
    bool is_mzml = false;
    bool frozen = false;
    bool detected_dia = false;
    bool in_group = false;
    std::string cur_group_id;
    std::vector<RawParam> cur_group_params;
    std::unordered_map<std::string, std::vector<RawParam>> groups;

    std::vector<AcqSpectrum> spectra;
    std::unordered_map<int8_t, WindowCyclesCpp> cycles;
    std::unordered_map<int8_t, std::pair<double, double>> ms1_ranges;
    std::unordered_map<int8_t, int> full_range_wins;
    std::unordered_map<int8_t, std::set<std::string>> ms1_rt_samples;
    int64_t ms1_with_rt = 0;
    bool ms1_has_im = false;
    bool dda = false;
    std::set<std::string> families;
    std::vector<std::string> evidence;
    std::vector<std::string> models;
    std::vector<std::string> manufacturers;

    void add_dia(const std::string& fam, const std::string& ev) {
        families.insert(fam);
        if (std::find(evidence.begin(), evidence.end(), ev) == evidence.end()) {
            evidence.push_back(ev);
        }
        if (!spectra.empty()) detected_dia = true;
    }

    void check_mode(std::string_view name, std::string_view val, std::string_view acc, int acc_num) {
        static const std::regex re_mode_field(
            "acquisition|scan.?type|experiment.?type|method.?type|^dia$",
            std::regex::icase | std::regex::optimize
        );
        static const std::regex re_mode(
            "\\b(?:data[ -]?independent(?:\\s+acquisition)?|dia(?:pasef)?|swath|"
            "all[ -]?ions?\\s+fragmentation|aif|(?:hd)?ms(?:\\^|\\()?e\\)?|bbcid|sonar)\\b",
            std::regex::icase | std::regex::optimize
        );
        static const std::regex re_negated(
            "\\b(?:no|not|non)[ -]+(?:dia|swath|aif|data[ -]?independent)\\b",
            std::regex::icase | std::regex::optimize
        );
        static const std::regex re_dda(
            "\\bdda\\b|data[ -]?dependent",
            std::regex::icase | std::regex::optimize
        );
        if (is_false_sv(val)) return;
        if (acc_num >= 1003215 && acc_num <= 1003228) {
            if (acc_num == 1003221) {
                dda = true;
                return;
            }
            const char* fam = nullptr;
            switch (acc_num) {
                case 1003215: fam = "dia"; break;
                case 1003216: case 1003227: fam = "all_ion"; break;
                case 1003217: case 1003228: fam = "scanning_window"; break;
                case 1003218: case 1003224: fam = "windowed"; break;
                case 1003225: fam = "dia_pasef"; break;
                case 1003226: fam = "all_ion_mobility"; break;
                default: break;
            }
            if (fam) {
                add_dia(fam, "PSI-MS " + std::string(acc) + ": " + std::string(name));
                return;
            }
        }
        if (name.empty() || !has_mode_name_hint_sv(name)) return;
        std::string nlow = to_lower_ascii(name);
        if (std::regex_search(nlow, re_mode_field)) {
            std::string vlow = to_lower_ascii(val);
            size_t a = 0, b = vlow.size();
            while (a < b && is_ascii_space(static_cast<unsigned char>(vlow[a]))) ++a;
            while (b > a && is_ascii_space(static_cast<unsigned char>(vlow[b - 1]))) --b;
            std::string_view vtrim(vlow.data() + a, b - a);
            bool is_flag = (vtrim == "true" || vtrim == "yes" || vtrim == "on" || vtrim == "1");
            std::string text = is_flag ? std::string(name) : (val.empty() ? std::string(name) : std::string(val));
            if (has_non_ascii(text)) {
                res.fallback_python = true;
                return;
            }
            if (std::regex_search(text, re_negated)) return;
            if (std::regex_search(text, re_mode)) {
                std::string ev = "Declared " + std::string(name) + ": " + std::string(val);
                if (ev.size() > 300) ev.resize(300);
                add_dia("declared_dia", ev);
            } else if (std::regex_search(text, re_dda)) {
                dda = true;
            }
        }
    }

    void handle_param(std::string_view acc, std::string_view name, std::string_view val, std::string_view parent) {
        static const std::regex re_serial(
            "serial number|instrument attribute",
            std::regex::icase | std::regex::optimize
        );
        if (in_group) {
            cur_group_params.push_back({std::string(acc), std::string(name), std::string(val)});
            return;
        }
        int acc_num = fast_ms_acc(acc);
        if (!spectra.empty() && parent == "spectrum" &&
            (acc_num == 1000804 || acc_num == 1000805 || acc_num == 1000806)) {
            spectra.back().non_ms = true;
        }
        if (!spectra.empty() && spectra.back().non_ms) return;

        if (parent != "software" && parent != "sourceFile" && parent != "contact" && parent != "sample") {
            check_mode(name, val, acc, acc_num);
            if (detected_dia || res.fallback_python) return;
        }
        if (spectra.empty()) {
            if (parent == "instrumentConfiguration") {
                std::string_view model = (acc_num == 1000031) ? val : name;
                if (!model.empty() && !std::regex_search(std::string(name), re_serial)) {
                    std::string ms(model);
                    if (std::find(models.begin(), models.end(), ms) == models.end()) models.push_back(ms);
                }
            } else if (name.size() == 12 || name.size() == 14) {
                std::string nlow = to_lower_ascii(name);
                if (nlow == "msmanufacturer" || nlow == "manufacturer") {
                    manufacturers.emplace_back(val);
                }
            }
            return;
        }
        AcqSpectrum& scan = spectra.back();
        double v = 0.0;
        switch (acc_num) {
            case 1000511:
                scan.level_str.assign(val.data(), val.size());
                scan.has_level_str = true;
                break;
            case 1000130: scan.polarity = POL_POSITIVE; break;
            case 1000129: scan.polarity = POL_NEGATIVE; break;
            case 1000827:
                if (parse_double_strict(val, v) && std::isfinite(v)) scan.targets.push_back(v);
                break;
            case 1000744:
                if (parent == "selectedIon" && parse_double_strict(val, v) && std::isfinite(v))
                    scan.selected_ions.push_back(v);
                break;
            case 1000828:
                if (parse_double_strict(val, v) && std::isfinite(v)) { scan.lower = v; scan.has_lower = true; }
                break;
            case 1000829:
                if (parse_double_strict(val, v) && std::isfinite(v)) { scan.upper = v; scan.has_upper = true; }
                break;
            case 1000501:
                if (parse_double_strict(val, v) && std::isfinite(v)) { scan.scan_lo = v; scan.has_scan_lo = true; }
                break;
            case 1000500:
                if (parse_double_strict(val, v) && std::isfinite(v)) { scan.scan_hi = v; scan.has_scan_hi = true; }
                break;
            case 1000528:
                if (parse_double_strict(val, v) && std::isfinite(v)) { scan.obs_lo = v; scan.has_obs_lo = true; }
                break;
            case 1000527:
                if (parse_double_strict(val, v) && std::isfinite(v)) { scan.obs_hi = v; scan.has_obs_hi = true; }
                break;
            case 1000016:
            case 1000894:
                if (!scan.has_rt && parse_double_strict(val, v) && std::isfinite(v)) {
                    scan.has_rt = true;
                    char tmp[64];
                    std::snprintf(tmp, sizeof(tmp), "%.12g", v);
                    scan.rt_str = tmp;
                }
                break;
            case 1000512:
                if (is_all_ion_filter_sv(val)) {
                    std::string ev = "All-ion scan filter: " + std::string(val);
                    if (ev.size() > 300) ev.resize(300);
                    add_dia("all_ion", ev);
                }
                break;
            case 1002476:
            case 1002815:
            case 1001581:
                if (parse_double_strict(val, v) && std::isfinite(v)) scan.has_im = true;
                break;
            case 1002477: case 1002816: case 1002893: case 1003006: case 1003007:
            case 1003008: case 1003153: case 1003154: case 1003155: case 1003156:
                scan.has_im = true;
                break;
            default:
                break;
        }
    }

    void emit_scan(AcqSpectrum& scan) {
        if (scan.emitted) return;
        scan.emitted = true;
        res.spectra_inspected += 1;
        if (scan.non_ms) {
            res.non_ms_spectra_inspected += 1;
            return;
        }
        if (scan.has_level_str) {
            int64_t lv = 0;
            if (!parse_int64_strict(scan.level_str, lv)) throw AcqMetadataError("Invalid MS level");
            scan.level = static_cast<int>(lv);
        }
        res.ms_levels[scan.level] += 1;
        auto& cyc = cycles[scan.polarity];
        if (scan.level == 1) {
            if (scan.has_rt) {
                ++ms1_with_rt;
                auto& s = ms1_rt_samples[scan.polarity];
                if (s.size() < 5) s.insert(scan.rt_str);
            }
            if (scan.has_im) ms1_has_im = true;
            if (!scan.scan_ranges.empty()) {
                double lo = scan.scan_ranges[0].first, hi = scan.scan_ranges[0].second;
                for (const auto& p : scan.scan_ranges) {
                    if (p.first < lo) lo = p.first;
                    if (p.second > hi) hi = p.second;
                }
                scan.scan_lo = lo; scan.scan_hi = hi;
                scan.has_scan_lo = scan.has_scan_hi = true;
            }
            if (!scan.has_scan_lo || !scan.has_scan_hi) {
                if (scan.has_obs_lo && scan.has_obs_hi && (scan.obs_hi - scan.obs_lo) >= 100.0) {
                    scan.scan_lo = scan.obs_lo; scan.scan_hi = scan.obs_hi;
                    scan.has_scan_lo = scan.has_scan_hi = true;
                }
            }
            if (scan.has_scan_lo && scan.has_scan_hi && (scan.scan_hi - scan.scan_lo) >= 100.0) {
                ms1_ranges[scan.polarity] = {scan.scan_lo, scan.scan_hi};
                cyc.has_survey = true;
                cyc.survey_lo = scan.scan_lo;
                cyc.survey_hi = scan.scan_hi;
            }
            if (cyc.boundary()) {
                add_dia("windowed", "Three identical MS1-delimited cycles densely tile >=100 Da");
            }
        } else if (scan.level == 2) {
            const auto& tvec = !scan.targets.empty() ? scan.targets : scan.selected_ions;
            std::vector<double> valid;
            for (double v : tvec) if (v > 0.0) valid.push_back(v);
            bool has_w = scan.has_width;
            double w = scan.width;
            if (!has_w && scan.has_lower && scan.has_upper) {
                w = scan.lower + scan.upper;
                has_w = true;
            }
            bool off_ok = (!scan.has_lower || scan.lower >= 0.0) && (!scan.has_upper || scan.upper >= 0.0);
            if (valid.size() == 1 && scan.precursor_count <= 1 && has_w && w > 0.0 && off_ok) {
                double lo = valid[0] - (scan.has_lower ? scan.lower : w * 0.5);
                double hi = valid[0] + (scan.has_upper ? scan.upper : w * 0.5);
                if (lo >= 0.0 && hi > lo) {
                    WinPair wp{static_cast<int64_t>(std::llrint(lo * 100.0)),
                               static_cast<int64_t>(std::llrint(hi * 100.0))};
                    auto it = ms1_ranges.find(scan.polarity);
                    if (it != ms1_ranges.end()) {
                        double slo = it->second.first, shi = it->second.second;
                        double ov = std::max(0.0, std::min(hi, shi) - std::max(lo, slo));
                        if (hi - lo >= 100.0 && ov / (shi - slo) >= 0.90) {
                            int cnt = ++full_range_wins[scan.polarity];
                            if (cnt >= 3) {
                                char buf[256];
                                std::snprintf(
                                    buf, sizeof(buf),
                                    "Three MS2 isolation windows (e.g. (%.2f, %.2f)) cover >=90%% of the acquired MS1 range (%.1f, %.1f)",
                                    wp.lo * 0.01, wp.hi * 0.01, slo, shi
                                );
                                add_dia("all_ion", buf);
                            }
                        } else {
                            full_range_wins.erase(scan.polarity);
                        }
                    }
                    if (!detected_dia && cyc.add(wp)) {
                        add_dia("windowed", "Three repeated isolation-window blocks densely tile >=100 Da");
                    }
                    return;
                }
            }
            cyc.interrupt();
            full_range_wins.erase(scan.polarity);
        }
    }

    void on_open_or_self(std::string_view tag, int kind, std::string_view parent, const std::vector<XmlAttr>& attrs) {
        if (frozen) return;
        if (tag == "referenceableParamGroup") {
            in_group = (kind == 1);
            cur_group_id = unescape_xml(get_attr(attrs, "id"));
            cur_group_params.clear();
            if (kind == 3) groups[cur_group_id] = {};
        } else if (tag == "referenceableParamGroupRef") {
            std::string ref = unescape_xml(get_attr(attrs, "ref"));
            auto it = groups.find(ref);
            if (it == groups.end()) throw AcqMetadataError("Unresolved referenceableParamGroup: " + ref);
            for (const auto& p : it->second) {
                handle_param(p.accession, p.name, p.value, parent);
                if (detected_dia || res.fallback_python) break;
            }
        } else if (tag == "cvParam" || tag == "userParam") {
            std::string_view raw_acc = get_attr(attrs, "accession");
            std::string_view raw_name = get_attr(attrs, "name");
            std::string_view raw_val = get_attr(attrs, "value");
            if (raw_acc.find('&') == std::string_view::npos &&
                raw_name.find('&') == std::string_view::npos &&
                raw_val.find('&') == std::string_view::npos) {
                handle_param(raw_acc, raw_name, raw_val, parent);
            } else {
                std::string acc = unescape_xml(raw_acc);
                std::string name = unescape_xml(raw_name);
                std::string val = unescape_xml(raw_val);
                handle_param(acc, name, val, parent);
            }
        } else if (tag == "msManufacturer") {
            manufacturers.push_back(unescape_xml(get_attr(attrs, "value")));
        } else if (tag == "msModel") {
            models.push_back(unescape_xml(get_attr(attrs, "value")));
        } else if (tag == "chromatogram") {
            res.chromatograms_inspected += 1;
        } else if ((is_mzml && tag == "spectrum") || (!is_mzml && tag == "scan")) {
            if (!families.empty()) {
                detected_dia = true;
                return;
            }
            if (!is_mzml && !spectra.empty()) emit_scan(spectra.back());
            AcqSpectrum sc;
            if (!is_mzml) {
                std::string_view rl = get_attr(attrs, "msLevel");
                if (has_attr(attrs, "msLevel") && rl.empty()) {
                    sc.non_ms = true;
                } else if (!rl.empty()) {
                    int64_t lv = 0;
                    if (!parse_int64_strict(rl, lv)) throw AcqMetadataError("Invalid mzXML msLevel");
                    sc.level = static_cast<int>(lv);
                }
                std::string_view pol = get_attr(attrs, "polarity");
                if (pol == "+") sc.polarity = POL_POSITIVE;
                else if (pol == "-") sc.polarity = POL_NEGATIVE;
                double v = 0.0;
                if (parse_double_strict(get_attr(attrs, "startMz"), v) && std::isfinite(v)) { sc.scan_lo = v; sc.has_scan_lo = true; }
                if (parse_double_strict(get_attr(attrs, "endMz"), v) && std::isfinite(v)) { sc.scan_hi = v; sc.has_scan_hi = true; }
                if (parse_double_strict(get_attr(attrs, "lowMz"), v) && std::isfinite(v)) { sc.obs_lo = v; sc.has_obs_lo = true; }
                if (parse_double_strict(get_attr(attrs, "highMz"), v) && std::isfinite(v)) { sc.obs_hi = v; sc.has_obs_hi = true; }
                std::string_view rt_a = get_attr(attrs, "retentionTime");
                if (!rt_a.empty()) { sc.has_rt = true; sc.rt_str = std::string(rt_a); }
                std::string st = unescape_xml(get_attr(attrs, "scanType"));
                if (!st.empty()) check_mode("scan type", st, {}, -1);
                std::string fl = unescape_xml(get_attr(attrs, "filterLine"));
                if (!fl.empty() && is_all_ion_filter_sv(fl)) {
                    std::string ev = "All-ion scan filter: " + fl;
                    if (ev.size() > 300) ev.resize(300);
                    add_dia("all_ion", ev);
                }
            }
            spectra.push_back(std::move(sc));
            if (kind == 3) {
                emit_scan(spectra.back());
                spectra.pop_back();
            }
        } else if (tag == "precursor" && !spectra.empty()) {
            spectra.back().precursor_count += 1;
        }
    }

    void on_mzxml_precursor(const std::vector<XmlAttr>& attrs, std::string_view text) {
        if (frozen || spectra.empty()) return;
        spectra.back().precursor_count += 1;
        double w = 0.0;
        if (parse_double_strict(get_attr(attrs, "windowWideness"), w) && std::isfinite(w)) {
            spectra.back().width = w;
            spectra.back().has_width = true;
        }
        if (!text.empty()) {
            double pmz = 0.0;
            if (parse_double_strict(text, pmz) && std::isfinite(pmz)) {
                spectra.back().targets.push_back(pmz);
            }
        }
    }

    void on_close(std::string_view tag) {
        if (frozen) return;
        if (tag == "referenceableParamGroup") {
            groups[cur_group_id] = std::move(cur_group_params);
            in_group = false;
        } else if (tag == "scanWindow" && !spectra.empty()) {
            auto& sc = spectra.back();
            if (sc.has_scan_lo && sc.has_scan_hi && 0.0 <= sc.scan_lo && sc.scan_lo < sc.scan_hi) {
                sc.scan_ranges.push_back({sc.scan_lo, sc.scan_hi});
            }
            sc.has_scan_lo = sc.has_scan_hi = false;
        } else if ((is_mzml && tag == "spectrum") || (!is_mzml && tag == "scan")) {
            if (!spectra.empty()) {
                emit_scan(spectra.back());
                spectra.pop_back();
            }
        }
    }

    AcquisitionResult finalize(bool complete) {
        if (res.fallback_python) return res;
        std::string identity;
        for (const auto& s : manufacturers) { if (!identity.empty()) identity.push_back(' '); identity += s; }
        for (const auto& s : models) { if (!identity.empty()) identity.push_back(' '); identity += s; }
        static const std::pair<const char*, std::regex> VENDORS[] = {
            {"Thermo", std::regex("thermo|finnigan|orbitrap|exactive|\\bltq\\b", std::regex::icase | std::regex::optimize)},
            {"SCIEX", std::regex("sciex|applied biosystems|tripletof|qstar|qtrap", std::regex::icase | std::regex::optimize)},
            {"Agilent", std::regex("agilent|\\b65\\d\\d\\b.*(?:tof|q-tof)", std::regex::icase | std::regex::optimize)},
            {"Waters", std::regex("waters|synapt|xevo|q-tof ultima", std::regex::icase | std::regex::optimize)},
            {"Bruker", std::regex("bruker|micr[o0]tof|maxis|impact|tims", std::regex::icase | std::regex::optimize)},
            {"Shimadzu", std::regex("shimadzu|lcms[- ]?(?:90|80)|gcms[- ]?qp", std::regex::icase | std::regex::optimize)},
        };
        res.vendor = "unknown";
        for (const auto& kv : VENDORS) {
            if (std::regex_search(identity, kv.second)) {
                res.vendor = kv.first;
                break;
            }
        }
        for (const auto& m : models) {
            if (std::find(res.instrument_models.begin(), res.instrument_models.end(), m) == res.instrument_models.end())
                res.instrument_models.push_back(m);
        }

        int64_t ms1_count = res.ms_levels.count(1) ? res.ms_levels[1] : 0;
        bool all_rt_const = !ms1_rt_samples.empty();
        for (const auto& kv : ms1_rt_samples) {
            if (kv.second.size() > 1) { all_rt_const = false; break; }
        }

        if (!families.empty()) {
            res.mode = dda ? "mixed_dia" : "dia";
            res.confidence = "high";
        } else if (dda) {
            res.mode = "dda";
            res.confidence = "declared";
        } else if (res.non_ms_spectra_inspected > 0 && res.ms_levels.empty()) {
            res.mode = "non_ms_only";
            res.confidence = "observed";
        } else if (res.spectra_inspected == 0 && res.chromatograms_inspected > 0) {
            res.mode = "chromatogram_only";
            res.confidence = "observed";
        } else if (ms1_count >= 1 && ms1_with_rt == 0) {
            res.mode = "non_chromatographic";
            res.confidence = "observed";
            evidence.push_back("MS1 spectra have no retention time metadata");
        } else if (ms1_count >= 5 && !ms1_has_im && all_rt_const) {
            res.mode = "non_chromatographic";
            res.confidence = "observed";
            evidence.push_back("MS1 retention times are constant across all scans");
        } else if (res.ms_levels.size() == 1 && ms1_count > 0) {
            res.mode = "ms1_only";
            res.confidence = "observed";
        } else {
            res.mode = "unknown";
            res.confidence = "insufficient_metadata";
        }
        res.evidence = std::move(evidence);
        res.dia_families.assign(families.begin(), families.end());
        res.inspection_complete = complete;
        return res;
    }
};

AcquisitionResult inspect_acquisition_cpp(const std::string& path) {
    XmlStream xs(path);
    AcqTracker acq;
    bool root_seen = false;
    std::vector<SmallTag> tag_stack;
    tag_stack.reserve(32);
    std::string_view tag;
    std::vector<XmlAttr> attrs;
    std::string text_buf;

    while (true) {
        if (xs.is_mmap()) xs.release_up_to(xs.pos());
        int kind = xs.next_tag(tag, attrs);
        if (xs.fallback || acq.res.fallback_python) {
            acq.res.fallback_python = true;
            return acq.res;
        }
        if (kind == 0) break;

        if (kind == 1 || kind == 3) {
            std::string_view parent = tag_stack.empty() ? std::string_view{} : tag_stack.back().view();
            if (!root_seen) {
                if (tag == "mzML" || tag == "indexedmzML") acq.is_mzml = true;
                else if (tag == "mzXML" || tag == "msRun") acq.is_mzml = false;
                else throw std::runtime_error("Unexpected XML root tag: " + std::string(tag));
                root_seen = true;
            }
            if (kind == 1) tag_stack.emplace_back(tag);

            if (tag == "binary" && acq.is_mzml) {
                if (kind == 1) {
                    if (!xs.skip_element_content("binary")) {
                        if (xs.fallback) { acq.res.fallback_python = true; return acq.res; }
                        throw std::runtime_error("Premature end of data in tag binary");
                    }
                    tag_stack.pop_back();
                }
                continue;
            }
            if (tag == "peaks" && !acq.is_mzml) {
                if (kind == 1) {
                    if (!xs.skip_element_content("peaks")) {
                        if (xs.fallback) { acq.res.fallback_python = true; return acq.res; }
                        throw std::runtime_error("Premature end of data in tag peaks");
                    }
                    tag_stack.pop_back();
                }
                continue;
            }
            if (!acq.is_mzml && tag == "precursorMz") {
                if (kind == 1) {
                    if (!xs.capture_element_text("precursorMz", text_buf, 128)) {
                        if (xs.fallback) { acq.res.fallback_python = true; return acq.res; }
                        throw std::runtime_error("Premature end of precursorMz");
                    }
                    tag_stack.pop_back();
                    acq.on_mzxml_precursor(attrs, text_buf);
                } else {
                    acq.on_mzxml_precursor(attrs, {});
                }
            } else {
                acq.on_open_or_self(tag, kind, parent, attrs);
            }
            if (acq.detected_dia || acq.res.fallback_python) break;
        } else if (kind == 2) {
            if (tag_stack.empty() || tag_stack.back() != tag)
                throw std::runtime_error("Mismatched XML closing tag: " + std::string(tag));
            tag_stack.pop_back();
            acq.on_close(tag);
            if (acq.detected_dia) break;
        }
    }

    if (acq.res.fallback_python) return acq.res;
    bool complete = !acq.detected_dia;
    if (complete) {
        if (!root_seen) throw std::runtime_error("Acquisition metadata: empty XML document");
        if (!tag_stack.empty()) throw std::runtime_error("Premature end of XML document");
    }
    return acq.finalize(complete);
}

// ============================================================================
// Single-Pass Parallel Binary File Reader (mzML & mzXML)
// ============================================================================

struct RawBinaryArray {
    int kind = 0;        // 1=mz, 2=intensity
    int comp = 0;        // 0=none, 1=zlib
    int numpress = 0;    // 0=none, 1=linear, 2=pic, 3=slof
    bool numpress_zlib = false;
    int bits = 0;        // 32 or 64
    bool big_endian = false;
    bool has_encoded_len = false;
    int64_t encoded_len = 0;
    const char* raw_ptr = nullptr;  // zero-copy slice into mmap (valid until flush_batch)
    size_t raw_len = 0;
    std::string text;               // fallback owning buffer for gz streams

    const char* data() const { return raw_ptr ? raw_ptr : text.data(); }
    size_t size() const { return raw_ptr ? raw_len : text.size(); }
};

struct RawSpectrumJob {
    bool is_mzml = true;
    int level = 0;
    int64_t spec_idx = -1;
    std::string native_id;
    int8_t polarity = POL_UNKNOWN;
    double rt = std::numeric_limits<double>::quiet_NaN();
    bool has_rt = false;
    int8_t mode = -1;  // -1=None, 0=profile, 1=centroid
    bool inferred_repr = false;
    bool has_im_scan = false;
    bool has_im_array = false;
    bool has_drift = false;
    double drift_s = 0.0;
    bool has_acq_range = false;
    double acq_lo = std::numeric_limits<double>::quiet_NaN();
    double acq_hi = std::numeric_limits<double>::quiet_NaN();
    bool invalid_acq_range = false;
    int64_t expected_len = -1;
    // MS2 metadata
    int32_t precursor_count = 0;
    double precursor_mz = std::numeric_limits<double>::quiet_NaN();
    uint8_t precursor_mz_source = 0;
    double precursor_intensity = std::numeric_limits<double>::quiet_NaN();
    int32_t precursor_charge = 0;
    bool has_charge = false;
    std::string precursor_ref;
    double isolation_width = std::numeric_limits<double>::quiet_NaN();
    double isolation_target_mz = std::numeric_limits<double>::quiet_NaN();
    double isolation_lower_offset = std::numeric_limits<double>::quiet_NaN();
    double isolation_upper_offset = std::numeric_limits<double>::quiet_NaN();
    // Binary payloads
    std::vector<RawBinaryArray> arrays;  // mzML: up to 2; mzXML: 1 interleaved
    bool mzxml_has_peaks = false;
    bool inline_centroid_profile = false;
    bool drop_raw_profile = false;

    // Decoded outputs (written by worker thread)
    std::vector<double> mz;
    std::vector<double> intensity;
    bool has_prof_cache = false;
    bool has_preproc_cache = false;
    bool has_pilot_cache = false;
    bool raw_dropped = false;
    size_t raw_point_count = 0;
    double raw_obs_lo = std::numeric_limits<double>::quiet_NaN();
    double raw_obs_hi = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> prof_cmz;
    std::vector<double> prof_cy;
    std::vector<double> prof_cthr;
    std::vector<double> preproc_mz;
    std::vector<double> preproc_y;
    std::vector<double> preproc_thr;
    std::vector<double> pilot_mz;
    std::vector<double> pilot_y;
    std::vector<double> pilot_flags;
    std::vector<int64_t> pilot_counts;
    double fragment_intensity = std::numeric_limits<double>::quiet_NaN();
    double clean_fragment_intensity = std::numeric_limits<double>::quiet_NaN();
    int32_t peak_count = -1;
    int32_t informative_peak_count = -1;
    bool has_decoded_peaks = false;
    std::string error;
};

struct DecodeWorkerState {
    z_stream zs{};
    bool zs_init = false;
    std::vector<uint8_t> b64_buf;
    std::vector<uint8_t> z_buf;
    std::string clean_buf;
    ProfileScratch prof_sc;
    std::vector<double> tmp_mz, tmp_y, tmp_thr, tmp_km, tmp_ky;
    std::vector<double> tmp_est_thr, tmp_est_sc, tmp_kmz, tmp_kthr, tmp_vbuf;
    std::vector<size_t> tmp_keep, tmp_sel_idx, tmp_cuts;
    void* ld_decomp = nullptr;

    DecodeWorkerState() {
        if (inflateInit(&zs) != Z_OK) throw std::runtime_error("zlib inflateInit failed");
        zs_init = true;
        const auto& ld = LibdeflateAPI::get();
        if (ld.available) {
            ld_decomp = ld.alloc_decompressor();
        }
    }
    ~DecodeWorkerState() {
        if (ld_decomp) {
            LibdeflateAPI::get().free_decompressor(ld_decomp);
            ld_decomp = nullptr;
        }
        if (zs_init) inflateEnd(&zs);
    }
    DecodeWorkerState(const DecodeWorkerState&) = delete;
    DecodeWorkerState& operator=(const DecodeWorkerState&) = delete;
    DecodeWorkerState(DecodeWorkerState&& o) noexcept
        : zs(o.zs),
          zs_init(o.zs_init),
          b64_buf(std::move(o.b64_buf)),
          z_buf(std::move(o.z_buf)),
          clean_buf(std::move(o.clean_buf)),
          prof_sc(std::move(o.prof_sc)),
          tmp_mz(std::move(o.tmp_mz)),
          tmp_y(std::move(o.tmp_y)),
          tmp_thr(std::move(o.tmp_thr)),
          tmp_km(std::move(o.tmp_km)),
          tmp_ky(std::move(o.tmp_ky)),
          tmp_est_thr(std::move(o.tmp_est_thr)),
          tmp_est_sc(std::move(o.tmp_est_sc)),
          tmp_kmz(std::move(o.tmp_kmz)),
          tmp_kthr(std::move(o.tmp_kthr)),
          tmp_vbuf(std::move(o.tmp_vbuf)),
          tmp_keep(std::move(o.tmp_keep)),
          tmp_sel_idx(std::move(o.tmp_sel_idx)),
          tmp_cuts(std::move(o.tmp_cuts)),
          ld_decomp(o.ld_decomp) {
        o.zs_init = false;
        o.ld_decomp = nullptr;
    }

    void trim_oversized() {
        constexpr size_t LIM_BYTES = 16ULL << 20;
        constexpr size_t LIM_DOUBLES = LIM_BYTES / sizeof(double);
        if (b64_buf.capacity() > LIM_BYTES) std::vector<uint8_t>().swap(b64_buf);
        if (z_buf.capacity() > LIM_BYTES) std::vector<uint8_t>().swap(z_buf);
        if (clean_buf.capacity() > LIM_BYTES) std::string().swap(clean_buf);
        if (tmp_mz.capacity() > LIM_DOUBLES) std::vector<double>().swap(tmp_mz);
        if (tmp_y.capacity() > LIM_DOUBLES) std::vector<double>().swap(tmp_y);
        if (tmp_thr.capacity() > LIM_DOUBLES) std::vector<double>().swap(tmp_thr);
        if (tmp_est_thr.capacity() > LIM_DOUBLES) std::vector<double>().swap(tmp_est_thr);
        if (tmp_est_sc.capacity() > LIM_DOUBLES) std::vector<double>().swap(tmp_est_sc);
    }
};

static void decode_one_job(RawSpectrumJob& job, const ReadOptions& opts, DecodeWorkerState& ws) {
    auto& zs = ws.zs;
    auto& b64_buf = ws.b64_buf;
    auto& z_buf = ws.z_buf;
    auto& clean_buf = ws.clean_buf;
    try {
        bool is_ms1 = (job.level == 1);
        bool is_ms2 = (job.level == 2);
        if (is_ms2 && !opts.decode_ms2 && !opts.sum_ms2) return;

        bool profile = is_ms1 ? (job.mode == 0 || job.inferred_repr) : (job.mode == 0);

        if (job.is_mzml) {
            if (job.expected_len < 0) throw std::runtime_error("Missing or invalid defaultArrayLength");
            bool got_mz = false, got_int = false;
            for (const auto& arr : job.arrays) {
                std::vector<double>& target = (arr.kind == 1) ? job.mz : job.intensity;
                if (arr.kind == 1) {
                    if (got_mz) throw std::runtime_error("Duplicate mzML m/z array");
                    got_mz = true;
                } else if (arr.kind == 2) {
                    if (got_int) throw std::runtime_error("Duplicate mzML intensity array");
                    got_int = true;
                } else continue;

                if (!decode_base64_clean(arr.data(), arr.size(), b64_buf, clean_buf))
                    throw std::runtime_error("Invalid base64 binary payload");
                if (job.expected_len == 0 && b64_buf.empty()) {
                    if (arr.has_encoded_len && arr.encoded_len != 0)
                        throw std::runtime_error("Empty mzML binary payload has nonzero encodedLength");
                    target.clear();
                    continue;
                }
                const uint8_t* raw = b64_buf.data();
                size_t raw_n = b64_buf.size();
                if (arr.comp == 1 || (arr.numpress != 0 && arr.numpress_zlib)) {
                    size_t exp_b = 0;
                    if (arr.numpress == 0 && (arr.bits == 32 || arr.bits == 64) && job.expected_len > 0) {
                        size_t elem_b = static_cast<size_t>(arr.bits / 8);
                        if (static_cast<uint64_t>(job.expected_len) <= std::numeric_limits<size_t>::max() / elem_b) {
                            exp_b = static_cast<size_t>(job.expected_len) * elem_b;
                        }
                    }
                    zlib_inflate_reuse(zs, ws.ld_decomp, raw, raw_n, exp_b, z_buf);
                    raw = z_buf.data();
                    raw_n = z_buf.size();
                }
                if (arr.numpress != 0) {
                    decode_numpress_cpp(arr.numpress, raw, raw_n, job.expected_len, target);
                } else if (arr.bits == 32) {
                    if (raw_n % 4 != 0) throw std::runtime_error("Invalid 32-bit binary array length");
                    size_t cnt = raw_n / 4;
                    target.resize(cnt);
                    const float* fp = reinterpret_cast<const float*>(raw);
                    for (size_t i = 0; i < cnt; ++i) target[i] = static_cast<double>(fp[i]);
                } else if (arr.bits == 64) {
                    if (raw_n % 8 != 0) throw std::runtime_error("Invalid 64-bit binary array length");
                    size_t cnt = raw_n / 8;
                    target.resize(cnt);
                    std::memcpy(target.data(), raw, raw_n);
                } else {
                    throw std::runtime_error("mzML arrays require one 32-bit or 64-bit floating-point type");
                }
                if (static_cast<int64_t>(target.size()) != job.expected_len)
                    throw std::runtime_error("Binary array length does not match defaultArrayLength");
            }
            if (job.expected_len > 0 && (!got_mz || !got_int))
                throw std::runtime_error("Missing m/z or intensity array");
        } else {
            // mzXML interleaved peaks
            if (job.expected_len < 0) throw std::runtime_error("Missing or invalid peaksCount");
            if (!job.mzxml_has_peaks) {
                if (job.expected_len > 0) throw std::runtime_error("Missing mzXML peaks");
            } else {
                const auto& arr = job.arrays[0];
                const char* ad = arr.data();
                size_t as = arr.size();
                bool empty_txt = true;
                for (size_t ci = 0; ci < as; ++ci) {
                    if (!std::isspace(static_cast<unsigned char>(ad[ci]))) { empty_txt = false; break; }
                }
                if (job.expected_len == 0 && empty_txt) {
                    job.mz.clear();
                    job.intensity.clear();
                } else {
                    if (!decode_base64_clean(ad, as, b64_buf, clean_buf))
                        throw std::runtime_error("Invalid base64 mzXML peaks");
                    const uint8_t* raw = b64_buf.data();
                    size_t raw_n = b64_buf.size();
                    size_t stride = (arr.bits == 32) ? 4 : 8;
                    if (static_cast<uint64_t>(job.expected_len) > std::numeric_limits<size_t>::max() / (2 * stride))
                        throw std::runtime_error("mzXML peaksCount overflow");
                    size_t expected_total_bytes = static_cast<size_t>(job.expected_len) * 2 * stride;
                    if (arr.comp == 1) {
                        zlib_inflate_reuse(zs, ws.ld_decomp, raw, raw_n, expected_total_bytes, z_buf);
                        raw = z_buf.data();
                        raw_n = z_buf.size();
                    }
                    if (raw_n != expected_total_bytes)
                        throw std::runtime_error("mzXML binary array length does not match peaksCount");
                    size_t cnt = static_cast<size_t>(job.expected_len);
                    job.mz.resize(cnt);
                    job.intensity.resize(cnt);
                    if (arr.bits == 32) {
                        if (arr.big_endian) {
                            for (size_t i = 0; i < cnt; ++i) {
                                uint32_t u0, u1;
                                std::memcpy(&u0, raw + 8 * i, 4);
                                std::memcpy(&u1, raw + 8 * i + 4, 4);
                                u0 = bswap32(u0); u1 = bswap32(u1);
                                float f0, f1;
                                std::memcpy(&f0, &u0, 4); std::memcpy(&f1, &u1, 4);
                                job.mz[i] = static_cast<double>(f0);
                                job.intensity[i] = static_cast<double>(f1);
                            }
                        } else {
                            const float* fp = reinterpret_cast<const float*>(raw);
                            for (size_t i = 0; i < cnt; ++i) {
                                job.mz[i] = static_cast<double>(fp[2 * i]);
                                job.intensity[i] = static_cast<double>(fp[2 * i + 1]);
                            }
                        }
                    } else {
                        if (arr.big_endian) {
                            for (size_t i = 0; i < cnt; ++i) {
                                job.mz[i] = unpack_be_f64(raw + 16 * i);
                                job.intensity[i] = unpack_be_f64(raw + 16 * i + 8);
                            }
                        } else {
                            const double* dp = reinterpret_cast<const double*>(raw);
                            for (size_t i = 0; i < cnt; ++i) {
                                job.mz[i] = dp[2 * i];
                                job.intensity[i] = dp[2 * i + 1];
                            }
                        }
                    }
                }
            }
        }

        normalize_arrays_cpp(job.mz, job.intensity, profile);

        if (is_ms1 && job.inline_centroid_profile) {
            job.raw_point_count = job.mz.size();
            if (!job.mz.empty()) {
                job.raw_obs_lo = job.mz.front();
                job.raw_obs_hi = job.mz.back();
            }
            profile_baseline_bins_cpp(
                job.mz.data(), job.intensity.data(), job.mz.size(), opts.noise_window_da,
                ws.prof_sc.base_raw, &ws.prof_sc.bin_scratch
            );
            if (job.drop_raw_profile && opts.inline_profile_postfilter) {
                centroid_profile_cpp(
                    job.mz.data(), job.intensity.data(), ws.prof_sc.base_raw.data(), ws.prof_sc.base_raw.data(),
                    job.mz.size(), opts.profile_min_points, opts.profile_gap_factor,
                    ws.tmp_mz, ws.tmp_y, ws.tmp_thr, &ws.prof_sc
                );
                if (opts.inline_pilot_prep) {
                    prepare_pilot_scan_centroids_cpp(
                        ws.tmp_mz.data(), ws.tmp_y.data(), ws.tmp_mz.size(),
                        opts.tuning_mz_breaks, opts.tuning_peak_limit,
                        opts.tuning_search_da, opts.tuning_search_ppm,
                        job.pilot_mz, job.pilot_y, job.pilot_flags, job.pilot_counts,
                        ws.tmp_sel_idx, ws.tmp_cuts, ws.tmp_vbuf
                    );
                    job.has_pilot_cache = true;
                }
                if (job.rt >= 0.0 && job.rt <= 600000.0) {
                    filter_profile_centroids_cpp(
                        ws.tmp_mz.data(), ws.tmp_y.data(), ws.tmp_thr.data(), ws.tmp_mz.size(),
                        opts.noise_estimator, opts.noise_window_da, opts.noise_fraction,
                        opts.noise_min_neighbors, opts.min_intensity, opts.noise_sigma,
                        opts.noise_iterations, opts.noise_clip_sigma, opts.centroid_mz_tolerance_da,
                        job.preproc_mz, job.preproc_y, job.preproc_thr,
                        ws.tmp_est_thr, ws.tmp_est_sc, ws.tmp_kmz, ws.tmp_ky, ws.tmp_kthr
                    );
                    job.has_preproc_cache = true;
                }
                std::vector<double>().swap(job.mz);
                std::vector<double>().swap(job.intensity);
                job.raw_dropped = true;
            } else {
                centroid_profile_cpp(
                    job.mz.data(), job.intensity.data(), ws.prof_sc.base_raw.data(), ws.prof_sc.base_raw.data(),
                    job.mz.size(), opts.profile_min_points, opts.profile_gap_factor,
                    job.prof_cmz, job.prof_cy, job.prof_cthr, &ws.prof_sc
                );
                job.has_prof_cache = true;
                if (job.drop_raw_profile) {
                    std::vector<double>().swap(job.mz);
                    std::vector<double>().swap(job.intensity);
                    job.raw_dropped = true;
                }
            }
        }

        if (is_ms2) {
            if (job.has_im_array && opts.im_collapse) {
                collapse_duplicate_mz_cpp(job.mz, job.intensity);
            }
            if (opts.do_preprocess_ms2 && opts.decode_ms2) {
                // Inline preprocess_ms2 matching upstream_adapter.preprocess_ms2 + MS2Collector pruning
                if (job.mode == 0 && static_cast<int>(job.mz.size()) >= opts.profile_min_points) {
                    profile_baseline_bins_cpp(
                        job.mz.data(), job.intensity.data(), job.mz.size(), opts.noise_window_da,
                        ws.prof_sc.base_raw, &ws.prof_sc.bin_scratch
                    );
                    centroid_profile_cpp(
                        job.mz.data(), job.intensity.data(), ws.prof_sc.base_raw.data(), ws.prof_sc.base_raw.data(),
                        job.mz.size(), opts.profile_min_points, opts.profile_gap_factor,
                        ws.tmp_mz, ws.tmp_y, ws.tmp_thr, &ws.prof_sc
                    );
                    job.mz.swap(ws.tmp_mz);
                    job.intensity.swap(ws.tmp_y);
                }
                double max_y = 0.0;
                for (double v : job.intensity) if (v > max_y) max_y = v;
                double cutoff = std::max(opts.ms2_min_intensity, max_y * opts.ms2_relative_intensity);
                size_t w = 0;
                for (size_t i = 0; i < job.mz.size(); ++i) {
                    if (job.mz[i] > 0.0 && job.mz[i] < 100000.0 && job.intensity[i] > cutoff) {
                        job.mz[w] = job.mz[i];
                        job.intensity[w] = job.intensity[i];
                        ++w;
                    }
                }
                job.mz.resize(w);
                job.intensity.resize(w);
                if (opts.centroid_mz_tolerance_da > 0.0 && job.mz.size() > 1) {
                    merge_centroids_cpp(job.mz.data(), job.intensity.data(), nullptr,
                                        job.mz.size(), opts.centroid_mz_tolerance_da, ws.tmp_mz, ws.tmp_y, ws.tmp_thr);
                    job.mz.swap(ws.tmp_mz);
                    job.intensity.swap(ws.tmp_y);
                }
                double fsum = pairwise_sum_f64(job.intensity.data(), job.intensity.size());
                if (!std::isfinite(fsum)) throw std::runtime_error("MS2 summed fragment intensity overflow");
                job.fragment_intensity = fsum;
                job.peak_count = static_cast<int32_t>(job.mz.size());
                {
                    bool has_cut = std::isfinite(job.precursor_mz) && job.precursor_mz > 0.0;
                    double cut = has_cut ? (job.precursor_mz - 1.6) : std::numeric_limits<double>::infinity();
                    ws.tmp_y.clear();
                    double cmax = 0.0;
                    for (size_t i = 0; i < job.mz.size(); ++i) {
                        if (job.mz[i] < cut && job.intensity[i] > 0.0) {
                            ws.tmp_y.push_back(job.intensity[i]);
                            if (job.intensity[i] > cmax) cmax = job.intensity[i];
                        }
                    }
                    double csum = ws.tmp_y.empty() ? 0.0 : pairwise_sum_f64(ws.tmp_y.data(), ws.tmp_y.size());
                    int32_t icnt = 0;
                    if (cmax > 0.0) {
                        double fl = 0.01 * cmax;
                        for (double vy : ws.tmp_y) {
                            if (vy >= fl) ++icnt;
                        }
                    }
                    job.clean_fragment_intensity = csum;
                    job.informative_peak_count = icnt;
                }
                if (!opts.retain_ms2_peaks) {
                    std::vector<double>().swap(job.mz);
                    std::vector<double>().swap(job.intensity);
                    job.has_decoded_peaks = false;
                } else {
                    // ISF pruning
                    if (!job.mz.empty() && (opts.isf_min_relative_intensity > 0.0 ||
                        (opts.isf_max_peaks > 0 && static_cast<int>(job.mz.size()) > opts.isf_max_peaks))) {
                        double pmax = 0.0;
                        for (double v : job.intensity) if (v > pmax) pmax = v;
                        double rel_cut = pmax * opts.isf_min_relative_intensity;
                        ws.tmp_keep.clear();
                        if (ws.tmp_keep.capacity() < job.mz.size()) ws.tmp_keep.reserve(job.mz.size());
                        for (size_t i = 0; i < job.mz.size(); ++i) {
                            if (job.intensity[i] >= rel_cut) ws.tmp_keep.push_back(i);
                        }
                        if (opts.isf_max_peaks > 0 && static_cast<int>(ws.tmp_keep.size()) > opts.isf_max_peaks) {
                            std::stable_sort(ws.tmp_keep.begin(), ws.tmp_keep.end(), [&](size_t a, size_t b) {
                                return job.intensity[a] > job.intensity[b];
                            });
                            ws.tmp_keep.resize(static_cast<size_t>(opts.isf_max_peaks));
                            std::sort(ws.tmp_keep.begin(), ws.tmp_keep.end());
                        }
                        ws.tmp_km.resize(ws.tmp_keep.size());
                        ws.tmp_ky.resize(ws.tmp_keep.size());
                        for (size_t i = 0; i < ws.tmp_keep.size(); ++i) {
                            ws.tmp_km[i] = job.mz[ws.tmp_keep[i]];
                            ws.tmp_ky[i] = job.intensity[ws.tmp_keep[i]];
                        }
                        job.mz.swap(ws.tmp_km);
                        job.intensity.swap(ws.tmp_ky);
                    }
                    job.has_decoded_peaks = true;
                }
            } else {
                double fsum = pairwise_sum_f64(job.intensity.data(), job.intensity.size());
                if (!std::isfinite(fsum)) throw std::runtime_error("MS2 summed fragment intensity overflow");
                job.fragment_intensity = fsum;
                if (opts.decode_ms2) {
                    job.peak_count = static_cast<int32_t>(job.mz.size());
                    {
                        bool has_cut = std::isfinite(job.precursor_mz) && job.precursor_mz > 0.0;
                        double cut = has_cut ? (job.precursor_mz - 1.6) : std::numeric_limits<double>::infinity();
                        ws.tmp_y.clear();
                        double cmax = 0.0;
                        for (size_t i = 0; i < job.mz.size(); ++i) {
                            if (job.mz[i] < cut && job.intensity[i] > 0.0) {
                                ws.tmp_y.push_back(job.intensity[i]);
                                if (job.intensity[i] > cmax) cmax = job.intensity[i];
                            }
                        }
                        double csum = ws.tmp_y.empty() ? 0.0 : pairwise_sum_f64(ws.tmp_y.data(), ws.tmp_y.size());
                        int32_t icnt = 0;
                        if (cmax > 0.0) {
                            double fl = 0.01 * cmax;
                            for (double vy : ws.tmp_y) {
                                if (vy >= fl) ++icnt;
                            }
                        }
                        job.clean_fragment_intensity = csum;
                        job.informative_peak_count = icnt;
                    }
                    if (opts.retain_ms2_peaks) {
                        job.has_decoded_peaks = true;
                    } else {
                        std::vector<double>().swap(job.mz);
                        std::vector<double>().swap(job.intensity);
                        job.has_decoded_peaks = false;
                    }
                } else {
                    std::vector<double>().swap(job.mz);
                    std::vector<double>().swap(job.intensity);
                    job.has_decoded_peaks = false;
                }
            }
        }
        // Release raw base64 strings immediately inside thread!
        job.arrays.clear();
        job.arrays.shrink_to_fit();
        ws.trim_oversized();
    } catch (const std::exception& e) {
        job.error = e.what();
    }
}

// ============================================================================
// IM Frame Buffer, IM Profile Detector, Unlabelled MS1 Detector
// ============================================================================

struct EmittedItem {
    bool is_ms2 = false;
    // MS1 fields
    double rt = 0.0;
    std::vector<double> mz;
    std::vector<double> intensity;
    int8_t polarity = POL_UNKNOWN;
    std::string native_id;
    bool centroided = true;
    int64_t spec_idx = -1;
    double acq_lo = std::numeric_limits<double>::quiet_NaN();
    double acq_hi = std::numeric_limits<double>::quiet_NaN();
    bool invalid_acq = false;
    int32_t im_scans = 0;
    bool im_array_collapsed = false;
    bool im_profile_inferred = false;
    bool inferred_repr = false;
    std::vector<std::string> collapsed_native_ids;
    bool has_drift = false;
    double drift_s = 0.0;
    bool has_prof_cache = false;
    bool has_preproc_cache = false;
    bool has_pilot_cache = false;
    bool raw_dropped = false;
    size_t raw_point_count = 0;
    double raw_obs_lo = std::numeric_limits<double>::quiet_NaN();
    double raw_obs_hi = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> prof_cmz;
    std::vector<double> prof_cy;
    std::vector<double> prof_cthr;
    std::vector<double> preproc_mz;
    std::vector<double> preproc_y;
    std::vector<double> preproc_thr;
    std::vector<double> pilot_mz;
    std::vector<double> pilot_y;
    std::vector<double> pilot_flags;
    std::vector<int64_t> pilot_counts;
    // MS2 fields
    MS2RecordRec ms2_rec;
};

static int count_profile_shoulders_cpp(
    const double* mz, const double* intensity, size_t n,
    double max_step_da, double max_ratio, double max_span_da
) {
    if (n < 5) return 0;
    std::vector<size_t> maxima;
    maxima.reserve(n / 4 + 1);
    for (size_t i = 1; i + 1 < n; ++i) {
        if (intensity[i] > intensity[i - 1] && intensity[i] > intensity[i + 1]) maxima.push_back(i);
    }
    if (maxima.empty()) return 0;
    size_t count = std::min<size_t>(maxima.size(), 32);
    if (maxima.size() > count) {
        std::nth_element(maxima.begin(), maxima.begin() + (maxima.size() - count), maxima.end(),
                         [&](size_t a, size_t b) { return intensity[a] < intensity[b]; });
        maxima.erase(maxima.begin(), maxima.end() - static_cast<ptrdiff_t>(count));
    }
    int hits = 0;
    for (size_t apex : maxima) {
        if (apex < 2 || apex + 2 >= n) continue;
        double l = intensity[apex - 2], il = intensity[apex - 1], pk = intensity[apex],
               ir = intensity[apex + 1], r = intensity[apex + 2];
        if (!(pk > il && il > l && pk > ir && ir > r)) continue;
        double d0 = mz[apex - 1] - mz[apex - 2];
        double d1 = mz[apex] - mz[apex - 1];
        double d2 = mz[apex + 1] - mz[apex];
        double d3 = mz[apex + 2] - mz[apex + 1];
        double smin = std::min(std::min(d0, d1), std::min(d2, d3));
        double smax = std::max(std::max(d0, d1), std::max(d2, d3));
        double ssum = d0 + d1 + d2 + d3;
        if (smin > 0.0 && smax <= max_ratio * smin &&
            (max_step_da <= 0.0 || smax <= max_step_da) && ssum <= max_span_da) {
            ++hits;
        }
    }
    return hits;
}

struct IMFrameBufCpp {
    double rt = 0.0, max_rt = 0.0;
    int8_t polarity = POL_UNKNOWN;
    std::string native_id;
    std::vector<std::string> native_ids;
    std::unordered_set<std::string> native_id_set;
    bool centroided = true;
    bool inferred_repr = false;
    int64_t spec_idx = -1;
    bool has_acq = false;
    double acq_lo = std::numeric_limits<double>::quiet_NaN();
    double acq_hi = std::numeric_limits<double>::quiet_NaN();
    bool invalid_acq = false;
    bool has_im_array = false;
    bool has_drift = false;
    double first_drift = 0.0, last_drift = 0.0;
    std::vector<std::vector<double>> mz_parts;
    std::vector<std::vector<double>> int_parts;

    void init(EmittedItem& sc) {
        rt = max_rt = sc.rt;
        polarity = sc.polarity;
        native_id = sc.native_id;
        native_ids.clear();
        native_id_set.clear();
        if (!sc.native_id.empty()) {
            native_ids.push_back(sc.native_id);
            native_id_set.insert(sc.native_id);
        }
        centroided = sc.centroided;
        inferred_repr = sc.inferred_repr;
        spec_idx = sc.spec_idx;
        has_acq = std::isfinite(sc.acq_lo) && std::isfinite(sc.acq_hi);
        acq_lo = sc.acq_lo;
        acq_hi = sc.acq_hi;
        invalid_acq = sc.invalid_acq;
        has_im_array = sc.im_array_collapsed;
        has_drift = sc.has_drift;
        first_drift = last_drift = sc.drift_s;
        mz_parts.clear();
        int_parts.clear();
        mz_parts.push_back(std::move(sc.mz));
        int_parts.push_back(std::move(sc.intensity));
    }

    bool matches(const EmittedItem& sc) const {
        if (sc.polarity != polarity) return false;
        if (sc.rt == rt) return true;
        if (has_drift && sc.has_drift && sc.drift_s > last_drift &&
            std::abs((sc.rt - sc.drift_s) - (rt - first_drift)) <= 1e-3) {
            return true;
        }
        return false;
    }

    void add(EmittedItem& sc) {
        if (sc.centroided != centroided)
            throw std::runtime_error("Ion-mobility MS1 frame mixes centroid and profile spectra");
        if (!sc.native_id.empty()) {
            native_ids.push_back(sc.native_id);
            native_id_set.insert(sc.native_id);
        }
        if (sc.rt > max_rt) max_rt = sc.rt;
        inferred_repr = inferred_repr || sc.inferred_repr;
        has_im_array = has_im_array || sc.im_array_collapsed;
        invalid_acq = invalid_acq || sc.invalid_acq;
        if (sc.has_drift) last_drift = sc.drift_s;
        if (std::isfinite(sc.acq_lo) && std::isfinite(sc.acq_hi)) {
            if (!has_acq) {
                acq_lo = sc.acq_lo;
                acq_hi = sc.acq_hi;
                has_acq = true;
            } else {
                if (sc.acq_lo < acq_lo) acq_lo = sc.acq_lo;
                if (sc.acq_hi > acq_hi) acq_hi = sc.acq_hi;
            }
        }
        mz_parts.push_back(std::move(sc.mz));
        int_parts.push_back(std::move(sc.intensity));
    }

    EmittedItem collapse() {
        EmittedItem out;
        out.is_ms2 = false;
        out.rt = rt;
        out.polarity = polarity;
        out.native_id = std::move(native_id);
        out.centroided = centroided;
        out.spec_idx = spec_idx;
        out.acq_lo = acq_lo;
        out.acq_hi = acq_hi;
        out.invalid_acq = invalid_acq;
        out.im_scans = static_cast<int32_t>(mz_parts.size());
        out.im_array_collapsed = has_im_array;
        out.inferred_repr = inferred_repr;
        if (native_ids.size() > 1) out.collapsed_native_ids = std::move(native_ids);

        std::vector<size_t> non_empty;
        size_t total_n = 0;
        for (size_t i = 0; i < mz_parts.size(); ++i) {
            if (!mz_parts[i].empty()) {
                non_empty.push_back(i);
                total_n += mz_parts[i].size();
            }
        }
        if (non_empty.empty()) {
            return out;
        }
        if (non_empty.size() == 1) {
            out.mz = std::move(mz_parts[non_empty[0]]);
            out.intensity = std::move(int_parts[non_empty[0]]);
            collapse_duplicate_mz_cpp(out.mz, out.intensity);
            return out;
        }
        bool has_smin = false;
        double smin_da = std::numeric_limits<double>::infinity();
        double smin_sq = std::numeric_limits<double>::infinity();
        if (!centroided) {
            for (size_t idx : non_empty) {
                const auto& part = mz_parts[idx];
                if (part.size() >= 2) {
                    has_smin = true;
                    for (size_t j = 1; j < part.size(); ++j) {
                        double da = part[j] - part[j - 1];
                        double sq = std::sqrt(part[j]) - std::sqrt(part[j - 1]);
                        if (da < smin_da) smin_da = da;
                        if (sq < smin_sq) smin_sq = sq;
                    }
                }
            }
        }
        // Merge & sort
        std::vector<std::pair<double, double>> pairs;
        pairs.reserve(total_n);
        for (size_t idx : non_empty) {
            const auto& pm = mz_parts[idx];
            const auto& py = int_parts[idx];
            for (size_t j = 0; j < pm.size(); ++j) pairs.emplace_back(pm[j], py[j]);
        }
        std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        out.mz.reserve(total_n);
        out.intensity.reserve(total_n);
        for (const auto& kv : pairs) {
            if (!out.mz.empty() && kv.first == out.mz.back()) {
                out.intensity.back() += kv.second;
                if (!std::isfinite(out.intensity.back()))
                    throw std::runtime_error("Intensity overflow while collapsing ion-mobility frame");
            } else {
                out.mz.push_back(kv.first);
                out.intensity.push_back(kv.second);
            }
        }
        if (!centroided && out.mz.size() > 1 && has_smin) {
            double mmin_da = std::numeric_limits<double>::infinity();
            double mmin_sq = std::numeric_limits<double>::infinity();
            for (size_t j = 1; j < out.mz.size(); ++j) {
                double da = out.mz[j] - out.mz[j - 1];
                double sq = std::sqrt(out.mz[j]) - std::sqrt(out.mz[j - 1]);
                if (da < mmin_da) mmin_da = da;
                if (sq < mmin_sq) mmin_sq = sq;
            }
            bool shifted = (mmin_da < 0.75 * smin_da) && (mmin_sq < 0.75 * smin_sq);
            if (!shifted) {
                for (size_t idx : non_empty) {
                    const auto& part = mz_parts[idx];
                    if (part.size() < 3) continue;
                    // Linear two-pointer scan over sorted out.mz: O(N) instead of O(N log N)!
                    size_t n_out = out.mz.size();
                    const double* om = out.mz.data();
                    size_t p_prev = static_cast<size_t>(std::lower_bound(om, om + n_out, part[0]) - om);
                    size_t p_cur = p_prev;
                    while (p_cur < n_out && om[p_cur] < part[1]) ++p_cur;
                    size_t p_next = p_cur;
                    for (size_t j = 1; j + 1 < part.size(); ++j) {
                        while (p_next < n_out && om[p_next] < part[j + 1]) ++p_next;
                        double dl = part[j] - part[j - 1];
                        double dr = part[j + 1] - part[j];
                        if (std::max(dl, dr) <= 1.25 * std::min(dl, dr)) {
                            if ((p_cur - p_prev) > 1 || (p_next - p_cur) > 1) {
                                shifted = true;
                                break;
                            }
                        }
                        p_prev = p_cur;
                        p_cur = p_next;
                    }
                    if (shifted) break;
                }
            }
            if (shifted) {
                throw std::runtime_error(
                    "Profile ion-mobility MS1 scans do not share a common m/z grid "
                    "and cannot be collapsed without resampling"
                );
            }
        }
        return out;
    }
};

struct ProfileDetectorCpp {
    bool is_im_mode = false;  // true = _IMProfileDetector, false = _UnlabelledMS1Detector
    bool active = true;
    bool decided = false;
    bool inferred_profile = false;
    int frames_seen = 0;
    int frames_with_hit = 0;
    int total_hits = 0;
    int ms1_buffered = 0;
    size_t buffered_bytes = 0;
    std::vector<EmittedItem> buffer;

    bool decide() const {
        if (is_im_mode) {
            return (total_hits >= 4 && frames_with_hit >= 2) ||
                   (frames_with_hit == 1 && total_hits >= 8);
        }
        return (total_hits >= 4 && frames_with_hit >= 2) ||
               (frames_with_hit == 1 && total_hits >= 4);
    }

    void apply(EmittedItem& it) const {
        if (it.is_ms2) return;
        if (is_im_mode) {
            if (inferred_profile && it.im_scans > 0 && it.centroided) {
                it.centroided = false;
                it.im_profile_inferred = true;
            }
        } else {
            if (it.inferred_repr) {
                if (inferred_profile) {
                    it.centroided = false;
                } else {
                    it.centroided = true;
                    size_t w = 0;
                    for (size_t i = 0; i < it.intensity.size(); ++i) {
                        if (it.intensity[i] > 0.0) {
                            it.mz[w] = it.mz[i];
                            it.intensity[w] = it.intensity[i];
                            ++w;
                        }
                    }
                    it.mz.resize(w);
                    it.intensity.resize(w);
                }
            }
        }
    }

    template <typename EmitFn>
    void drain(EmitFn&& emit) {
        auto items = std::move(buffer);
        buffer.clear();
        ms1_buffered = 0;
        buffered_bytes = 0;
        for (auto& it : items) {
            apply(it);
            emit(std::move(it));
        }
    }

    template <typename EmitFn>
    void push(EmittedItem&& it, EmitFn&& emit) {
        if (!active || decided) {
            if (active) apply(it);
            emit(std::move(it));
            return;
        }
        bool match = !it.is_ms2 && (is_im_mode ? (it.im_scans > 0 && it.centroided) : it.inferred_repr);
        if (match) {
            if (it.mz.size() >= 5) {
                int hits = is_im_mode
                               ? count_profile_shoulders_cpp(it.mz.data(), it.intensity.data(), it.mz.size(), 0.02, 1.25, 1.0)
                               : count_profile_shoulders_cpp(it.mz.data(), it.intensity.data(), it.mz.size(), 0.0, 1.5, 1.0);
                ++frames_seen;
                total_hits += hits;
                if (hits > 0) ++frames_with_hit;
            }
            ++ms1_buffered;
            buffered_bytes += (it.mz.size() + it.intensity.size()) * sizeof(double);
            buffer.push_back(std::move(it));
            int early_frames = is_im_mode ? 3 : 2;
            if (total_hits >= 8 && frames_with_hit >= early_frames) {
                inferred_profile = true;
                decided = true;
                drain(emit);
            } else if (frames_seen == 0 && buffer.size() >= 64) {
                drain(emit);
            } else if (frames_seen >= 16 || buffered_bytes >= (16ULL << 20) ||
                       (frames_seen > 0 && ms1_buffered >= 128)) {
                inferred_profile = decide();
                decided = true;
                drain(emit);
            }
            return;
        }
        if (!buffer.empty()) {
            buffered_bytes += (it.mz.size() + it.intensity.size()) * sizeof(double);
            buffer.push_back(std::move(it));
            if (frames_seen == 0 && buffer.size() >= 64) {
                drain(emit);
            } else if (buffered_bytes >= (16ULL << 20) || buffer.size() >= 8192) {
                inferred_profile = decide();
                decided = true;
                drain(emit);
            }
            return;
        }
        emit(std::move(it));
    }

    template <typename EmitFn>
    void flush(EmitFn&& emit) {
        if (!active) return;
        if (!decided) {
            inferred_profile = decide();
            decided = true;
        }
        drain(emit);
    }
};

// ============================================================================
// Helper: parse mzML CV terms for spectrum/scan/binaryDataArray
// ============================================================================

struct CvMap {
    struct Entry {
        int acc_num = -1;
        std::string acc;
        std::string val;
        std::string unit;
        std::string name;
    };
    std::vector<Entry> entries;
    void clear() { entries.clear(); }
    void set_sv(std::string_view acc, std::string_view val, std::string_view unit, std::string_view name) {
        int anum = fast_ms_acc(acc);
        for (auto& e : entries) {
            if (anum >= 0 ? (e.acc_num == anum) : (e.acc == acc)) {
                e.val.assign(val.data(), val.size());
                e.unit.assign(unit.data(), unit.size());
                e.name.assign(name.data(), name.size());
                return;
            }
        }
        Entry e;
        e.acc_num = anum;
        e.acc.assign(acc.data(), acc.size());
        e.val.assign(val.data(), val.size());
        e.unit.assign(unit.data(), unit.size());
        e.name.assign(name.data(), name.size());
        entries.push_back(std::move(e));
    }
    const Entry* find_entry(const char* acc) const {
        std::string_view sv(acc);
        int anum = fast_ms_acc(sv);
        if (anum >= 0) {
            for (const auto& e : entries) if (e.acc_num == anum) return &e;
            return nullptr;
        }
        for (const auto& e : entries) if (e.acc == sv) return &e;
        return nullptr;
    }
    bool has(const char* acc) const { return find_entry(acc) != nullptr; }
    std::string val(const char* acc) const {
        const auto* e = find_entry(acc);
        return e ? e->val : std::string{};
    }
    std::string unit(const char* acc) const {
        const auto* e = find_entry(acc);
        return e ? e->unit : std::string{};
    }
    void merge_missing(const CvMap& o) {
        for (const auto& oe : o.entries) {
            bool found = false;
            for (const auto& e : entries) {
                if (oe.acc_num >= 0 ? (e.acc_num == oe.acc_num) : (e.acc == oe.acc)) {
                    found = true;
                    break;
                }
            }
            if (!found) entries.push_back(oe);
        }
    }
    void merge_overwrite(const CvMap& o) {
        for (const auto& oe : o.entries) {
            set_sv(oe.acc, oe.val, oe.unit, oe.name);
        }
    }
};

static double mzml_time_factor(const std::string& unit_raw) {
    if (unit_raw == "UO:0000010") return 1.0;
    if (unit_raw == "UO:0000031") return 60.0;
    if (unit_raw == "UO:0000032") return 3600.0;
    if (unit_raw == "UO:0000028") return 0.001;
    std::string u = to_lower_ascii(unit_raw);
    if (u == "second") return 1.0;
    if (u == "minute") return 60.0;
    if (u == "hour") return 3600.0;
    if (u == "millisecond") return 0.001;
    throw std::runtime_error("Missing or unsupported scan time unit: " + unit_raw);
}

static bool has_finite_cv(const CvMap& p, const char* acc, double& out_val) {
    const auto* e = p.find_entry(acc);
    if (!e) return false;
    const std::string& s = e->val;
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    if (a == b) return false;
    double v = 0.0;
    if (!parse_double_strict(std::string_view(s.data() + a, b - a), v))
        throw std::runtime_error("Invalid spectrum metadata number: " + s);
    if (std::isnan(v)) return false;
    if (!std::isfinite(v)) throw std::runtime_error("Invalid spectrum metadata number: " + s);
    out_val = v;
    return true;
}

static int8_t cv_polarity(const CvMap& p) {
    bool pos = p.has("MS:1000130");
    bool neg = p.has("MS:1000129");
    if (pos && neg) throw std::runtime_error("Conflicting positive and negative polarity metadata");
    return pos ? POL_POSITIVE : (neg ? POL_NEGATIVE : POL_UNKNOWN);
}

static bool mzml_time_cv(const CvMap& p, bool required, double& out_rt) {
    const char* acc = p.has("MS:1000016") ? "MS:1000016" : (p.has("MS:1000894") ? "MS:1000894" : nullptr);
    if (!acc) {
        if (required) throw std::runtime_error("MS1 spectrum has no scan start time");
        return false;
    }
    double val = 0.0;
    if (!parse_double_strict(p.val(acc), val))
        throw std::runtime_error("Invalid scan start time");
    out_rt = val * mzml_time_factor(p.unit(acc));
    return true;
}

static bool mzml_drift_cv(const CvMap& p, double& out_s) {
    double v = 0.0;
    if (!has_finite_cv(p, "MS:1002476", v)) return false;
    std::string u = p.unit("MS:1002476");
    double f = 0.0;
    if (u.empty() || u == "UO:0000028") f = 0.001;
    else if (u == "UO:0000010") f = 1.0;
    else if (u == "UO:0000029") f = 1e-6;
    else {
        std::string ul = to_lower_ascii(u);
        if (ul == "millisecond") f = 0.001;
        else if (ul == "second") f = 1.0;
        else if (ul == "microsecond") f = 1e-6;
        else return false;
    }
    out_s = v * f;
    return true;
}

static std::unique_ptr<DecodedFile> read_file_core(
    const std::string& path,
    const ReadOptions& opts,
    AcqTracker* acq_ptr,
    const std::string* dia_policy,
    std::string* out_read_error,
    bool* out_need_reread_no_drop,
    bool* out_need_reread_ms1_only,
    bool* out_acq_complete
) {
    auto out = std::make_unique<DecodedFile>();
    out->spill_bytes = opts.ms1_spill_bytes;
    out->temp_dir = opts.temp_dir;
    out->ms1.data.configure(2, opts.ms1_spill_bytes, opts.temp_dir, "mcx_ms1_");
    out->ms2_peaks.configure(2, opts.ms1_spill_bytes, opts.temp_dir, "mcx_ms2_");
    out->profile_cache.data.configure(3, opts.ms1_spill_bytes, opts.temp_dir, "mcx_prof_");
    out->preproc_cache.data.configure(3, opts.ms1_spill_bytes, opts.temp_dir, "mcx_pre_");
    out->pilot_cache.data.configure(3, opts.ms1_spill_bytes, opts.temp_dir, "mcx_plt_");
    XmlStream xs(path);

    bool is_mzml = false;
    bool root_seen = false;
    std::vector<SmallTag> tag_stack;
    tag_stack.reserve(32);

    std::unordered_map<std::string, CvMap> groups;
    bool in_group = false;
    std::string cur_group_id;
    CvMap cur_group_cv;

    int8_t file_mode = -1;  // mzML fileContent mode
    bool has_file_mode_raw = false;
    std::string file_mode_raw;  // mzXML global dataProcessing centroided
    bool effective_include_ms2 = opts.include_ms2;
    bool speculative_ms1_only = false;
    bool dropped_any_raw_profile = false;
    bool any_ms2_seen = false;
    bool any_im_seen = false;
    bool decode_aborted = false;
    bool read_error_from_ms2 = false;
    bool all_prof_cached = opts.inline_profile_centroid;
    bool any_prof_scan = false;
    bool any_preproc_scan = false;
    bool any_pilot_scan = false;
    const size_t pilot_n_regions = opts.tuning_mz_breaks.size() + 1;

    if (out_acq_complete) *out_acq_complete = true;

    // Detectors & IM frame buffers (preserve Python dict insertion order across polarities)
    std::unordered_map<int8_t, IMFrameBufCpp> im_frames;
    std::vector<int8_t> im_pol_order;
    std::unordered_map<int8_t, std::vector<EmittedItem>> deferred_ms2;
    ProfileDetectorCpp unlabelled_det;
    unlabelled_det.is_im_mode = false;
    unlabelled_det.active = (opts.infer_ms1_representation && !opts.assume_centroid);
    ProfileDetectorCpp im_det;
    im_det.is_im_mode = true;
    im_det.active = opts.im_collapse;

    int32_t last_ms1_pos = -1, last_ms1_neg = -1, last_ms1_unk = -1;
    size_t next_cursor_pos = 0, next_cursor_neg = 0, next_cursor_unk = 0;

    // Batch parallel decode queue + persistent worker pool
    const int pool_threads = std::max(1, opts.decode_threads);
    FixedThreadPool decode_pool(pool_threads);
    std::vector<DecodeWorkerState> worker_states(static_cast<size_t>(pool_threads));
    ProfileScratch commit_prof_sc;
    std::vector<double> commit_cmz, commit_cy, commit_cthr;

    std::vector<RawSpectrumJob> batch;
    size_t batch_payload_bytes = 0;
    size_t batch_est_points = 0;
    const size_t BATCH_MAX_ITEMS = 128;
    const size_t BATCH_MAX_BYTES = 32ULL << 20;
    const size_t BATCH_MAX_EST_POINTS =
        std::max<size_t>(4000000ULL, static_cast<size_t>(pool_threads) * 1000000ULL);

    auto handle_read_error = [&](const std::string& msg, bool from_ms2) {
        if (!acq_ptr) throw std::runtime_error(msg);
        if (!decode_aborted) {
            decode_aborted = true;
            read_error_from_ms2 = from_ms2;
            if (out_read_error && out_read_error->empty()) *out_read_error = msg;
            batch.clear();
            batch_payload_bytes = 0;
            batch_est_points = 0;
        }
    };

    auto on_dia_detected = [&]() -> bool {
        if (!dia_policy || *dia_policy != "process") {
            if (out_acq_complete) *out_acq_complete = false;
            return true;
        }
        acq_ptr->frozen = true;
        if (out_acq_complete) *out_acq_complete = false;
        effective_include_ms2 = false;
        if ((decode_aborted && read_error_from_ms2) ||
            (any_ms2_seen && (any_im_seen || !unlabelled_det.buffer.empty() || !im_det.buffer.empty()))) {
            if (out_need_reread_ms1_only) *out_need_reread_ms1_only = true;
            decode_aborted = true;
            batch.clear();
            batch_payload_bytes = 0;
            batch_est_points = 0;
            return true;
        }
        deferred_ms2.clear();
        out->ms2.clear();
        out->ms2_peaks.clear();
        out->ms2_peaks.configure(2, opts.ms1_spill_bytes, opts.temp_dir, "mcx_ms2_");
        if (!batch.empty()) {
            std::vector<RawSpectrumJob> kept;
            kept.reserve(batch.size());
            size_t kept_bytes = 0;
            size_t kept_pts = 0;
            for (auto& j : batch) {
                if (j.level != 2) {
                    for (const auto& a : j.arrays) kept_bytes += a.size();
                    if (j.expected_len > 0) kept_pts += static_cast<size_t>(j.expected_len);
                    kept.push_back(std::move(j));
                }
            }
            batch.swap(kept);
            batch_payload_bytes = kept_bytes;
            batch_est_points = kept_pts;
        }
        return false;
    };

    auto commit_final = [&](EmittedItem&& it) {
        if (it.is_ms2) {
            if (!effective_include_ms2) return;
            if (std::isfinite(it.ms2_rec.rt) && it.ms2_rec.rt < 0.0)
                throw std::runtime_error("Invalid retention time in scan " + it.ms2_rec.native_id);
            it.ms2_rec.prev_ms1_pos = last_ms1_pos;
            it.ms2_rec.prev_ms1_neg = last_ms1_neg;
            it.ms2_rec.prev_ms1_unk = last_ms1_unk;
            if (it.ms2_rec.has_peaks && opts.retain_ms2_peaks) {
                it.ms2_rec.peak_rec_idx = static_cast<int32_t>(out->ms2_peaks.n_records());
                out->ms2_peaks.append(it.mz.data(), it.intensity.data(), nullptr, it.mz.size());
            } else {
                it.ms2_rec.peak_rec_idx = -1;
            }
            out->ms2.push_back(std::move(it.ms2_rec));
        } else {
            if (!std::isfinite(it.rt) || it.rt < 0.0)
                throw std::runtime_error("Invalid retention time in scan " + it.native_id);
            // Drop empty zero-RT MS1 placeholder scans emitted mid-run by some
            // vendor converters (e.g. Shimadzu LCMS-IT-TOF).
            int32_t prev_same_pol =
                (it.polarity == POL_POSITIVE) ? last_ms1_pos :
                ((it.polarity == POL_NEGATIVE) ? last_ms1_neg : last_ms1_unk);
            if (prev_same_pol >= 0 && it.rt == 0.0 && it.mz.empty() &&
                (!it.raw_dropped || it.raw_point_count == 0)) {
                return;
            }
            int32_t cur_idx = static_cast<int32_t>(out->ms1.n_scans());
            if (it.polarity == POL_POSITIVE) {
                last_ms1_pos = cur_idx;
                for (size_t k = next_cursor_pos; k < out->ms2.size(); ++k) out->ms2[k].next_ms1_pos = cur_idx;
                next_cursor_pos = out->ms2.size();
            } else if (it.polarity == POL_NEGATIVE) {
                last_ms1_neg = cur_idx;
                for (size_t k = next_cursor_neg; k < out->ms2.size(); ++k) out->ms2[k].next_ms1_neg = cur_idx;
                next_cursor_neg = out->ms2.size();
            } else {
                last_ms1_unk = cur_idx;
                for (size_t k = next_cursor_unk; k < out->ms2.size(); ++k) out->ms2[k].next_ms1_unk = cur_idx;
                next_cursor_unk = out->ms2.size();
            }
            out->ms1.append_scan(
                it.mz.data(), it.intensity.data(), it.mz.size(),
                it.rt, it.polarity, it.centroided, it.spec_idx,
                it.acq_lo, it.acq_hi, it.invalid_acq,
                it.im_scans, it.im_array_collapsed, it.im_profile_inferred, it.inferred_repr,
                std::move(it.native_id), std::move(it.collapsed_native_ids),
                opts.ms1_spill_bytes, opts.temp_dir,
                it.raw_dropped, it.raw_point_count, it.raw_obs_lo, it.raw_obs_hi
            );
            if (opts.inline_profile_postfilter) {
                if (it.has_preproc_cache) {
                    out->preproc_cache.data.append(
                        it.preproc_mz.data(), it.preproc_y.data(), it.preproc_thr.data(), it.preproc_mz.size()
                    );
                    out->preproc_cache.has_scan.push_back(1);
                    any_preproc_scan = true;
                } else {
                    out->preproc_cache.data.append(nullptr, nullptr, nullptr, 0);
                    out->preproc_cache.has_scan.push_back(0);
                }
                if (opts.inline_pilot_prep) {
                    if (it.has_pilot_cache) {
                        out->pilot_cache.data.append(
                            it.pilot_mz.data(), it.pilot_y.data(), it.pilot_flags.data(), it.pilot_mz.size()
                        );
                        out->pilot_cache.sel_counts.insert(
                            out->pilot_cache.sel_counts.end(), it.pilot_counts.begin(), it.pilot_counts.end()
                        );
                        out->pilot_cache.has_scan.push_back(1);
                        any_pilot_scan = true;
                    } else {
                        out->pilot_cache.data.append(nullptr, nullptr, nullptr, 0);
                        out->pilot_cache.sel_counts.insert(
                            out->pilot_cache.sel_counts.end(), pilot_n_regions, 0
                        );
                        out->pilot_cache.has_scan.push_back(0);
                    }
                }
            }
            if (it.raw_dropped && !it.has_prof_cache) {
                if (all_prof_cached) {
                    all_prof_cached = false;
                    out->profile_cache.clear();
                }
            } else if (opts.inline_profile_centroid && all_prof_cached) {
                if (!it.centroided) {
                    any_prof_scan = true;
                    if (it.has_prof_cache) {
                        out->profile_cache.data.append(
                            it.prof_cmz.data(), it.prof_cy.data(), it.prof_cthr.data(), it.prof_cmz.size()
                        );
                    } else {
                        profile_baseline_bins_cpp(
                            it.mz.data(), it.intensity.data(), it.mz.size(), opts.noise_window_da,
                            commit_prof_sc.base_raw, &commit_prof_sc.bin_scratch
                        );
                        centroid_profile_cpp(
                            it.mz.data(), it.intensity.data(), commit_prof_sc.base_raw.data(),
                            commit_prof_sc.base_raw.data(), it.mz.size(),
                            opts.profile_min_points, opts.profile_gap_factor,
                            commit_cmz, commit_cy, commit_cthr, &commit_prof_sc
                        );
                        out->profile_cache.data.append(
                            commit_cmz.data(), commit_cy.data(), commit_cthr.data(), commit_cmz.size()
                        );
                    }
                } else {
                    out->profile_cache.data.append(nullptr, nullptr, nullptr, 0);
                }
            }
        }
    };

    auto push_detectors = [&](EmittedItem&& it) {
        unlabelled_det.push(std::move(it), [&](EmittedItem&& mid) {
            im_det.push(std::move(mid), commit_final);
        });
    };

    auto flush_im_pol = [&](int8_t pol) {
        auto it = im_frames.find(pol);
        if (it != im_frames.end()) {
            EmittedItem collapsed = it->second.collapse();
            im_frames.erase(it);
            im_pol_order.erase(std::remove(im_pol_order.begin(), im_pol_order.end(), pol), im_pol_order.end());
            push_detectors(std::move(collapsed));
            auto dit = deferred_ms2.find(pol);
            if (dit != deferred_ms2.end()) {
                auto list = std::move(dit->second);
                deferred_ms2.erase(dit);
                for (auto& ms2_it : list) push_detectors(std::move(ms2_it));
            }
        }
    };

    auto flush_all_im = [&]() {
        std::vector<int8_t> pols = im_pol_order;
        for (int8_t pol : pols) flush_im_pol(pol);
    };

    auto flush_batch = [&]() {
        if (batch.empty() || decode_aborted) {
            batch.clear();
            batch_payload_bytes = 0;
            batch_est_points = 0;
            return;
        }
        int nthreads = std::max(1, std::min<int>(pool_threads, static_cast<int>(batch.size())));
        // Avoid thread wake overhead on tiny MS2 batches (< 64 KB total payload)
        if (nthreads == 1 || batch_payload_bytes < 65536) {
            for (auto& job : batch) decode_one_job(job, opts, worker_states[0]);
        } else {
            size_t avg_bytes = batch_payload_bytes / std::max<size_t>(1, batch.size());
            size_t chunk = (avg_bytes < 4096) ? std::max<size_t>(1, std::min<size_t>(16, batch.size() / static_cast<size_t>(nthreads * 2))) : 1;
            std::atomic<size_t> next_idx{0};
            decode_pool.run(nthreads, [&](int wid) {
                auto& ws = worker_states[static_cast<size_t>(wid)];
                while (true) {
                    size_t i0 = next_idx.fetch_add(chunk, std::memory_order_relaxed);
                    if (i0 >= batch.size()) break;
                    size_t i1 = std::min(batch.size(), i0 + chunk);
                    for (size_t idx = i0; idx < i1; ++idx) {
                        decode_one_job(batch[idx], opts, ws);
                    }
                }
            });
        }
        // Commit in deterministic acquisition order
        for (auto& job : batch) {
            if (!job.error.empty()) {
                handle_read_error(job.error, job.level == 2);
                return;
            }
            try {
                if (job.level == 2) {
                    if (!effective_include_ms2) continue;
                    EmittedItem it;
                    it.is_ms2 = true;
                    it.mz = std::move(job.mz);
                    it.intensity = std::move(job.intensity);
                    auto& r = it.ms2_rec;
                    r.rt = job.has_rt ? job.rt : std::numeric_limits<double>::quiet_NaN();
                    r.native_id = std::move(job.native_id);
                    r.spectrum_index = job.spec_idx;
                    r.scan_number = extract_scan_number(r.native_id);
                    r.polarity = job.polarity;
                    r.precursor_mz = job.precursor_mz;
                    r.precursor_intensity = job.precursor_intensity;
                    r.precursor_charge = job.precursor_charge;
                    r.has_charge = job.has_charge;
                    r.precursor_ref = std::move(job.precursor_ref);
                    r.isolation_width = job.isolation_width;
                    r.isolation_target_mz = job.isolation_target_mz;
                    r.isolation_lower_offset = job.isolation_lower_offset;
                    r.isolation_upper_offset = job.isolation_upper_offset;
                    r.precursor_count = job.precursor_count;
                    r.precursor_mz_source = job.precursor_mz_source;
                    r.centroided = job.mode;
                    r.fragment_intensity = job.fragment_intensity;
                    r.clean_fragment_intensity = job.clean_fragment_intensity;
                    r.peak_count = job.peak_count;
                    r.informative_peak_count = job.informative_peak_count;
                    r.has_peaks = job.has_decoded_peaks;

                    if (im_frames.empty()) {
                        push_detectors(std::move(it));
                    } else {
                        bool has_tpol = false;
                        int8_t tpol = POL_UNKNOWN;
                        if (im_frames.count(r.polarity)) {
                            has_tpol = true;
                            tpol = r.polarity;
                        } else if (r.polarity == POL_UNKNOWN && im_frames.size() == 1) {
                            has_tpol = true;
                            tpol = im_frames.begin()->first;
                        }
                        bool defer = false;
                        if (has_tpol) {
                            const auto& fr = im_frames[tpol];
                            if (!r.precursor_ref.empty() && fr.native_id_set.count(r.precursor_ref)) {
                                defer = true;
                            } else if (std::isfinite(r.rt)) {
                                if (r.rt == fr.rt || (r.rt - fr.max_rt >= 0.0 && r.rt - fr.max_rt <= 0.05) ||
                                    (fr.has_drift && (r.rt - (fr.rt - fr.first_drift)) >= 0.0 &&
                                     (r.rt - (fr.rt - fr.first_drift)) <= 0.25)) {
                                    defer = true;
                                }
                            }
                        }
                        if (defer) {
                            deferred_ms2[tpol].push_back(std::move(it));
                        } else {
                            if (has_tpol) flush_im_pol(tpol);
                            push_detectors(std::move(it));
                        }
                    }
                } else if (job.level == 1) {
                    EmittedItem it;
                    it.is_ms2 = false;
                    it.rt = job.rt;
                    it.mz = std::move(job.mz);
                    it.intensity = std::move(job.intensity);
                    it.polarity = job.polarity;
                    it.native_id = std::move(job.native_id);
                    it.centroided = (job.mode != 0);
                    it.spec_idx = job.spec_idx;
                    it.acq_lo = job.acq_lo;
                    it.acq_hi = job.acq_hi;
                    it.invalid_acq = job.invalid_acq_range;
                    bool is_im = job.has_im_scan || job.has_im_array;
                    it.im_scans = is_im ? 1 : 0;
                    it.im_array_collapsed = job.has_im_array;
                    it.inferred_repr = job.inferred_repr;
                    it.has_drift = job.has_drift;
                    it.drift_s = job.drift_s;
                    it.has_prof_cache = job.has_prof_cache;
                    it.has_preproc_cache = job.has_preproc_cache;
                    it.has_pilot_cache = job.has_pilot_cache;
                    it.raw_dropped = job.raw_dropped;
                    it.raw_point_count = job.raw_point_count;
                    it.raw_obs_lo = job.raw_obs_lo;
                    it.raw_obs_hi = job.raw_obs_hi;
                    it.prof_cmz = std::move(job.prof_cmz);
                    it.prof_cy = std::move(job.prof_cy);
                    it.prof_cthr = std::move(job.prof_cthr);
                    it.preproc_mz = std::move(job.preproc_mz);
                    it.preproc_y = std::move(job.preproc_y);
                    it.preproc_thr = std::move(job.preproc_thr);
                    it.pilot_mz = std::move(job.pilot_mz);
                    it.pilot_y = std::move(job.pilot_y);
                    it.pilot_flags = std::move(job.pilot_flags);
                    it.pilot_counts = std::move(job.pilot_counts);

                    if (is_im) {
                        if (!std::isfinite(it.rt) || it.rt < 0.0)
                            throw std::runtime_error("Invalid retention time in scan " + it.native_id);
                        auto fit = im_frames.find(it.polarity);
                        if (fit != im_frames.end() && fit->second.matches(it)) {
                            fit->second.add(it);
                        } else {
                            if (fit != im_frames.end()) flush_im_pol(it.polarity);
                            im_frames[it.polarity].init(it);
                            im_pol_order.push_back(it.polarity);
                        }
                    } else {
                        if (im_frames.count(it.polarity)) flush_im_pol(it.polarity);
                        push_detectors(std::move(it));
                    }
                }
            } catch (const std::exception& e) {
                handle_read_error(e.what(), job.level == 2);
                return;
            }
        }
        batch.clear();
        batch_payload_bytes = 0;
        batch_est_points = 0;
    };

    // State for mzML spectrum parsing
    int64_t spec_counter = 0;
    bool in_file_content = false;
    CvMap file_content_cv;

    bool in_spectrum = false;
    std::string sp_native_id;
    int64_t sp_default_len = -1;
    CvMap sp_cv;
    bool in_scan = false;
    CvMap scan_merged_cv;
    CvMap cur_scan_cv;
    bool in_scan_window = false;
    CvMap cur_window_cv;
    std::vector<std::pair<double, double>> sp_acq_ranges;
    bool sp_invalid_acq = false;

    bool in_precursor = false;
    int sp_precursor_count = 0;
    int sp_selected_ion_count = 0;
    std::string sp_prec_ref;
    bool in_isolation_win = false;
    CvMap sp_iso_cv;
    bool in_selected_ion = false;
    CvMap sp_sel_cv;

    bool in_bda = false;
    CvMap cur_bda_cv;
    bool cur_bda_has_enc = false;
    int64_t cur_bda_enc = 0;
    std::vector<RawBinaryArray> sp_arrays;
    bool sp_has_im_array = false;

    // State for mzXML nested scan parsing
    struct MzXmlScanState {
        std::string native_id;
        std::string raw_level;
        bool has_level = false;
        int8_t polarity = POL_UNKNOWN;
        std::string flag;
        bool has_flag = false;
        std::string rt_str;
        int64_t peaks_count = -1;
        std::string start_mz, end_mz;
        int64_t spec_idx = -1;
        bool emitted = false;
        struct Prec {
            std::string text;
            std::string intensity;
            std::string scan_num;
            std::string width;
            std::string charge;
        };
        std::vector<Prec> precursors;
    };
    std::vector<MzXmlScanState> mzxml_stack;

    auto enqueue_mzxml = [&](MzXmlScanState& st, bool has_peaks, RawBinaryArray* peaks_arr) {
        if (decode_aborted) return;
        bool is_lv2 = false;
        try {
            if (!st.has_level) throw std::runtime_error("mzXML scan has no MS level");
            if (st.raw_level.empty()) return;
            int64_t lv = 0;
            if (!parse_int64_strict(st.raw_level, lv)) throw std::runtime_error("Invalid mzXML msLevel");
            is_lv2 = (lv == 2);
            if (lv == 1 && !opts.include_ms1) return;
            if (lv == 2 && !effective_include_ms2) return;
            if (lv == 2 && !opts.ms2_index_filter.empty() &&
                opts.ms2_index_filter.find(st.spec_idx) == opts.ms2_index_filter.end()) {
                return;
            }
            if (lv != 1 && lv != 2) return;
            if (lv == 2) {
                any_ms2_seen = true;
                if (dropped_any_raw_profile) {
                    if (out_need_reread_no_drop) *out_need_reread_no_drop = true;
                    decode_aborted = true;
                    batch.clear();
                    batch_payload_bytes = 0;
                    batch_est_points = 0;
                    return;
                }
            }

            RawSpectrumJob job;
            job.is_mzml = false;
            job.level = static_cast<int>(lv);
            job.spec_idx = st.spec_idx;
            job.native_id = st.native_id;
            job.polarity = st.polarity;
            job.expected_len = st.peaks_count;
            if (st.has_flag) {
                if (st.flag == "1" || st.flag == "true") job.mode = 1;
                else if (st.flag == "0" || st.flag == "false") job.mode = 0;
                else throw std::runtime_error("Invalid centroided value: " + st.flag);
            } else if (has_file_mode_raw) {
                if (file_mode_raw == "1" || file_mode_raw == "true") job.mode = 1;
                else if (file_mode_raw == "0" || file_mode_raw == "false") job.mode = 0;
                else throw std::runtime_error("Invalid centroided value: " + file_mode_raw);
            } else {
                job.mode = -1;
            }
            if (lv == 1) {
                job.inferred_repr = (job.mode == -1 && opts.infer_ms1_representation && !opts.assume_centroid);
                if (job.mode == -1 && !opts.assume_centroid && !job.inferred_repr)
                    throw std::runtime_error("Unknown centroid status in MS1 spectrum " + job.native_id);
                job.rt = parse_mzxml_duration(st.rt_str);
                job.has_rt = true;
                if (!st.start_mz.empty() || !st.end_mz.empty()) {
                    double lo = 0.0, hi = 0.0;
                    if (parse_double_strict(st.start_mz, lo) && parse_double_strict(st.end_mz, hi) &&
                        std::isfinite(lo) && std::isfinite(hi) && 0.0 <= lo && lo < hi) {
                        job.acq_lo = lo; job.acq_hi = hi; job.has_acq_range = true;
                    } else {
                        job.invalid_acq_range = true;
                    }
                }
                if (opts.inline_profile_centroid && job.mode == 0) {
                    job.inline_centroid_profile = true;
                    if (opts.drop_raw_profile_if_no_ms2 && !effective_include_ms2) {
                        job.drop_raw_profile = true;
                        dropped_any_raw_profile = true;
                    }
                }
            } else {
                if (!st.rt_str.empty()) {
                    job.rt = parse_mzxml_duration(st.rt_str);
                    job.has_rt = true;
                }
                job.precursor_count = static_cast<int32_t>(st.precursors.size());
                if (st.precursors.size() == 1) {
                    const auto& pr = st.precursors[0];
                    double v = 0.0; bool hv = false;
                    optional_number(pr.text, true, true, v, hv);
                    if (hv) { job.precursor_mz = v; job.precursor_mz_source = 1; }
                    optional_number(pr.intensity, false, true, v, hv);
                    if (hv) job.precursor_intensity = v;
                    job.precursor_ref = pr.scan_num;
                    optional_number(pr.width, false, true, v, hv);
                    if (hv) job.isolation_width = v;
                    if (!pr.charge.empty()) {
                        int64_t ch = 0;
                        if (!parse_int64_strict(pr.charge, ch)) throw std::runtime_error("Invalid precursorCharge");
                        ch = std::max<int64_t>(std::numeric_limits<int32_t>::min() + 1, std::min<int64_t>(std::numeric_limits<int32_t>::max(), ch));
                        job.precursor_charge = static_cast<int32_t>(ch);
                        job.has_charge = true;
                    }
                }
            }
            job.mzxml_has_peaks = has_peaks;
            if (has_peaks && peaks_arr) {
                batch_payload_bytes += peaks_arr->size();
                job.arrays.push_back(std::move(*peaks_arr));
            }
            if (job.expected_len > 0) batch_est_points += static_cast<size_t>(job.expected_len);
            batch.push_back(std::move(job));
            if (batch.size() >= BATCH_MAX_ITEMS || batch_payload_bytes >= BATCH_MAX_BYTES ||
                batch_est_points >= BATCH_MAX_EST_POINTS) {
                flush_batch();
            }
        } catch (const std::exception& e) {
            handle_read_error(e.what(), is_lv2);
        }
    };

    auto add_cv_to = [&](CvMap& target, const std::vector<XmlAttr>& attrs) {
        std::string_view acc = get_attr(attrs, "accession");
        std::string_view val = get_attr(attrs, "value");
        std::string_view uacc = get_attr(attrs, "unitAccession");
        if (uacc.empty()) uacc = get_attr(attrs, "unitName");
        std::string_view name = get_attr(attrs, "name");
        if (acc.find('&') == std::string_view::npos &&
            val.find('&') == std::string_view::npos &&
            uacc.find('&') == std::string_view::npos &&
            name.find('&') == std::string_view::npos) {
            target.set_sv(acc, val, uacc, name);
        } else {
            target.set_sv(unescape_xml(acc), unescape_xml(val), unescape_xml(uacc), unescape_xml(name));
        }
    };

    auto apply_group_ref = [&](CvMap& target, const std::vector<XmlAttr>& attrs) {
        std::string ref = unescape_xml(get_attr(attrs, "ref"));
        auto it = groups.find(ref);
        if (it == groups.end()) throw std::runtime_error("Unresolved referenceableParamGroup: " + ref);
        target.merge_overwrite(it->second);
    };

    auto finish_mzml_spectrum = [&]() {
        if (decode_aborted) return;
        bool is_lv2 = false;
        try {
            int64_t sidx = spec_counter++;
            // Check NON_MS_SPECTRUM_TERMS
            if (sp_cv.has("MS:1000804") || sp_cv.has("MS:1000805") || sp_cv.has("MS:1000806")) return;
            if (!sp_cv.has("MS:1000511")) throw std::runtime_error("mzML spectrum has no MS level");
            int64_t lv = 0;
            if (!parse_int64_strict(sp_cv.val("MS:1000511"), lv)) throw std::runtime_error("Invalid MS level");
            is_lv2 = (lv == 2);
            if (lv == 1 && !opts.include_ms1) return;
            if (lv == 2 && !effective_include_ms2) return;
            if (lv == 2 && !opts.ms2_index_filter.empty() &&
                opts.ms2_index_filter.find(sidx) == opts.ms2_index_filter.end()) {
                return;
            }
            if (lv != 1 && lv != 2) return;
            if (lv == 2) {
                any_ms2_seen = true;
                if (dropped_any_raw_profile) {
                    if (out_need_reread_no_drop) *out_need_reread_no_drop = true;
                    decode_aborted = true;
                    batch.clear();
                    batch_payload_bytes = 0;
                    batch_est_points = 0;
                    return;
                }
            }

            RawSpectrumJob job;
            job.is_mzml = true;
            job.level = static_cast<int>(lv);
            job.spec_idx = sidx;
            job.native_id = std::move(sp_native_id);
            job.expected_len = sp_default_len;
            job.polarity = cv_polarity(sp_cv);
            job.has_im_array = sp_has_im_array;

            if (sp_cv.has("MS:1000128")) job.mode = 0;
            else if (sp_cv.has("MS:1000127")) job.mode = 1;
            else if (lv == 1) job.mode = file_mode;
            else job.mode = -1;

            if (lv == 1) {
                job.inferred_repr = (job.mode == -1 && opts.infer_ms1_representation && !opts.assume_centroid);
                if (job.mode == -1 && !opts.assume_centroid && !job.inferred_repr)
                    throw std::runtime_error("Unknown centroid status in MS1 spectrum " + job.native_id);
                double dummy = 0.0;
                bool has_faims = has_finite_cv(sp_cv, "MS:1001581", dummy) || has_finite_cv(scan_merged_cv, "MS:1001581", dummy);
                if (has_faims)
                    throw std::runtime_error("FAIMS-resolved MS1 scans (MS:1001581) cannot be collapsed across compensation voltages");
                bool has_im = has_finite_cv(scan_merged_cv, "MS:1002476", dummy) || has_finite_cv(scan_merged_cv, "MS:1002815", dummy);
                if (has_im || sp_has_im_array) any_im_seen = true;
                if ((has_im || sp_has_im_array) && !opts.im_collapse)
                    throw std::runtime_error("Ion-mobility-resolved MS1 scans must be collapsed before extraction");
                job.has_im_scan = has_im;
                if (has_im) {
                    job.has_drift = mzml_drift_cv(scan_merged_cv, job.drift_s);
                }
                job.has_rt = mzml_time_cv(scan_merged_cv, true, job.rt);
                if (!sp_acq_ranges.empty()) {
                    double lo = sp_acq_ranges[0].first, hi = sp_acq_ranges[0].second;
                    for (const auto& p : sp_acq_ranges) {
                        if (p.first < lo) lo = p.first;
                        if (p.second > hi) hi = p.second;
                    }
                    job.acq_lo = lo; job.acq_hi = hi; job.has_acq_range = true;
                }
                job.invalid_acq_range = sp_invalid_acq;
                if (opts.inline_profile_centroid && job.mode == 0 && !has_im && !sp_has_im_array) {
                    job.inline_centroid_profile = true;
                    if (opts.drop_raw_profile_if_no_ms2 && (!effective_include_ms2 || speculative_ms1_only)) {
                        job.drop_raw_profile = true;
                        dropped_any_raw_profile = true;
                    }
                }
            } else {
                job.has_rt = mzml_time_cv(scan_merged_cv, false, job.rt);
                job.precursor_count = std::max(sp_precursor_count, sp_selected_ion_count);
                if (job.precursor_count == 1) {
                    job.precursor_ref = std::move(sp_prec_ref);
                    double lo = 0.0, hi = 0.0, iso_tgt = 0.0;
                    bool hlo = false, hhi = false, h_iso_tgt = false;
                    if (sp_iso_cv.has("MS:1000828")) optional_number(sp_iso_cv.val("MS:1000828"), false, true, lo, hlo);
                    if (sp_iso_cv.has("MS:1000829")) optional_number(sp_iso_cv.val("MS:1000829"), false, true, hi, hhi);
                    if (sp_iso_cv.has("MS:1000827")) optional_number(sp_iso_cv.val("MS:1000827"), true, true, iso_tgt, h_iso_tgt);
                    if (hlo) job.isolation_lower_offset = lo;
                    if (hhi) job.isolation_upper_offset = hi;
                    if (h_iso_tgt) job.isolation_target_mz = iso_tgt;
                    if (hlo && hhi) job.isolation_width = lo + hi;
                    double pmz = 0.0; bool hpmz = false;
                    if (sp_sel_cv.has("MS:1000744")) optional_number(sp_sel_cv.val("MS:1000744"), true, true, pmz, hpmz);
                    if (hpmz) {
                        job.precursor_mz = pmz;
                        job.precursor_mz_source = 1;
                    } else if (std::isfinite(job.isolation_width) && h_iso_tgt) {
                        job.precursor_mz = iso_tgt;
                        job.precursor_mz_source = 2;
                    }
                    double pint = 0.0; bool hpint = false;
                    if (sp_sel_cv.has("MS:1000042")) optional_number(sp_sel_cv.val("MS:1000042"), false, true, pint, hpint);
                    if (hpint) job.precursor_intensity = pint;
                    if (sp_sel_cv.has("MS:1000041")) {
                        std::string chs = sp_sel_cv.val("MS:1000041");
                        if (!chs.empty()) {
                            int64_t ch = 0;
                            if (!parse_int64_strict(chs, ch)) throw std::runtime_error("Invalid precursor charge");
                            ch = std::max<int64_t>(std::numeric_limits<int32_t>::min() + 1, std::min<int64_t>(std::numeric_limits<int32_t>::max(), ch));
                            job.precursor_charge = static_cast<int32_t>(ch);
                            job.has_charge = true;
                        }
                    }
                }
            }
            for (const auto& a : sp_arrays) batch_payload_bytes += a.size();
            if (job.expected_len > 0) batch_est_points += static_cast<size_t>(job.expected_len);
            job.arrays = std::move(sp_arrays);
            batch.push_back(std::move(job));
            if (batch.size() >= BATCH_MAX_ITEMS || batch_payload_bytes >= BATCH_MAX_BYTES ||
                batch_est_points >= BATCH_MAX_EST_POINTS) {
                flush_batch();
            }
        } catch (const std::exception& e) {
            handle_read_error(e.what(), is_lv2);
        }
    };

    std::string_view tag;
    std::vector<XmlAttr> attrs;
    bool stopped_early_for_dia = false;

    while (true) {
        if (xs.pending_unmap_bytes() >= (8ULL << 20)) {
            size_t safe = xs.pos();
            const char* base = xs.base_ptr();
            for (const auto& j : batch) {
                for (const auto& a : j.arrays) {
                    if (a.raw_ptr) {
                        size_t off = static_cast<size_t>(a.raw_ptr - base);
                        if (off < safe) safe = off;
                    }
                }
            }
            for (const auto& a : sp_arrays) {
                if (a.raw_ptr) {
                    size_t off = static_cast<size_t>(a.raw_ptr - base);
                    if (off < safe) safe = off;
                }
            }
            xs.release_up_to(safe);
        }
        int kind = 0;
        try {
            kind = xs.next_tag(tag, attrs);
        } catch (const StreamIOError&) {
            throw;
        } catch (const std::exception& e) {
            if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError(e.what());
            handle_read_error(e.what(), false);
            break;
        }
        if (xs.fallback || (acq_ptr && acq_ptr->res.fallback_python)) {
            out->fallback_python = true;
            return out;
        }
        if (kind == 0) break;

        if (kind == 1 || kind == 3) {
            std::string_view parent = tag_stack.empty() ? std::string_view{} : tag_stack.back().view();
            if (!root_seen) {
                if (tag == "mzML" || tag == "indexedmzML") {
                    is_mzml = true;
                    if (acq_ptr) acq_ptr->is_mzml = true;
                } else if (tag == "mzXML" || tag == "msRun") {
                    is_mzml = false;
                    if (acq_ptr) acq_ptr->is_mzml = false;
                } else {
                    std::string msg = "Unexpected XML root tag: " + std::string(tag);
                    if (acq_ptr) throw AcqMetadataError(msg);
                    throw std::runtime_error(msg);
                }
                root_seen = true;
            }
            if (kind == 1) tag_stack.emplace_back(tag);

            // Feed acquisition tracker (excluding mzXML precursorMz which needs element text, and binary/peaks)
            bool is_binary_or_peaks = (is_mzml && tag == "binary") || (!is_mzml && tag == "peaks");
            bool is_mzxml_prec = (!is_mzml && tag == "precursorMz");
            if (acq_ptr && !acq_ptr->frozen && !is_binary_or_peaks && !is_mzxml_prec) {
                acq_ptr->on_open_or_self(tag, kind, parent, attrs);
                if (acq_ptr->res.fallback_python) {
                    out->fallback_python = true;
                    return out;
                }
                if (acq_ptr->detected_dia) {
                    if (on_dia_detected()) {
                        stopped_early_for_dia = true;
                        break;
                    }
                }
            }

            if (is_mzml) {
                if (tag == "binary") {
                    bool keep_this = false;
                    bool is_mz_arr = false;
                    bool is_int_arr = false;
                    if (!decode_aborted && in_spectrum && in_bda) {
                        is_mz_arr = cur_bda_cv.has("MS:1000514");
                        is_int_arr = cur_bda_cv.has("MS:1000515");
                        for (const char* im_acc : {"MS:1002477","MS:1002816","MS:1002893","MS:1003006","MS:1003007",
                                                   "MS:1003008","MS:1003153","MS:1003154","MS:1003155","MS:1003156"}) {
                            if (cur_bda_cv.has(im_acc)) sp_has_im_array = true;
                        }
                        if (is_mz_arr || is_int_arr) {
                            if (is_mz_arr && is_int_arr) {
                                handle_read_error("Ambiguous binary array type", false);
                            } else {
                                int64_t lv = 0;
                                bool has_lv = sp_cv.has("MS:1000511") && parse_int64_strict(sp_cv.val("MS:1000511"), lv);
                                bool non_ms = sp_cv.has("MS:1000804") || sp_cv.has("MS:1000805") || sp_cv.has("MS:1000806");
                                if (!non_ms && has_lv &&
                                    ((lv == 1 && opts.include_ms1) ||
                                     (lv == 2 && effective_include_ms2 && (opts.decode_ms2 || opts.sum_ms2) &&
                                      (opts.ms2_index_filter.empty() ||
                                       opts.ms2_index_filter.find(spec_counter) != opts.ms2_index_filter.end())))) {
                                    keep_this = true;
                                }
                            }
                        }
                    }
                    if (!keep_this) {
                        if (kind == 1) {
                            bool ok = false;
                            try {
                                ok = xs.skip_element_content("binary");
                            } catch (const StreamIOError&) {
                                throw;
                            } catch (const std::exception& e) {
                                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError(e.what());
                                handle_read_error(e.what(), false);
                                break;
                            }
                            if (!ok) {
                                if (xs.fallback) { out->fallback_python = true; return out; }
                                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError("Premature end of data in tag binary");
                                handle_read_error("Premature end of binary tag", false);
                                break;
                            }
                            tag_stack.pop_back();
                        }
                    } else {
                        RawBinaryArray arr;
                        arr.kind = is_mz_arr ? 1 : 2;
                        arr.has_encoded_len = cur_bda_has_enc;
                        arr.encoded_len = cur_bda_enc;
                        bool arr_valid = true;
                        try {
                            int n_comp = 0;
                            bool has_no_comp = cur_bda_cv.has("MS:1000576");
                            bool has_zlib = cur_bda_cv.has("MS:1000574");
                            if (has_no_comp) ++n_comp;
                            if (has_zlib) { arr.comp = 1; ++n_comp; }
                            int n_np = 0;
                            if (cur_bda_cv.has("MS:1002312")) { arr.numpress = 1; arr.numpress_zlib = false; ++n_np; ++n_comp; }
                            if (cur_bda_cv.has("MS:1002313")) { arr.numpress = 2; arr.numpress_zlib = false; ++n_np; ++n_comp; }
                            if (cur_bda_cv.has("MS:1002314")) { arr.numpress = 3; arr.numpress_zlib = false; ++n_np; ++n_comp; }
                            if (cur_bda_cv.has("MS:1002746")) { arr.numpress = 1; arr.numpress_zlib = true; ++n_np; ++n_comp; }
                            if (cur_bda_cv.has("MS:1002747")) { arr.numpress = 2; arr.numpress_zlib = true; ++n_np; ++n_comp; }
                            if (cur_bda_cv.has("MS:1002748")) { arr.numpress = 3; arr.numpress_zlib = true; ++n_np; ++n_comp; }
                            for (const auto& ent : cur_bda_cv.entries) {
                                std::string nl = to_lower_ascii(ent.name);
                                if (nl.find("compression") != std::string::npos) {
                                    int an = ent.acc_num;
                                    if (an != 1000574 && an != 1000576 &&
                                        an != 1002312 && an != 1002313 && an != 1002314 &&
                                        an != 1002746 && an != 1002747 && an != 1002748) {
                                        throw std::runtime_error("Unsupported mzML compression: " + ent.name);
                                    }
                                }
                            }
                            if (n_comp == 0) throw std::runtime_error("Missing mzML compression");
                            if (has_no_comp && n_comp > 1) throw std::runtime_error("Conflicting mzML compression terms");
                            if (n_np > 1) throw std::runtime_error("Conflicting MS-Numpress encodings");
                            if (n_np == 0) {
                                bool f32 = cur_bda_cv.has("MS:1000521");
                                bool f64 = cur_bda_cv.has("MS:1000523");
                                if ((f32 ? 1 : 0) + (f64 ? 1 : 0) != 1)
                                    throw std::runtime_error("mzML arrays require one 32-bit or 64-bit floating-point type");
                                arr.bits = f32 ? 32 : 64;
                            }
                        } catch (const std::exception& e) {
                            int64_t lv = 0;
                            bool is_lv2 = sp_cv.has("MS:1000511") && parse_int64_strict(sp_cv.val("MS:1000511"), lv) && lv == 2;
                            handle_read_error(e.what(), is_lv2);
                            arr_valid = false;
                        }
                        if (kind == 1) {
                            bool ok = false;
                            try {
                                ok = arr_valid
                                         ? xs.capture_element_view("binary", arr.raw_ptr, arr.raw_len, arr.text)
                                         : xs.skip_element_content("binary");
                            } catch (const StreamIOError&) {
                                throw;
                            } catch (const std::exception& e) {
                                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError(e.what());
                                handle_read_error(e.what(), false);
                                break;
                            }
                            if (!ok) {
                                if (xs.fallback) { out->fallback_python = true; return out; }
                                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError("Premature end of data in tag binary");
                                handle_read_error("Premature end of binary tag", false);
                                break;
                            }
                            tag_stack.pop_back();
                        }
                        if (arr_valid) sp_arrays.push_back(std::move(arr));
                    }
                } else if (!decode_aborted) {
                    if (tag == "fileContent") {
                        in_file_content = (kind == 1);
                        file_content_cv.clear();
                    } else if (tag == "referenceableParamGroup") {
                        in_group = (kind == 1);
                        cur_group_id = unescape_xml(get_attr(attrs, "id"));
                        cur_group_cv.clear();
                        if (kind == 3) groups[cur_group_id] = {};
                    } else if (tag == "spectrum") {
                        in_spectrum = true;
                        sp_native_id = unescape_xml(get_attr(attrs, "id"));
                        sp_default_len = -1;
                        parse_int64_strict(get_attr(attrs, "defaultArrayLength"), sp_default_len);
                        sp_cv.clear();
                        scan_merged_cv.clear();
                        sp_acq_ranges.clear();
                        sp_invalid_acq = false;
                        sp_precursor_count = 0;
                        sp_selected_ion_count = 0;
                        sp_prec_ref.clear();
                        sp_iso_cv.clear();
                        sp_sel_cv.clear();
                        sp_arrays.clear();
                        sp_has_im_array = false;
                        if (kind == 3) {
                            finish_mzml_spectrum();
                            in_spectrum = false;
                        }
                    } else if (in_spectrum && tag == "scan" && parent == "scanList") {
                        in_scan = (kind == 1);
                        cur_scan_cv.clear();
                    } else if (in_scan && tag == "scanWindow") {
                        in_scan_window = (kind == 1);
                        cur_window_cv.clear();
                    } else if (in_spectrum && tag == "precursor") {
                        ++sp_precursor_count;
                        if (sp_precursor_count == 1) {
                            sp_prec_ref = unescape_xml(get_attr(attrs, "spectrumRef"));
                        }
                        in_precursor = (kind == 1);
                    } else if (in_precursor && tag == "isolationWindow") {
                        in_isolation_win = (kind == 1);
                    } else if (in_precursor && tag == "selectedIon") {
                        ++sp_selected_ion_count;
                        in_selected_ion = (kind == 1);
                    } else if (in_spectrum && tag == "binaryDataArray") {
                        in_bda = (kind == 1);
                        cur_bda_cv.clear();
                        cur_bda_has_enc = has_attr(attrs, "encodedLength");
                        cur_bda_enc = 0;
                        if (cur_bda_has_enc) {
                            std::string_view el = get_attr(attrs, "encodedLength");
                            if (!el.empty()) {
                                if (!parse_int64_strict(el, cur_bda_enc))
                                    handle_read_error("Invalid encodedLength", false);
                            } else {
                                cur_bda_has_enc = false;
                            }
                        }
                    } else if (tag == "cvParam") {
                        if (in_group) add_cv_to(cur_group_cv, attrs);
                        else if (in_file_content && parent == "fileContent") add_cv_to(file_content_cv, attrs);
                        else if (in_bda && parent == "binaryDataArray") add_cv_to(cur_bda_cv, attrs);
                        else if (in_scan_window && parent == "scanWindow") add_cv_to(cur_window_cv, attrs);
                        else if (in_scan && parent == "scan") add_cv_to(cur_scan_cv, attrs);
                        else if (in_isolation_win && parent == "isolationWindow" && sp_precursor_count == 1) add_cv_to(sp_iso_cv, attrs);
                        else if (in_selected_ion && parent == "selectedIon" && sp_selected_ion_count == 1) add_cv_to(sp_sel_cv, attrs);
                        else if (in_spectrum && parent == "spectrum") add_cv_to(sp_cv, attrs);
                    } else if (tag == "referenceableParamGroupRef") {
                        try {
                            if (in_group) apply_group_ref(cur_group_cv, attrs);
                            else if (in_file_content && parent == "fileContent") apply_group_ref(file_content_cv, attrs);
                            else if (in_bda && parent == "binaryDataArray") apply_group_ref(cur_bda_cv, attrs);
                            else if (in_scan_window && parent == "scanWindow") apply_group_ref(cur_window_cv, attrs);
                            else if (in_scan && parent == "scan") apply_group_ref(cur_scan_cv, attrs);
                            else if (in_isolation_win && parent == "isolationWindow" && sp_precursor_count == 1) apply_group_ref(sp_iso_cv, attrs);
                            else if (in_selected_ion && parent == "selectedIon" && sp_selected_ion_count == 1) apply_group_ref(sp_sel_cv, attrs);
                            else if (in_spectrum && parent == "spectrum") apply_group_ref(sp_cv, attrs);
                        } catch (const std::exception& e) {
                            handle_read_error(e.what(), false);
                        }
                    }
                }
            } else {
                // mzXML
                if (tag == "precursorMz") {
                    std::string ptext;
                    if (kind == 1) {
                        bool ok = false;
                        size_t max_b = (acq_ptr && !acq_ptr->frozen) ? 128 : 0;
                        try {
                            ok = xs.capture_element_text("precursorMz", ptext, max_b);
                        } catch (const StreamIOError&) {
                            throw;
                        } catch (const std::exception& e) {
                            if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError(e.what());
                            handle_read_error(e.what(), true);
                            break;
                        }
                        if (!ok) {
                            if (xs.fallback) { out->fallback_python = true; return out; }
                            if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError("Premature end of precursorMz");
                            handle_read_error("Premature end of precursorMz", true);
                            break;
                        }
                        tag_stack.pop_back();
                    }
                    if (acq_ptr && !acq_ptr->frozen) {
                        acq_ptr->on_mzxml_precursor(attrs, ptext);
                    }
                    if (!decode_aborted && !mzxml_stack.empty()) {
                        MzXmlScanState::Prec pr;
                        pr.intensity = unescape_xml(get_attr(attrs, "precursorIntensity"));
                        pr.scan_num = unescape_xml(get_attr(attrs, "precursorScanNum"));
                        pr.width = unescape_xml(get_attr(attrs, "windowWideness"));
                        pr.charge = unescape_xml(get_attr(attrs, "precursorCharge"));
                        pr.text = std::move(ptext);
                        mzxml_stack.back().precursors.push_back(std::move(pr));
                    }
                } else if (tag == "peaks") {
                    bool need_decode = false;
                    bool is_lv2 = false;
                    if (!decode_aborted) {
                        if (mzxml_stack.empty()) {
                            handle_read_error("mzXML peaks outside a scan", false);
                        } else if (mzxml_stack.back().emitted) {
                            handle_read_error("Duplicate mzXML peaks element", false);
                        } else {
                            auto& st = mzxml_stack.back();
                            int64_t lv = 0;
                            if (!st.raw_level.empty() && parse_int64_strict(st.raw_level, lv)) {
                                is_lv2 = (lv == 2);
                                need_decode = (
                                    (lv == 1 && opts.include_ms1) ||
                                    (lv == 2 && effective_include_ms2 && (opts.decode_ms2 || opts.sum_ms2) &&
                                     (opts.ms2_index_filter.empty() ||
                                      opts.ms2_index_filter.find(st.spec_idx) != opts.ms2_index_filter.end()))
                                );
                            }
                        }
                    }
                    if (!need_decode) {
                        if (kind == 1) {
                            bool ok = false;
                            try {
                                ok = xs.skip_element_content("peaks");
                            } catch (const StreamIOError&) {
                                throw;
                            } catch (const std::exception& e) {
                                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError(e.what());
                                handle_read_error(e.what(), is_lv2);
                                break;
                            }
                            if (!ok) {
                                if (xs.fallback) { out->fallback_python = true; return out; }
                                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError("Premature end of data in tag peaks");
                                handle_read_error("Premature end of peaks", is_lv2);
                                break;
                            }
                            tag_stack.pop_back();
                        }
                        if (!decode_aborted && !mzxml_stack.empty()) {
                            mzxml_stack.back().emitted = true;
                            enqueue_mzxml(mzxml_stack.back(), false, nullptr);
                        }
                    } else {
                        RawBinaryArray arr;
                        if (kind == 1) {
                            bool ok = false;
                            try {
                                ok = xs.capture_element_view("peaks", arr.raw_ptr, arr.raw_len, arr.text);
                            } catch (const StreamIOError&) {
                                throw;
                            } catch (const std::exception& e) {
                                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError(e.what());
                                handle_read_error(e.what(), is_lv2);
                                break;
                            }
                            if (!ok) {
                                if (xs.fallback) { out->fallback_python = true; return out; }
                                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError("Premature end of data in tag peaks");
                                handle_read_error("Premature end of peaks", is_lv2);
                                break;
                            }
                            tag_stack.pop_back();
                        }
                        bool empty_txt = true;
                        const char* ad = arr.data();
                        size_t as = arr.size();
                        for (size_t ci = 0; ci < as; ++ci) {
                            if (!std::isspace(static_cast<unsigned char>(ad[ci]))) { empty_txt = false; break; }
                        }
                        if (!decode_aborted && !mzxml_stack.empty() && mzxml_stack.back().peaks_count == 0 && empty_txt) {
                            mzxml_stack.back().emitted = true;
                            enqueue_mzxml(mzxml_stack.back(), false, nullptr);
                        } else {
                            bool arr_valid = true;
                            try {
                                std::string_view ct = has_attr(attrs, "compressionType") ? get_attr(attrs, "compressionType") : "none";
                                if (ct == "none") arr.comp = 0;
                                else if (ct == "zlib") arr.comp = 1;
                                else throw std::runtime_error("Unsupported mzXML compression: " + std::string(ct));
                                std::string_view bo = has_attr(attrs, "byteOrder") ? get_attr(attrs, "byteOrder") : "network";
                                if (bo == "little") arr.big_endian = false;
                                else if (bo == "network" || bo == "big") arr.big_endian = true;
                                else throw std::runtime_error("Unsupported mzXML byteOrder: " + std::string(bo));
                                std::string_view pr = get_attr(attrs, "precision");
                                if (pr == "32") arr.bits = 32;
                                else if (pr == "64") arr.bits = 64;
                                else throw std::runtime_error("Unsupported mzXML precision: " + std::string(pr));
                                std::string_view po = has_attr(attrs, "pairOrder") ? get_attr(attrs, "pairOrder")
                                                    : (has_attr(attrs, "contentType") ? get_attr(attrs, "contentType") : "m/z-int");
                                if (po != "m/z-int" && po != "m/z-intensity")
                                    throw std::runtime_error("Unsupported mzXML peak ordering: " + std::string(po));
                            } catch (const std::exception& e) {
                                handle_read_error(e.what(), is_lv2);
                                arr_valid = false;
                            }
                            if (arr_valid && !decode_aborted && !mzxml_stack.empty()) {
                                mzxml_stack.back().emitted = true;
                                enqueue_mzxml(mzxml_stack.back(), true, &arr);
                            }
                        }
                    }
                } else if (!decode_aborted) {
                    if (tag == "dataProcessing" && has_attr(attrs, "centroided")) {
                        has_file_mode_raw = true;
                        file_mode_raw = unescape_xml(get_attr(attrs, "centroided"));
                    } else if (tag == "scan") {
                        MzXmlScanState st;
                        st.spec_idx = spec_counter++;
                        st.has_level = has_attr(attrs, "msLevel");
                        if (!st.has_level) {
                            handle_read_error("mzXML scan has no MS level", false);
                        } else {
                            st.raw_level = unescape_xml(get_attr(attrs, "msLevel"));
                            st.native_id = unescape_xml(get_attr(attrs, "num"));
                            std::string_view pol = get_attr(attrs, "polarity");
                            if (pol == "+") st.polarity = POL_POSITIVE;
                            else if (pol == "-") st.polarity = POL_NEGATIVE;
                            st.has_flag = has_attr(attrs, "centroided");
                            if (st.has_flag) st.flag = unescape_xml(get_attr(attrs, "centroided"));
                            st.rt_str = unescape_xml(get_attr(attrs, "retentionTime"));
                            parse_int64_strict(get_attr(attrs, "peaksCount"), st.peaks_count);
                            st.start_mz = unescape_xml(get_attr(attrs, "startMz"));
                            st.end_mz = unescape_xml(get_attr(attrs, "endMz"));
                            if (kind == 3) {
                                enqueue_mzxml(st, false, nullptr);
                            } else {
                                mzxml_stack.push_back(std::move(st));
                            }
                        }
                    }
                }
            }
        } else if (kind == 2) {
            if (tag_stack.empty() || tag_stack.back() != tag) {
                std::string msg = "Mismatched XML closing tag: " + std::string(tag);
                if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError(msg);
                handle_read_error(msg, false);
                break;
            }
            tag_stack.pop_back();
            if (acq_ptr && !acq_ptr->frozen) {
                acq_ptr->on_close(tag);
                if (acq_ptr->detected_dia) {
                    if (on_dia_detected()) {
                        stopped_early_for_dia = true;
                        break;
                    }
                }
            }
            if (!decode_aborted) {
                if (is_mzml) {
                    if (tag == "fileContent") {
                        in_file_content = false;
                        if (file_content_cv.has("MS:1000128") && !file_content_cv.has("MS:1000127")) file_mode = 0;
                        else if (file_content_cv.has("MS:1000127") && !file_content_cv.has("MS:1000128")) file_mode = 1;
                        if (opts.inline_profile_centroid && opts.drop_raw_profile_if_no_ms2 &&
                            file_content_cv.has("MS:1000579") && !file_content_cv.has("MS:1000580")) {
                            speculative_ms1_only = true;
                        }
                    } else if (tag == "referenceableParamGroup") {
                        groups[cur_group_id] = std::move(cur_group_cv);
                        in_group = false;
                    } else if (tag == "scanWindow" && in_scan_window) {
                        in_scan_window = false;
                        if (cur_window_cv.has("MS:1000501") || cur_window_cv.has("MS:1000500")) {
                            double lo = 0.0, hi = 0.0;
                            if (cur_window_cv.has("MS:1000501") && cur_window_cv.has("MS:1000500") &&
                                parse_double_strict(cur_window_cv.val("MS:1000501"), lo) &&
                                parse_double_strict(cur_window_cv.val("MS:1000500"), hi) &&
                                std::isfinite(lo) && std::isfinite(hi) && 0.0 <= lo && lo < hi) {
                                sp_acq_ranges.push_back({lo, hi});
                            } else {
                                sp_invalid_acq = true;
                            }
                        }
                    } else if (tag == "scan" && in_scan) {
                        in_scan = false;
                        scan_merged_cv.merge_missing(cur_scan_cv);
                    } else if (tag == "isolationWindow") {
                        in_isolation_win = false;
                    } else if (tag == "selectedIon") {
                        in_selected_ion = false;
                    } else if (tag == "precursor") {
                        in_precursor = false;
                    } else if (tag == "binaryDataArray") {
                        in_bda = false;
                    } else if (tag == "spectrum" && in_spectrum) {
                        finish_mzml_spectrum();
                        in_spectrum = false;
                    }
                } else {
                    if (tag == "scan" && !mzxml_stack.empty()) {
                        auto st = std::move(mzxml_stack.back());
                        mzxml_stack.pop_back();
                        if (!st.emitted) enqueue_mzxml(st, false, nullptr);
                    }
                }
            }
        }
    }

    if (!stopped_early_for_dia) {
        if (!root_seen) {
            if (acq_ptr) throw AcqMetadataError("Acquisition metadata: empty XML document");
            throw std::runtime_error("Expected an mzML/mzXML document");
        }
        if (!tag_stack.empty()) {
            if (acq_ptr && !acq_ptr->frozen) throw AcqMetadataError("Premature end of XML document");
            handle_read_error("Premature end of XML document", false);
        }
    }

    if (!decode_aborted && !stopped_early_for_dia) {
        try {
            flush_batch();
            if (!decode_aborted) {
                flush_all_im();
                unlabelled_det.flush([&](EmittedItem&& mid) {
                    im_det.push(std::move(mid), commit_final);
                });
                im_det.flush(commit_final);
                out->ms1.finalize_storage();
                out->ms2_peaks.finalize();
                if (opts.inline_profile_centroid && all_prof_cached && any_prof_scan) {
                    out->profile_cache.data.finalize();
                    out->profile_cache.noise_window_da = opts.noise_window_da;
                    out->profile_cache.profile_min_points = opts.profile_min_points;
                    out->profile_cache.profile_gap_factor = opts.profile_gap_factor;
                    out->profile_cache.valid = true;
                } else {
                    out->profile_cache.clear();
                }
                if (opts.inline_profile_postfilter && any_preproc_scan) {
                    out->preproc_cache.data.finalize();
                    out->preproc_cache.noise_estimator = opts.noise_estimator;
                    out->preproc_cache.noise_window_da = opts.noise_window_da;
                    out->preproc_cache.noise_fraction = opts.noise_fraction;
                    out->preproc_cache.noise_min_neighbors = opts.noise_min_neighbors;
                    out->preproc_cache.min_intensity = opts.min_intensity;
                    out->preproc_cache.noise_sigma = opts.noise_sigma;
                    out->preproc_cache.noise_iterations = opts.noise_iterations;
                    out->preproc_cache.noise_clip_sigma = opts.noise_clip_sigma;
                    out->preproc_cache.centroid_mz_tolerance_da = opts.centroid_mz_tolerance_da;
                    out->preproc_cache.profile_min_points = opts.profile_min_points;
                    out->preproc_cache.profile_gap_factor = opts.profile_gap_factor;
                    out->preproc_cache.valid = true;
                } else {
                    out->preproc_cache.clear();
                }
                if (opts.inline_profile_postfilter && opts.inline_pilot_prep && any_pilot_scan) {
                    out->pilot_cache.data.finalize();
                    out->pilot_cache.mz_breaks = opts.tuning_mz_breaks;
                    out->pilot_cache.tuning_peak_limit = opts.tuning_peak_limit;
                    out->pilot_cache.tuning_search_da = opts.tuning_search_da;
                    out->pilot_cache.tuning_search_ppm = opts.tuning_search_ppm;
                    out->pilot_cache.noise_window_da = opts.noise_window_da;
                    out->pilot_cache.profile_min_points = opts.profile_min_points;
                    out->pilot_cache.profile_gap_factor = opts.profile_gap_factor;
                    out->pilot_cache.n_regions = pilot_n_regions;
                    out->pilot_cache.valid = true;
                } else {
                    out->pilot_cache.clear();
                }
            }
        } catch (const std::exception& e) {
            handle_read_error(e.what(), false);
        }
    }
    return out;
}

std::unique_ptr<DecodedFile> read_file_cpp(const std::string& path, const ReadOptions& opts) {
    bool dummy_no_drop = false;
    bool dummy_ms1_only = false;
    bool dummy_complete = true;
    auto df = read_file_core(
        path, opts, nullptr, nullptr, nullptr, &dummy_no_drop, &dummy_ms1_only, &dummy_complete
    );
    if (!df->fallback_python && dummy_no_drop) {
        ReadOptions safe_opts = opts;
        safe_opts.drop_raw_profile_if_no_ms2 = false;
        df = read_file_core(
            path, safe_opts, nullptr, nullptr, nullptr, &dummy_no_drop, &dummy_ms1_only, &dummy_complete
        );
    }
    return df;
}

ReadAndInspectResult read_and_inspect_cpp(
    const std::string& path, const ReadOptions& opts, const std::string& dia_policy
) {
    ReadAndInspectResult out;
    AcqTracker acq;
    bool need_reread_no_drop = false;
    bool need_reread_ms1_only = false;
    bool acq_complete = true;

    out.file = read_file_core(
        path, opts, &acq, &dia_policy, &out.read_error,
        &need_reread_no_drop, &need_reread_ms1_only, &acq_complete
    );
    if (acq.res.fallback_python || (out.file && out.file->fallback_python)) {
        out.fallback_python = true;
        out.file.reset();
        return out;
    }

    out.acq = acq.finalize(acq_complete);
    bool is_dia = (out.acq.mode == "dia" || out.acq.mode == "mixed_dia");
    bool non_proc = (out.acq.mode == "chromatogram_only" ||
                     out.acq.mode == "non_ms_only" ||
                     out.acq.mode == "non_chromatographic" ||
                     (is_dia && dia_policy != "process"));
    if (non_proc) {
        out.file.reset();
        out.read_error.clear();
        return out;
    }

    if (need_reread_ms1_only || need_reread_no_drop) {
        ReadOptions ropts = opts;
        if (need_reread_ms1_only || is_dia) {
            ropts.include_ms2 = false;
            ropts.decode_ms2 = false;
            ropts.sum_ms2 = false;
            ropts.do_preprocess_ms2 = false;
        }
        if (need_reread_no_drop) {
            ropts.drop_raw_profile_if_no_ms2 = false;
        }
        out.read_error.clear();
        out.file.reset();
        try {
            out.file = read_file_cpp(path, ropts);
        } catch (const StreamIOError&) {
            throw;
        } catch (const std::exception& e) {
            out.read_error = e.what();
        }
        if (out.file && out.file->fallback_python) {
            out.fallback_python = true;
            out.file.reset();
        }
    } else if (!out.read_error.empty()) {
        out.file.reset();
    }
    return out;
}

bool DecodedFile::ensure_profile_cache(
    double noise_window_da, int profile_min_points, double profile_gap_factor, int n_threads
) const {
    if (profile_cache.valid &&
        profile_cache.noise_window_da == noise_window_da &&
        profile_cache.profile_min_points == profile_min_points &&
        profile_cache.profile_gap_factor == profile_gap_factor) {
        return true;
    }
    size_t n_scans = ms1.n_scans();
    bool has_prof = false;
    for (size_t s = 0; s < n_scans; ++s) {
        if (!ms1.centroided[s]) { has_prof = true; break; }
    }
    if (!has_prof) return false;

    profile_cache.clear();
    profile_cache.data.configure(3, spill_bytes, temp_dir, "mcx_prof_");

    int pool_threads = std::max(1, n_threads);
    FixedThreadPool pool(pool_threads);
    std::vector<ProfileScratch> worker_sc(static_cast<size_t>(pool_threads));
    const size_t BATCH_MAX_SCANS = 64;
    const size_t BATCH_MAX_POINTS =
        std::max<size_t>(2000000ULL, static_cast<size_t>(pool_threads) * 500000ULL);
    struct ProfOut { std::vector<double> mz, y, thr; };
    std::vector<ProfOut> results;
    std::vector<double> ms1_batch_buf;
    const auto& offs = ms1.offsets();

    for (size_t b0 = 0; b0 < n_scans; ) {
        size_t b1 = b0;
        size_t b_pts = 0;
        size_t prof_in_batch = 0;
        while (b1 < n_scans && (b1 - b0) < BATCH_MAX_SCANS) {
            size_t sp = static_cast<size_t>(offs[b1 + 1] - offs[b1]);
            if (b1 > b0 && b_pts + sp > BATCH_MAX_POINTS) break;
            b_pts += sp;
            if (!ms1.centroided[b1]) ++prof_in_batch;
            ++b1;
        }
        size_t bsz = b1 - b0;
        if (prof_in_batch == 0) {
            for (size_t s = b0; s < b1; ++s) {
                profile_cache.data.append(nullptr, nullptr, nullptr, 0);
            }
            b0 = b1;
            continue;
        }
        if (ms1.spilled()) {
            ms1.read_batch(b0, b1, ms1_batch_buf);
        }
        if (pool_threads > 1 && prof_in_batch >= 4) {
            results.resize(bsz);
            std::atomic<size_t> nxt{0};
            int nt = std::min<int>(pool_threads, static_cast<int>(prof_in_batch));
            pool.run(nt, [&](int wid) {
                auto& sc = worker_sc[static_cast<size_t>(wid)];
                while (true) {
                    size_t k = nxt.fetch_add(1, std::memory_order_relaxed);
                    if (k >= bsz) break;
                    size_t s = b0 + k;
                    if (ms1.centroided[s]) continue;
                    const double* smz = nullptr;
                    const double* sy = nullptr;
                    size_t n = 0;
                    ms1.batch_slice(s, b0, ms1_batch_buf, smz, sy, n);
                    profile_baseline_bins_cpp(smz, sy, n, noise_window_da, sc.base_raw, &sc.bin_scratch);
                    centroid_profile_cpp(
                        smz, sy, sc.base_raw.data(), sc.base_raw.data(), n,
                        profile_min_points, profile_gap_factor,
                        results[k].mz, results[k].y, results[k].thr, &sc
                    );
                }
            });
            for (size_t k = 0; k < bsz; ++k) {
                size_t s = b0 + k;
                if (!ms1.centroided[s]) {
                    profile_cache.data.append(
                        results[k].mz.data(), results[k].y.data(), results[k].thr.data(), results[k].mz.size()
                    );
                } else {
                    profile_cache.data.append(nullptr, nullptr, nullptr, 0);
                }
            }
        } else {
            auto& sc = worker_sc[0];
            std::vector<double> cmz, cy, cthr;
            for (size_t s = b0; s < b1; ++s) {
                if (!ms1.centroided[s]) {
                    const double* smz = nullptr;
                    const double* sy = nullptr;
                    size_t n = 0;
                    ms1.batch_slice(s, b0, ms1_batch_buf, smz, sy, n);
                    profile_baseline_bins_cpp(smz, sy, n, noise_window_da, sc.base_raw, &sc.bin_scratch);
                    centroid_profile_cpp(
                        smz, sy, sc.base_raw.data(), sc.base_raw.data(), n,
                        profile_min_points, profile_gap_factor, cmz, cy, cthr, &sc
                    );
                    profile_cache.data.append(cmz.data(), cy.data(), cthr.data(), cmz.size());
                } else {
                    profile_cache.data.append(nullptr, nullptr, nullptr, 0);
                }
            }
        }
        b0 = b1;
    }
    profile_cache.data.finalize();
    profile_cache.noise_window_da = noise_window_da;
    profile_cache.profile_min_points = profile_min_points;
    profile_cache.profile_gap_factor = profile_gap_factor;
    profile_cache.valid = true;
    return true;
}

}  // namespace mcx
