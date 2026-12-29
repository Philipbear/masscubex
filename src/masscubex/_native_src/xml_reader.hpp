#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "common.hpp"

namespace mcx {

struct StreamIOError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct StreamEOFError : StreamIOError {
    using StreamIOError::StreamIOError;
};

struct StreamBadGzipError : StreamIOError {
    using StreamIOError::StreamIOError;
};

struct AcqMetadataError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct AcquisitionResult {
    bool fallback_python = false;
    std::string mode;
    std::string confidence;
    std::vector<std::string> evidence;
    std::vector<std::string> dia_families;
    std::string vendor;
    std::vector<std::string> instrument_models;
    int64_t spectra_inspected = 0;
    std::map<int, int64_t> ms_levels;
    bool inspection_complete = true;
    int64_t chromatograms_inspected = 0;
    int64_t non_ms_spectra_inspected = 0;
};

struct ReadOptions {
    bool assume_centroid = false;
    bool infer_ms1_representation = true;
    bool include_ms1 = true;
    bool include_ms2 = true;
    bool decode_ms2 = true;
    bool sum_ms2 = true;
    bool im_collapse = true;  // false => error on IM
    int decode_threads = 1;
    // Optional filter: when non-empty, decode and retain only MS2 spectra whose spectrum_index is in this set.
    std::unordered_set<int64_t> ms2_index_filter;
    // MS2 preprocessing parameters (applied inside decode threads when preprocess_ms2=true)
    bool do_preprocess_ms2 = false;
    double ms2_min_intensity = 0.0;
    double ms2_relative_intensity = 0.0;
    double centroid_mz_tolerance_da = 0.002;
    double noise_window_da = 100.0;
    int profile_min_points = 3;
    double profile_gap_factor = 4.0;
    double isf_min_relative_intensity = 0.0;
    int isf_max_peaks = 0;
    // MS2 peak retention (only needed when group_ions && group_isf)
    bool retain_ms2_peaks = true;
    // Inline parallel profile centroiding during read_file / read_and_inspect
    bool inline_profile_centroid = false;
    bool drop_raw_profile_if_no_ms2 = true;
    // Inline noise filtering & pilot selection when raw profile arrays are dropped
    // (eliminates multi-GB ProfileCentroidCache temp-disk writes/reads on giant MS1-only/DIA profile files)
    bool inline_profile_postfilter = false;
    int noise_estimator = 0;       // 0=robust, 1=low_tail, 2=clipped
    double noise_fraction = 0.10;
    double noise_sigma = 3.5;
    double noise_clip_sigma = 2.0;
    int noise_iterations = 2;
    int noise_min_neighbors = 5;
    double min_intensity = 0.0;
    bool inline_pilot_prep = false;
    int tuning_peak_limit = 128;
    double tuning_search_da = 0.025;
    double tuning_search_ppm = 50.0;
    std::vector<double> tuning_mz_breaks;
    // Spill binary stores to anonymous unlinked temp files above this byte threshold (0 = always RAM)
    size_t ms1_spill_bytes = 64ULL * 1024ULL * 1024ULL;
    std::string temp_dir;
};

struct ProfileScratch {
    std::vector<double> base_raw;
    std::vector<double> bin_scratch;
    std::vector<size_t> peaks;
    std::vector<size_t> starts;
    std::vector<size_t> ends;
    std::vector<size_t> valleys;
};

// Bounded-RAM, zero-mmap spillable store for 2 or 3 parallel double arrays per record.
// Below spill_threshold: zero-copy contiguous RAM vectors.
// Above spill_threshold: 1 MiB buffered sequential writes to a single unlinked fd,
// read via thread-safe pread() (zero RssFile / VmRSS growth on Linux & macOS).
struct SpillableScanStore {
    size_t n_cols = 2;
    size_t spill_threshold = 64ULL * 1024ULL * 1024ULL;
    std::string temp_dir;
    std::string temp_prefix = "mcx_bin_";

    std::vector<double> col0;
    std::vector<double> col1;
    std::vector<double> col2;
    int fd = -1;
    std::vector<char> wbuf;
    bool spilled = false;
    size_t total_points = 0;
    std::vector<int64_t> offsets;  // len = n_records + 1

    explicit SpillableScanStore(size_t cols = 2, const char* prefix = "mcx_bin_")
        : n_cols(cols), temp_prefix(prefix ? prefix : "mcx_bin_") {}
    ~SpillableScanStore();
    SpillableScanStore(const SpillableScanStore&) = delete;
    SpillableScanStore& operator=(const SpillableScanStore&) = delete;
    SpillableScanStore(SpillableScanStore&& other) noexcept;
    SpillableScanStore& operator=(SpillableScanStore&& other) noexcept;

    void configure(size_t cols, size_t threshold, const std::string& tdir, const char* prefix);
    size_t n_records() const { return offsets.size() > 1 ? (offsets.size() - 1) : 0; }
    void append(const double* c0, const double* c1, const double* c2, size_t n);
    void finalize();
    void release_data();
    void clear();

    // Thread-safe single-record read (zero-copy when !spilled; single pread() into scratch when spilled).
    void read_record(
        size_t r,
        const double*& p0, const double*& p1, const double*& p2, size_t& n,
        std::vector<double>& scratch
    ) const;

    // Single pread() of contiguous records [r_begin, r_end) into batch_buf (no-op when !spilled).
    void read_batch(size_t r_begin, size_t r_end, std::vector<double>& batch_buf) const;

    // Zero-copy slice into RAM or batch_buf populated by read_batch(r_begin, r_end, batch_buf).
    inline void batch_slice(
        size_t r, size_t r_begin, const std::vector<double>& batch_buf,
        const double*& p0, const double*& p1, const double*& p2, size_t& n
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
        } else {
            size_t rel = static_cast<size_t>(o0 - offsets[r_begin]);
            p0 = batch_buf.data() + rel * n_cols;
            p1 = p0 + n;
            p2 = (n_cols == 3) ? (p1 + n) : nullptr;
        }
    }

private:
    void write_buffered(const void* data, size_t bytes);
    void flush_wbuf();
};

struct MS1Store {
    SpillableScanStore data{2, "mcx_ms1_"};

    std::vector<double> rts;              // seconds
    std::vector<int8_t> polarities;       // POL_*
    std::vector<uint8_t> centroided;      // 1 or 0
    std::vector<int64_t> spectrum_index;
    std::vector<double> acq_low;          // NaN if none
    std::vector<double> acq_high;         // NaN if none
    std::vector<uint8_t> invalid_acq_range;
    std::vector<int32_t> im_scans;
    std::vector<uint8_t> im_array_collapsed;
    std::vector<uint8_t> im_profile_inferred;
    std::vector<uint8_t> inferred_repr;
    std::vector<std::string> native_ids;
    std::vector<std::vector<std::string>> collapsed_native_ids;
    // Raw point counts & observed m/z bounds preserved even when inline profile centroiding drops raw points
    std::vector<size_t> raw_point_counts;
    std::vector<double> raw_obs_low;
    std::vector<double> raw_obs_high;

    MS1Store() = default;
    MS1Store(const MS1Store&) = delete;
    MS1Store& operator=(const MS1Store&) = delete;
    MS1Store(MS1Store&&) noexcept = default;
    MS1Store& operator=(MS1Store&&) noexcept = default;

    bool spilled() const { return data.spilled; }
    size_t total_points() const { return data.total_points; }
    const std::vector<int64_t>& offsets() const { return data.offsets; }
    size_t n_scans() const { return rts.size(); }

    void read_scan(
        size_t s, const double*& pmz, const double*& py, size_t& n, std::vector<double>& scratch
    ) const {
        const double* dummy = nullptr;
        data.read_record(s, pmz, py, dummy, n, scratch);
    }
    void read_batch(size_t s_begin, size_t s_end, std::vector<double>& batch_buf) const {
        data.read_batch(s_begin, s_end, batch_buf);
    }
    inline void batch_slice(
        size_t s, size_t s_begin, const std::vector<double>& batch_buf,
        const double*& pmz, const double*& py, size_t& n
    ) const {
        const double* dummy = nullptr;
        data.batch_slice(s, s_begin, batch_buf, pmz, py, dummy, n);
    }

    void append_scan(
        const double* mz, const double* intensity, size_t n,
        double rt, int8_t polarity, bool is_centroided, int64_t spec_idx,
        double alo, double ahi, bool inv_acq,
        int32_t im_sc, bool im_arr, bool im_prof_inf, bool inf_rep,
        std::string native_id, std::vector<std::string> collapsed_ids,
        size_t spill_threshold, const std::string& temp_dir,
        bool raw_dropped = false, size_t raw_n_pts = 0,
        double raw_lo = std::numeric_limits<double>::quiet_NaN(),
        double raw_hi = std::numeric_limits<double>::quiet_NaN()
    );
    void finalize_storage() { data.finalize(); }
    void release_data() { data.release_data(); }
};

struct MS2RecordRec {
    double rt = std::numeric_limits<double>::quiet_NaN();                    // NaN if missing
    double precursor_mz = std::numeric_limits<double>::quiet_NaN();          // NaN if None
    double precursor_intensity = std::numeric_limits<double>::quiet_NaN();   // NaN if None
    double isolation_width = std::numeric_limits<double>::quiet_NaN();       // NaN if None
    double isolation_target_mz = std::numeric_limits<double>::quiet_NaN();
    double isolation_lower_offset = std::numeric_limits<double>::quiet_NaN();
    double isolation_upper_offset = std::numeric_limits<double>::quiet_NaN();
    double fragment_intensity = std::numeric_limits<double>::quiet_NaN();    // NaN if None
    double clean_fragment_intensity = std::numeric_limits<double>::quiet_NaN();
    double precursor_purity = std::numeric_limits<double>::quiet_NaN();
    int64_t spectrum_index = -1;
    int64_t scan_number = -1;            // -1 if None
    std::string native_id;
    std::string precursor_ref;
    int32_t precursor_charge = 0;        // 0 if None (has_charge distinguishes)
    int32_t precursor_count = 0;
    int32_t peak_count = -1;             // -1 if None
    int32_t informative_peak_count = -1; // -1 if None
    // Preceding & following MS1 scan indices in MS1Store by polarity at stream emission time
    int32_t prev_ms1_pos = -1;
    int32_t prev_ms1_neg = -1;
    int32_t prev_ms1_unk = -1;
    int32_t next_ms1_pos = -1;
    int32_t next_ms1_neg = -1;
    int32_t next_ms1_unk = -1;
    // Record index into DecodedFile::ms2_peaks (-1 if not retained)
    int32_t peak_rec_idx = -1;
    int8_t polarity = POL_UNKNOWN;
    int8_t centroided = -1;              // -1=None, 0=False, 1=True
    int8_t intensity_polarity = POL_UNKNOWN;
    uint8_t precursor_mz_source = 0;     // 0=missing, 1=selected_ion, 2=isolation_target
    uint8_t intensity_source = 0;        // 0=unavailable, 1=metadata, 2=preceding_ms1
    uint8_t polarity_source = 0;         // 0=metadata, 1=unknown, 2=precursor_reference
    bool has_charge = false;
    bool has_peaks = false;
};

struct ProfileCentroidCache {
    bool valid = false;
    double noise_window_da = 0.0;
    int profile_min_points = 0;
    double profile_gap_factor = 0.0;
    SpillableScanStore data{3, "mcx_prof_"};

    void clear() {
        valid = false;
        noise_window_da = 0.0;
        profile_min_points = 0;
        profile_gap_factor = 0.0;
        data.clear();
    }
};

// Compact post-noise filtered & merged centroids built inline for dropped-raw profile scans.
struct PreprocScanCache {
    bool valid = false;
    int noise_estimator = 0;
    double noise_window_da = 0.0;
    double noise_fraction = 0.0;
    int noise_min_neighbors = 0;
    double min_intensity = 0.0;
    double noise_sigma = 0.0;
    int noise_iterations = 0;
    double noise_clip_sigma = 0.0;
    double centroid_mz_tolerance_da = 0.0;
    int profile_min_points = 0;
    double profile_gap_factor = 0.0;
    std::vector<uint8_t> has_scan;
    SpillableScanStore data{3, "mcx_pre_"};

    void clear() {
        valid = false;
        std::vector<uint8_t>().swap(has_scan);
        data.clear();
    }
};

// Compact pilot calibration top-K centroids + competing-peak flags built inline for dropped-raw profile scans.
struct PilotScanCache {
    bool valid = false;
    std::vector<double> mz_breaks;
    int tuning_peak_limit = 0;
    double tuning_search_da = 0.0;
    double tuning_search_ppm = 0.0;
    double noise_window_da = 0.0;
    int profile_min_points = 0;
    double profile_gap_factor = 0.0;
    size_t n_regions = 0;
    std::vector<uint8_t> has_scan;
    std::vector<int64_t> sel_counts;  // flat n_scans * n_regions
    SpillableScanStore data{3, "mcx_plt_"};

    void clear() {
        valid = false;
        n_regions = 0;
        std::vector<double>().swap(mz_breaks);
        std::vector<uint8_t>().swap(has_scan);
        std::vector<int64_t>().swap(sel_counts);
        data.clear();
    }
};

struct DecodedFile {
    bool fallback_python = false;
    size_t spill_bytes = 64ULL * 1024ULL * 1024ULL;
    std::string temp_dir;
    MS1Store ms1;
    std::vector<MS2RecordRec> ms2;
    SpillableScanStore ms2_peaks{2, "mcx_ms2_"};
    mutable ProfileCentroidCache profile_cache;
    PreprocScanCache preproc_cache;
    PilotScanCache pilot_cache;

    bool ensure_profile_cache(
        double noise_window_da, int profile_min_points, double profile_gap_factor, int n_threads = 1
    ) const;
};

struct ReadAndInspectResult {
    bool fallback_python = false;
    AcquisitionResult acq;
    std::unique_ptr<DecodedFile> file;
    std::string read_error;
};

AcquisitionResult inspect_acquisition_cpp(const std::string& path);

std::unique_ptr<DecodedFile> read_file_cpp(const std::string& path, const ReadOptions& opts);

ReadAndInspectResult read_and_inspect_cpp(
    const std::string& path, const ReadOptions& opts, const std::string& dia_policy
);

// Standalone profile centroiding + merging shared by xml_reader & core_ops
void profile_baseline_bins_cpp(
    const double* mz, const double* intensity, size_t n, double width,
    std::vector<double>& out, std::vector<double>* bin_scratch = nullptr
);
void centroid_profile_cpp(
    const double* mz, const double* intensity, const double* baseline, const double* threshold,
    size_t n, int min_points, double gap_factor,
    std::vector<double>& out_mz, std::vector<double>& out_int, std::vector<double>& out_thr,
    ProfileScratch* scratch = nullptr
);
void merge_centroids_cpp(
    const double* mz, const double* intensity, const double* threshold, size_t n, double tol,
    std::vector<double>& out_mz, std::vector<double>& out_int, std::vector<double>& out_thr
);

// Shared pilot selection & post-centroid profile noise filtering (defined in core_ops.cpp)
void prepare_pilot_scan_centroids_cpp(
    const double* cur_mz, const double* cur_y, size_t cur_n,
    const std::vector<double>& mz_breaks, int tuning_peak_limit,
    double tuning_search_da, double tuning_search_ppm,
    std::vector<double>& out_sel_mz, std::vector<double>& out_sel_y,
    std::vector<double>& out_sel_flags, std::vector<int64_t>& out_sel_counts,
    std::vector<size_t>& sel_idx_scratch, std::vector<size_t>& cuts_scratch,
    std::vector<double>& vbuf_scratch
);
void filter_profile_centroids_cpp(
    const double* p_cmz, const double* p_cy, const double* p_cthr, size_t p_cn,
    int noise_estimator, double noise_window_da, double noise_fraction,
    int noise_min_neighbors, double min_intensity, double noise_sigma,
    int noise_iterations, double noise_clip_sigma, double centroid_mz_tolerance_da,
    std::vector<double>& out_mmz, std::vector<double>& out_my, std::vector<double>& out_mthr,
    std::vector<double>& thr_scratch, std::vector<double>& est_scratch,
    std::vector<double>& kmz_scratch, std::vector<double>& ky_scratch, std::vector<double>& kthr_scratch
);

}  // namespace mcx
