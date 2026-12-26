#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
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
    bool include_ms2 = true;
    bool decode_ms2 = true;
    bool sum_ms2 = true;
    bool im_collapse = true;  // false => error on IM
    int decode_threads = 1;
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
    // Inline parallel profile centroiding during read_file / read_and_inspect
    bool inline_profile_centroid = false;
    bool drop_raw_profile_if_no_ms2 = true;
    // Spill MS1 binary store to anonymous unlinked temp file above this byte threshold (0 = always RAM)
    size_t ms1_spill_bytes = 256ULL * 1024ULL * 1024ULL;
    std::string temp_dir;
};

struct MS1Store {
    // Flat contiguous MS1 arrays: either backed by vectors or read-only mmap
    std::vector<double> mz_vec;
    std::vector<double> int_vec;
    // Optional mmap backing (POSIX)
    int mz_fd = -1;
    int int_fd = -1;
    double* mz_map = nullptr;
    double* int_map = nullptr;
    size_t mz_map_bytes = 0;
    size_t int_map_bytes = 0;
    bool spilled = false;
    size_t total_points = 0;

    std::vector<int64_t> offsets;         // len = n_scans + 1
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

    ~MS1Store();
    MS1Store() = default;
    MS1Store(const MS1Store&) = delete;
    MS1Store& operator=(const MS1Store&) = delete;
    MS1Store(MS1Store&& other) noexcept;
    MS1Store& operator=(MS1Store&& other) noexcept;

    const double* mz_data() const { return spilled ? mz_map : mz_vec.data(); }
    const double* int_data() const { return spilled ? int_map : int_vec.data(); }
    size_t n_scans() const { return rts.size(); }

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
    void finalize_storage();
    void close_mmap();
};

struct MS2RecordRec {
    double rt = -1.0;  // NaN if missing
    std::string native_id;
    int64_t spectrum_index = -1;
    int64_t scan_number = -1;  // -1 if None
    int8_t polarity = POL_UNKNOWN;
    double precursor_mz = -1.0;          // NaN if None
    double precursor_intensity = -1.0;   // NaN if None
    int32_t precursor_charge = 0;        // 0 if None (has_charge flag distinguishes)
    bool has_charge = false;
    std::string precursor_ref;
    double isolation_width = -1.0;       // NaN if None
    int32_t precursor_count = 0;
    uint8_t precursor_mz_source = 0;     // 0=missing, 1=selected_ion, 2=isolation_target
    int8_t centroided = -1;              // -1=None, 0=False, 1=True
    double fragment_intensity = -1.0;    // NaN if None
    int32_t peak_count = -1;             // -1 if None
    uint8_t intensity_source = 0;        // 0=unavailable, 1=metadata, 2=preceding_ms1
    uint8_t polarity_source = 0;         // 0=metadata, 1=unknown, 2=precursor_reference
    int8_t intensity_polarity = POL_UNKNOWN;
    // Preceding MS1 scan index in MS1Store by polarity at stream emission time
    int32_t prev_ms1_pos = -1;
    int32_t prev_ms1_neg = -1;
    int32_t prev_ms1_unk = -1;
    // Offset into MS2Store flat arrays (0..0 if not retained)
    int64_t peak_start = 0;
    int64_t peak_stop = 0;
    bool has_peaks = false;
};

struct ProfileCentroidCache {
    bool valid = false;
    double noise_window_da = 0.0;
    int profile_min_points = 0;
    double profile_gap_factor = 0.0;
    std::vector<int64_t> offsets;  // length n_scans + 1 (only populated for !centroided scans)
    std::vector<double> mz;
    std::vector<double> intensity;
    std::vector<double> thr;
};

struct DecodedFile {
    bool fallback_python = false;
    MS1Store ms1;
    std::vector<MS2RecordRec> ms2;
    std::vector<double> ms2_mz;
    std::vector<double> ms2_int;
    mutable ProfileCentroidCache profile_cache;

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
    const double* mz, const double* intensity, size_t n, double width, std::vector<double>& out
);
void centroid_profile_cpp(
    const double* mz, const double* intensity, const double* baseline, const double* threshold,
    size_t n, int min_points, double gap_factor,
    std::vector<double>& out_mz, std::vector<double>& out_int, std::vector<double>& out_thr
);
void merge_centroids_cpp(
    const double* mz, const double* intensity, const double* threshold, size_t n, double tol,
    std::vector<double>& out_mz, std::vector<double>& out_int, std::vector<double>& out_thr
);

}  // namespace mcx
