#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.hpp"
#include "core_ops.hpp"
#include "ms2_grouping.hpp"
#include "xml_reader.hpp"

namespace {

constexpr const char* DECODED_FILE_CAPSULE = "masscubex.DecodedFile";

static void decoded_file_destructor(PyObject* cap) {
    auto* ptr = static_cast<mcx::DecodedFile*>(PyCapsule_GetPointer(cap, DECODED_FILE_CAPSULE));
    delete ptr;
}

static mcx::DecodedFile* get_decoded_file(PyObject* cap) {
    auto* ptr = static_cast<mcx::DecodedFile*>(PyCapsule_GetPointer(cap, DECODED_FILE_CAPSULE));
    if (!ptr) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "Invalid or released DecodedFile handle");
    }
    return ptr;
}

// Helpers to extract fields from Python dicts safely (borrowing references)
static bool dict_get_bool(PyObject* d, const char* key, bool defval) {
    PyObject* v = PyDict_GetItemString(d, key);
    if (!v || v == Py_None) return defval;
    int t = PyObject_IsTrue(v);
    return (t > 0);
}

static int dict_get_int(PyObject* d, const char* key, int defval) {
    PyObject* v = PyDict_GetItemString(d, key);
    if (!v || v == Py_None) return defval;
    long val = PyLong_AsLong(v);
    if (val == -1 && PyErr_Occurred()) { PyErr_Clear(); return defval; }
    return static_cast<int>(val);
}

static size_t dict_get_size(PyObject* d, const char* key, size_t defval) {
    PyObject* v = PyDict_GetItemString(d, key);
    if (!v || v == Py_None) return defval;
    unsigned long long val = PyLong_AsUnsignedLongLong(v);
    if (val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) { PyErr_Clear(); return defval; }
    return static_cast<size_t>(val);
}

static double dict_get_double(PyObject* d, const char* key, double defval) {
    PyObject* v = PyDict_GetItemString(d, key);
    if (!v || v == Py_None) return defval;
    double val = PyFloat_AsDouble(v);
    if (val == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return defval; }
    return val;
}

static std::string dict_get_str(PyObject* d, const char* key, const char* defval = "") {
    PyObject* v = PyDict_GetItemString(d, key);
    if (!v || v == Py_None || !PyUnicode_Check(v)) return defval;
    Py_ssize_t sz = 0;
    const char* p = PyUnicode_AsUTF8AndSize(v, &sz);
    return p ? std::string(p, static_cast<size_t>(sz)) : std::string(defval);
}

static mcx::PolarityConfigCpp parse_pol_config(PyObject* d) {
    mcx::PolarityConfigCpp c;
    c.mz_tolerance_ppm = dict_get_double(d, "mz_tolerance_ppm", 0.0);
    c.mz_tolerance_da = dict_get_double(d, "mz_tolerance_da", 0.01);
    c.centroid_mz_tolerance_da = dict_get_double(d, "centroid_mz_tolerance_da", 0.002);
    c.noise_mode = dict_get_int(d, "noise_mode", 1);
    c.noise_estimator = dict_get_int(d, "noise_estimator", 0);
    c.noise_fraction = dict_get_double(d, "noise_fraction", 0.10);
    c.noise_window_da = dict_get_double(d, "noise_window_da", 100.0);
    c.noise_sigma = dict_get_double(d, "noise_sigma", 3.5);
    c.noise_clip_sigma = dict_get_double(d, "noise_clip_sigma", 2.0);
    c.noise_iterations = dict_get_int(d, "noise_iterations", 2);
    c.noise_min_neighbors = dict_get_int(d, "noise_min_neighbors", 5);
    c.min_intensity = dict_get_double(d, "min_intensity", 0.0);
    c.min_scans = dict_get_int(d, "min_scans", 5);
    c.max_gap_scans = dict_get_int(d, "max_gap_scans", 3);
    c.max_gap_seconds = dict_get_double(d, "max_gap_seconds", 0.0);
    c.segment = dict_get_bool(d, "segment", true);
    c.peak_shape_guard = dict_get_bool(d, "peak_shape_guard", true);
    c.peak_noise_score_limit = dict_get_double(d, "peak_noise_score_limit", 3.0);
    c.smoothing_sigma = dict_get_double(d, "smoothing_sigma", 0.6);
    c.smoothing_seconds = dict_get_double(d, "smoothing_seconds", 0.0);
    c.peak_prominence = dict_get_double(d, "peak_prominence", 0.03);
    c.peak_distance = dict_get_int(d, "peak_distance", 3);
    c.peak_distance_seconds = dict_get_double(d, "peak_distance_seconds", 0.0);
    c.segmentation_passes = dict_get_int(d, "segmentation_passes", 2);
    c.profile_centroid = dict_get_bool(d, "profile_centroid", true);
    c.profile_min_points = dict_get_int(d, "profile_min_points", 3);
    c.profile_gap_factor = dict_get_double(d, "profile_gap_factor", 4.0);
    c.quant_peak_area = dict_get_bool(d, "quant_peak_area", false);
    c.ms2_mz_tolerance_ppm = dict_get_double(d, "ms2_mz_tolerance_ppm", 0.0);
    c.ms2_mz_tolerance_da = dict_get_double(d, "ms2_mz_tolerance_da", 0.1);
    c.ms2_rt_tolerance = dict_get_double(d, "ms2_rt_tolerance", 0.0);
    c.ms2_max_isolation_width = dict_get_double(d, "ms2_max_isolation_width", 0.0);
    c.ms2_gapfill_rt_window = dict_get_double(d, "ms2_gapfill_rt_window", 5.0);
    c.ms2_seed_rt_tolerance = dict_get_double(d, "ms2_seed_rt_tolerance", 5.0);
    c.gapfill_mz_tolerance_ppm = dict_get_double(d, "gapfill_mz_tolerance_ppm", 10.0);
    c.gapfill_mz_tolerance_da = dict_get_double(d, "gapfill_mz_tolerance_da", 0.002);
    c.gapfill_noise_fraction = dict_get_double(d, "gapfill_noise_fraction", 0.1);
    c.precursor_max_age_seconds = dict_get_double(d, "precursor_max_age_seconds", 15.0);
    c.gapfill_max_gap_seconds = dict_get_double(d, "gapfill_max_gap_seconds", 15.0);
    c.group_mz_tolerance_ppm = dict_get_double(d, "group_mz_tolerance_ppm", 0.0);
    c.group_mz_tolerance_da = dict_get_double(d, "group_mz_tolerance_da", 0.01);
    c.group_eic_mz_tolerance_da = dict_get_double(d, "group_eic_mz_tolerance_da", 0.005);
    c.group_rt_tolerance = dict_get_double(d, "group_rt_tolerance", 3.0);
    c.group_min_correlation = dict_get_double(d, "group_min_correlation", 0.85);
    c.is_tuned = dict_get_bool(d, "is_tuned", false);

    PyObject* regs = PyDict_GetItemString(d, "regions");
    if (regs && PySequence_Check(regs)) {
        Py_ssize_t nr = PySequence_Size(regs);
        c.regions.reserve(static_cast<size_t>(nr));
        for (Py_ssize_t i = 0; i < nr; ++i) {
            PyObject* item = PySequence_GetItem(regs, i);
            if (item && PyTuple_Check(item) && PyTuple_Size(item) == 8) {
                mcx::MassRegionRec mr{};
                mr.lower = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 0));
                PyObject* up = PyTuple_GET_ITEM(item, 1);
                mr.upper = (up == Py_None) ? std::numeric_limits<double>::infinity() : PyFloat_AsDouble(up);
                mr.ms1_da = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 2));
                mr.ms1_ppm = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 3));
                mr.ms2_da = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 4));
                mr.ms2_ppm = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 5));
                mr.gap_da = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 6));
                mr.gap_ppm = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 7));
                c.regions.push_back(mr);
            }
            Py_XDECREF(item);
        }
    }
    return c;
}

static mcx::AdductRuleCpp parse_adduct_tuple(PyObject* tup) {
    mcx::AdductRuleCpp r;
    r.id = static_cast<int32_t>(PyLong_AsLong(PyTuple_GET_ITEM(tup, 0)));
    Py_ssize_t sz = 0;
    const char* nm = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(tup, 1), &sz);
    r.name = nm ? std::string(nm, static_cast<size_t>(sz)) : std::string();
    r.charge = static_cast<int32_t>(PyLong_AsLong(PyTuple_GET_ITEM(tup, 2)));
    r.molecules = static_cast<int32_t>(PyLong_AsLong(PyTuple_GET_ITEM(tup, 3)));
    r.mass_shift = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 4));
    r.is_neutral_loss = (PyObject_IsTrue(PyTuple_GET_ITEM(tup, 5)) > 0);
    return r;
}

static void set_stream_error(const std::string& err, int err_kind) {
    if (err_kind == 1) {
        PyErr_SetString(PyExc_EOFError, err.c_str());
        return;
    }
    if (err_kind == 2) {
        PyObject* gzip_mod = PyImport_ImportModule("gzip");
        if (gzip_mod) {
            PyObject* exc_cls = PyObject_GetAttrString(gzip_mod, "BadGzipFile");
            Py_DECREF(gzip_mod);
            if (exc_cls) {
                PyErr_SetString(exc_cls, err.c_str());
                Py_DECREF(exc_cls);
                return;
            }
        }
        PyErr_Clear();
        PyErr_SetString(PyExc_OSError, err.c_str());
        return;
    }
    PyErr_SetString(PyExc_ValueError, err.c_str());
}

static inline double round_half_even_exact(double x, int digits) {
    static constexpr double SCALES[7] = {1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0};
    // Keep x * sc strictly below 2^52 (4.5e15) on the nearbyint fast path so scaling never loses mantissa bits.
    static constexpr double SAFE_LIMITS[7] = {4.5e15, 4.5e14, 4.5e13, 4.5e12, 4.5e11, 4.5e10, 4.5e9};
    if (!std::isfinite(x) || std::abs(x) >= 9.007199254740992e15 || digits < 0 || digits > 6) return x;
    double sc = SCALES[digits];
    if (std::abs(x) < SAFE_LIMITS[digits]) {
        double scaled = x * sc;
        double frac = std::abs(scaled - std::floor(scaled) - 0.5);
        if (frac > 1e-6) {
            double out = std::nearbyint(scaled) / sc;
            return (out == 0.0) ? 0.0 : out;
        }
    }
    // Locale-independent exact CPython dtoa half-even rounding (GIL held).
    char* s = PyOS_double_to_string(x, 'f', digits, 0, nullptr);
    if (s) {
        double out = PyOS_string_to_double(s, nullptr, nullptr);
        PyMem_Free(s);
        if (PyErr_Occurred()) PyErr_Clear();
        return (out == 0.0) ? 0.0 : out;
    }
    if (PyErr_Occurred()) PyErr_Clear();
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, x);
    double out = std::strtod(buf, nullptr);
    return (out == 0.0) ? 0.0 : out;
}

static const char* quant_status_cstr(uint8_t s) {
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
        default: return "detected";
    }
}

static const char* gapfill_status_cstr(uint8_t s) {
    switch (s) {
        case 1: return "peak_bounds";
        case 2: return "single_observation";
        case 3: return "fixed_window";
        case 4: return "no_ms1_signal";
        case 5: return "no_local_ms1_signal";
        case 6: return "no_local_peak";
        case 7: return "sampling_limit";
        default: return nullptr;
    }
}

static const char* pol_source_cstr(uint8_t s) {
    if (s == 1) return "unknown";
    if (s == 2) return "precursor_reference";
    return "metadata";
}

static PyObject* acquisition_result_to_pydict(const mcx::AcquisitionResult& res) {
    PyObject* out = PyDict_New();
    if (!out) return nullptr;

    auto set_str = [&](const char* k, const std::string& v) {
        PyObject* o = PyUnicode_FromStringAndSize(v.data(), static_cast<Py_ssize_t>(v.size()));
        PyDict_SetItemString(out, k, o);
        Py_DECREF(o);
    };
    auto set_i64 = [&](const char* k, int64_t v) {
        PyObject* o = PyLong_FromLongLong(v);
        PyDict_SetItemString(out, k, o);
        Py_DECREF(o);
    };
    auto set_str_tuple = [&](const char* k, const std::vector<std::string>& vec) {
        PyObject* tup = PyTuple_New(static_cast<Py_ssize_t>(vec.size()));
        for (size_t i = 0; i < vec.size(); ++i) {
            PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(i),
                             PyUnicode_FromStringAndSize(vec[i].data(), static_cast<Py_ssize_t>(vec[i].size())));
        }
        PyDict_SetItemString(out, k, tup);
        Py_DECREF(tup);
    };

    set_str("mode", res.mode);
    set_str("confidence", res.confidence);
    set_str_tuple("evidence", res.evidence);
    set_str_tuple("dia_families", res.dia_families);
    set_str("vendor", res.vendor);
    set_str_tuple("instrument_models", res.instrument_models);
    set_i64("spectra_inspected", res.spectra_inspected);
    set_i64("chromatograms_inspected", res.chromatograms_inspected);
    set_i64("non_ms_spectra_inspected", res.non_ms_spectra_inspected);
    PyDict_SetItemString(out, "inspection_complete", res.inspection_complete ? Py_True : Py_False);

    PyObject* levels = PyDict_New();
    for (const auto& kv : res.ms_levels) {
        std::string ks = std::to_string(kv.first);
        PyObject* vo = PyLong_FromLongLong(kv.second);
        PyDict_SetItemString(levels, ks.c_str(), vo);
        Py_DECREF(vo);
    }
    PyDict_SetItemString(out, "ms_levels", levels);
    Py_DECREF(levels);
    return out;
}

static mcx::ReadOptions parse_read_options(PyObject* opts_dict) {
    mcx::ReadOptions opts;
    opts.assume_centroid = dict_get_bool(opts_dict, "assume_centroid", false);
    opts.infer_ms1_representation = dict_get_bool(opts_dict, "infer_ms1_representation", true);
    opts.include_ms2 = dict_get_bool(opts_dict, "include_ms2", true);
    opts.decode_ms2 = dict_get_bool(opts_dict, "decode_ms2", true);
    opts.sum_ms2 = dict_get_bool(opts_dict, "sum_ms2", true);
    opts.im_collapse = dict_get_bool(opts_dict, "im_collapse", true);
    opts.decode_threads = dict_get_int(opts_dict, "decode_threads", 1);
    opts.do_preprocess_ms2 = dict_get_bool(opts_dict, "do_preprocess_ms2", false);
    opts.ms2_min_intensity = dict_get_double(opts_dict, "ms2_min_intensity", 0.0);
    opts.ms2_relative_intensity = dict_get_double(opts_dict, "ms2_relative_intensity", 0.0);
    opts.centroid_mz_tolerance_da = dict_get_double(opts_dict, "centroid_mz_tolerance_da", 0.002);
    opts.noise_window_da = dict_get_double(opts_dict, "noise_window_da", 100.0);
    opts.profile_min_points = dict_get_int(opts_dict, "profile_min_points", 3);
    opts.profile_gap_factor = dict_get_double(opts_dict, "profile_gap_factor", 4.0);
    opts.isf_min_relative_intensity = dict_get_double(opts_dict, "isf_min_relative_intensity", 0.0);
    opts.isf_max_peaks = dict_get_int(opts_dict, "isf_max_peaks", 0);
    opts.retain_ms2_peaks = dict_get_bool(opts_dict, "retain_ms2_peaks", true);
    opts.inline_profile_centroid = dict_get_bool(opts_dict, "inline_profile_centroid", false);
    opts.drop_raw_profile_if_no_ms2 = dict_get_bool(opts_dict, "drop_raw_profile_if_no_ms2", true);
    opts.inline_profile_postfilter = dict_get_bool(opts_dict, "inline_profile_postfilter", false);
    opts.noise_estimator = dict_get_int(opts_dict, "noise_estimator", 0);
    opts.noise_fraction = dict_get_double(opts_dict, "noise_fraction", 0.10);
    opts.noise_sigma = dict_get_double(opts_dict, "noise_sigma", 3.5);
    opts.noise_clip_sigma = dict_get_double(opts_dict, "noise_clip_sigma", 2.0);
    opts.noise_iterations = dict_get_int(opts_dict, "noise_iterations", 2);
    opts.noise_min_neighbors = dict_get_int(opts_dict, "noise_min_neighbors", 5);
    opts.min_intensity = dict_get_double(opts_dict, "min_intensity", 0.0);
    opts.inline_pilot_prep = dict_get_bool(opts_dict, "inline_pilot_prep", false);
    opts.tuning_peak_limit = dict_get_int(opts_dict, "tuning_peak_limit", 128);
    opts.tuning_search_da = dict_get_double(opts_dict, "tuning_search_da", 0.025);
    opts.tuning_search_ppm = dict_get_double(opts_dict, "tuning_search_ppm", 50.0);
    PyObject* brks = PyDict_GetItemString(opts_dict, "tuning_mz_breaks");
    if (brks && PySequence_Check(brks)) {
        Py_ssize_t nb = PySequence_Size(brks);
        opts.tuning_mz_breaks.reserve(static_cast<size_t>(nb));
        for (Py_ssize_t i = 0; i < nb; ++i) {
            PyObject* it = PySequence_GetItem(brks, i);
            if (it) {
                opts.tuning_mz_breaks.push_back(PyFloat_AsDouble(it));
                Py_DECREF(it);
            }
        }
    }
    opts.ms1_spill_bytes = dict_get_size(opts_dict, "ms1_spill_bytes", 64ULL << 20);
    opts.temp_dir = dict_get_str(opts_dict, "temp_dir", "");
    return opts;
}

// ============================================================================
// 1. inspect_acquisition(path) -> dict | None
// ============================================================================

static PyObject* py_inspect_acquisition(PyObject*, PyObject* args) {
    const char* path_c = nullptr;
    Py_ssize_t path_len = 0;
    if (!PyArg_ParseTuple(args, "s#", &path_c, &path_len)) return nullptr;
    std::string path(path_c, static_cast<size_t>(path_len));

    mcx::AcquisitionResult res;
    std::string err;
    int err_kind = 0;
    Py_BEGIN_ALLOW_THREADS
    try {
        res = mcx::inspect_acquisition_cpp(path);
    } catch (const mcx::StreamBadGzipError& e) {
        err = e.what();
        err_kind = 2;
    } catch (const mcx::StreamEOFError& e) {
        err = e.what();
        err_kind = 1;
    } catch (const std::exception& e) {
        err = e.what();
    }
    Py_END_ALLOW_THREADS

    if (!err.empty()) {
        set_stream_error(err, err_kind);
        return nullptr;
    }
    if (res.fallback_python) {
        Py_RETURN_NONE;
    }
    return acquisition_result_to_pydict(res);
}

// ============================================================================
// 2. read_file(path, opts_dict) -> PyCapsule | None
//    read_and_inspect(path, opts_dict, dia_policy) -> (acq_dict, cap|None, read_err|None) | None
// ============================================================================

static PyObject* py_read_file(PyObject*, PyObject* args) {
    const char* path_c = nullptr;
    Py_ssize_t path_len = 0;
    PyObject* opts_dict = nullptr;
    if (!PyArg_ParseTuple(args, "s#O!", &path_c, &path_len, &PyDict_Type, &opts_dict)) return nullptr;

    std::string path(path_c, static_cast<size_t>(path_len));
    mcx::ReadOptions opts = parse_read_options(opts_dict);

    std::unique_ptr<mcx::DecodedFile> df;
    std::string err;
    int err_kind = 0;
    Py_BEGIN_ALLOW_THREADS
    try {
        df = mcx::read_file_cpp(path, opts);
    } catch (const mcx::StreamBadGzipError& e) {
        err = e.what();
        err_kind = 2;
    } catch (const mcx::StreamEOFError& e) {
        err = e.what();
        err_kind = 1;
    } catch (const std::exception& e) {
        err = e.what();
    }
    Py_END_ALLOW_THREADS

    if (!err.empty()) {
        set_stream_error(err, err_kind);
        return nullptr;
    }
    if (!df || df->fallback_python) {
        Py_RETURN_NONE;
    }
    return PyCapsule_New(df.release(), DECODED_FILE_CAPSULE, decoded_file_destructor);
}

static PyObject* py_read_and_inspect(PyObject*, PyObject* args) {
    const char* path_c = nullptr;
    Py_ssize_t path_len = 0;
    PyObject* opts_dict = nullptr;
    const char* dia_c = nullptr;
    Py_ssize_t dia_len = 0;
    if (!PyArg_ParseTuple(args, "s#O!s#", &path_c, &path_len, &PyDict_Type, &opts_dict, &dia_c, &dia_len)) {
        return nullptr;
    }

    std::string path(path_c, static_cast<size_t>(path_len));
    std::string dia_policy(dia_c, static_cast<size_t>(dia_len));
    mcx::ReadOptions opts = parse_read_options(opts_dict);

    mcx::ReadAndInspectResult r;
    std::string err;
    int err_kind = 0;
    Py_BEGIN_ALLOW_THREADS
    try {
        r = mcx::read_and_inspect_cpp(path, opts, dia_policy);
    } catch (const mcx::StreamBadGzipError& e) {
        err = e.what();
        err_kind = 2;
    } catch (const mcx::StreamEOFError& e) {
        err = e.what();
        err_kind = 1;
    } catch (const mcx::AcqMetadataError& e) {
        err = e.what();
    } catch (const std::exception& e) {
        err = e.what();
    }
    Py_END_ALLOW_THREADS

    if (!err.empty()) {
        set_stream_error(err, err_kind);
        return nullptr;
    }
    if (r.fallback_python) {
        Py_RETURN_NONE;
    }

    PyObject* acq_dict = acquisition_result_to_pydict(r.acq);
    if (!acq_dict) return nullptr;
    PyObject* cap_obj = nullptr;
    if (r.file) {
        cap_obj = PyCapsule_New(r.file.release(), DECODED_FILE_CAPSULE, decoded_file_destructor);
        if (!cap_obj) {
            Py_DECREF(acq_dict);
            return nullptr;
        }
    } else {
        Py_INCREF(Py_None);
        cap_obj = Py_None;
    }
    PyObject* err_obj = nullptr;
    if (!r.read_error.empty()) {
        err_obj = PyUnicode_FromStringAndSize(r.read_error.data(), static_cast<Py_ssize_t>(r.read_error.size()));
    } else {
        Py_INCREF(Py_None);
        err_obj = Py_None;
    }
    PyObject* tup = PyTuple_New(3);
    PyTuple_SET_ITEM(tup, 0, acq_dict);
    PyTuple_SET_ITEM(tup, 1, cap_obj);
    PyTuple_SET_ITEM(tup, 2, err_obj);
    return tup;
}

static PyObject* py_release_file(PyObject*, PyObject* args) {
    PyObject* cap = nullptr;
    if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
    if (PyCapsule_IsValid(cap, DECODED_FILE_CAPSULE)) {
        auto* ptr = static_cast<mcx::DecodedFile*>(PyCapsule_GetPointer(cap, DECODED_FILE_CAPSULE));
        delete ptr;
        PyCapsule_SetDestructor(cap, nullptr);
        PyCapsule_SetName(cap, "masscubex.DecodedFile.released");
        mcx::trim_malloc_heap();
    }
    Py_RETURN_NONE;
}

static PyObject* py_file_cache_info(PyObject*, PyObject* args) {
    PyObject* cap = nullptr;
    if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
    auto* df = get_decoded_file(cap);
    if (!df) return nullptr;
    PyObject* d = PyDict_New();
    PyObject* n1 = PyLong_FromSize_t(df->ms1.n_scans());
    PyObject* n2 = PyLong_FromSize_t(df->ms2.size());
    PyObject* pts = PyLong_FromSize_t(df->ms1.total_points());
    PyDict_SetItemString(d, "ms1_scans", n1);
    PyDict_SetItemString(d, "ms2_scans", n2);
    PyDict_SetItemString(d, "ms1_points", pts);
    bool any_spilled = df->ms1.spilled() || df->profile_cache.data.spilled ||
                       df->preproc_cache.data.spilled || df->pilot_cache.data.spilled ||
                       df->ms2_peaks.spilled;
    PyDict_SetItemString(d, "spilled", any_spilled ? Py_True : Py_False);
    Py_DECREF(n1); Py_DECREF(n2); Py_DECREF(pts);
    return d;
}

// ============================================================================
// 3. run_pilot_calibration(decoded_cap, pilot_cfg_dict) -> (pol_list, ms2_list)
// ============================================================================

static PyObject* py_run_pilot_calibration(PyObject*, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* cfg_dict = nullptr;
    if (!PyArg_ParseTuple(args, "OO!", &cap, &PyDict_Type, &cfg_dict)) return nullptr;
    auto* df = get_decoded_file(cap);
    if (!df) return nullptr;

    mcx::PilotConfigCpp cfg;
    cfg.tuning_max_peaks = dict_get_int(cfg_dict, "tuning_max_peaks", 100);
    cfg.tuning_min_gaussian_similarity = dict_get_double(cfg_dict, "tuning_min_gaussian_similarity", 0.8);
    cfg.tuning_search_ppm = dict_get_double(cfg_dict, "tuning_search_ppm", 50.0);
    cfg.tuning_search_da = dict_get_double(cfg_dict, "tuning_search_da", 0.025);
    cfg.tuning_peak_limit = dict_get_int(cfg_dict, "tuning_peak_limit", 128);
    cfg.tuning_block_scans = dict_get_int(cfg_dict, "tuning_block_scans", 512);
    cfg.tuning_block_seconds = dict_get_double(cfg_dict, "tuning_block_seconds", 120.0);
    cfg.centroid_mz_tolerance_da = dict_get_double(cfg_dict, "centroid_mz_tolerance_da", 0.002);
    cfg.noise_window_da = dict_get_double(cfg_dict, "noise_window_da", 100.0);
    cfg.profile_centroid = dict_get_bool(cfg_dict, "profile_centroid", true);
    cfg.profile_min_points = dict_get_int(cfg_dict, "profile_min_points", 3);
    cfg.profile_gap_factor = dict_get_double(cfg_dict, "profile_gap_factor", 4.0);
    cfg.max_gap_seconds = dict_get_double(cfg_dict, "max_gap_seconds", 0.0);
    PyObject* brks = PyDict_GetItemString(cfg_dict, "mz_breaks");
    if (brks && PySequence_Check(brks)) {
        Py_ssize_t nb = PySequence_Size(brks);
        for (Py_ssize_t i = 0; i < nb; ++i) {
            PyObject* it = PySequence_GetItem(brks, i);
            if (it) {
                cfg.mz_breaks.push_back(PyFloat_AsDouble(it));
                Py_DECREF(it);
            }
        }
    }

    int n_threads = dict_get_int(cfg_dict, "n_threads", 1);
    bool skip_ms2_tuples = dict_get_bool(cfg_dict, "skip_ms2_tuples", false);
    std::vector<mcx::PilotPolResult> results;
    struct Ms2CalibItem { int8_t pol; double pmz; double rt; };
    std::vector<Ms2CalibItem> ms2_calib;
    std::string err;

    Py_BEGIN_ALLOW_THREADS
    try {
        results = mcx::run_pilot_calibration_cpp(*df, cfg, n_threads);
        if (!skip_ms2_tuples) {
            // Collect lightweight MS2 anchors for _precursor_errors (with precursor_ref polarity inference)
            const auto& ms1 = df->ms1;
            for (const auto& rec : df->ms2) {
                if (rec.precursor_count != 1 || !std::isfinite(rec.precursor_mz) ||
                    !std::isfinite(rec.rt) || rec.precursor_mz_source != 1) {
                    continue;
                }
                int8_t pol = rec.polarity;
                if (pol == mcx::POL_UNKNOWN && !rec.precursor_ref.empty()) {
                    int32_t cands[3] = {rec.prev_ms1_pos, rec.prev_ms1_neg, rec.prev_ms1_unk};
                    int32_t m_idx = -1;
                    int m_cnt = 0;
                    for (int k = 0; k < 3; ++k) {
                        if (cands[k] < 0) continue;
                        bool hit = (ms1.native_ids[cands[k]] == rec.precursor_ref);
                        if (!hit) {
                            for (const auto& s : ms1.collapsed_native_ids[cands[k]]) {
                                if (s == rec.precursor_ref) { hit = true; break; }
                            }
                        }
                        if (hit) { m_idx = cands[k]; ++m_cnt; }
                    }
                    if (m_cnt == 1 && ms1.polarities[m_idx] != mcx::POL_UNKNOWN) {
                        pol = ms1.polarities[m_idx];
                    }
                }
                ms2_calib.push_back({pol, rec.precursor_mz, rec.rt});
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
    }
    Py_END_ALLOW_THREADS

    if (!err.empty()) {
        PyErr_SetString(PyExc_ValueError, err.c_str());
        return nullptr;
    }

    PyObject* pol_list = PyList_New(static_cast<Py_ssize_t>(results.size()));
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        PyObject* d = PyDict_New();
        PyObject* ps = PyUnicode_FromString(mcx::polarity_to_str(r.polarity));
        PyDict_SetItemString(d, "polarity", ps); Py_DECREF(ps);

        // Candidates list of tuples (mz, rt, start, end, height, fwhm, width, err_da, err_ppm, obs, gsim, region)
        PyObject* clist = PyList_New(static_cast<Py_ssize_t>(r.candidates.size()));
        for (size_t k = 0; k < r.candidates.size(); ++k) {
            const auto& c = r.candidates[k];
            PyObject* tup = Py_BuildValue(
                "(dddddddddidi)",
                c.mz, c.rt, c.start, c.end, c.height, c.fwhm, c.width,
                c.mass_error_da, c.mass_error_ppm, c.observations, c.gsim, c.region
            );
            PyList_SET_ITEM(clist, static_cast<Py_ssize_t>(k), tup);
        }
        PyDict_SetItemString(d, "candidates", clist); Py_DECREF(clist);

        npy_intp ilen = static_cast<npy_intp>(r.all_intervals.size());
        PyObject* iarr = PyArray_SimpleNew(1, &ilen, NPY_FLOAT64);
        if (ilen > 0) {
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(iarr)),
                        r.all_intervals.data(), static_cast<size_t>(ilen) * sizeof(double));
        }
        PyDict_SetItemString(d, "all_intervals", iarr); Py_DECREF(iarr);

        PyObject* rej = PyDict_New();
        for (const auto& kv : r.rejected) {
            PyObject* vo = PyLong_FromLongLong(kv.second);
            PyDict_SetItemString(rej, kv.first.c_str(), vo);
            Py_DECREF(vo);
        }
        PyDict_SetItemString(d, "rejected", rej); Py_DECREF(rej);

        auto set_i64 = [&](const char* k, int64_t v) {
            PyObject* o = PyLong_FromLongLong(v);
            PyDict_SetItemString(d, k, o); Py_DECREF(o);
        };
        auto set_i64_list = [&](const char* k, const std::vector<int64_t>& vec) {
            PyObject* lst = PyList_New(static_cast<Py_ssize_t>(vec.size()));
            for (size_t j = 0; j < vec.size(); ++j)
                PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(j), PyLong_FromLongLong(vec[j]));
            PyDict_SetItemString(d, k, lst); Py_DECREF(lst);
        };
        auto set_opt_f64 = [&](const char* k, double v) {
            if (std::isfinite(v)) {
                PyObject* o = PyFloat_FromDouble(v);
                PyDict_SetItemString(d, k, o); Py_DECREF(o);
            } else {
                PyDict_SetItemString(d, k, Py_None);
            }
        };
        set_i64("ms1_scans", r.ms1_scans);
        set_i64("total_candidates", r.total_candidates);
        set_i64("metadata_scans", r.metadata_scans);
        set_i64("invalid_scans", r.invalid_scans);
        set_i64_list("selected_centroids", r.selected_centroids);
        set_i64_list("candidate_counts", r.candidate_counts);
        set_opt_f64("obs_low", r.obs_low);
        set_opt_f64("obs_high", r.obs_high);
        set_opt_f64("acq_low", r.acq_low);
        set_opt_f64("acq_high", r.acq_high);

        PyList_SET_ITEM(pol_list, static_cast<Py_ssize_t>(i), d);
    }

    PyObject* ms2_list = PyList_New(static_cast<Py_ssize_t>(ms2_calib.size()));
    for (size_t i = 0; i < ms2_calib.size(); ++i) {
        PyObject* tup = Py_BuildValue(
            "(sdd)", mcx::polarity_to_str(ms2_calib[i].pol), ms2_calib[i].pmz, ms2_calib[i].rt
        );
        PyList_SET_ITEM(ms2_list, static_cast<Py_ssize_t>(i), tup);
    }

    PyObject* ret = PyTuple_New(2);
    PyTuple_SET_ITEM(ret, 0, pol_list);
    PyTuple_SET_ITEM(ret, 1, ms2_list);
    return ret;
}

// ============================================================================
// 3b. match_calib_precursors(cap, polarity, peak_mzs, peak_starts, peak_ends, da, ppm)
//     O(N_ms2 log P) exact precursor-error matching without Python per-scan allocations!
// ============================================================================

static PyObject* py_match_calib_precursors(PyObject*, PyObject* args) {
    PyObject* cap = nullptr;
    const char* pol_c = nullptr;
    Py_ssize_t pol_len = 0;
    PyObject* mzs_obj = nullptr;
    PyObject* starts_obj = nullptr;
    PyObject* ends_obj = nullptr;
    double search_da = 0.0;
    double search_ppm = 0.0;
    if (!PyArg_ParseTuple(args, "Os#OOOdd", &cap, &pol_c, &pol_len,
                          &mzs_obj, &starts_obj, &ends_obj, &search_da, &search_ppm)) {
        return nullptr;
    }
    auto* df = get_decoded_file(cap);
    if (!df) return nullptr;
    int8_t target_pol = mcx::polarity_from_str(pol_c, static_cast<size_t>(pol_len));

    PyObject* mzs_arr = PyArray_FROM_OTF(mzs_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyObject* starts_arr = PyArray_FROM_OTF(starts_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyObject* ends_arr = PyArray_FROM_OTF(ends_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!mzs_arr || !starts_arr || !ends_arr) {
        Py_XDECREF(mzs_arr);
        Py_XDECREF(starts_arr);
        Py_XDECREF(ends_arr);
        return nullptr;
    }
    size_t np = static_cast<size_t>(PyArray_SIZE(reinterpret_cast<PyArrayObject*>(mzs_arr)));
    if (static_cast<size_t>(PyArray_SIZE(reinterpret_cast<PyArrayObject*>(starts_arr))) != np ||
        static_cast<size_t>(PyArray_SIZE(reinterpret_cast<PyArrayObject*>(ends_arr))) != np) {
        Py_DECREF(mzs_arr);
        Py_DECREF(starts_arr);
        Py_DECREF(ends_arr);
        PyErr_SetString(PyExc_ValueError, "Peak array length mismatch in match_calib_precursors");
        return nullptr;
    }

    const double* pmzs = static_cast<const double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(mzs_arr)));
    const double* pstarts = static_cast<const double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(starts_arr)));
    const double* pends = static_cast<const double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(ends_arr)));

    std::vector<std::vector<double>> residuals(np);
    Py_BEGIN_ALLOW_THREADS
    if (np > 0 && !df->ms2.empty()) {
        std::vector<size_t> order(np);
        for (size_t i = 0; i < np; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return pmzs[a] < pmzs[b];
        });
        std::vector<double> sorted_mz(np);
        for (size_t i = 0; i < np; ++i) sorted_mz[i] = pmzs[order[i]];

        const auto& ms1 = df->ms1;
        for (const auto& rec : df->ms2) {
            if (rec.precursor_count != 1 || !std::isfinite(rec.precursor_mz) ||
                !std::isfinite(rec.rt) || rec.precursor_mz_source != 1) {
                continue;
            }
            int8_t pol = rec.polarity;
            if (pol == mcx::POL_UNKNOWN && !rec.precursor_ref.empty()) {
                int32_t cands[3] = {rec.prev_ms1_pos, rec.prev_ms1_neg, rec.prev_ms1_unk};
                int32_t m_idx = -1;
                int m_cnt = 0;
                for (int k = 0; k < 3; ++k) {
                    if (cands[k] < 0) continue;
                    bool hit = (ms1.native_ids[cands[k]] == rec.precursor_ref);
                    if (!hit) {
                        for (const auto& s : ms1.collapsed_native_ids[cands[k]]) {
                            if (s == rec.precursor_ref) { hit = true; break; }
                        }
                    }
                    if (hit) { m_idx = cands[k]; ++m_cnt; }
                }
                if (m_cnt == 1 && ms1.polarities[m_idx] != mcx::POL_UNKNOWN) {
                    pol = ms1.polarities[m_idx];
                }
            }
            if (pol != target_pol) continue;
            double pmz = rec.precursor_mz;
            double rt = rec.rt;
            double tol = std::max(search_da, pmz * search_ppm * 1e-6);
            double pad = tol * (1.0 + 1e-12) + 1e-12;
            size_t lo = static_cast<size_t>(
                std::lower_bound(sorted_mz.begin(), sorted_mz.end(), pmz - pad) - sorted_mz.begin()
            );
            size_t hi = static_cast<size_t>(
                std::upper_bound(sorted_mz.begin() + static_cast<ptrdiff_t>(lo), sorted_mz.end(), pmz + pad) -
                sorted_mz.begin()
            );
            int hits = 0;
            size_t hit_idx = 0;
            for (size_t j = lo; j < hi; ++j) {
                size_t idx = order[j];
                if (pstarts[idx] <= rt && rt <= pends[idx] && std::abs(pmzs[idx] - pmz) <= tol) {
                    hit_idx = idx;
                    if (++hits > 1) break;
                }
            }
            if (hits == 1) {
                residuals[hit_idx].push_back(std::abs(pmz - pmzs[hit_idx]));
            }
        }
    }
    Py_END_ALLOW_THREADS

    Py_DECREF(mzs_arr);
    Py_DECREF(starts_arr);
    Py_DECREF(ends_arr);

    PyObject* out_list = PyList_New(static_cast<Py_ssize_t>(np));
    for (size_t i = 0; i < np; ++i) {
        npy_intp len = static_cast<npy_intp>(residuals[i].size());
        PyObject* arr = PyArray_SimpleNew(1, &len, NPY_FLOAT64);
        if (len > 0) {
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr)),
                        residuals[i].data(), static_cast<size_t>(len) * sizeof(double));
        }
        PyList_SET_ITEM(out_list, static_cast<Py_ssize_t>(i), arr);
    }
    return out_list;
}

// ============================================================================
// 4. extract_and_process(cap, cfg_by_pol, default_cfg, run_opts) -> (cols, stats)
// ============================================================================

static PyObject* py_extract_and_process(PyObject*, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* cfg_map = nullptr;
    PyObject* def_cfg_dict = nullptr;
    PyObject* opts_dict = nullptr;
    if (!PyArg_ParseTuple(args, "OO!O!O!", &cap, &PyDict_Type, &cfg_map,
                          &PyDict_Type, &def_cfg_dict, &PyDict_Type, &opts_dict)) {
        return nullptr;
    }
    auto* df = get_decoded_file(cap);
    if (!df) return nullptr;

    mcx::PolarityConfigCpp default_cfg = parse_pol_config(def_cfg_dict);
    std::unordered_map<int8_t, mcx::PolarityConfigCpp> cfg_by_pol;
    {
        PyObject *key = nullptr, *val = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(cfg_map, &pos, &key, &val)) {
            if (PyUnicode_Check(key) && PyDict_Check(val)) {
                Py_ssize_t sz = 0;
                const char* ps = PyUnicode_AsUTF8AndSize(key, &sz);
                int8_t pc = mcx::polarity_from_str(ps, static_cast<size_t>(sz));
                cfg_by_pol[pc] = parse_pol_config(val);
            }
        }
    }

    mcx::PipelineRunOptions opts;
    opts.associate_ms2 = dict_get_bool(opts_dict, "associate_ms2", true);
    opts.ms2_seeded_features = dict_get_bool(opts_dict, "ms2_seeded_features", true);
    opts.group_ions = dict_get_bool(opts_dict, "group_ions", true);
    opts.group_isf = dict_get_bool(opts_dict, "group_isf", true);
    opts.include_ion_relations = dict_get_bool(opts_dict, "include_ion_relations", false);
    opts.quant_peak_area = dict_get_bool(opts_dict, "quant_peak_area", false);
    opts.best_ms2_mode = dict_get_int(opts_dict, "best_ms2_mode", 0);
    opts.group_min_correlation = dict_get_double(opts_dict, "group_min_correlation", 0.85);
    bool do_eic_bleed = dict_get_bool(opts_dict, "do_eic_bleed", true);
    bool do_round = dict_get_bool(opts_dict, "round_floats", true);
    bool consume_decoded = dict_get_bool(opts_dict, "consume_decoded", true);
    int n_threads = dict_get_int(opts_dict, "n_threads", 1);

    PyObject* add_seq = PyDict_GetItemString(opts_dict, "adducts");
    if (add_seq && PySequence_Check(add_seq)) {
        Py_ssize_t na = PySequence_Size(add_seq);
        opts.adducts.reserve(static_cast<size_t>(na));
        for (Py_ssize_t i = 0; i < na; ++i) {
            PyObject* it = PySequence_GetItem(add_seq, i);
            if (it && PyTuple_Check(it) && PyTuple_Size(it) == 6) {
                opts.adducts.push_back(parse_adduct_tuple(it));
            }
            Py_XDECREF(it);
        }
    }
    PyObject* dpos = PyDict_GetItemString(opts_dict, "default_pos");
    if (dpos && PyTuple_Check(dpos) && PyTuple_Size(dpos) == 6) opts.default_pos = parse_adduct_tuple(dpos);
    PyObject* dneg = PyDict_GetItemString(opts_dict, "default_neg");
    if (dneg && PyTuple_Check(dneg) && PyTuple_Size(dneg) == 6) opts.default_neg = parse_adduct_tuple(dneg);

    std::unique_ptr<mcx::ExtractedState> state;
    std::vector<int64_t> ms2_scan_nums;
    mcx::PostProcessStats pp_stats;
    double t_extract = 0.0;
    std::string err;

    Py_BEGIN_ALLOW_THREADS
    try {
        if (consume_decoded) {
            df->pilot_cache.clear();
        }
        auto t0 = std::chrono::steady_clock::now();
        state = mcx::extract_features_cpp(
            *df, cfg_by_pol, default_cfg,
            opts.group_ions,                         // keep_post_ms1
            opts.group_ions || opts.associate_ms2,   // keep_traces (matches Python summary.py!)
            do_eic_bleed,
            n_threads
        );
        auto t1 = std::chrono::steady_clock::now();
        t_extract = std::chrono::duration<double>(t1 - t0).count();
        if (consume_decoded) {
            df->preproc_cache.clear();
        }

        std::vector<mcx::MS2RecordRec> ms2_records;
        mcx::run_ms2_and_grouping_cpp(
            *df, *state, cfg_by_pol, default_cfg, opts, ms2_records, pp_stats, consume_decoded, n_threads
        );
        // Only scan_number is needed for ms2_scan_numbers column; free full MS2RecordRec vector immediately!
        ms2_scan_nums.resize(ms2_records.size());
        for (size_t i = 0; i < ms2_records.size(); ++i) {
            ms2_scan_nums[i] = ms2_records[i].scan_number;
        }
        std::vector<mcx::MS2RecordRec>().swap(ms2_records);
        mcx::trim_malloc_heap();
    } catch (const std::exception& e) {
        err = e.what();
    }
    Py_END_ALLOW_THREADS

    if (!err.empty()) {
        PyErr_SetString(PyExc_ValueError, err.c_str());
        return nullptr;
    }

    const auto& feats = state->features;
    size_t nf = feats.size();

    // Validate core quant & float columns finite (matching output.py overflow checks)
    for (size_t i = 0; i < nf; ++i) {
        const auto& f = feats[i];
        if (!std::isfinite(f.mz) ||
            (f.has_peak_height && !std::isfinite(f.peak_height)) ||
            (f.has_peak_area && !std::isfinite(f.peak_area)) ||
            !std::isfinite(f.rt_apex) || !std::isfinite(f.rt_start) || !std::isfinite(f.rt_end) ||
            (f.has_apex_noise_threshold && !std::isfinite(f.apex_noise_threshold)) ||
            (f.has_fwhm && !std::isfinite(f.fwhm_seconds)) ||
            (f.has_noise_score && !std::isfinite(f.noise_score)) ||
            (f.has_gsim && !std::isfinite(f.gaussian_similarity)) ||
            (f.has_best_ms2_precursor_mz && !std::isfinite(f.best_ms2_precursor_mz)) ||
            (f.has_best_ms2_isolation_width && !std::isfinite(f.best_ms2_isolation_width)) ||
            (f.has_best_ms2_fragment_intensity && !std::isfinite(f.best_ms2_fragment_intensity))) {
            PyErr_Format(PyExc_ValueError,
                         "Non-finite feature value (numerical overflow) in feature %zu", i + 1);
            return nullptr;
        }
        if (opts.include_ion_relations && i < state->relations.size()) {
            for (const auto& r : state->relations[i]) {
                if (!std::isfinite(r.mass_error_ppm) ||
                    (r.has_correlation && !std::isfinite(r.correlation)) ||
                    (r.has_neutral_mass && !std::isfinite(r.neutral_mass)) ||
                    (r.kind == 3 && (!std::isfinite(r.fragment_mz) || !std::isfinite(r.fragment_rel_int)))) {
                    PyErr_Format(PyExc_ValueError,
                                 "Non-finite ion evidence in feature %zu", i + 1);
                    return nullptr;
                }
            }
        }
    }

    npy_intp dims[1] = {static_cast<npy_intp>(nf)};
    PyObject* cols = PyDict_New();
    if (!cols) return nullptr;

    auto make_f64_col = [&](const char* name, int digits, auto getter, auto has_getter) {
        PyObject* vals_arr = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
        PyObject* mask_arr = PyArray_SimpleNew(1, dims, NPY_BOOL);
        auto* vp = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(vals_arr)));
        auto* mp = static_cast<npy_bool*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(mask_arr)));
        bool any_null = false;
        for (size_t i = 0; i < nf; ++i) {
            if (has_getter(feats[i])) {
                double v = getter(feats[i]);
                vp[i] = do_round ? round_half_even_exact(v, digits) : v;
                mp[i] = 0;
            } else {
                vp[i] = 0.0;
                mp[i] = 1;
                any_null = true;
            }
        }
        PyObject* tup = PyTuple_New(2);
        PyTuple_SET_ITEM(tup, 0, vals_arr);
        if (any_null) {
            PyTuple_SET_ITEM(tup, 1, mask_arr);
        } else {
            Py_DECREF(mask_arr);
            Py_INCREF(Py_None);
            PyTuple_SET_ITEM(tup, 1, Py_None);
        }
        PyDict_SetItemString(cols, name, tup);
        Py_DECREF(tup);
    };

    auto make_i64_col = [&](const char* name, auto getter, auto has_getter) {
        PyObject* vals_arr = PyArray_SimpleNew(1, dims, NPY_INT64);
        PyObject* mask_arr = PyArray_SimpleNew(1, dims, NPY_BOOL);
        auto* vp = static_cast<int64_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(vals_arr)));
        auto* mp = static_cast<npy_bool*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(mask_arr)));
        bool any_null = false;
        for (size_t i = 0; i < nf; ++i) {
            if (has_getter(feats[i])) {
                vp[i] = getter(feats[i]);
                mp[i] = 0;
            } else {
                vp[i] = 0;
                mp[i] = 1;
                any_null = true;
            }
        }
        PyObject* tup = PyTuple_New(2);
        PyTuple_SET_ITEM(tup, 0, vals_arr);
        if (any_null) {
            PyTuple_SET_ITEM(tup, 1, mask_arr);
        } else {
            Py_DECREF(mask_arr);
            Py_INCREF(Py_None);
            PyTuple_SET_ITEM(tup, 1, Py_None);
        }
        PyDict_SetItemString(cols, name, tup);
        Py_DECREF(tup);
    };

    // Always-valid lambda
    auto always_true = [](const mcx::FeatureRecCpp&) { return true; };

    make_f64_col("mz", 5, [](const auto& f) { return f.mz; }, always_true);
    make_f64_col("rt_apex_seconds", 2, [](const auto& f) { return f.rt_apex; }, always_true);
    make_f64_col("rt_start_seconds", 2, [](const auto& f) { return f.rt_start; }, always_true);
    make_f64_col("rt_end_seconds", 2, [](const auto& f) { return f.rt_end; }, always_true);
    make_f64_col("peak_height", 4, [](const auto& f) { return f.peak_height; }, [](const auto& f) { return f.has_peak_height; });
    make_f64_col("peak_area", 4, [](const auto& f) { return f.peak_area; }, [](const auto& f) { return f.has_peak_area; });
    make_f64_col("apex_noise_threshold", 4, [](const auto& f) { return f.apex_noise_threshold; }, [](const auto& f) { return f.has_apex_noise_threshold; });
    make_f64_col("fwhm_seconds", 2, [](const auto& f) { return f.fwhm_seconds; }, [](const auto& f) { return f.has_fwhm; });
    make_f64_col("noise_score", 4, [](const auto& f) { return f.noise_score; }, [](const auto& f) { return f.has_noise_score; });
    make_f64_col("best_ms2_precursor_mz", 5, [](const auto& f) { return f.best_ms2_precursor_mz; }, [](const auto& f) { return f.has_best_ms2_precursor_mz; });
    make_f64_col("best_ms2_isolation_width", 3, [](const auto& f) { return f.best_ms2_isolation_width; }, [](const auto& f) { return f.has_best_ms2_isolation_width; });
    make_f64_col("best_ms2_fragment_intensity", 4, [](const auto& f) { return f.best_ms2_fragment_intensity; }, [](const auto& f) { return f.has_best_ms2_fragment_intensity; });
    make_f64_col("gaussian_similarity", 4, [](const auto& f) { return f.gaussian_similarity; }, [](const auto& f) { return f.has_gsim; });

    make_i64_col("scan_count", [](const auto& f) { return static_cast<int64_t>(f.scan_count); }, always_true);
    make_i64_col("apex_scan_index", [](const auto& f) { return f.apex_scan_index; }, [](const auto& f) { return f.apex_scan_index >= 0; });
    make_i64_col("best_ms2_scan_number", [](const auto& f) { return f.best_ms2_scan_number; }, [](const auto& f) { return f.has_best_ms2_scan_number; });
    make_i64_col("best_ms2_spectrum_index", [](const auto& f) { return f.best_ms2_spectrum_index; }, [](const auto& f) { return f.best_ms2_spectrum_index >= 0; });
    make_i64_col("best_ms2_peak_count", [](const auto& f) { return static_cast<int64_t>(f.best_ms2_peak_count); }, [](const auto& f) { return f.best_ms2_peak_count >= 0; });
    make_i64_col("charge", [](const auto& f) { return static_cast<int64_t>(f.charge); }, [](const auto& f) { return f.charge != 0; });
    make_i64_col("group_id", [](const auto& f) { return static_cast<int64_t>(f.group_id); }, [](const auto& f) { return f.group_id > 0; });

    // Bool column: is_in_source_fragment
    {
        PyObject* vals_arr = PyArray_SimpleNew(1, dims, NPY_BOOL);
        PyObject* mask_arr = PyArray_SimpleNew(1, dims, NPY_BOOL);
        auto* vp = static_cast<npy_bool*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(vals_arr)));
        auto* mp = static_cast<npy_bool*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(mask_arr)));
        bool any_null = false;
        for (size_t i = 0; i < nf; ++i) {
            if (feats[i].is_in_source_fragment >= 0) {
                vp[i] = feats[i].is_in_source_fragment ? 1 : 0;
                mp[i] = 0;
            } else {
                vp[i] = 0;
                mp[i] = 1;
                any_null = true;
            }
        }
        PyObject* tup = PyTuple_New(2);
        PyTuple_SET_ITEM(tup, 0, vals_arr);
        if (any_null) {
            PyTuple_SET_ITEM(tup, 1, mask_arr);
        } else {
            Py_DECREF(mask_arr);
            Py_INCREF(Py_None);
            PyTuple_SET_ITEM(tup, 1, Py_None);
        }
        PyDict_SetItemString(cols, "is_in_source_fragment", tup);
        Py_DECREF(tup);
    }

    // String interning cache for categorical columns
    std::unordered_map<std::string, PyObject*> str_cache;
    auto intern_str = [&](const std::string& s) -> PyObject* {
        auto it = str_cache.find(s);
        if (it != str_cache.end()) {
            Py_INCREF(it->second);
            return it->second;
        }
        PyObject* o = PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size()));
        str_cache.emplace(s, o);
        Py_INCREF(o);  // one owned by cache, one returned to caller
        return o;
    };

    auto set_str_list = [&](const char* name, auto getter) {
        PyObject* lst = PyList_New(static_cast<Py_ssize_t>(nf));
        for (size_t i = 0; i < nf; ++i) {
            PyObject* item = getter(feats[i]);
            PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), item);
        }
        PyDict_SetItemString(cols, name, lst);
        Py_DECREF(lst);
    };

    set_str_list("polarity", [&](const auto& f) {
        return intern_str(mcx::polarity_to_str(f.polarity));
    });
    set_str_list("adduct", [&](const auto& f) -> PyObject* {
        if (f.adduct.empty()) { Py_INCREF(Py_None); return Py_None; }
        return intern_str(f.adduct);
    });
    set_str_list("isotope_state", [&](const auto& f) -> PyObject* {
        if (f.isotope_state.empty()) { Py_INCREF(Py_None); return Py_None; }
        return intern_str(f.isotope_state);
    });
    set_str_list("feature_origin", [&](const auto& f) {
        return intern_str(f.feature_origin == 1 ? "ms2_seeded" : "ms1_detected");
    });
    set_str_list("ms1_quant_status", [&](const auto& f) {
        return intern_str(quant_status_cstr(f.ms1_quant_status));
    });
    set_str_list("gapfill_status", [&](const auto& f) -> PyObject* {
        const char* s = gapfill_status_cstr(f.gapfill_status);
        if (!s) { Py_INCREF(Py_None); return Py_None; }
        return intern_str(s);
    });

    // Nested list column: ms2_scan_numbers
    {
        PyObject* empty_tup = PyTuple_New(0);
        PyObject* lst = PyList_New(static_cast<Py_ssize_t>(nf));
        for (size_t i = 0; i < nf; ++i) {
            const auto& idxs = feats[i].ms2_rec_indices;
            if (idxs.empty()) {
                Py_INCREF(empty_tup);
                PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), empty_tup);
            } else {
                PyObject* tup = PyTuple_New(static_cast<Py_ssize_t>(idxs.size()));
                for (size_t k = 0; k < idxs.size(); ++k) {
                    int64_t sn = ms2_scan_nums[static_cast<size_t>(idxs[k])];
                    if (sn >= 0) {
                        PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(k), PyLong_FromLongLong(sn));
                    } else {
                        Py_INCREF(Py_None);
                        PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(k), Py_None);
                    }
                }
                PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), tup);
            }
        }
        Py_DECREF(empty_tup);
        PyDict_SetItemString(cols, "ms2_scan_numbers", lst);
        Py_DECREF(lst);
    }

    // Optional ion_relations
    if (opts.include_ion_relations) {
        PyObject* empty_tup = PyTuple_New(0);
        PyObject* lst = PyList_New(static_cast<Py_ssize_t>(nf));
        for (size_t i = 0; i < nf; ++i) {
            if (i >= state->relations.size() || state->relations[i].empty()) {
                Py_INCREF(empty_tup);
                PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), empty_tup);
                continue;
            }
            const auto& rels = state->relations[i];
            PyObject* rtup = PyTuple_New(static_cast<Py_ssize_t>(rels.size()));
            for (size_t k = 0; k < rels.size(); ++k) {
                const auto& r = rels[k];
                PyObject* rd = PyDict_New();
                auto r_str = [&](const char* key, const std::string& v) {
                    PyObject* o = intern_str(v);
                    PyDict_SetItemString(rd, key, o);
                    Py_DECREF(o);
                };
                auto r_i64 = [&](const char* key, int64_t v) {
                    PyObject* o = PyLong_FromLongLong(v);
                    PyDict_SetItemString(rd, key, o);
                    Py_DECREF(o);
                };
                auto r_f64 = [&](const char* key, double v, int digits) {
                    double rv = round_half_even_exact(v, digits);
                    PyObject* o = PyFloat_FromDouble(rv);
                    PyDict_SetItemString(rd, key, o);
                    Py_DECREF(o);
                };
                r_str("status", "assigned");
                r_i64("partner_feature_id", r.partner_id);
                r_i64("shared_scans", r.shared_scans);
                r_f64("mass_error_ppm", r.mass_error_ppm, 2);
                if (r.has_correlation) r_f64("correlation", r.correlation, 4);
                else PyDict_SetItemString(rd, "correlation", Py_None);

                if (r.kind == 0) {
                    r_str("relation", "isotope");
                    r_str("isotope_state", r.isotope_state);
                } else if (r.kind == 1 || r.kind == 2) {
                    r_str("relation", r.kind == 2 ? "neutral_loss" : "adduct");
                    r_str("ion", r.ion);
                    r_str("partner_ion", r.partner_ion);
                    if (r.has_neutral_mass) r_f64("neutral_mass", r.neutral_mass, 5);
                } else {
                    r_str("relation", "in_source_fragment");
                    r_i64("parent_feature_id", r.parent_id);
                    r_i64("fragment_feature_id", r.fragment_id);
                    if (r.parent_ion.empty()) PyDict_SetItemString(rd, "parent_ion", Py_None);
                    else r_str("parent_ion", r.parent_ion);
                    if (r.fragment_ion.empty()) PyDict_SetItemString(rd, "fragment_ion", Py_None);
                    else r_str("fragment_ion", r.fragment_ion);
                    r_str("role", r.role_is_parent ? "parent" : "fragment");
                    PyDict_SetItemString(rd, "ms2_supported", r.ms2_supported ? Py_True : Py_False);
                    if (r.has_ev_ms2_scan_number) r_i64("evidence_ms2_scan_number", r.ev_ms2_scan_number);
                    else PyDict_SetItemString(rd, "evidence_ms2_scan_number", Py_None);
                    r_str("evidence_ms2_native_id", r.ev_ms2_native_id);
                    r_i64("evidence_ms2_spectrum_index", r.ev_ms2_spectrum_index);
                    r_f64("fragment_mz", r.fragment_mz, 5);
                    r_f64("fragment_relative_intensity", r.fragment_rel_int, 4);
                }
                PyTuple_SET_ITEM(rtup, static_cast<Py_ssize_t>(k), rd);
            }
            PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), rtup);
        }
        Py_DECREF(empty_tup);
        PyDict_SetItemString(cols, "ion_relations", lst);
        Py_DECREF(lst);
    }

    // Free feature/relation vectors before allocating potentially large MS2 stats lists!
    std::vector<int64_t>().swap(ms2_scan_nums);
    std::vector<mcx::FeatureRecCpp>().swap(state->features);
    std::vector<std::vector<mcx::IonRelationCpp>>().swap(state->relations);
    mcx::trim_malloc_heap();

    // Build stats dict matching pipeline.py + ms2.py + gapfill.py + grouping.py
    PyObject* stats = PyDict_New();
    auto s_i64 = [&](const char* k, int64_t v) {
        PyObject* o = PyLong_FromLongLong(v);
        PyDict_SetItemString(stats, k, o); Py_DECREF(o);
    };
    auto s_f64 = [&](const char* k, double v) {
        PyObject* o = PyFloat_FromDouble(v);
        PyDict_SetItemString(stats, k, o); Py_DECREF(o);
    };
    auto s_map = [&](const char* k, const std::map<std::string, int64_t>& m) {
        PyObject* md = PyDict_New();
        for (const auto& kv : m) {
            PyObject* vo = PyLong_FromLongLong(kv.second);
            PyDict_SetItemString(md, kv.first.c_str(), vo);
            Py_DECREF(vo);
        }
        PyDict_SetItemString(stats, k, md);
        Py_DECREF(md);
    };

    s_i64("feature_count", static_cast<int64_t>(nf));
    s_i64("ms1_scans", state->ms1_scans);
    s_i64("input_points", state->input_points);
    s_i64("retained_centroids", state->retained_centroids);
    s_i64("profile_scans", state->profile_scans);
    s_i64("inferred_profile_scans", state->inferred_profile_scans);
    s_i64("inferred_centroid_scans", state->inferred_centroid_scans);
    s_i64("ion_mobility_ms1_frames", state->im_frames);
    s_i64("ion_mobility_ms1_source_scans", state->im_source_scans);
    s_i64("ion_mobility_ms1_array_spectra", state->im_array_spectra);
    s_i64("ion_mobility_ms1_profile_inferred_frames", state->im_profile_inferred_frames);
    s_i64("peak_active_traces", state->peak_active_traces);
    s_i64("peak_live_nodes", state->peak_live_nodes);
    s_i64("discarded_ms1_noise_spans", state->discarded_spans_count);
    if (state->discarded_bleed_features > 0) {
        s_i64("discarded_ms1_bleed_features", state->discarded_bleed_features);
    }
    {
        PyObject* pl = PyList_New(static_cast<Py_ssize_t>(state->ms1_polarities.size()));
        for (size_t i = 0; i < state->ms1_polarities.size(); ++i) {
            PyList_SET_ITEM(pl, static_cast<Py_ssize_t>(i),
                            PyUnicode_FromString(mcx::polarity_to_str(state->ms1_polarities[i])));
        }
        PyDict_SetItemString(stats, "ms1_polarities", pl);
        Py_DECREF(pl);
    }
    state.reset();

    s_f64("_t_extract", t_extract);
    s_f64("_t_ms2_assoc", pp_stats.t_ms2_assoc);
    s_f64("_t_ms2_gapfill", pp_stats.t_ms2_gapfill);
    s_f64("_t_grouping", pp_stats.t_grouping);

    if (opts.associate_ms2) {
        s_i64("ms2_scans", pp_stats.ms2_scans);
        s_i64("ms2_assigned", pp_stats.ms2_assigned);
        s_i64("ms2_unassigned", pp_stats.ms2_unassigned);
        s_i64("ms2_skipped_wide_isolation", pp_stats.ms2_skipped_wide_isolation);
        s_i64("ms2_skipped_multiprecursor", pp_stats.ms2_skipped_multiprecursor);
        s_i64("ms2_missing_metadata", pp_stats.ms2_missing_metadata);
        s_i64("ms2_ambiguous_polarity", pp_stats.ms2_ambiguous_polarity);
        s_map("ms2_unassigned_reasons", pp_stats.ms2_unassigned_reasons);
        s_i64("ms2_matched_detected", pp_stats.ms2_matched_detected);
        s_i64("ms2_initially_unassigned", pp_stats.ms2_initially_unassigned);
        s_map("ms2_initial_unassigned_reasons", pp_stats.ms2_initial_unassigned_reasons);
        s_i64("ms2_seeded_scans", pp_stats.ms2_seeded_scans);
        s_i64("ms2_seeded_features", pp_stats.ms2_seeded_features);
        s_i64("ms2_gapfill_passes", pp_stats.ms2_gapfill_passes);
        s_i64("ms2_gapfill_sample_points", pp_stats.ms2_gapfill_sample_points);
        s_i64("ms2_gapfill_peak_retained_values", pp_stats.ms2_gapfill_peak_retained_values);
        s_map("ms2_gapfill_status_counts", pp_stats.ms2_gapfill_status_counts);

        // Pre-intern all repeated dict keys once so 700k+ PASEF dicts share key PyUnicode objects!
        PyObject* k_spec_idx = PyUnicode_InternFromString("spectrum_index");
        PyObject* k_native_id = PyUnicode_InternFromString("native_id");
        PyObject* k_scan_num = PyUnicode_InternFromString("scan_number");
        PyObject* k_rt_sec = PyUnicode_InternFromString("rt_seconds");
        PyObject* k_pmz = PyUnicode_InternFromString("precursor_mz");
        PyObject* k_pol = PyUnicode_InternFromString("polarity");
        PyObject* k_pcnt = PyUnicode_InternFromString("precursor_count");
        PyObject* k_iso_w = PyUnicode_InternFromString("isolation_width");
        PyObject* k_reason = PyUnicode_InternFromString("reason");
        PyObject* k_pol_src = PyUnicode_InternFromString("polarity_source");
        PyObject* k_prec_ref = PyUnicode_InternFromString("precursor_ref");
        PyObject* k_feat_id = PyUnicode_InternFromString("feature_id");
        PyObject* k_ms2_lidx = PyUnicode_InternFromString("ms2_list_index");

        // unassigned_ms2 list (pop from deque incrementally so C++ memory releases as Python dicts allocate)
        Py_ssize_t n_un = static_cast<Py_ssize_t>(pp_stats.unassigned_ms2.size());
        PyObject* ulst = PyList_New(n_un);
        for (Py_ssize_t i = 0; i < n_un; ++i) {
            const auto& u = pp_stats.unassigned_ms2.front();
            PyObject* ud = PyDict_New();
            auto ui = [&](PyObject* k, int64_t v) { PyObject* o = PyLong_FromLongLong(v); PyDict_SetItem(ud, k, o); Py_DECREF(o); };
            auto us_intern = [&](PyObject* k, const std::string& v) { PyObject* o = intern_str(v); PyDict_SetItem(ud, k, o); Py_DECREF(o); };
            ui(k_spec_idx, u.spectrum_index);
            {
                PyObject* o = PyUnicode_FromStringAndSize(u.native_id.data(), static_cast<Py_ssize_t>(u.native_id.size()));
                PyDict_SetItem(ud, k_native_id, o);
                Py_DECREF(o);
            }
            if (u.scan_number >= 0) ui(k_scan_num, u.scan_number);
            else PyDict_SetItem(ud, k_scan_num, Py_None);
            if (u.has_rt) { PyObject* o = PyFloat_FromDouble(u.rt_seconds); PyDict_SetItem(ud, k_rt_sec, o); Py_DECREF(o); }
            else PyDict_SetItem(ud, k_rt_sec, Py_None);
            if (u.has_precursor_mz) { PyObject* o = PyFloat_FromDouble(u.precursor_mz); PyDict_SetItem(ud, k_pmz, o); Py_DECREF(o); }
            else PyDict_SetItem(ud, k_pmz, Py_None);
            us_intern(k_pol, mcx::polarity_to_str(u.polarity));
            ui(k_pcnt, u.precursor_count);
            if (u.has_isolation_width) { PyObject* o = PyFloat_FromDouble(u.isolation_width); PyDict_SetItem(ud, k_iso_w, o); Py_DECREF(o); }
            else PyDict_SetItem(ud, k_iso_w, Py_None);
            us_intern(k_reason, u.reason);
            us_intern(k_pol_src, pol_source_cstr(u.polarity_source));
            PyList_SET_ITEM(ulst, i, ud);
            pp_stats.unassigned_ms2.pop_front();
        }
        std::deque<mcx::UnassignedMS2Rec>().swap(pp_stats.unassigned_ms2);
        PyDict_SetItemString(stats, "unassigned_ms2", ulst); Py_DECREF(ulst);

        // ms2_polarity_inferences
        PyObject* pilst = PyList_New(static_cast<Py_ssize_t>(pp_stats.ms2_polarity_inferences.size()));
        for (size_t i = 0; i < pp_stats.ms2_polarity_inferences.size(); ++i) {
            const auto& p = pp_stats.ms2_polarity_inferences[i];
            PyObject* pd = PyDict_New();
            PyObject* o0 = PyLong_FromLongLong(p.spectrum_index); PyDict_SetItem(pd, k_spec_idx, o0); Py_DECREF(o0);
            PyObject* o1 = PyUnicode_FromStringAndSize(p.native_id.data(), static_cast<Py_ssize_t>(p.native_id.size())); PyDict_SetItem(pd, k_native_id, o1); Py_DECREF(o1);
            PyObject* o2 = intern_str(mcx::polarity_to_str(p.polarity)); PyDict_SetItem(pd, k_pol, o2); Py_DECREF(o2);
            PyObject* o3 = PyUnicode_FromStringAndSize(p.precursor_ref.data(), static_cast<Py_ssize_t>(p.precursor_ref.size())); PyDict_SetItem(pd, k_prec_ref, o3); Py_DECREF(o3);
            PyList_SET_ITEM(pilst, static_cast<Py_ssize_t>(i), pd);
        }
        std::vector<mcx::PolarityInferenceRec>().swap(pp_stats.ms2_polarity_inferences);
        PyDict_SetItemString(stats, "ms2_polarity_inferences", pilst); Py_DECREF(pilst);

        // best_ms2_apex_fallback_feature_ids
        PyObject* afb = PyList_New(static_cast<Py_ssize_t>(pp_stats.best_ms2_apex_fallback_feature_ids.size()));
        for (size_t i = 0; i < pp_stats.best_ms2_apex_fallback_feature_ids.size(); ++i) {
            PyList_SET_ITEM(afb, static_cast<Py_ssize_t>(i),
                            PyLong_FromLongLong(pp_stats.best_ms2_apex_fallback_feature_ids[i]));
        }
        PyDict_SetItemString(stats, "best_ms2_apex_fallback_feature_ids", afb); Py_DECREF(afb);

        // ms2_identifier_fallbacks
        PyObject* rfb = PyList_New(static_cast<Py_ssize_t>(pp_stats.ms2_identifier_fallbacks.size()));
        for (size_t i = 0; i < pp_stats.ms2_identifier_fallbacks.size(); ++i) {
            const auto& x = pp_stats.ms2_identifier_fallbacks[i];
            PyObject* xd = PyDict_New();
            PyObject* o1 = PyLong_FromLongLong(x.feature_id); PyDict_SetItem(xd, k_feat_id, o1); Py_DECREF(o1);
            PyObject* o2 = PyLong_FromLong(x.ms2_list_index); PyDict_SetItem(xd, k_ms2_lidx, o2); Py_DECREF(o2);
            if (x.scan_number >= 0) {
                PyObject* o3 = PyLong_FromLongLong(x.scan_number); PyDict_SetItem(xd, k_scan_num, o3); Py_DECREF(o3);
            } else {
                PyDict_SetItem(xd, k_scan_num, Py_None);
            }
            PyObject* o4 = PyUnicode_FromStringAndSize(x.native_id.data(), static_cast<Py_ssize_t>(x.native_id.size()));
            PyDict_SetItem(xd, k_native_id, o4); Py_DECREF(o4);
            PyObject* o5 = PyLong_FromLongLong(x.spectrum_index); PyDict_SetItem(xd, k_spec_idx, o5); Py_DECREF(o5);
            PyList_SET_ITEM(rfb, static_cast<Py_ssize_t>(i), xd);
        }
        std::vector<mcx::MS2RefFallbackRec>().swap(pp_stats.ms2_identifier_fallbacks);
        PyDict_SetItemString(stats, "ms2_identifier_fallbacks", rfb); Py_DECREF(rfb);

        // best_ms2_identifier_fallbacks
        PyObject* bfb = PyList_New(static_cast<Py_ssize_t>(pp_stats.best_ms2_identifier_fallbacks.size()));
        for (size_t i = 0; i < pp_stats.best_ms2_identifier_fallbacks.size(); ++i) {
            const auto& x = pp_stats.best_ms2_identifier_fallbacks[i];
            PyObject* xd = PyDict_New();
            PyObject* o1 = PyLong_FromLongLong(x.feature_id); PyDict_SetItem(xd, k_feat_id, o1); Py_DECREF(o1);
            PyObject* o2 = PyUnicode_FromStringAndSize(x.native_id.data(), static_cast<Py_ssize_t>(x.native_id.size())); PyDict_SetItem(xd, k_native_id, o2); Py_DECREF(o2);
            PyObject* o3 = PyLong_FromLongLong(x.spectrum_index); PyDict_SetItem(xd, k_spec_idx, o3); Py_DECREF(o3);
            PyList_SET_ITEM(bfb, static_cast<Py_ssize_t>(i), xd);
        }
        std::vector<mcx::BestMS2FallbackRec>().swap(pp_stats.best_ms2_identifier_fallbacks);
        PyDict_SetItemString(stats, "best_ms2_identifier_fallbacks", bfb); Py_DECREF(bfb);

        Py_DECREF(k_spec_idx); Py_DECREF(k_native_id); Py_DECREF(k_scan_num);
        Py_DECREF(k_rt_sec); Py_DECREF(k_pmz); Py_DECREF(k_pol);
        Py_DECREF(k_pcnt); Py_DECREF(k_iso_w); Py_DECREF(k_reason);
        Py_DECREF(k_pol_src); Py_DECREF(k_prec_ref); Py_DECREF(k_feat_id);
        Py_DECREF(k_ms2_lidx);
    }

    for (auto& kv : str_cache) Py_DECREF(kv.second);
    mcx::trim_malloc_heap();

    if (opts.group_ions) {
        s_i64("adduct_relations", pp_stats.adduct_relations);
        s_i64("neutral_loss_relations", pp_stats.neutral_loss_relations);
        s_i64("isf_relations", pp_stats.isf_relations);
        s_i64("isotope_relations", pp_stats.isotope_relations);
        s_i64("ion_groups", pp_stats.ion_groups);
    }

    PyObject* ret = PyTuple_New(2);
    PyTuple_SET_ITEM(ret, 0, cols);
    PyTuple_SET_ITEM(ret, 1, stats);
    return ret;
}

static PyMethodDef NativeMethods[] = {
    {"inspect_acquisition", py_inspect_acquisition, METH_VARARGS, "Fast streaming C++ acquisition metadata inspection."},
    {"read_file", py_read_file, METH_VARARGS, "Single-pass parallel-decode C++ mzML/mzXML reader."},
    {"read_and_inspect", py_read_and_inspect, METH_VARARGS, "Fused single-pass acquisition inspection and parallel-decode C++ mzML/mzXML reader."},
    {"release_file", py_release_file, METH_VARARGS, "Release DecodedFile backing memory/mmap immediately."},
    {"file_cache_info", py_file_cache_info, METH_VARARGS, "Return decoded scan counts and spill status."},
    {"run_pilot_calibration", py_run_pilot_calibration, METH_VARARGS, "Run C++ pilot calibration over DecodedFile."},
    {"match_calib_precursors", py_match_calib_precursors, METH_VARARGS, "Match MS2 calibration precursors against representative peaks in C++."},
    {"extract_and_process", py_extract_and_process, METH_VARARGS, "Run C++ feature extraction, EIC bleed filter, MS2 association/gapfill, and DAG/adduct/ISF grouping."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef nativemodule = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Native C++17 accelerator for MassCubeX.",
    -1,
    NativeMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__native(void) {
    import_array();
    return PyModule_Create(&nativemodule);
}
