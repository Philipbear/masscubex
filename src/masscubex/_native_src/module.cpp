#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common.hpp"
#include "core_ops.hpp"
#include "ms2_grouping.hpp"
#include "study_ops.hpp"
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

// Safe UTF-8 decoding with replacement (never crashes on ISO-8859-1 / Latin-1 vendor XML bytes)
static PyObject* py_unicode_safe(const char* data, size_t len) {
    return PyUnicode_DecodeUTF8(data, static_cast<Py_ssize_t>(len), "replace");
}

static PyObject* py_unicode_safe(const std::string& s) {
    return py_unicode_safe(s.data(), s.size());
}

// Build a Python tuple stealing owned references; cleanly decrefs all non-null items if any item or tuple alloc fails.
static PyObject* make_tuple_owned(std::initializer_list<PyObject*> items) {
    bool any_null = false;
    for (PyObject* o : items) {
        if (!o) { any_null = true; break; }
    }
    PyObject* tup = any_null ? nullptr : PyTuple_New(static_cast<Py_ssize_t>(items.size()));
    if (!tup) {
        for (PyObject* o : items) Py_XDECREF(o);
        return nullptr;
    }
    Py_ssize_t idx = 0;
    for (PyObject* o : items) {
        PyTuple_SET_ITEM(tup, idx++, o);
    }
    return tup;
}

// Helpers to extract fields from Python dicts safely (borrowing references, clearing conversion errors)
static bool dict_get_bool(PyObject* d, const char* key, bool defval) {
    PyObject* v = PyDict_GetItemString(d, key);
    if (!v || v == Py_None) return defval;
    int t = PyObject_IsTrue(v);
    if (t < 0) { PyErr_Clear(); return defval; }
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
    if (!p) { PyErr_Clear(); return std::string(defval); }
    return std::string(p, static_cast<size_t>(sz));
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
        case 9: return "poor_ms1_peak";
        case 10: return "persistent_bleed";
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
        case 8: return "ambiguous_polarity";
        case 9: return "no_ms1_scans";
        case 10: return "persistent_bleed";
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

    auto set_owned = [&](const char* k, PyObject* o) -> bool {
        if (!o) return false;
        int rc = PyDict_SetItemString(out, k, o);
        Py_DECREF(o);
        return rc == 0;
    };
    auto set_str = [&](const char* k, const std::string& v) -> bool {
        return set_owned(k, py_unicode_safe(v));
    };
    auto set_i64 = [&](const char* k, int64_t v) -> bool {
        return set_owned(k, PyLong_FromLongLong(v));
    };
    auto set_str_tuple = [&](const char* k, const std::vector<std::string>& vec) -> bool {
        PyObject* tup = PyTuple_New(static_cast<Py_ssize_t>(vec.size()));
        if (!tup) return false;
        for (size_t i = 0; i < vec.size(); ++i) {
            PyObject* item = py_unicode_safe(vec[i]);
            if (!item) { Py_DECREF(tup); return false; }
            PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(i), item);
        }
        return set_owned(k, tup);
    };

    bool ok = set_str("mode", res.mode) &&
              set_str("confidence", res.confidence) &&
              set_str_tuple("evidence", res.evidence) &&
              set_str_tuple("dia_families", res.dia_families) &&
              set_str("vendor", res.vendor) &&
              set_str_tuple("instrument_models", res.instrument_models) &&
              set_i64("spectra_inspected", res.spectra_inspected) &&
              set_i64("chromatograms_inspected", res.chromatograms_inspected) &&
              set_i64("non_ms_spectra_inspected", res.non_ms_spectra_inspected) &&
              (PyDict_SetItemString(out, "inspection_complete", res.inspection_complete ? Py_True : Py_False) == 0);
    if (!ok) {
        Py_DECREF(out);
        return nullptr;
    }

    PyObject* levels = PyDict_New();
    if (!levels) {
        Py_DECREF(out);
        return nullptr;
    }
    for (const auto& kv : res.ms_levels) {
        std::string ks = std::to_string(kv.first);
        PyObject* vo = PyLong_FromLongLong(kv.second);
        if (!vo || PyDict_SetItemString(levels, ks.c_str(), vo) != 0) {
            Py_XDECREF(vo);
            Py_DECREF(levels);
            Py_DECREF(out);
            return nullptr;
        }
        Py_DECREF(vo);
    }
    if (!set_owned("ms_levels", levels)) {
        Py_DECREF(out);
        return nullptr;
    }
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
    PyObject* cap = PyCapsule_New(df.get(), DECODED_FILE_CAPSULE, decoded_file_destructor);
    if (!cap) return nullptr;
    df.release();
    return cap;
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
        cap_obj = PyCapsule_New(r.file.get(), DECODED_FILE_CAPSULE, decoded_file_destructor);
        if (!cap_obj) {
            Py_DECREF(acq_dict);
            return nullptr;
        }
        r.file.release();
    } else {
        Py_INCREF(Py_None);
        cap_obj = Py_None;
    }
    PyObject* err_obj = nullptr;
    if (!r.read_error.empty()) {
        err_obj = py_unicode_safe(r.read_error);
    } else {
        Py_INCREF(Py_None);
        err_obj = Py_None;
    }
    return make_tuple_owned({acq_dict, cap_obj, err_obj});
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
    std::vector<int32_t> ms2_spec_idxs;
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
        // Keep only scan_number & spectrum_index for nested MS2 columns; free full MS2RecordRec vector immediately!
        ms2_scan_nums.resize(ms2_records.size());
        ms2_spec_idxs.resize(ms2_records.size());
        for (size_t i = 0; i < ms2_records.size(); ++i) {
            ms2_scan_nums[i] = ms2_records[i].scan_number;
            ms2_spec_idxs[i] = static_cast<int32_t>(ms2_records[i].spectrum_index);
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
    make_f64_col("best_ms2_precursor_purity", 4, [](const auto& f) { return f.best_ms2_precursor_purity; }, [](const auto& f) { return f.has_best_ms2_precursor_purity; });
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
        PyObject* o = py_unicode_safe(s);
        if (!o) return nullptr;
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

    // Nested list column: ms2_spectrum_indices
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
                    int32_t si = ms2_spec_idxs[static_cast<size_t>(idxs[k])];
                    PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(k), PyLong_FromLong(static_cast<long>(si)));
                }
                PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), tup);
            }
        }
        Py_DECREF(empty_tup);
        PyDict_SetItemString(cols, "ms2_spectrum_indices", lst);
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
                PyObject* o = py_unicode_safe(u.native_id);
                if (o) { PyDict_SetItem(ud, k_native_id, o); Py_DECREF(o); }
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
            PyObject* o0 = PyLong_FromLongLong(p.spectrum_index); if (o0) { PyDict_SetItem(pd, k_spec_idx, o0); Py_DECREF(o0); }
            PyObject* o1 = py_unicode_safe(p.native_id); if (o1) { PyDict_SetItem(pd, k_native_id, o1); Py_DECREF(o1); }
            PyObject* o2 = intern_str(mcx::polarity_to_str(p.polarity)); if (o2) { PyDict_SetItem(pd, k_pol, o2); Py_DECREF(o2); }
            PyObject* o3 = py_unicode_safe(p.precursor_ref); if (o3) { PyDict_SetItem(pd, k_prec_ref, o3); Py_DECREF(o3); }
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
            PyObject* o4 = py_unicode_safe(x.native_id);
            if (o4) { PyDict_SetItem(xd, k_native_id, o4); Py_DECREF(o4); }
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
            PyObject* o1 = PyLong_FromLongLong(x.feature_id); if (o1) { PyDict_SetItem(xd, k_feat_id, o1); Py_DECREF(o1); }
            PyObject* o2 = py_unicode_safe(x.native_id); if (o2) { PyDict_SetItem(xd, k_native_id, o2); Py_DECREF(o2); }
            PyObject* o3 = PyLong_FromLongLong(x.spectrum_index); if (o3) { PyDict_SetItem(xd, k_spec_idx, o3); Py_DECREF(o3); }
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

static PyObject* py_extract_targeted_eics(PyObject*, PyObject* args) {
    const char* path_c = nullptr;
    const char* pol_c = nullptr;
    PyObject* mz_obj = nullptr;
    PyObject* rad_obj = nullptr;
    PyObject* r0_obj = nullptr;
    PyObject* r1_obj = nullptr;
    PyObject* opts_obj = nullptr;
    if (!PyArg_ParseTuple(
            args, "ssOOOO|O", &path_c, &pol_c, &mz_obj, &rad_obj, &r0_obj, &r1_obj, &opts_obj)) {
        return nullptr;
    }

    PyArrayObject* mz_arr = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(mz_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayObject* rad_arr = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(rad_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayObject* r0_arr = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(r0_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    PyArrayObject* r1_arr = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(r1_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    if (!mz_arr || !rad_arr || !r0_arr || !r1_arr) {
        Py_XDECREF(mz_arr);
        Py_XDECREF(rad_arr);
        Py_XDECREF(r0_arr);
        Py_XDECREF(r1_arr);
        return nullptr;
    }
    if (PyArray_NDIM(mz_arr) != 1 || PyArray_NDIM(rad_arr) != 1 ||
        PyArray_NDIM(r0_arr) != 1 || PyArray_NDIM(r1_arr) != 1) {
        Py_DECREF(mz_arr); Py_DECREF(rad_arr); Py_DECREF(r0_arr); Py_DECREF(r1_arr);
        PyErr_SetString(PyExc_ValueError, "Targeted EIC arrays must be 1-D float64 arrays");
        return nullptr;
    }
    npy_intp n_targets = PyArray_DIM(mz_arr, 0);
    if (PyArray_DIM(rad_arr, 0) != n_targets || PyArray_DIM(r0_arr, 0) != n_targets ||
        PyArray_DIM(r1_arr, 0) != n_targets) {
        Py_DECREF(mz_arr); Py_DECREF(rad_arr); Py_DECREF(r0_arr); Py_DECREF(r1_arr);
        PyErr_SetString(PyExc_ValueError, "Targeted EIC arrays must have identical length");
        return nullptr;
    }

    npy_intp dims[1] = {n_targets};
    PyObject* out_h = PyArray_ZEROS(1, dims, NPY_FLOAT64, 0);
    PyObject* out_a = PyArray_ZEROS(1, dims, NPY_FLOAT64, 0);
    PyObject* out_rt = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
    PyObject* out_sc = PyArray_ZEROS(1, dims, NPY_INT32, 0);
    PyObject* out_ws = PyArray_ZEROS(1, dims, NPY_INT32, 0);
    PyObject* out_ns = PyArray_ZEROS(1, dims, NPY_FLOAT64, 0);
    PyObject* out_edge = PyArray_ZEROS(1, dims, NPY_BOOL, 0);
    if (!out_h || !out_a || !out_rt || !out_sc || !out_ws || !out_ns || !out_edge) {
        Py_DECREF(mz_arr); Py_DECREF(rad_arr); Py_DECREF(r0_arr); Py_DECREF(r1_arr);
        Py_XDECREF(out_h); Py_XDECREF(out_a); Py_XDECREF(out_rt);
        Py_XDECREF(out_sc); Py_XDECREF(out_ws); Py_XDECREF(out_ns); Py_XDECREF(out_edge);
        return nullptr;
    }
    double* ph = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_h)));
    double* pa = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_a)));
    double* prt = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_rt)));
    int32_t* psc = static_cast<int32_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_sc)));
    int32_t* pws = static_cast<int32_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_ws)));
    double* pns = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_ns)));
    npy_bool* pedge = static_cast<npy_bool*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_edge)));
    for (npy_intp i = 0; i < n_targets; ++i) {
        prt[i] = std::numeric_limits<double>::quiet_NaN();
    }

    if (n_targets == 0) {
        Py_DECREF(mz_arr); Py_DECREF(rad_arr); Py_DECREF(r0_arr); Py_DECREF(r1_arr);
        return make_tuple_owned({out_h, out_a, out_rt, out_sc, out_ws, out_ns, out_edge});
    }

    std::string path(path_c);
    int8_t target_pol = mcx::POL_UNKNOWN;
    if (std::strcmp(pol_c, "positive") == 0) target_pol = mcx::POL_POSITIVE;
    else if (std::strcmp(pol_c, "negative") == 0) target_pol = mcx::POL_NEGATIVE;

    mcx::ReadOptions ropts;
    ropts.assume_centroid = false;
    ropts.infer_ms1_representation = true;
    ropts.include_ms1 = true;
    ropts.include_ms2 = false;
    ropts.decode_ms2 = false;
    ropts.sum_ms2 = false;
    ropts.retain_ms2_peaks = false;
    ropts.im_collapse = true;
    ropts.inline_profile_centroid = true;
    ropts.drop_raw_profile_if_no_ms2 = true;
    ropts.inline_profile_postfilter = false;
    ropts.noise_window_da = 100.0;
    ropts.profile_min_points = 3;
    ropts.profile_gap_factor = 4.0;
    ropts.ms1_spill_bytes = 32ULL * 1024ULL * 1024ULL;
    ropts.decode_threads = 1;
    if (opts_obj && PyDict_Check(opts_obj)) {
        ropts.decode_threads = std::max(1, dict_get_int(opts_obj, "decode_threads", 1));
        ropts.ms1_spill_bytes = dict_get_size(opts_obj, "ms1_spill_bytes", 32ULL * 1024ULL * 1024ULL);
        ropts.temp_dir = dict_get_str(opts_obj, "temp_dir", "");
        ropts.im_collapse = dict_get_bool(opts_obj, "im_collapse", true);
    }

    const double* tmz = static_cast<const double*>(PyArray_DATA(mz_arr));
    const double* trad = static_cast<const double*>(PyArray_DATA(rad_arr));
    const double* tr0 = static_cast<const double*>(PyArray_DATA(r0_arr));
    const double* tr1 = static_cast<const double*>(PyArray_DATA(r1_arr));

    bool fallback = false;
    std::string err;
    int err_kind = 0;

    Py_BEGIN_ALLOW_THREADS
    try {
        auto df = mcx::read_file_cpp(path, ropts);
        if (!df || df->fallback_python) {
            fallback = true;
        } else {
            const auto& ms1 = df->ms1;
            const size_t n_scans = ms1.n_scans();
            bool any_prof = false;
            std::vector<size_t> scan_order;
            scan_order.reserve(n_scans);
            for (size_t s = 0; s < n_scans; ++s) {
                if (ms1.polarities[s] == target_pol && std::isfinite(ms1.rts[s])) {
                    scan_order.push_back(s);
                    if (ms1.centroided[s] == 0) any_prof = true;
                }
            }
            if (any_prof && !df->profile_cache.valid) {
                df->ensure_profile_cache(
                    ropts.noise_window_da, ropts.profile_min_points, ropts.profile_gap_factor, ropts.decode_threads
                );
            }
            if (!scan_order.empty()) {
                bool is_sorted = true;
                for (size_t k = 1; k < scan_order.size(); ++k) {
                    if (ms1.rts[scan_order[k]] < ms1.rts[scan_order[k - 1]]) {
                        is_sorted = false;
                        break;
                    }
                }
                if (!is_sorted) {
                    std::stable_sort(scan_order.begin(), scan_order.end(), [&](size_t a, size_t b) {
                        return ms1.rts[a] < ms1.rts[b];
                    });
                }

                const size_t T = static_cast<size_t>(n_targets);
                std::vector<size_t> t_order;
                t_order.reserve(T);
                for (size_t i = 0; i < T; ++i) {
                    if (std::isfinite(tmz[i]) && std::isfinite(trad[i]) && trad[i] >= 0.0 &&
                        std::isfinite(tr0[i]) && std::isfinite(tr1[i]) && tr1[i] >= tr0[i]) {
                        t_order.push_back(i);
                    }
                }
                const size_t TV = t_order.size();
                std::stable_sort(t_order.begin(), t_order.end(), [&](size_t a, size_t b) {
                    return tr0[a] < tr0[b];
                });

                std::vector<std::vector<double>> eic_rts(T);
                std::vector<std::vector<double>> eic_vals(T);
                std::vector<std::vector<double>> noise_samples(T);
                std::vector<size_t> active;
                active.reserve(std::min<size_t>(TV, 4096));
                size_t next_t = 0;

                auto finalize_target = [&](size_t t) {
                    auto& nv = noise_samples[t];
                    if (!nv.empty()) {
                        size_t mid = nv.size() / 2;
                        std::nth_element(nv.begin(), nv.begin() + mid, nv.end());
                        double med = nv[mid];
                        if ((nv.size() & 1U) == 0) {
                            double lo_max = *std::max_element(nv.begin(), nv.begin() + mid);
                            med = 0.5 * (lo_max + med);
                        }
                        pns[t] = med;
                        std::vector<double>().swap(nv);
                    }
                    auto& rts = eic_rts[t];
                    auto& vals = eic_vals[t];
                    const size_t m = vals.size();
                    pws[t] = static_cast<int32_t>(m);
                    if (m > 0) {
                        size_t best_k = 0;
                        double apex_h = vals[0];
                        for (size_t k = 1; k < m; ++k) {
                            if (vals[k] > apex_h) {
                                apex_h = vals[k];
                                best_k = k;
                            }
                        }
                        if (apex_h > 0.0) {
                            ph[t] = apex_h;
                            prt[t] = rts[best_k];
                            npy_bool edge = 0;
                            if (m >= 3) {
                                if (best_k == 0 && rts[0] > 1.0 && vals[0] > vals[1] && vals[1] > 0.0) {
                                    edge = 1;
                                } else if (best_k == m - 1 && vals[m - 1] > vals[m - 2] && vals[m - 2] > 0.0) {
                                    edge = 1;
                                }
                            }
                            pedge[t] = edge;
                            size_t L = best_k;
                            while (L > 0 && vals[L - 1] > 0.0) {
                                if (vals[L] < 0.5 * apex_h && vals[L - 1] > vals[L] * 1.1) break;
                                --L;
                            }
                            size_t R = best_k;
                            while (R + 1 < m && vals[R + 1] > 0.0) {
                                if (vals[R] < 0.5 * apex_h && vals[R + 1] > vals[R] * 1.1) break;
                                ++R;
                            }
                            psc[t] = static_cast<int32_t>(R - L + 1);
                            size_t trap_L = (L > 0 && vals[L - 1] == 0.0) ? (L - 1) : L;
                            size_t trap_R = (R + 1 < m && vals[R + 1] == 0.0) ? (R + 1) : R;
                            double area = 0.0;
                            for (size_t k = trap_L + 1; k <= trap_R; ++k) {
                                double dt = rts[k] - rts[k - 1];
                                if (dt > 0.0) area += 0.5 * (vals[k - 1] + vals[k]) * dt;
                            }
                            pa[t] = area;
                        }
                    }
                    std::vector<double>().swap(rts);
                    std::vector<double>().swap(vals);
                };

                std::vector<double> scan_scratch;
                std::vector<double> bin_scratch;
                std::vector<std::pair<int64_t, double>> scan_bins;

                for (size_t s : scan_order) {
                    double rt = ms1.rts[s];
                    // Retire finished targets
                    size_t w = 0;
                    for (size_t k = 0; k < active.size(); ++k) {
                        size_t t = active[k];
                        if (tr1[t] >= rt) {
                            active[w++] = t;
                        } else {
                            finalize_target(t);
                        }
                    }
                    active.resize(w);

                    // Activate newly eligible targets
                    while (next_t < TV && tr0[t_order[next_t]] <= rt) {
                        size_t t = t_order[next_t++];
                        if (tr1[t] >= rt) {
                            active.push_back(t);
                        }
                    }
                    if (active.empty()) continue;

                    const double* smz = nullptr;
                    const double* sy = nullptr;
                    const double* dummy_thr = nullptr;
                    size_t sn = 0;
                    if (ms1.centroided[s] == 0 && df->profile_cache.valid) {
                        df->profile_cache.data.read_record(s, smz, sy, dummy_thr, sn, scan_scratch);
                    } else {
                        ms1.read_scan(s, smz, sy, sn, scan_scratch);
                    }

                    // Compute per-100-Da-bin 20th-percentile positive intensity once for this scan
                    scan_bins.clear();
                    if (sn > 0) {
                        size_t pos = 0;
                        while (pos < sn) {
                            int64_t b = static_cast<int64_t>(std::floor(smz[pos] / 100.0));
                            size_t end = pos + 1;
                            while (end < sn && static_cast<int64_t>(std::floor(smz[end] / 100.0)) == b) {
                                ++end;
                            }
                            bin_scratch.clear();
                            for (size_t j = pos; j < end; ++j) {
                                if (sy[j] > 0.0 && std::isfinite(sy[j])) bin_scratch.push_back(sy[j]);
                            }
                            if (!bin_scratch.empty()) {
                                size_t q = static_cast<size_t>(0.20 * static_cast<double>(bin_scratch.size() - 1));
                                std::nth_element(bin_scratch.begin(), bin_scratch.begin() + q, bin_scratch.end());
                                scan_bins.emplace_back(b, bin_scratch[q]);
                            }
                            pos = end;
                        }
                    }

                    for (size_t t : active) {
                        double val = 0.0;
                        if (sn > 0) {
                            double lo = tmz[t] - trad[t];
                            double hi = tmz[t] + trad[t];
                            const double* it0 = std::lower_bound(smz, smz + sn, lo);
                            const double* it1 = std::upper_bound(it0, smz + sn, hi);
                            for (const double* p = it0; p < it1; ++p) {
                                double yv = sy[p - smz];
                                if (yv > val) val = yv;
                            }
                        }
                        eic_rts[t].push_back(rt);
                        eic_vals[t].push_back(val);
                        if (!scan_bins.empty() && noise_samples[t].size() < 32) {
                            int64_t tb = static_cast<int64_t>(std::floor(tmz[t] / 100.0));
                            auto bit = std::lower_bound(
                                scan_bins.begin(), scan_bins.end(), tb,
                                [](const std::pair<int64_t, double>& kv, int64_t key) {
                                    return kv.first < key;
                                });
                            if (bit != scan_bins.end() && bit->first == tb && bit->second > 0.0) {
                                noise_samples[t].push_back(bit->second);
                            }
                        }
                    }
                }
                for (size_t t : active) {
                    finalize_target(t);
                }
            }
            df.reset();
            mcx::trim_malloc_heap();
        }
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

    Py_DECREF(mz_arr);
    Py_DECREF(rad_arr);
    Py_DECREF(r0_arr);
    Py_DECREF(r1_arr);

    if (!err.empty()) {
        Py_DECREF(out_h); Py_DECREF(out_a); Py_DECREF(out_rt);
        Py_DECREF(out_sc); Py_DECREF(out_ws); Py_DECREF(out_ns); Py_DECREF(out_edge);
        set_stream_error(err, err_kind);
        return nullptr;
    }
    if (fallback) {
        Py_DECREF(out_h); Py_DECREF(out_a); Py_DECREF(out_rt);
        Py_DECREF(out_sc); Py_DECREF(out_ws); Py_DECREF(out_ns); Py_DECREF(out_edge);
        Py_RETURN_NONE;
    }

    return make_tuple_owned({out_h, out_a, out_rt, out_sc, out_ws, out_ns, out_edge});
}

static PyObject* py_read_ms2_by_indices(PyObject*, PyObject* args) {
    const char* path_c = nullptr;
    PyObject* indices_obj = nullptr;
    PyObject* opts_obj = nullptr;
    if (!PyArg_ParseTuple(args, "sO|O", &path_c, &indices_obj, &opts_obj)) {
        return nullptr;
    }
    PyObject* seq = PySequence_Fast(indices_obj, "indices must be a sequence of integers");
    if (!seq) return nullptr;
    Py_ssize_t n_idx = PySequence_Fast_GET_SIZE(seq);
    mcx::ReadOptions ropts;
    ropts.assume_centroid = true;
    ropts.infer_ms1_representation = false;
    ropts.include_ms1 = false;
    ropts.include_ms2 = true;
    ropts.decode_ms2 = true;
    ropts.sum_ms2 = true;
    ropts.retain_ms2_peaks = true;
    ropts.do_preprocess_ms2 = true;
    ropts.ms2_min_intensity = 0.0;
    ropts.ms2_relative_intensity = 0.0;
    ropts.centroid_mz_tolerance_da = 0.002;
    ropts.isf_min_relative_intensity = 0.0;
    ropts.isf_max_peaks = 0;
    ropts.decode_threads = 1;
    ropts.ms1_spill_bytes = 32ULL * 1024ULL * 1024ULL;
    for (Py_ssize_t i = 0; i < n_idx; ++i) {
        long long v = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq, i));
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(seq);
            return nullptr;
        }
        ropts.ms2_index_filter.insert(static_cast<int64_t>(v));
    }
    Py_DECREF(seq);

    if (ropts.ms2_index_filter.empty()) {
        return PyDict_New();
    }
    if (opts_obj && PyDict_Check(opts_obj)) {
        ropts.decode_threads = std::max(1, dict_get_int(opts_obj, "decode_threads", 1));
        ropts.temp_dir = dict_get_str(opts_obj, "temp_dir", "");
        ropts.centroid_mz_tolerance_da = dict_get_double(opts_obj, "centroid_mz_tolerance_da", 0.002);
    }

    std::string path(path_c);
    std::unique_ptr<mcx::DecodedFile> df;
    std::string err;
    int err_kind = 0;
    Py_BEGIN_ALLOW_THREADS
    try {
        df = mcx::read_file_cpp(path, ropts);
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

    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    std::vector<double> scratch;
    for (const auto& rec : df->ms2) {
        if (ropts.ms2_index_filter.find(rec.spectrum_index) == ropts.ms2_index_filter.end()) {
            continue;
        }
        const double* pmz = nullptr;
        const double* py = nullptr;
        const double* dummy = nullptr;
        size_t n = 0;
        if (rec.peak_rec_idx >= 0) {
            df->ms2_peaks.read_record(static_cast<size_t>(rec.peak_rec_idx), pmz, py, dummy, n, scratch);
        }
        npy_intp dims[1] = {static_cast<npy_intp>(n)};
        PyObject* arr_mz = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
        PyObject* arr_y = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
        if (!arr_mz || !arr_y) {
            Py_XDECREF(arr_mz); Py_XDECREF(arr_y); Py_DECREF(out);
            return nullptr;
        }
        if (n > 0 && pmz && py) {
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr_mz)), pmz, n * sizeof(double));
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr_y)), py, n * sizeof(double));
        }
        PyObject* pmz_o = nullptr;
        if (std::isfinite(rec.precursor_mz) && rec.precursor_mz > 0.0) {
            pmz_o = PyFloat_FromDouble(rec.precursor_mz);
        } else {
            Py_INCREF(Py_None);
            pmz_o = Py_None;
        }
        PyObject* pol_o = PyUnicode_FromString(mcx::polarity_to_str(rec.polarity));
        PyObject* rt_o = nullptr;
        if (std::isfinite(rec.rt) && rec.rt >= 0.0) {
            rt_o = PyFloat_FromDouble(rec.rt);
        } else {
            Py_INCREF(Py_None);
            rt_o = Py_None;
        }
        PyObject* val = make_tuple_owned({pmz_o, pol_o, rt_o, arr_mz, arr_y});
        if (!val) {
            Py_DECREF(out);
            return nullptr;
        }
        PyObject* key = PyLong_FromLongLong(rec.spectrum_index);
        if (!key || PyDict_SetItem(out, key, val) != 0) {
            Py_XDECREF(key);
            Py_DECREF(val);
            Py_DECREF(out);
            return nullptr;
        }
        Py_DECREF(key);
        Py_DECREF(val);
    }
    df.reset();
    mcx::trim_malloc_heap();
    return out;
}

// ============================================================================
// Stage 2 Study Pipeline Native Wrappers (study_ops.cpp)
// ============================================================================

template <typename T>
static PyObject* vec_to_np1d(const std::vector<T>& v, int npy_type) {
    npy_intp dims[1] = {static_cast<npy_intp>(v.size())};
    PyObject* arr = PyArray_EMPTY(1, dims, npy_type, 0);
    if (!arr) return nullptr;
    if (!v.empty()) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr)), v.data(), v.size() * sizeof(T));
    }
    return arr;
}

static bool validate_csr_offsets(const int64_t* offs, size_t n_offs, size_t total_elems, const char* name) {
    if (n_offs == 0) {
        PyErr_Format(PyExc_ValueError, "%s offsets array must be non-empty", name);
        return false;
    }
    int64_t prev = 0;
    for (size_t i = 0; i < n_offs; ++i) {
        int64_t v = offs[i];
        if (v < prev || static_cast<uint64_t>(v) > total_elems) {
            PyErr_Format(PyExc_ValueError, "%s offsets out of bounds or non-monotonic", name);
            return false;
        }
        prev = v;
    }
    return true;
}

template <typename IntT>
static bool validate_indices_range(const IntT* arr, size_t n, size_t upper, const char* name) {
    for (size_t i = 0; i < n; ++i) {
        if (arr[i] < 0 || static_cast<size_t>(arr[i]) >= upper) {
            PyErr_Format(PyExc_ValueError, "%s index out of bounds [0, %zu)", name, upper);
            return false;
        }
    }
    return true;
}

static PyObject* py_qc_rlsc_batch(PyObject*, PyObject* args) {
    PyObject *mat_o, *rel_o, *qc_o, *blk_o, *ord_o, *bat_o;
    int n_batches = 1, min_pts = 4, n_threads = 1;
    if (!PyArg_ParseTuple(
            args, "OOOOOOiii", &mat_o, &rel_o, &qc_o, &blk_o, &ord_o, &bat_o,
            &n_batches, &min_pts, &n_threads)) {
        return nullptr;
    }
    PyArrayObject* mat = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mat_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* rel = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(rel_o, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* qc = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(qc_o, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* blk = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(blk_o, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* ord = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(ord_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* bat = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(bat_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = mat && rel && qc && blk && ord && bat &&
              PyArray_NDIM(mat) == 2 && PyArray_NDIM(rel) == 2 &&
              PyArray_DIM(rel, 0) == PyArray_DIM(mat, 0) &&
              PyArray_DIM(rel, 1) == PyArray_DIM(mat, 1) &&
              PyArray_NDIM(qc) == 1 && PyArray_NDIM(blk) == 1 &&
              PyArray_NDIM(ord) == 1 && PyArray_NDIM(bat) == 1 &&
              PyArray_SIZE(qc) == PyArray_DIM(mat, 1) &&
              PyArray_SIZE(blk) == PyArray_DIM(mat, 1) &&
              PyArray_SIZE(ord) == PyArray_DIM(mat, 1) &&
              PyArray_SIZE(bat) == PyArray_DIM(mat, 1) &&
              n_batches >= 1;
    if (ok && PyArray_DIM(mat, 1) > 0) {
        ok = validate_indices_range(
            static_cast<const int32_t*>(PyArray_DATA(bat)),
            static_cast<size_t>(PyArray_SIZE(bat)),
            static_cast<size_t>(n_batches),
            "qc_rlsc_batch batch_ids"
        );
    }
    if (!ok) {
        Py_XDECREF(mat); Py_XDECREF(rel); Py_XDECREF(qc); Py_XDECREF(blk); Py_XDECREF(ord); Py_XDECREF(bat);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "qc_rlsc_batch invalid array shapes or arguments");
        return nullptr;
    }
    size_t nf = static_cast<size_t>(PyArray_DIM(mat, 0));
    size_t ns = static_cast<size_t>(PyArray_DIM(mat, 1));
    mcx::QcRlscOut res;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        res = mcx::qc_rlsc_batch_cpp(
            static_cast<const double*>(PyArray_DATA(mat)),
            static_cast<const uint8_t*>(PyArray_DATA(rel)),
            nf, ns,
            static_cast<const uint8_t*>(PyArray_DATA(qc)),
            static_cast<const uint8_t*>(PyArray_DATA(blk)),
            static_cast<const double*>(PyArray_DATA(ord)),
            static_cast<const int32_t*>(PyArray_DATA(bat)),
            n_batches, min_pts, std::max(1, n_threads)
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in qc_rlsc_batch";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(mat); Py_DECREF(rel); Py_DECREF(qc); Py_DECREF(blk); Py_DECREF(ord); Py_DECREF(bat);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }

    npy_intp dims2[2] = {static_cast<npy_intp>(nf), static_cast<npy_intp>(ns)};
    PyObject* corr_arr = PyArray_EMPTY(2, dims2, NPY_FLOAT64, 0);
    if (!corr_arr) return nullptr;
    if (!res.corrected.empty()) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(corr_arr)), res.corrected.data(), res.corrected.size() * sizeof(double));
    }
    return make_tuple_owned({
        corr_arr,
        vec_to_np1d(res.qc_n, NPY_INT32),
        vec_to_np1d(res.rsd_before, NPY_FLOAT64),
        vec_to_np1d(res.rsd_after, NPY_FLOAT64),
        vec_to_np1d(res.rlsc_applied, NPY_BOOL),
        PyLong_FromLongLong(res.n_applied),
        PyLong_FromLongLong(res.n_reverted),
    });
}

static PyObject* py_cohorts_overlap_batch(PyObject*, PyObject* args) {
    PyObject *mz_o, *rt_o, *off_o, *pa_o, *pb_o, *sp_o;
    double mz_da = 0.01, mz_ppm = 15.0;
    int n_threads = 1;
    if (!PyArg_ParseTuple(args, "OOOOOOddi", &mz_o, &rt_o, &off_o, &pa_o, &pb_o, &sp_o, &mz_da, &mz_ppm, &n_threads)) {
        return nullptr;
    }
    PyArrayObject* mz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* rt = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(rt_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* off = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(off_o, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* pa = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(pa_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* pb = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(pb_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* sp = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(sp_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = mz && rt && off && pa && pb && sp &&
              PyArray_NDIM(mz) == 1 && PyArray_NDIM(rt) == 1 && PyArray_NDIM(off) == 1 &&
              PyArray_NDIM(pa) == 1 && PyArray_NDIM(pb) == 1 && PyArray_NDIM(sp) == 1 &&
              PyArray_SIZE(mz) == PyArray_SIZE(rt) &&
              PyArray_SIZE(off) >= 1 &&
              PyArray_SIZE(pa) == PyArray_SIZE(pb) &&
              PyArray_SIZE(pa) == PyArray_SIZE(sp);
    size_t n_sigs = ok ? static_cast<size_t>(PyArray_SIZE(off) - 1) : 0;
    size_t n_pairs = ok ? static_cast<size_t>(PyArray_SIZE(pa)) : 0;
    if (ok) {
        ok = validate_csr_offsets(
                 static_cast<const int64_t*>(PyArray_DATA(off)),
                 static_cast<size_t>(PyArray_SIZE(off)),
                 static_cast<size_t>(PyArray_SIZE(mz)),
                 "cohorts_overlap_batch") &&
             validate_indices_range(static_cast<const int32_t*>(PyArray_DATA(pa)), n_pairs, n_sigs, "cohorts_overlap_batch pa") &&
             validate_indices_range(static_cast<const int32_t*>(PyArray_DATA(pb)), n_pairs, n_sigs, "cohorts_overlap_batch pb");
    }
    if (!ok) {
        Py_XDECREF(mz); Py_XDECREF(rt); Py_XDECREF(off); Py_XDECREF(pa); Py_XDECREF(pb); Py_XDECREF(sp);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "cohorts_overlap_batch invalid array shapes");
        return nullptr;
    }
    mcx::OverlapResult res;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        res = mcx::cohorts_overlap_batch_cpp(
            static_cast<const double*>(PyArray_DATA(mz)),
            static_cast<const double*>(PyArray_DATA(rt)),
            static_cast<const int64_t*>(PyArray_DATA(off)),
            n_sigs,
            static_cast<const int32_t*>(PyArray_DATA(pa)),
            static_cast<const int32_t*>(PyArray_DATA(pb)),
            static_cast<const double*>(PyArray_DATA(sp)),
            n_pairs, mz_da, mz_ppm, std::max(1, n_threads)
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in cohorts_overlap_batch";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(mz); Py_DECREF(rt); Py_DECREF(off); Py_DECREF(pa); Py_DECREF(pb); Py_DECREF(sp);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({
        vec_to_np1d(res.ov, NPY_FLOAT64),
        vec_to_np1d(res.matches, NPY_INT32),
        vec_to_np1d(res.shift0, NPY_FLOAT64),
    });
}

static PyObject* py_ion_network_isotopes_isf(PyObject*, PyObject* args) {
    PyObject *mz_o, *rt_o, *h_o, *mh_o, *dc_o, *vi_o;
    PyObject *iso_k_o, *iso_r_o, *isf_k_o, *isf_r_o, *m_off_o, *m_mz_o, *m_int_o;
    double mz_da, mz_ppm, rt_tol, ms2_tol;
    int n_threads = 1;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOOOOddddi",
            &mz_o, &rt_o, &h_o, &mh_o, &dc_o, &vi_o,
            &iso_k_o, &iso_r_o, &isf_k_o, &isf_r_o, &m_off_o, &m_mz_o, &m_int_o,
            &mz_da, &mz_ppm, &rt_tol, &ms2_tol, &n_threads)) {
        return nullptr;
    }
    PyArrayObject* mz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* rt = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(rt_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* h = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(h_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mh = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mh_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* dc = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(dc_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* vi = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(vi_o, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* isok = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(iso_k_o, NPY_UINT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* isor = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(iso_r_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* isfk = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(isf_k_o, NPY_UINT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* isfr = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(isf_r_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    bool any_ms2 = (m_off_o != Py_None) || (m_mz_o != Py_None) || (m_int_o != Py_None);
    bool all_ms2 = (m_off_o != Py_None) && (m_mz_o != Py_None) && (m_int_o != Py_None);
    PyArrayObject* moff = all_ms2 ? reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(m_off_o, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS)) : nullptr;
    PyArrayObject* mmz = all_ms2 ? reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(m_mz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS)) : nullptr;
    PyArrayObject* mint = all_ms2 ? reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(m_int_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS)) : nullptr;
    bool ok = mz && rt && h && mh && dc && vi && isok && isor && isfk && isfr &&
              (!any_ms2 || (all_ms2 && moff && mmz && mint)) &&
              PyArray_NDIM(h) == 2 &&
              PyArray_NDIM(mz) == 1 && PyArray_NDIM(rt) == 1 && PyArray_NDIM(mh) == 1 &&
              PyArray_NDIM(dc) == 1 && PyArray_NDIM(vi) == 1 &&
              PyArray_NDIM(isok) == 1 && PyArray_NDIM(isor) == 1 &&
              PyArray_NDIM(isfk) == 1 && PyArray_NDIM(isfr) == 1 &&
              PyArray_SIZE(mz) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(rt) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(mh) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(dc) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(vi) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(isok) == PyArray_SIZE(isor) &&
              PyArray_SIZE(isfk) == PyArray_SIZE(isfr);
    if (ok && all_ms2) {
        ok = PyArray_NDIM(moff) == 1 && PyArray_NDIM(mmz) == 1 && PyArray_NDIM(mint) == 1 &&
             PyArray_SIZE(moff) == PyArray_DIM(h, 0) + 1 &&
             PyArray_SIZE(mmz) == PyArray_SIZE(mint) &&
             validate_csr_offsets(
                 static_cast<const int64_t*>(PyArray_DATA(moff)),
                 static_cast<size_t>(PyArray_SIZE(moff)),
                 static_cast<size_t>(PyArray_SIZE(mmz)),
                 "ion_network_isotopes_isf ms2"
             );
    }
    if (!ok) {
        Py_XDECREF(mz); Py_XDECREF(rt); Py_XDECREF(h); Py_XDECREF(mh); Py_XDECREF(dc); Py_XDECREF(vi);
        Py_XDECREF(isok); Py_XDECREF(isor); Py_XDECREF(isfk); Py_XDECREF(isfr);
        Py_XDECREF(moff); Py_XDECREF(mmz); Py_XDECREF(mint);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "ion_network_isotopes_isf invalid array shapes");
        return nullptr;
    }
    size_t nf = static_cast<size_t>(PyArray_DIM(h, 0));
    size_t ns = static_cast<size_t>(PyArray_DIM(h, 1));
    std::vector<mcx::IsoEdgeOut> out_isos;
    std::vector<mcx::IsfEdgeOut> out_isfs;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::ion_network_isotopes_isf_cpp(
            static_cast<const double*>(PyArray_DATA(mz)),
            static_cast<const double*>(PyArray_DATA(rt)),
            static_cast<const double*>(PyArray_DATA(h)),
            static_cast<const double*>(PyArray_DATA(mh)),
            static_cast<const int32_t*>(PyArray_DATA(dc)),
            static_cast<const uint8_t*>(PyArray_DATA(vi)),
            nf, ns,
            static_cast<const uint64_t*>(PyArray_DATA(isok)),
            static_cast<const double*>(PyArray_DATA(isor)),
            static_cast<size_t>(PyArray_SIZE(isok)),
            static_cast<const uint64_t*>(PyArray_DATA(isfk)),
            static_cast<const double*>(PyArray_DATA(isfr)),
            static_cast<size_t>(PyArray_SIZE(isfk)),
            moff ? static_cast<const int64_t*>(PyArray_DATA(moff)) : nullptr,
            mmz ? static_cast<const double*>(PyArray_DATA(mmz)) : nullptr,
            mint ? static_cast<const double*>(PyArray_DATA(mint)) : nullptr,
            mz_da, mz_ppm, rt_tol, ms2_tol, std::max(1, n_threads),
            out_isos, out_isfs
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in ion_network_isotopes_isf";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(mz); Py_DECREF(rt); Py_DECREF(h); Py_DECREF(mh); Py_DECREF(dc); Py_DECREF(vi);
    Py_DECREF(isok); Py_DECREF(isor); Py_DECREF(isfk); Py_DECREF(isfr);
    Py_XDECREF(moff); Py_XDECREF(mmz); Py_XDECREF(mint);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }

    std::vector<int32_t> iso_p(out_isos.size()), iso_c(out_isos.size());
    std::vector<int8_t> iso_code(out_isos.size());
    std::vector<double> iso_conf(out_isos.size());
    for (size_t i = 0; i < out_isos.size(); ++i) {
        iso_p[i] = out_isos[i].parent;
        iso_c[i] = out_isos[i].child;
        iso_code[i] = out_isos[i].iso_code;
        iso_conf[i] = out_isos[i].conf;
    }
    std::vector<int32_t> isf_p(out_isfs.size()), isf_c(out_isfs.size());
    std::vector<double> isf_conf(out_isfs.size());
    for (size_t i = 0; i < out_isfs.size(); ++i) {
        isf_p[i] = out_isfs[i].parent;
        isf_c[i] = out_isfs[i].child;
        isf_conf[i] = out_isfs[i].conf;
    }
    return make_tuple_owned({
        vec_to_np1d(iso_p, NPY_INT32),
        vec_to_np1d(iso_c, NPY_INT32),
        vec_to_np1d(iso_code, NPY_INT8),
        vec_to_np1d(iso_conf, NPY_FLOAT64),
        vec_to_np1d(isf_p, NPY_INT32),
        vec_to_np1d(isf_c, NPY_INT32),
        vec_to_np1d(isf_conf, NPY_FLOAT64),
    });
}

static PyObject* py_ion_network_eval_nm_edges(PyObject*, PyObject* args) {
    PyObject *hm_o, *hu_o, *hf_o, *mz_o, *rt_o, *h_o, *mh_o, *fmol_o, *fz_o, *fsh_o, *sk_o, *sr_o;
    double scan_dm, mz_da, mz_ppm, rt_tol;
    int n_threads = 1;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOOOddddi",
            &hm_o, &hu_o, &hf_o, &mz_o, &rt_o, &h_o, &mh_o, &fmol_o, &fz_o, &fsh_o, &sk_o, &sr_o,
            &scan_dm, &mz_da, &mz_ppm, &rt_tol, &n_threads)) {
        return nullptr;
    }
    PyArrayObject* hm = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(hm_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* hu = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(hu_o, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* hf = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(hf_o, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* rt = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(rt_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* h = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(h_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mh = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mh_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* fmol = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(fmol_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* fz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(fz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* fsh = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(fsh_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* sk = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(sk_o, NPY_UINT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* sr = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(sr_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = hm && hu && hf && mz && rt && h && mh && fmol && fz && fsh && sk && sr &&
              PyArray_NDIM(h) == 2 &&
              PyArray_NDIM(hm) == 1 && PyArray_NDIM(hu) == 1 && PyArray_NDIM(hf) == 1 &&
              PyArray_NDIM(mz) == 1 && PyArray_NDIM(rt) == 1 && PyArray_NDIM(mh) == 1 &&
              PyArray_NDIM(fmol) == 1 && PyArray_NDIM(fz) == 1 && PyArray_NDIM(fsh) == 1 &&
              PyArray_NDIM(sk) == 1 && PyArray_NDIM(sr) == 1 &&
              PyArray_SIZE(hm) == PyArray_SIZE(hu) && PyArray_SIZE(hm) == PyArray_SIZE(hf) &&
              PyArray_SIZE(mz) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(rt) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(mh) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(fmol) == PyArray_SIZE(fz) && PyArray_SIZE(fmol) == PyArray_SIZE(fsh) &&
              PyArray_SIZE(sk) == PyArray_SIZE(sr);
    if (ok) {
        size_t n_hyp = static_cast<size_t>(PyArray_SIZE(hm));
        size_t nf = static_cast<size_t>(PyArray_DIM(h, 0));
        size_t n_forms = static_cast<size_t>(PyArray_SIZE(fmol));
        ok = validate_indices_range(static_cast<const int64_t*>(PyArray_DATA(hu)), n_hyp, nf, "ion_network_eval_nm_edges hyp_u") &&
             validate_indices_range(static_cast<const int64_t*>(PyArray_DATA(hf)), n_hyp, n_forms, "ion_network_eval_nm_edges hyp_f");
    }
    if (!ok) {
        Py_XDECREF(hm); Py_XDECREF(hu); Py_XDECREF(hf); Py_XDECREF(mz); Py_XDECREF(rt); Py_XDECREF(h);
        Py_XDECREF(mh); Py_XDECREF(fmol); Py_XDECREF(fz); Py_XDECREF(fsh); Py_XDECREF(sk); Py_XDECREF(sr);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "ion_network_eval_nm_edges invalid array shapes");
        return nullptr;
    }
    std::vector<mcx::NmEdgeOut> edges;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::ion_network_eval_nm_edges_cpp(
            static_cast<const double*>(PyArray_DATA(hm)),
            static_cast<const int64_t*>(PyArray_DATA(hu)),
            static_cast<const int64_t*>(PyArray_DATA(hf)),
            static_cast<size_t>(PyArray_SIZE(hm)),
            static_cast<const double*>(PyArray_DATA(mz)),
            static_cast<const double*>(PyArray_DATA(rt)),
            static_cast<const double*>(PyArray_DATA(h)),
            static_cast<const double*>(PyArray_DATA(mh)),
            static_cast<size_t>(PyArray_DIM(h, 0)),
            static_cast<size_t>(PyArray_DIM(h, 1)),
            static_cast<const double*>(PyArray_DATA(fmol)),
            static_cast<const double*>(PyArray_DATA(fz)),
            static_cast<const double*>(PyArray_DATA(fsh)),
            static_cast<const uint64_t*>(PyArray_DATA(sk)),
            static_cast<const double*>(PyArray_DATA(sr)),
            static_cast<size_t>(PyArray_SIZE(sk)),
            scan_dm, mz_da, mz_ppm, rt_tol, std::max(1, n_threads), edges
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in ion_network_eval_nm_edges";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(hm); Py_DECREF(hu); Py_DECREF(hf); Py_DECREF(mz); Py_DECREF(rt); Py_DECREF(h);
    Py_DECREF(mh); Py_DECREF(fmol); Py_DECREF(fz); Py_DECREF(fsh); Py_DECREF(sk); Py_DECREF(sr);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }

    std::vector<int64_t> ea(edges.size()), eb(edges.size());
    std::vector<double> ec(edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
        ea[i] = edges[i].a_pos;
        eb[i] = edges[i].b_pos;
        ec[i] = edges[i].conf;
    }
    return make_tuple_owned({
        vec_to_np1d(ea, NPY_INT64),
        vec_to_np1d(eb, NPY_INT64),
        vec_to_np1d(ec, NPY_FLOAT64),
    });
}

static PyObject* py_ion_network_pair_stats_batch(PyObject*, PyObject* args) {
    PyObject *h_o, *mh_o, *u_o, *v_o;
    int n_threads = 1;
    if (!PyArg_ParseTuple(args, "OOOOi", &h_o, &mh_o, &u_o, &v_o, &n_threads)) return nullptr;
    PyArrayObject* h = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(h_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mh = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mh_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* ua = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(u_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* va = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(v_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = h && mh && ua && va &&
              PyArray_NDIM(h) == 2 &&
              PyArray_NDIM(mh) == 1 && PyArray_NDIM(ua) == 1 && PyArray_NDIM(va) == 1 &&
              PyArray_SIZE(mh) == PyArray_DIM(h, 0) &&
              PyArray_SIZE(ua) == PyArray_SIZE(va);
    if (ok) {
        size_t nf = static_cast<size_t>(PyArray_DIM(h, 0));
        size_t np = static_cast<size_t>(PyArray_SIZE(ua));
        ok = validate_indices_range(static_cast<const int32_t*>(PyArray_DATA(ua)), np, nf, "ion_network_pair_stats_batch u") &&
             validate_indices_range(static_cast<const int32_t*>(PyArray_DATA(va)), np, nf, "ion_network_pair_stats_batch v");
    }
    if (!ok) {
        Py_XDECREF(h); Py_XDECREF(mh); Py_XDECREF(ua); Py_XDECREF(va);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "ion_network_pair_stats_batch invalid array shapes");
        return nullptr;
    }
    std::vector<int32_t> nc;
    std::vector<double> rlog, mad, iqr, pab;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::ion_network_pair_stats_batch_cpp(
            static_cast<const double*>(PyArray_DATA(h)),
            static_cast<const double*>(PyArray_DATA(mh)),
            static_cast<size_t>(PyArray_DIM(h, 0)),
            static_cast<size_t>(PyArray_DIM(h, 1)),
            static_cast<const int32_t*>(PyArray_DATA(ua)),
            static_cast<const int32_t*>(PyArray_DATA(va)),
            static_cast<size_t>(PyArray_SIZE(ua)),
            std::max(1, n_threads), nc, rlog, mad, iqr, pab
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in ion_network_pair_stats_batch";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(h); Py_DECREF(mh); Py_DECREF(ua); Py_DECREF(va);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({
        vec_to_np1d(nc, NPY_INT32),
        vec_to_np1d(rlog, NPY_FLOAT64),
        vec_to_np1d(mad, NPY_FLOAT64),
        vec_to_np1d(iqr, NPY_FLOAT64),
        vec_to_np1d(pab, NPY_FLOAT64),
    });
}

static PyObject* py_align_find_candidates(PyObject*, PyObject* args) {
    PyObject *smz_o, *ord_o, *cmz_o, *crt_o, *cch_o, *mzf_o, *rtf_o, *chf_o;
    double mz_da, mz_ppm, rt_tol, mz_w, rt_w;
    int cmp_ch = 1;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOdddddi",
            &smz_o, &ord_o, &cmz_o, &crt_o, &cch_o, &mzf_o, &rtf_o, &chf_o,
            &mz_da, &mz_ppm, &rt_tol, &mz_w, &rt_w, &cmp_ch)) {
        return nullptr;
    }
    PyArrayObject* smz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(smz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* ord = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(ord_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* cmz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(cmz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* crt = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(crt_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* cch = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(cch_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mzf = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mzf_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* rtf = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(rtf_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* chf = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(chf_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = smz && ord && cmz && crt && cch && mzf && rtf && chf &&
              std::isfinite(rt_tol) && rt_tol > 0.0 &&
              std::isfinite(mz_da) && std::isfinite(mz_ppm) &&
              mz_da >= 0.0 && mz_ppm >= 0.0 && (mz_da > 0.0 || mz_ppm > 0.0) &&
              PyArray_NDIM(smz) == 1 && PyArray_NDIM(ord) == 1 &&
              PyArray_NDIM(cmz) == 1 && PyArray_NDIM(crt) == 1 && PyArray_NDIM(cch) == 1 &&
              PyArray_NDIM(mzf) == 1 && PyArray_NDIM(rtf) == 1 && PyArray_NDIM(chf) == 1 &&
              PyArray_SIZE(smz) == PyArray_SIZE(ord) &&
              PyArray_SIZE(smz) == PyArray_SIZE(cmz) &&
              PyArray_SIZE(smz) == PyArray_SIZE(crt) &&
              PyArray_SIZE(smz) == PyArray_SIZE(cch) &&
              PyArray_SIZE(mzf) == PyArray_SIZE(rtf) &&
              PyArray_SIZE(mzf) == PyArray_SIZE(chf);
    if (ok) {
        size_t n_c = static_cast<size_t>(PyArray_SIZE(smz));
        ok = validate_indices_range(static_cast<const int32_t*>(PyArray_DATA(ord)), n_c, n_c, "align_find_candidates ord");
    }
    if (!ok) {
        Py_XDECREF(smz); Py_XDECREF(ord); Py_XDECREF(cmz); Py_XDECREF(crt);
        Py_XDECREF(cch); Py_XDECREF(mzf); Py_XDECREF(rtf); Py_XDECREF(chf);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "align_find_candidates invalid array shapes or tolerances");
        return nullptr;
    }
    mcx::AlignCandidatesOut res;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        res = mcx::align_find_candidates_cpp(
            static_cast<const double*>(PyArray_DATA(smz)),
            static_cast<const int32_t*>(PyArray_DATA(ord)),
            static_cast<const double*>(PyArray_DATA(cmz)),
            static_cast<const double*>(PyArray_DATA(crt)),
            static_cast<const int32_t*>(PyArray_DATA(cch)),
            static_cast<size_t>(PyArray_SIZE(smz)),
            static_cast<const double*>(PyArray_DATA(mzf)),
            static_cast<const double*>(PyArray_DATA(rtf)),
            static_cast<const int32_t*>(PyArray_DATA(chf)),
            static_cast<size_t>(PyArray_SIZE(mzf)),
            mz_da, mz_ppm, rt_tol, mz_w, rt_w, cmp_ch != 0
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in align_find_candidates";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(smz); Py_DECREF(ord); Py_DECREF(cmz); Py_DECREF(crt);
    Py_DECREF(cch); Py_DECREF(mzf); Py_DECREF(rtf); Py_DECREF(chf);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({
        vec_to_np1d(res.cand_j, NPY_INT32),
        vec_to_np1d(res.cand_k, NPY_INT32),
        vec_to_np1d(res.cand_dist, NPY_FLOAT64),
        vec_to_np1d(res.cand_drt, NPY_FLOAT64),
    });
}

static PyObject* py_align_greedy_1to1(PyObject*, PyObject* args) {
    PyObject *d_o, *j_o, *k_o;
    long long nf = 0, nc = 0;
    if (!PyArg_ParseTuple(args, "OOOLL", &d_o, &j_o, &k_o, &nf, &nc)) return nullptr;
    PyArrayObject* da = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(d_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* ja = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(j_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* ka = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(k_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = da && ja && ka && nf >= 0 && nc >= 0 &&
              PyArray_NDIM(da) == 1 && PyArray_NDIM(ja) == 1 && PyArray_NDIM(ka) == 1 &&
              PyArray_SIZE(da) == PyArray_SIZE(ja) && PyArray_SIZE(da) == PyArray_SIZE(ka);
    if (ok) {
        size_t ne = static_cast<size_t>(PyArray_SIZE(da));
        ok = validate_indices_range(static_cast<const int32_t*>(PyArray_DATA(ja)), ne, static_cast<size_t>(nf), "align_greedy_1to1 j") &&
             validate_indices_range(static_cast<const int32_t*>(PyArray_DATA(ka)), ne, static_cast<size_t>(nc), "align_greedy_1to1 k");
    }
    if (!ok) {
        Py_XDECREF(da); Py_XDECREF(ja); Py_XDECREF(ka);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "align_greedy_1to1 invalid array shapes");
        return nullptr;
    }
    std::vector<int32_t> oj, ok_v;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::align_greedy_1to1_cpp(
            static_cast<const double*>(PyArray_DATA(da)),
            static_cast<const int32_t*>(PyArray_DATA(ja)),
            static_cast<const int32_t*>(PyArray_DATA(ka)),
            static_cast<size_t>(PyArray_SIZE(da)),
            static_cast<size_t>(nf),
            static_cast<size_t>(nc),
            oj, ok_v
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in align_greedy_1to1";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(da); Py_DECREF(ja); Py_DECREF(ka);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({
        vec_to_np1d(oj, NPY_INT32),
        vec_to_np1d(ok_v, NPY_INT32),
    });
}

static PyObject* py_align_merge_pairs(PyObject*, PyObject* args) {
    PyObject *smz_o, *ord_o, *cmz_o, *crt_o, *cch_o;
    double mz_da, mz_ppm, rt_tol, mz_w, rt_w;
    int cmp_ch = 1;
    if (!PyArg_ParseTuple(
            args, "OOOOOdddddi",
            &smz_o, &ord_o, &cmz_o, &crt_o, &cch_o,
            &mz_da, &mz_ppm, &rt_tol, &mz_w, &rt_w, &cmp_ch)) {
        return nullptr;
    }
    PyArrayObject* smz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(smz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* ord = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(ord_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* cmz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(cmz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* crt = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(crt_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* cch = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(cch_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = smz && ord && cmz && crt && cch &&
              std::isfinite(rt_tol) && rt_tol > 0.0 &&
              std::isfinite(mz_da) && std::isfinite(mz_ppm) &&
              mz_da >= 0.0 && mz_ppm >= 0.0 && (mz_da > 0.0 || mz_ppm > 0.0) &&
              PyArray_NDIM(smz) == 1 && PyArray_NDIM(ord) == 1 &&
              PyArray_NDIM(cmz) == 1 && PyArray_NDIM(crt) == 1 && PyArray_NDIM(cch) == 1 &&
              PyArray_SIZE(smz) == PyArray_SIZE(ord) &&
              PyArray_SIZE(smz) == PyArray_SIZE(cmz) &&
              PyArray_SIZE(smz) == PyArray_SIZE(crt) &&
              PyArray_SIZE(smz) == PyArray_SIZE(cch);
    if (ok) {
        size_t n_c = static_cast<size_t>(PyArray_SIZE(smz));
        ok = validate_indices_range(static_cast<const int32_t*>(PyArray_DATA(ord)), n_c, n_c, "align_merge_pairs ord");
    }
    if (!ok) {
        Py_XDECREF(smz); Py_XDECREF(ord); Py_XDECREF(cmz); Py_XDECREF(crt); Py_XDECREF(cch);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "align_merge_pairs invalid array shapes or tolerances");
        return nullptr;
    }
    mcx::MergePairsOut res;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        res = mcx::align_merge_pairs_cpp(
            static_cast<const double*>(PyArray_DATA(smz)),
            static_cast<const int32_t*>(PyArray_DATA(ord)),
            static_cast<const double*>(PyArray_DATA(cmz)),
            static_cast<const double*>(PyArray_DATA(crt)),
            static_cast<const int32_t*>(PyArray_DATA(cch)),
            static_cast<size_t>(PyArray_SIZE(smz)),
            mz_da, mz_ppm, rt_tol, mz_w, rt_w, cmp_ch != 0
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in align_merge_pairs";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(smz); Py_DECREF(ord); Py_DECREF(cmz); Py_DECREF(crt); Py_DECREF(cch);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({
        vec_to_np1d(res.dist, NPY_FLOAT64),
        vec_to_np1d(res.k1, NPY_INT32),
        vec_to_np1d(res.k2, NPY_INT32),
    });
}

static PyObject* py_observations_to_dense(PyObject*, PyObject* args) {
    PyObject *afid_o, *sidx_o, *val_o, *st_o, *faf_o;
    long long n_samples = 0;
    if (!PyArg_ParseTuple(args, "OOOOOL", &afid_o, &sidx_o, &val_o, &st_o, &faf_o, &n_samples)) {
        return nullptr;
    }
    PyArrayObject* afid = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(afid_o, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* sidx = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(sidx_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* vals = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(val_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* st = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(st_o, NPY_INT8, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* faf = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(faf_o, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = afid && sidx && vals && st && faf && n_samples >= 0 &&
              PyArray_NDIM(afid) == 1 && PyArray_NDIM(sidx) == 1 &&
              PyArray_NDIM(vals) == 1 && PyArray_NDIM(st) == 1 && PyArray_NDIM(faf) == 1 &&
              PyArray_SIZE(afid) == PyArray_SIZE(sidx) &&
              PyArray_SIZE(afid) == PyArray_SIZE(vals) &&
              PyArray_SIZE(afid) == PyArray_SIZE(st);
    if (!ok) {
        Py_XDECREF(afid); Py_XDECREF(sidx); Py_XDECREF(vals); Py_XDECREF(st); Py_XDECREF(faf);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "observations_to_dense invalid array shapes");
        return nullptr;
    }
    size_t nf = static_cast<size_t>(PyArray_SIZE(faf));
    size_t ns = static_cast<size_t>(n_samples);
    npy_intp dims[2] = {static_cast<npy_intp>(nf), static_cast<npy_intp>(ns)};
    PyObject* out_m = PyArray_ZEROS(2, dims, NPY_FLOAT64, 0);
    PyObject* out_s = PyArray_ZEROS(2, dims, NPY_INT8, 0);
    if (!out_m || !out_s) {
        Py_XDECREF(out_m); Py_XDECREF(out_s);
        Py_DECREF(afid); Py_DECREF(sidx); Py_DECREF(vals); Py_DECREF(st); Py_DECREF(faf);
        return nullptr;
    }
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::observations_to_dense_cpp(
            static_cast<const int64_t*>(PyArray_DATA(afid)),
            static_cast<const int32_t*>(PyArray_DATA(sidx)),
            static_cast<const double*>(PyArray_DATA(vals)),
            static_cast<const int8_t*>(PyArray_DATA(st)),
            static_cast<size_t>(PyArray_SIZE(afid)),
            static_cast<const int64_t*>(PyArray_DATA(faf)),
            nf, ns,
            static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_m))),
            static_cast<int8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_s)))
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in observations_to_dense";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(afid); Py_DECREF(sidx); Py_DECREF(vals); Py_DECREF(st); Py_DECREF(faf);
    if (!err.empty()) {
        Py_DECREF(out_m); Py_DECREF(out_s);
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({out_m, out_s});
}

static PyObject* py_clean_ms2(PyObject*, PyObject* args) {
    PyObject *mz_o, *int_o;
    double pmz = std::numeric_limits<double>::quiet_NaN();
    double prem = 1.6, nrel = 0.01, mtol = 0.02;
    int max_pk = 200;
    if (!PyArg_ParseTuple(args, "OOddddi", &mz_o, &int_o, &pmz, &prem, &nrel, &mtol, &max_pk)) return nullptr;
    PyArrayObject* mz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* inten = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(int_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    if (!mz || !inten || PyArray_NDIM(mz) != 1 || PyArray_NDIM(inten) != 1 || PyArray_SIZE(mz) != PyArray_SIZE(inten)) {
        Py_XDECREF(mz); Py_XDECREF(inten);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "clean_ms2 expects matching 1D mz and intensity arrays");
        return nullptr;
    }
    std::vector<double> om, oi;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::clean_ms2_cpp(
            static_cast<const double*>(PyArray_DATA(mz)),
            static_cast<const double*>(PyArray_DATA(inten)),
            static_cast<size_t>(PyArray_SIZE(mz)),
            pmz, prem, nrel, mtol, max_pk, om, oi
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in clean_ms2";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(mz); Py_DECREF(inten);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({
        vec_to_np1d(om, NPY_FLOAT64),
        vec_to_np1d(oi, NPY_FLOAT64),
    });
}

static PyObject* py_spectral_similarity(PyObject*, PyObject* args) {
    PyObject *ma_o, *ia_o, *mb_o, *ib_o;
    double tol_da = 0.02, tol_ppm = 0.0, pshift = 0.0;
    int has_shift = 0;
    if (!PyArg_ParseTuple(args, "OOOOddid", &ma_o, &ia_o, &mb_o, &ib_o, &tol_da, &tol_ppm, &has_shift, &pshift)) {
        return nullptr;
    }
    PyArrayObject* ma = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(ma_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* ia = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(ia_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mb = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mb_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* ib = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(ib_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = ma && ia && mb && ib &&
              PyArray_NDIM(ma) == 1 && PyArray_NDIM(ia) == 1 &&
              PyArray_NDIM(mb) == 1 && PyArray_NDIM(ib) == 1 &&
              PyArray_SIZE(ma) == PyArray_SIZE(ia) &&
              PyArray_SIZE(mb) == PyArray_SIZE(ib);
    if (!ok) {
        Py_XDECREF(ma); Py_XDECREF(ia); Py_XDECREF(mb); Py_XDECREF(ib);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "spectral_similarity expects matching 1D spectrum arrays");
        return nullptr;
    }
    double es = 0.0, cs = 0.0;
    int32_t nm = 0;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::spectral_similarity_cpp(
            static_cast<const double*>(PyArray_DATA(ma)),
            static_cast<const double*>(PyArray_DATA(ia)),
            static_cast<size_t>(PyArray_SIZE(ma)),
            static_cast<const double*>(PyArray_DATA(mb)),
            static_cast<const double*>(PyArray_DATA(ib)),
            static_cast<size_t>(PyArray_SIZE(mb)),
            tol_da, tol_ppm, has_shift != 0, pshift, es, cs, nm
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in spectral_similarity";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(ma); Py_DECREF(ia); Py_DECREF(mb); Py_DECREF(ib);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return Py_BuildValue("(ddi)", es, cs, nm);
}

static PyObject* str_vec_to_pylist(const std::vector<std::string>& v, bool none_if_empty) {
    PyObject* lst = PyList_New(static_cast<Py_ssize_t>(v.size()));
    if (!lst) return nullptr;
    for (size_t i = 0; i < v.size(); ++i) {
        PyObject* item = nullptr;
        if (none_if_empty && v[i].empty()) {
            Py_INCREF(Py_None);
            item = Py_None;
        } else {
            item = py_unicode_safe(v[i]);
            if (!item) {
                Py_DECREF(lst);
                return nullptr;
            }
        }
        PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), item);
    }
    return lst;
}

static PyObject* py_load_msms_text_library(PyObject*, PyObject* args) {
    const char* path_c = nullptr;
    int is_mgf = 0, n_threads = 1;
    double merge_tol = 0.02, prem = 1.6;
    if (!PyArg_ParseTuple(args, "siddi", &path_c, &is_mgf, &merge_tol, &prem, &n_threads)) return nullptr;
    std::string path(path_c);
    mcx::ParsedLibraryCSR csr;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        csr = mcx::load_msms_text_library_cpp(path, is_mgf != 0, merge_tol, prem, std::max(1, n_threads));
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in load_msms_text_library";
    }
    Py_END_ALLOW_THREADS
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    auto put_owned = [&](const char* key, PyObject* obj) -> bool {
        if (!obj) return false;
        int rc = PyDict_SetItemString(d, key, obj);
        Py_DECREF(obj);
        return rc == 0;
    };
    if (!put_owned("library_id", str_vec_to_pylist(csr.library_id, false)) ||
        !put_owned("name", str_vec_to_pylist(csr.name, false)) ||
        !put_owned("polarity", vec_to_np1d(csr.polarity, NPY_INT8)) ||
        !put_owned("precursor_mz", vec_to_np1d(csr.precursor_mz, NPY_FLOAT64)) ||
        !put_owned("adduct", str_vec_to_pylist(csr.adduct, true)) ||
        !put_owned("formula", str_vec_to_pylist(csr.formula, true)) ||
        !put_owned("inchikey", str_vec_to_pylist(csr.inchikey, true)) ||
        !put_owned("smiles", str_vec_to_pylist(csr.smiles, true)) ||
        !put_owned("offsets", vec_to_np1d(csr.offsets, NPY_INT64)) ||
        !put_owned("mz", vec_to_np1d(csr.mz, NPY_FLOAT64)) ||
        !put_owned("intensity", vec_to_np1d(csr.intensity, NPY_FLOAT64)) ||
        !put_owned("ent_w", vec_to_np1d(csr.ent_w, NPY_FLOAT64)) ||
        !put_owned("cos_w", vec_to_np1d(csr.cos_w, NPY_FLOAT64))) {
        Py_DECREF(d);
        return nullptr;
    }
    return d;
}

static PyObject* py_search_identity_batch(PyObject*, PyObject* args) {
    PyObject *lpmz_o, *loff_o, *lmz_o, *lew_o, *lcw_o, *qpmz_o, *qoff_o, *qmz_o, *qint_o;
    double ms1_da, ms1_ppm, ms2_da, ms2_ppm, ent_cut, cos_cut;
    int match_all = 0, min_pks = 3, n_threads = 1;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOddddddiii",
            &lpmz_o, &loff_o, &lmz_o, &lew_o, &lcw_o,
            &qpmz_o, &qoff_o, &qmz_o, &qint_o,
            &ms1_da, &ms1_ppm, &ms2_da, &ms2_ppm, &ent_cut, &cos_cut,
            &match_all, &min_pks, &n_threads)) {
        return nullptr;
    }
    PyArrayObject* lpmz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(lpmz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* loff = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(loff_o, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* lmz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(lmz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* lew = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(lew_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* lcw = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(lcw_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* qpmz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(qpmz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* qoff = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(qoff_o, NPY_INT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* qmz = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(qmz_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* qint = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(qint_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = lpmz && loff && lmz && lew && lcw && qpmz && qoff && qmz && qint &&
              PyArray_NDIM(lpmz) == 1 && PyArray_NDIM(loff) == 1 &&
              PyArray_NDIM(lmz) == 1 && PyArray_NDIM(lew) == 1 && PyArray_NDIM(lcw) == 1 &&
              PyArray_NDIM(qpmz) == 1 && PyArray_NDIM(qoff) == 1 &&
              PyArray_NDIM(qmz) == 1 && PyArray_NDIM(qint) == 1 &&
              PyArray_SIZE(loff) == PyArray_SIZE(lpmz) + 1 &&
              PyArray_SIZE(lmz) == PyArray_SIZE(lew) && PyArray_SIZE(lmz) == PyArray_SIZE(lcw) &&
              PyArray_SIZE(qoff) == PyArray_SIZE(qpmz) + 1 &&
              PyArray_SIZE(qmz) == PyArray_SIZE(qint);
    if (ok) {
        ok = validate_csr_offsets(
                 static_cast<const int64_t*>(PyArray_DATA(loff)),
                 static_cast<size_t>(PyArray_SIZE(loff)),
                 static_cast<size_t>(PyArray_SIZE(lmz)),
                 "search_identity_batch lib") &&
             validate_csr_offsets(
                 static_cast<const int64_t*>(PyArray_DATA(qoff)),
                 static_cast<size_t>(PyArray_SIZE(qoff)),
                 static_cast<size_t>(PyArray_SIZE(qmz)),
                 "search_identity_batch query");
    }
    if (!ok) {
        Py_XDECREF(lpmz); Py_XDECREF(loff); Py_XDECREF(lmz); Py_XDECREF(lew); Py_XDECREF(lcw);
        Py_XDECREF(qpmz); Py_XDECREF(qoff); Py_XDECREF(qmz); Py_XDECREF(qint);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "search_identity_batch invalid array shapes");
        return nullptr;
    }
    mcx::IdentitySearchOut res;
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        res = mcx::search_identity_batch_cpp(
            static_cast<const double*>(PyArray_DATA(lpmz)),
            static_cast<const int64_t*>(PyArray_DATA(loff)),
            static_cast<const double*>(PyArray_DATA(lmz)),
            static_cast<const double*>(PyArray_DATA(lew)),
            static_cast<const double*>(PyArray_DATA(lcw)),
            static_cast<size_t>(PyArray_SIZE(lpmz)),
            static_cast<const double*>(PyArray_DATA(qpmz)),
            static_cast<const int64_t*>(PyArray_DATA(qoff)),
            static_cast<const double*>(PyArray_DATA(qmz)),
            static_cast<const double*>(PyArray_DATA(qint)),
            static_cast<size_t>(PyArray_SIZE(qpmz)),
            ms1_da, ms1_ppm, ms2_da, ms2_ppm, ent_cut, cos_cut,
            match_all != 0, min_pks, std::max(1, n_threads)
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in search_identity_batch";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(lpmz); Py_DECREF(loff); Py_DECREF(lmz); Py_DECREF(lew); Py_DECREF(lcw);
    Py_DECREF(qpmz); Py_DECREF(qoff); Py_DECREF(qmz); Py_DECREF(qint);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({
        vec_to_np1d(res.best_lib_idx, NPY_INT32),
        vec_to_np1d(res.best_ent, NPY_FLOAT64),
        vec_to_np1d(res.best_cos, NPY_FLOAT64),
        vec_to_np1d(res.best_n_matched, NPY_INT32),
        vec_to_np1d(res.best_dmz, NPY_FLOAT64),
    });
}

static PyObject* py_mann_whitney_u_batch(PyObject*, PyObject* args) {
    PyObject *ma_o, *mb_o, *mk_o;
    int n_threads = 1;
    if (!PyArg_ParseTuple(args, "OOOi", &ma_o, &mb_o, &mk_o, &n_threads)) return nullptr;
    PyArrayObject* ma = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(ma_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mb = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mb_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mk = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mk_o, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = ma && mb && mk &&
              PyArray_NDIM(ma) == 2 && PyArray_NDIM(mb) == 2 && PyArray_NDIM(mk) == 1 &&
              PyArray_DIM(ma, 0) == PyArray_DIM(mb, 0) &&
              PyArray_SIZE(mk) == PyArray_DIM(ma, 0);
    if (!ok) {
        Py_XDECREF(ma); Py_XDECREF(mb); Py_XDECREF(mk);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "mann_whitney_u_batch invalid array shapes");
        return nullptr;
    }
    size_t nf = static_cast<size_t>(PyArray_DIM(ma, 0));
    size_t na = static_cast<size_t>(PyArray_DIM(ma, 1));
    size_t nb = static_cast<size_t>(PyArray_DIM(mb, 1));
    npy_intp dims[1] = {static_cast<npy_intp>(nf)};
    PyObject* ou = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
    PyObject* oz = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
    PyObject* oe = PyArray_EMPTY(1, dims, NPY_UINT8, 0);
    if (!ou || !oz || !oe) {
        Py_XDECREF(ou); Py_XDECREF(oz); Py_XDECREF(oe);
        Py_DECREF(ma); Py_DECREF(mb); Py_DECREF(mk);
        return nullptr;
    }
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::mann_whitney_u_batch_cpp(
            static_cast<const double*>(PyArray_DATA(ma)),
            static_cast<const double*>(PyArray_DATA(mb)),
            static_cast<const uint8_t*>(PyArray_DATA(mk)),
            nf, na, nb, std::max(1, n_threads),
            static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(ou))),
            static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(oz))),
            static_cast<uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(oe)))
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in mann_whitney_u_batch";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(ma); Py_DECREF(mb); Py_DECREF(mk);
    if (!err.empty()) {
        Py_DECREF(ou); Py_DECREF(oz); Py_DECREF(oe);
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return make_tuple_owned({ou, oz, oe});
}

static PyObject* py_kruskal_wallis_batch(PyObject*, PyObject* args) {
    PyObject *m_o, *g_o, *mk_o;
    int n_groups = 0, n_threads = 1;
    if (!PyArg_ParseTuple(args, "OOOii", &m_o, &g_o, &mk_o, &n_groups, &n_threads)) return nullptr;
    PyArrayObject* mat = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(m_o, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* gid = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(g_o, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS));
    PyArrayObject* mk = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mk_o, NPY_UINT8, NPY_ARRAY_C_CONTIGUOUS));
    bool ok = mat && gid && mk && n_groups >= 0 &&
              PyArray_NDIM(mat) == 2 && PyArray_NDIM(gid) == 1 && PyArray_NDIM(mk) == 1 &&
              PyArray_SIZE(gid) == PyArray_DIM(mat, 1) &&
              PyArray_SIZE(mk) == PyArray_DIM(mat, 0);
    if (ok && PyArray_DIM(mat, 1) > 0) {
        ok = validate_indices_range(
            static_cast<const int32_t*>(PyArray_DATA(gid)),
            static_cast<size_t>(PyArray_SIZE(gid)),
            static_cast<size_t>(n_groups),
            "kruskal_wallis_batch group_ids"
        );
    }
    if (!ok) {
        Py_XDECREF(mat); Py_XDECREF(gid); Py_XDECREF(mk);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "kruskal_wallis_batch invalid array shapes");
        return nullptr;
    }
    size_t nf = static_cast<size_t>(PyArray_DIM(mat, 0));
    size_t nt_tot = static_cast<size_t>(PyArray_DIM(mat, 1));
    npy_intp dims[1] = {static_cast<npy_intp>(nf)};
    PyObject* oh = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
    if (!oh) {
        Py_DECREF(mat); Py_DECREF(gid); Py_DECREF(mk);
        return nullptr;
    }
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        mcx::kruskal_wallis_batch_cpp(
            static_cast<const double*>(PyArray_DATA(mat)),
            static_cast<const int32_t*>(PyArray_DATA(gid)),
            static_cast<const uint8_t*>(PyArray_DATA(mk)),
            nf, nt_tot, n_groups, std::max(1, n_threads),
            static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(oh)))
        );
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "Unknown native error in kruskal_wallis_batch";
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(mat); Py_DECREF(gid); Py_DECREF(mk);
    if (!err.empty()) {
        Py_DECREF(oh);
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    return oh;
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
    {"extract_targeted_eics", py_extract_targeted_eics, METH_VARARGS, "Streaming C++ targeted MS1 EIC re-integration for cross-sample gap filling."},
    {"read_ms2_by_indices", py_read_ms2_by_indices, METH_VARARGS, "On-demand C++ MS2 spectrum lookup by spectrum_index skipping MS1 decode."},
    {"qc_rlsc_batch", py_qc_rlsc_batch, METH_VARARGS, "Parallel C++17 QC-RLSC LOWESS + LOO-CV batch kernel."},
    {"cohorts_overlap_batch", py_cohorts_overlap_batch, METH_VARARGS, "Parallel C++17 shift-tolerant cohort overlap matrix kernel."},
    {"ion_network_isotopes_isf", py_ion_network_isotopes_isf, METH_VARARGS, "Parallel C++17 co-eluting isotope (+1/+2/z=2) & MS2-ISF scanner."},
    {"ion_network_eval_nm_edges", py_ion_network_eval_nm_edges, METH_VARARGS, "Parallel C++17 neutral-mass edge scan + cross-sample validator."},
    {"ion_network_pair_stats_batch", py_ion_network_pair_stats_batch, METH_VARARGS, "Parallel C++17 cross-sample log2 correlation/MAD/IQR kernel."},
    {"align_find_candidates", py_align_find_candidates, METH_VARARGS, "C++17 m/z-weighted + charge-guarded alignment candidate search."},
    {"align_greedy_1to1", py_align_greedy_1to1, METH_VARARGS, "C++17 deterministic 1-to-1 greedy alignment assignment."},
    {"align_merge_pairs", py_align_merge_pairs, METH_VARARGS, "C++17 disjoint cluster merge pair generation."},
    {"observations_to_dense", py_observations_to_dense, METH_VARARGS, "C++17 sparse observations to dense (F, S) matrix filler."},
    {"clean_ms2", py_clean_ms2, METH_VARARGS, "C++17 MS/MS spectrum cleaning & greedy merging."},
    {"spectral_similarity", py_spectral_similarity, METH_VARARGS, "C++17 dual spectral entropy + GNPS cosine similarity."},
    {"load_msms_text_library", py_load_msms_text_library, METH_VARARGS, "Parallel mmap C++17 .msp/.mgf library loader & pre-cleaner."},
    {"search_identity_batch", py_search_identity_batch, METH_VARARGS, "Parallel C++17 exact-match MS/MS identity search engine."},
    {"mann_whitney_u_batch", py_mann_whitney_u_batch, METH_VARARGS, "Parallel C++17 Mann-Whitney U rank-sum & tie-variance kernel."},
    {"kruskal_wallis_batch", py_kruskal_wallis_batch, METH_VARARGS, "Parallel C++17 Kruskal-Wallis H rank-sum & tie-variance kernel."},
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
