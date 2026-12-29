"""Pre-alignment heterogeneous folder inspection and automatic cohort partitioning.

Real LC-MS folders routinely mix positive and negative injections, fast
polarity-switching runs (FPS), different instruments (Orbitrap vs Q-TOF),
different columns (C18 vs HILIC on the same instrument), different gradients
(short SCFA vs long metabolomics), and sparse solvent blanks or standards.

This module inspects extracted feature tables and sidecars purely from measured
acquisition and chromatographic evidence (NEVER filename regexes):
1. Polarity-switching files yield independent (file, polarity) slices so they
   contribute cleanly to both positive and negative cohorts.
2. Hard metadata gates enforce strict polarity separation and vendor/instrument
   compatibility when declared.
3. Rich slices are partitioned by m/z range, RT span, and shift-tolerant
   chromatographic (m/z, RT) overlap (separating C18 vs HILIC even on the exact
   same instrument and gradient length).
4. Sparse slices (e.g., solvent blanks/standards) are attached using asymmetric
   overlap coefficient (|A ∩ B| / min(|A|, |B|)) so blanks stay with their true
   column/batch cohort instead of being falsely ejected.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
import pyarrow.parquet as pq

from .native_pipeline import _get_native, native_available
from .output import iter_feature_rows
from .study_io import (
    SampleMetadataRow,
    UNQUANTIFIED_MS1_STATUSES,
    arrow_dict_encode_safe,
    extract_source_file_from_sidecar,
    match_sample_metadata,
    normalize_polarity_str,
    read_feature_sidecar,
    strip_ms_extensions,
    study_threads,
)


@dataclass
class SliceSummary:
    """Metadata and compact top-feature fingerprint for one (feature_table, polarity) slice."""

    feature_table: Path
    source_file: str | None
    polarity: str
    n_features: int
    vendor: str
    instrument_model: str
    acquisition_mode: str
    rt_min: float
    rt_max: float
    rt_p02: float
    rt_p98: float
    mz_min: float
    mz_max: float
    tuned_mz_da: float | None
    tuned_mz_ppm: float | None
    tuned_fwhm_p50: float | None
    sig_mz: np.ndarray  # sorted top-K RT-stratified feature m/z (query signature)
    sig_rt: np.ndarray  # matching RT (seconds)
    ref_mz: np.ndarray | None = None  # deeper top-R sorted m/z target index for asymmetric blank/sample matching
    ref_rt: np.ndarray | None = None  # matching RT (seconds)
    explicit_cohort: str | None = None
    sample_metadata: SampleMetadataRow | None = None

    @property
    def rt_span(self) -> float:
        return max(0.0, self.rt_max - self.rt_min)

    @property
    def robust_rt_span(self) -> float:
        span = max(0.0, self.rt_p98 - self.rt_p02)
        return span if span > 0.0 else self.rt_span


@dataclass
class CohortPlan:
    cohort_id: str
    polarity: str
    vendor: str
    instrument_model: str
    slices: list[SliceSummary]
    split_reasons: list[str] = field(default_factory=list)
    rt_span_median: float = 0.0
    mz_min_median: float = 0.0
    mz_max_median: float = 0.0
    is_sparse_unmatched: bool = False

    def to_summary_dict(self, relative_dir: str = ".") -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "relative_dir": relative_dir,
            "polarity": self.polarity,
            "vendor": self.vendor,
            "instrument_model": self.instrument_model,
            "n_samples": len(self.slices),
            "total_input_features": sum(s.n_features for s in self.slices),
            "rt_span_median_seconds": round(float(self.rt_span_median), 2),
            "mz_range_median": [
                round(float(self.mz_min_median), 2),
                round(float(self.mz_max_median), 2),
            ],
            "is_sparse_unmatched": self.is_sparse_unmatched,
            "split_reasons": list(self.split_reasons),
            "feature_tables": [str(s.feature_table) for s in self.slices],
        }


@dataclass
class CohortDiscoveryResult:
    cohorts: list[CohortPlan]
    excluded: list[dict[str, Any]]
    cohort_mode: str


def _is_feature_table_file(name: str) -> bool:
    low = name.lower()
    if low.startswith("."):
        return False
    if low.endswith(".features.parquet") or low.endswith(".features.tsv"):
        return True
    # Avoid ingesting study-level outputs or archive catalog tables when scanning a directory
    if low in {
        "samples.parquet",
        "aligned_features.parquet",
        "aligned_observations.parquet",
        "errors.tsv",
        "skipped.tsv",
        "files.parquet",
        "file_versions.parquet",
        "outputs.parquet",
        "recipes.parquet",
    }:
        return False
    return low.endswith(".parquet") or low.endswith(".tsv")


def discover_feature_tables(
    inputs: Iterable[Path | str],
    *,
    manifest: Path | str | None = None,
) -> list[Path]:
    """Recursively discover extracted per-file feature Parquet/TSV tables deterministically."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            found.append(rp)

    raw_paths = [Path(p) for p in inputs]
    if manifest is not None:
        mpath = Path(manifest).resolve()
        for line in mpath.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line)
            raw_paths.append(p if p.is_absolute() else mpath.parent / p)

    for path in raw_paths:
        if path.is_file():
            _add(path)
        elif path.is_dir():
            for root, dirs, files in os.walk(path):
                # Skip report/cohort subdirectories when scanning extracted trees
                dirs[:] = sorted(d for d in dirs if d not in {"reports", "cohorts", "__pycache__"})
                for fname in sorted(files):
                    if _is_feature_table_file(fname):
                        _add(Path(root) / fname)
        else:
            raise FileNotFoundError(f"Feature table input not found: {path}")

    found.sort(key=lambda p: str(p))
    return found


def _read_sidecar(table_path: Path) -> dict[str, Any]:
    return read_feature_sidecar(table_path)


def _normalize_instrument(models: Any) -> str:
    if not models:
        return ""
    if isinstance(models, str):
        return models.strip()
    if isinstance(models, (list, tuple)):
        cleaned = sorted({str(m).strip() for m in models if str(m).strip()})
        return "; ".join(cleaned)
    return ""


def _build_signature(
    mz: np.ndarray,
    rt: np.ndarray,
    height: np.ndarray,
    *,
    max_peaks: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Select RT-stratified strongest features, returned sorted ascending by m/z."""
    n = mz.size
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    valid = np.isfinite(mz) & np.isfinite(rt) & np.isfinite(height) & (height > 0.0)
    if not np.any(valid):
        valid = np.isfinite(mz) & np.isfinite(rt)
    mz_v, rt_v, h_v = mz[valid], rt[valid], np.where(np.isfinite(height[valid]), height[valid], 0.0)
    if mz_v.size <= max_peaks:
        ord_m = np.argsort(mz_v, kind="mergesort")
        return np.ascontiguousarray(mz_v[ord_m]), np.ascontiguousarray(rt_v[ord_m])

    n_bins = 16
    per_bin = max(1, max_peaks // n_bins)
    edges = np.quantile(rt_v, np.linspace(0.0, 1.0, n_bins + 1))
    picks = []
    for b in range(n_bins):
        if b < n_bins - 1:
            in_b = np.flatnonzero((rt_v >= edges[b]) & (rt_v < edges[b + 1]))
        else:
            in_b = np.flatnonzero((rt_v >= edges[b]) & (rt_v <= edges[b + 1]))
        if in_b.size == 0:
            continue
        top = in_b[np.argsort(-h_v[in_b], kind="mergesort")[:per_bin]]
        picks.append(top)
    idx = np.concatenate(picks) if picks else np.argsort(-h_v)[:max_peaks]
    smz = mz_v[idx]
    srt = rt_v[idx]
    ord_m = np.argsort(smz, kind="mergesort")
    return np.ascontiguousarray(smz[ord_m]), np.ascontiguousarray(srt[ord_m])


def _build_dual_signatures(
    mz: np.ndarray,
    rt: np.ndarray,
    height: np.ndarray,
    *,
    sig_peaks: int = 400,
    ref_peaks: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute RT-stratified compact (sig_peaks) and deep (ref_peaks) signatures in ONE pass."""
    n = mz.size
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty
    valid = np.isfinite(mz) & np.isfinite(rt) & np.isfinite(height) & (height > 0.0)
    if not np.any(valid):
        valid = np.isfinite(mz) & np.isfinite(rt)
    mz_v = mz[valid]
    rt_v = rt[valid]
    h_v = np.where(np.isfinite(height[valid]), height[valid], 0.0)
    nv = mz_v.size
    if nv <= sig_peaks:
        ord_m = np.argsort(mz_v, kind="mergesort")
        smz = np.ascontiguousarray(mz_v[ord_m])
        srt = np.ascontiguousarray(rt_v[ord_m])
        return smz, srt, smz, srt

    n_bins = 16
    per_sig = max(1, sig_peaks // n_bins)
    per_ref = max(1, ref_peaks // n_bins)
    edges = np.quantile(rt_v, np.linspace(0.0, 1.0, n_bins + 1))
    # Single vectorized bin assignment + lexsort by (bin, -height) instead of 32 mask scans!
    bin_id = np.searchsorted(edges[1:-1], rt_v, side="right").astype(np.int32)
    ord_bh = np.lexsort((-h_v, bin_id))
    b_sorted = bin_id[ord_bh]
    _, starts, counts = np.unique(b_sorted, return_index=True, return_counts=True)

    sig_chunks = []
    ref_chunks = []
    need_ref = nv > ref_peaks
    for st, cnt in zip(starts.tolist(), counts.tolist()):
        sig_chunks.append(ord_bh[st : st + min(cnt, per_sig)])
        if need_ref:
            ref_chunks.append(ord_bh[st : st + min(cnt, per_ref)])

    s_idx = np.concatenate(sig_chunks) if sig_chunks else np.argsort(-h_v)[:sig_peaks]
    smz_s = mz_v[s_idx]
    srt_s = rt_v[s_idx]
    ord_s = np.argsort(smz_s, kind="mergesort")
    sig_mz = np.ascontiguousarray(smz_s[ord_s])
    sig_rt = np.ascontiguousarray(srt_s[ord_s])

    if not need_ref:
        ord_all = np.argsort(mz_v, kind="mergesort")
        ref_mz = np.ascontiguousarray(mz_v[ord_all])
        ref_rt = np.ascontiguousarray(rt_v[ord_all])
    else:
        r_idx = np.concatenate(ref_chunks) if ref_chunks else np.argsort(-h_v)[:ref_peaks]
        rmz_s = mz_v[r_idx]
        rrt_s = rt_v[r_idx]
        ord_r = np.argsort(rmz_s, kind="mergesort")
        ref_mz = np.ascontiguousarray(rmz_s[ord_r])
        ref_rt = np.ascontiguousarray(rrt_s[ord_r])
    return sig_mz, sig_rt, ref_mz, ref_rt


def inspect_feature_table_slices(
    table_path: Path,
    *,
    sample_lookup: dict[str, SampleMetadataRow] | None = None,
    raw_root: Path | str | None = None,
    signature_peaks: int = 400,
    reference_peaks: int = 2000,
    build_signatures: bool = True,
) -> tuple[list[SliceSummary], dict[str, Any] | None]:
    """Read lightweight summary + polarity slices from one extracted feature table."""
    sidecar = _read_sidecar(table_path)
    source_file = extract_source_file_from_sidecar(sidecar, raw_root=raw_root)
    acq = sidecar.get("acquisition") if isinstance(sidecar.get("acquisition"), dict) else {}
    vendor = str(acq.get("vendor") or "unknown").strip() or "unknown"
    instrument = _normalize_instrument(acq.get("instrument_models"))
    acq_mode = str(acq.get("mode") or "unknown").strip() or "unknown"

    try:
        if table_path.suffix.lower() == ".parquet":
            pf = pq.ParquetFile(table_path)
            cols_avail = set(pf.schema_arrow.names)
            needed = [
                c
                for c in (
                    "polarity",
                    "mz",
                    "rt_apex_seconds",
                    "peak_height",
                    "peak_area",
                    "ms1_quant_status",
                )
                if c in cols_avail
            ]
            if not {"mz", "rt_apex_seconds"} <= set(needed):
                return [], {
                    "feature_table": str(table_path),
                    "reason": "missing_required_columns",
                }
            tbl = pf.read(columns=needed)
            n_rows = tbl.num_rows
            if n_rows == 0:
                return [], {"feature_table": str(table_path), "reason": "empty_feature_table"}
            mz_all = tbl["mz"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            rt_all = tbl["rt_apex_seconds"].to_numpy(zero_copy_only=False).astype(
                np.float64, copy=False
            )
            if "peak_height" in needed:
                h_all = np.nan_to_num(
                    tbl["peak_height"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False),
                    nan=0.0,
                )
            elif "peak_area" in needed:
                h_all = np.nan_to_num(
                    tbl["peak_area"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False),
                    nan=0.0,
                )
            else:
                h_all = np.ones(n_rows, dtype=np.float64)
            if "ms1_quant_status" in needed:
                qvals, qidx = arrow_dict_encode_safe(tbl["ms1_quant_status"])
                # Extra trailing False handles null index -1 safely
                qbad = np.array(
                    [str(v or "") in UNQUANTIFIED_MS1_STATUSES for v in qvals] + [False],
                    dtype=np.bool_,
                )
                unquant_mask = qbad[qidx]
                if np.any(unquant_mask):
                    h_all = np.where(unquant_mask, 0.0, h_all)
            pol_indices: dict[str, np.ndarray] = {}
            if "polarity" in needed:
                pvals, pidx = arrow_dict_encode_safe(tbl["polarity"])
                norm_map: dict[str, list[int]] = defaultdict(list)
                for code, pv in enumerate(pvals):
                    p = normalize_polarity_str(pv)
                    norm_map[p].append(code)
                if np.any(pidx == -1):
                    norm_map["unknown"].append(-1)
                for p, codes in norm_map.items():
                    if len(codes) == 1:
                        pol_indices[p] = np.flatnonzero(pidx == codes[0])
                    else:
                        pol_indices[p] = np.flatnonzero(np.isin(pidx, codes))
            else:
                pol_indices["unknown"] = np.arange(n_rows, dtype=np.int64)
        else:
            rows = list(iter_feature_rows(table_path))
            if not rows:
                return [], {"feature_table": str(table_path), "reason": "empty_feature_table"}
            pol_list = [normalize_polarity_str(r.get("polarity")) for r in rows]

            def _opt_float(val: Any) -> float:
                if val is None or val == "":
                    return float("nan")
                try:
                    return float(val)
                except (TypeError, ValueError):
                    return float("nan")

            mz_all = np.array([_opt_float(r.get("mz")) for r in rows], dtype=np.float64)
            rt_all = np.array([_opt_float(r.get("rt_apex_seconds")) for r in rows], dtype=np.float64)
            h_all = np.array(
                [
                    0.0
                    if str(r.get("ms1_quant_status") or "") in UNQUANTIFIED_MS1_STATUSES
                    else (
                        _opt_float(r.get("peak_height"))
                        if r.get("peak_height") not in {None, ""}
                        else (
                            _opt_float(r.get("peak_area"))
                            if r.get("peak_area") not in {None, ""}
                            else 0.0
                        )
                    )
                    for r in rows
                ],
                dtype=np.float64,
            )
            h_all = np.where(np.isfinite(h_all), h_all, 0.0)
            pol_buckets: dict[str, list[int]] = defaultdict(list)
            for idx, pol in enumerate(pol_list):
                p = str(pol or "unknown").strip().lower()
                if p not in {"positive", "negative", "unknown"}:
                    p = "unknown"
                pol_buckets[p].append(idx)
            pol_indices = {p: np.asarray(v, dtype=np.int64) for p, v in pol_buckets.items()}
    except Exception as error:
        return [], {
            "feature_table": str(table_path),
            "reason": f"read_error: {type(error).__name__}: {error}",
        }

    # Resolve explicit sample_table metadata (never guesses from filename!)
    stem_id = strip_ms_extensions(Path(source_file).name if source_file else table_path.name)
    meta_row = match_sample_metadata(stem_id, source_file, str(table_path), sample_lookup)

    tuning = (
        sidecar.get("parameter_tuning")
        if isinstance(sidecar.get("parameter_tuning"), dict)
        else {}
    )
    pol_tuning = tuning.get("polarities") if isinstance(tuning.get("polarities"), dict) else {}

    slices: list[SliceSummary] = []
    for pol in sorted(pol_indices):
        idxs = pol_indices[pol]
        if idxs.size == 0:
            continue
        mz_p = mz_all[idxs]
        rt_p = rt_all[idxs]
        h_p = h_all[idxs]
        valid = np.isfinite(mz_p) & np.isfinite(rt_p)
        if not np.any(valid):
            continue
        mz_p, rt_p, h_p = mz_p[valid], rt_p[valid], h_p[valid]

        pt = pol_tuning.get(pol) if isinstance(pol_tuning.get(pol), dict) else {}
        applied = pt.get("applied_parameters") if isinstance(pt.get("applied_parameters"), dict) else {}
        est = pt.get("estimated_parameters") if isinstance(pt.get("estimated_parameters"), dict) else {}
        # Read actual calibrated regional Da/ppm tolerances first!
        # tuning.py sets top-level mz_tolerance_da=0.0005 as a sparse-region floor whenever
        # mass regions are enabled; the real per-region tolerances live in pt["regions"].
        regions = pt.get("regions") if isinstance(pt.get("regions"), list) else []
        reg_das: list[float] = []
        reg_ppms: list[float] = []
        for reg in regions:
            if not isinstance(reg, dict):
                continue
            ep = reg.get("effective_parameters") or reg.get("estimated_parameters")
            if not isinstance(ep, dict):
                continue
            rda = ep.get("mz_tolerance_da")
            rppm = ep.get("mz_tolerance_ppm")
            if reg.get("ms1_status") == "tuned" and rda is not None and float(rda) > 0.00051:
                reg_das.append(float(rda))
            if rppm is not None and float(rppm) > 0.0:
                reg_ppms.append(float(rppm))
        if reg_das:
            tuned_da = float(np.median(reg_das))
        else:
            raw_da = applied.get("mz_tolerance_da", est.get("mz_tolerance_da"))
            tuned_da = float(raw_da) if raw_da is not None and float(raw_da) > 0.00051 else None
        raw_ppm = applied.get("mz_tolerance_ppm", est.get("mz_tolerance_ppm"))
        if raw_ppm is not None and float(raw_ppm) > 0.0:
            tuned_ppm = float(raw_ppm)
        elif reg_ppms:
            tuned_ppm = float(np.median(reg_ppms))
        else:
            tuned_ppm = None
        fwhm_q = pt.get("fwhm_seconds_p10_p50_p90")
        tuned_fwhm = (
            float(fwhm_q[1])
            if isinstance(fwhm_q, list) and len(fwhm_q) >= 2 and fwhm_q[1] is not None
            else None
        )

        if build_signatures:
            sig_mz, sig_rt, ref_mz, ref_rt = _build_dual_signatures(
                mz_p, rt_p, h_p, sig_peaks=signature_peaks, ref_peaks=reference_peaks
            )
            rt_p02, rt_p98 = (float(x) for x in np.quantile(rt_p, (0.02, 0.98)))
        else:
            empty_f = np.empty(0, dtype=np.float64)
            sig_mz = sig_rt = ref_mz = ref_rt = empty_f
            rt_p02 = float(np.min(rt_p))
            rt_p98 = float(np.max(rt_p))
        slices.append(
            SliceSummary(
                feature_table=table_path,
                source_file=source_file,
                polarity=pol,
                n_features=int(mz_p.size),
                vendor=vendor,
                instrument_model=instrument,
                acquisition_mode=acq_mode,
                rt_min=float(np.min(rt_p)),
                rt_max=float(np.max(rt_p)),
                rt_p02=rt_p02,
                rt_p98=rt_p98,
                mz_min=float(np.min(mz_p)),
                mz_max=float(np.max(mz_p)),
                tuned_mz_da=float(tuned_da) if tuned_da is not None else None,
                tuned_mz_ppm=float(tuned_ppm) if tuned_ppm is not None else None,
                tuned_fwhm_p50=tuned_fwhm,
                sig_mz=sig_mz,
                sig_rt=sig_rt,
                ref_mz=ref_mz,
                ref_rt=ref_rt,
                explicit_cohort=meta_row.cohort if meta_row is not None else None,
                sample_metadata=meta_row,
            )
        )
    if not slices:
        return [], {"feature_table": str(table_path), "reason": "no_finite_features"}
    return slices, None


def _mz_range_overlap(a: SliceSummary, b: SliceSummary) -> float:
    lo = max(a.mz_min, b.mz_min)
    hi = min(a.mz_max, b.mz_max)
    inter = max(0.0, hi - lo)
    span_a = max(1.0, a.mz_max - a.mz_min)
    span_b = max(1.0, b.mz_max - b.mz_min)
    narrower = min(span_a, span_b)
    if narrower <= 5.0:
        # Tiny synthetic single-peak/narrow-m/z test: overlap if within 1 Da
        return 1.0 if abs(a.mz_min - b.mz_min) <= 1.0 or inter > 0.0 else 0.0
    return inter / narrower


def _rt_span_compatible(a: SliceSummary, b: SliceSummary, *, max_ratio: float = 1.55) -> bool:
    sa = max(a.robust_rt_span, a.rt_span)
    sb = max(b.robust_rt_span, b.rt_span)
    if max(sa, sb) < 30.0:
        # Tiny synthetic chromatograms
        return True
    lo, hi = min(sa, sb), max(sa, sb)
    if lo <= 1.0:
        # Allow a very sparse slice whose few peaks fall inside the richer slice's RT window
        # (defer final decision to shifted (m/z, RT) overlap).
        smaller, larger = (a, b) if sa <= sb else (b, a)
        if smaller.n_features < 30 and (
            smaller.rt_min >= larger.rt_min - 30.0 and smaller.rt_max <= larger.rt_max + 30.0
        ):
            return True
        return False
    if hi / lo > max_ratio:
        # Also tolerate a sparse subset slice (e.g., ultra-clean blank missing late-eluting peaks)
        smaller, larger = (a, b) if a.n_features <= b.n_features else (b, a)
        if smaller.n_features < 30 and (
            smaller.rt_min >= larger.rt_min - 30.0 and smaller.rt_max <= larger.rt_max + 30.0
        ):
            return True
        return False
    # Also ensure RT ranges themselves overlap substantially (e.g. [0,600] vs [600,1200] are disjoint)
    inter = max(0.0, min(a.rt_max, b.rt_max) - max(a.rt_min, b.rt_min))
    return inter / lo >= 0.50


def shifted_overlap_coefficient(
    mz_a: np.ndarray,
    rt_a: np.ndarray,
    mz_b: np.ndarray,
    rt_b: np.ndarray,
    *,
    rt_span: float,
    mz_tol_da: float = 0.01,
    mz_tol_ppm: float = 15.0,
) -> tuple[float, int, float]:
    """Compute shift-tolerant Szymkiewicz-Simpson overlap coefficient ``|A ∩ B| / min(|A|, |B|)``.

    Finds the modal RT shift ``Δ0`` within ``±max(60s, 0.15 * rt_span)`` and counts
    1-to-1 shifted (m/z, RT) matches within ``±min(40s, max(15s, 0.04 * rt_span))``
    of ``Δ0``. Tolerates real inter-batch LC drift while separating different
    columns (e.g., C18 vs HILIC) whose RT differences are scattered.
    """
    na = mz_a.size
    nb = mz_b.size
    if na == 0 or nb == 0:
        return 0.0, 0, 0.0

    if native_available():
        ext = _get_native()
        if ext is not None and callable(getattr(ext, "cohorts_overlap_batch", None)):
            cat_mz = np.concatenate(
                [np.ascontiguousarray(mz_a, dtype=np.float64), np.ascontiguousarray(mz_b, dtype=np.float64)]
            )
            cat_rt = np.concatenate(
                [np.ascontiguousarray(rt_a, dtype=np.float64), np.ascontiguousarray(rt_b, dtype=np.float64)]
            )
            offs = np.array([0, na, na + nb], dtype=np.int64)
            ovs, ms, shs = ext.cohorts_overlap_batch(
                cat_mz,
                cat_rt,
                offs,
                np.array([0], dtype=np.int32),
                np.array([1], dtype=np.int32),
                np.array([float(rt_span)], dtype=np.float64),
                float(mz_tol_da),
                float(mz_tol_ppm),
                1,
            )
            return float(ovs[0]), int(ms[0]), float(shs[0])

    # Iterate over the smaller signature and binary-search the larger (both sorted by m/z)
    if na > nb:
        mz_a, rt_a, mz_b, rt_b = mz_b, rt_b, mz_a, rt_a
        na, nb = nb, na

    max_shift = min(120.0, max(60.0, 0.15 * max(rt_span, 60.0)))
    win = min(40.0, max(15.0, 0.04 * max(rt_span, 60.0)))

    # Collect all (i, j, drt) m/z matches within coarse max_shift
    cand_pairs: list[tuple[int, int, float]] = []
    diffs = []
    for i in range(na):
        m = float(mz_a[i])
        tol = max(mz_tol_da, m * mz_tol_ppm * 1e-6)
        lo = int(np.searchsorted(mz_b, m - tol, side="left"))
        hi = int(np.searchsorted(mz_b, m + tol, side="right"))
        for j in range(lo, hi):
            drt = float(rt_b[j] - rt_a[i])
            if abs(drt) <= max_shift:
                cand_pairs.append((i, j, drt))
                diffs.append(drt)
    if not cand_pairs:
        return 0.0, 0, 0.0

    # Find modal shift Δ0 via sliding window of width 2 * win (bounded around 0 if tiny)
    sdiffs = np.sort(np.asarray(diffs, dtype=np.float64))
    best_cnt = 0
    best_lo = 0
    best_hi = 0
    right = 0
    nd = sdiffs.size
    width = 2.0 * win
    for left in range(nd):
        lim = sdiffs[left] + width
        while right < nd and sdiffs[right] <= lim:
            right += 1
        c = right - left
        if c > best_cnt:
            best_cnt = c
            best_lo = left
            best_hi = right
    shift0 = float(np.median(sdiffs[best_lo:best_hi]))

    # Greedy 1-to-1 match within |drt - shift0| <= win
    in_band = [
        (abs(drt - shift0), i, j)
        for i, j, drt in cand_pairs
        if abs(drt - shift0) <= win
    ]
    in_band.sort()
    used_i: set[int] = set()
    used_j: set[int] = set()
    matches = 0
    for _, i, j in in_band:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            matches += 1
    ov = matches / float(min(na, nb))
    return ov, matches, shift0


def _slice_pair_meta_compatible(a: SliceSummary, b: SliceSummary) -> bool:
    """Cheap metadata, RT-span, and resolution-tier compatibility gate (before overlap)."""
    va = a.vendor.strip().lower()
    vb = b.vendor.strip().lower()
    if va and vb and va != "unknown" and vb != "unknown" and va != vb:
        return False
    ia = a.instrument_model.strip().lower()
    ib = b.instrument_model.strip().lower()
    if ia and ib and ia != ib:
        return False
    if not _rt_span_compatible(a, b):
        return False
    if (
        a.tuned_mz_ppm is not None
        and b.tuned_mz_ppm is not None
        and min(a.tuned_mz_ppm, b.tuned_mz_ppm) > 0.0
    ):
        ratio = max(a.tuned_mz_ppm, b.tuned_mz_ppm) / min(a.tuned_mz_ppm, b.tuned_mz_ppm)
        max_ppm_ratio = 4.0 if (not ia or not ib) else 5.0
        if ratio > max_ppm_ratio:
            return False
    return True


def _slice_pair_compatibility(a: SliceSummary, b: SliceSummary, *, min_overlap: float) -> tuple[bool, float]:
    """Return ``(is_compatible, overlap_score)`` between two slices.

    Checks declared vendor/instrument compatibility (tolerating missing fields
    when mzML and mzXML are mixed), resolution tier, RT gradient span, and
    shift-tolerant chromatographic (m/z, RT) overlap. Intentionally does NOT
    gate on m/z scan range so AcquireX/GPF sub-ranges stay with their method.
    """
    if not _slice_pair_meta_compatible(a, b):
        return False, 0.0

    span = max(a.rt_span, b.rt_span, 60.0)
    # Asymmetric query: match the sparser slice's compact top-400 signature against
    # the richer slice's deeper top-2000 reference index so blanks (whose solvent peaks
    # rank #401..#2000 in biological samples) stay strongly linked to their true column.
    smaller, larger = (a, b) if a.n_features <= b.n_features else (b, a)
    q_mz, q_rt = smaller.sig_mz, smaller.sig_rt
    t_mz = larger.ref_mz if larger.ref_mz is not None else larger.sig_mz
    t_rt = larger.ref_rt if larger.ref_rt is not None else larger.sig_rt
    ov, matches, _ = shifted_overlap_coefficient(q_mz, q_rt, t_mz, t_rt, rt_span=span)
    if min(q_mz.size, t_mz.size) < 20:
        return (matches >= 1 and ov >= max(min_overlap, 0.20)), ov
    return (ov >= min_overlap and matches >= 5), ov


def _slices_compatible(a: SliceSummary, b: SliceSummary, *, min_overlap: float) -> bool:
    ok, _ = _slice_pair_compatibility(a, b, min_overlap=min_overlap)
    return ok


def _cluster_rich_slices(
    slices: list[SliceSummary],
    *,
    min_overlap: float = 0.12,
) -> list[list[SliceSummary]]:
    """Cluster rich slices into bridge-resistant chromatographically compatible cohorts."""
    n = len(slices)
    if n <= 1:
        return [slices] if slices else []

    if n <= 120:
        compat = np.zeros((n, n), dtype=np.bool_)
        ov_mat = np.zeros((n, n), dtype=np.float64)
        np.fill_diagonal(compat, True)
        np.fill_diagonal(ov_mat, 1.0)
        ext = _get_native() if native_available() else None
        if ext is not None and callable(getattr(ext, "cohorts_overlap_batch", None)):
            # Pack 2*n CSR signatures: [0..n-1] = sig (top-400), [n..2n-1] = ref (top-2000)
            sig_mzs: list[np.ndarray] = []
            sig_rts: list[np.ndarray] = []
            offsets = np.empty(2 * n + 1, dtype=np.int64)
            offsets[0] = 0
            sig_lens = np.empty(2 * n, dtype=np.int64)
            cur = 0
            for idx_s in range(n):
                smz = np.ascontiguousarray(slices[idx_s].sig_mz, dtype=np.float64)
                srt = np.ascontiguousarray(slices[idx_s].sig_rt, dtype=np.float64)
                sig_mzs.append(smz)
                sig_rts.append(srt)
                sig_lens[idx_s] = smz.size
                cur += smz.size
                offsets[idx_s + 1] = cur
            for idx_s in range(n):
                rmz_s = slices[idx_s].ref_mz if slices[idx_s].ref_mz is not None else slices[idx_s].sig_mz
                rrt_s = slices[idx_s].ref_rt if slices[idx_s].ref_rt is not None else slices[idx_s].sig_rt
                rmz = np.ascontiguousarray(rmz_s, dtype=np.float64)
                rrt = np.ascontiguousarray(rrt_s, dtype=np.float64)
                sig_mzs.append(rmz)
                sig_rts.append(rrt)
                sig_lens[n + idx_s] = rmz.size
                cur += rmz.size
                offsets[n + idx_s + 1] = cur

            pair_ij: list[tuple[int, int]] = []
            pair_a_list: list[int] = []
            pair_b_list: list[int] = []
            pair_sp_list: list[float] = []
            for i in range(n):
                for j in range(i + 1, n):
                    if not _slice_pair_meta_compatible(slices[i], slices[j]):
                        continue
                    pair_ij.append((i, j))
                    if slices[i].n_features <= slices[j].n_features:
                        pair_a_list.append(i)
                        pair_b_list.append(n + j)
                    else:
                        pair_a_list.append(j)
                        pair_b_list.append(n + i)
                    pair_sp_list.append(max(slices[i].rt_span, slices[j].rt_span, 60.0))

            if pair_ij:
                all_mz = np.concatenate(sig_mzs) if cur > 0 else np.empty(0, dtype=np.float64)
                all_rt = np.concatenate(sig_rts) if cur > 0 else np.empty(0, dtype=np.float64)
                pa_arr = np.asarray(pair_a_list, dtype=np.int32)
                pb_arr = np.asarray(pair_b_list, dtype=np.int32)
                sp_arr = np.asarray(pair_sp_list, dtype=np.float64)
                ovs, ms, _ = ext.cohorts_overlap_batch(
                    all_mz,
                    all_rt,
                    offsets,
                    pa_arr,
                    pb_arr,
                    sp_arr,
                    0.01,
                    15.0,
                    study_threads(),
                )
                for p_idx, (i, j) in enumerate(pair_ij):
                    ov = float(ovs[p_idx])
                    matches = int(ms[p_idx])
                    min_sz = min(int(sig_lens[pa_arr[p_idx]]), int(sig_lens[pb_arr[p_idx]]))
                    if min_sz < 20:
                        ok = matches >= 1 and ov >= max(min_overlap, 0.20)
                    else:
                        ok = ov >= min_overlap and matches >= 5
                    compat[i, j] = compat[j, i] = ok
                    ov_mat[i, j] = ov_mat[j, i] = ov
        else:
            for i in range(n):
                for j in range(i + 1, n):
                    ok, ov = _slice_pair_compatibility(
                        slices[i], slices[j], min_overlap=min_overlap
                    )
                    compat[i, j] = compat[j, i] = ok
                    ov_mat[i, j] = ov_mat[j, i] = ov

        # Majority-compatible cohesive clustering (resistant to single contaminated bridge files):
        # Seed cores in descending compatible-degree order; join an existing cluster only if
        # compatible with >= 50% of its members, picking the highest mean-overlap cluster.
        deg = np.sum(compat, axis=1) - 1
        order = sorted(
            range(n),
            key=lambda i: (-int(deg[i]), -slices[i].n_features, str(slices[i].feature_table)),
        )
        clusters: list[list[int]] = []
        for idx in order:
            best_ci = -1
            best_score = -1.0
            for ci, members in enumerate(clusters):
                n_comp = sum(1 for m in members if compat[idx, m])
                if n_comp * 2 >= len(members) and n_comp >= 1:
                    mean_ov = float(np.mean([ov_mat[idx, m] for m in members]))
                    if mean_ov > best_score:
                        best_score = mean_ov
                        best_ci = ci
            if best_ci >= 0:
                clusters[best_ci].append(idx)
            else:
                clusters.append([idx])

        # Merge clusters ONLY when >= 50% of cross-cluster pairs are mutually compatible
        merged = True
        while merged and len(clusters) > 1:
            merged = False
            best_pair = None
            best_cross = 0.0
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    ci_m, cj_m = clusters[i], clusters[j]
                    n_pairs = len(ci_m) * len(cj_m)
                    n_ok = sum(1 for u in ci_m for v in cj_m if compat[u, v])
                    if n_ok * 2 >= n_pairs and n_ok >= 1:
                        cross_ov = float(np.mean([ov_mat[u, v] for u in ci_m for v in cj_m]))
                        if cross_ov > best_cross:
                            best_cross = cross_ov
                            best_pair = (i, j)
            if best_pair is not None:
                i, j = best_pair
                clusters[i].extend(clusters[j])
                clusters.pop(j)
                merged = True

        # Re-assign singleton bridge/borderline slices if they match >= 50% of a multi-file cluster
        # (assigning to the single highest-overlap cluster without merging distinct clusters)
        multi_idx = [ci for ci, cl in enumerate(clusters) if len(cl) >= 2]
        if multi_idx:
            single_cis = [ci for ci, cl in enumerate(clusters) if len(cl) == 1]
            absorbed: set[int] = set()
            for sci in single_cis:
                u = clusters[sci][0]
                best_target = -1
                best_ov = 0.0
                for mci in multi_idx:
                    members = clusters[mci]
                    n_ok = sum(1 for m in members if compat[u, m])
                    if n_ok * 2 >= len(members) and n_ok >= 1:
                        mean_ov = float(np.mean([ov_mat[u, m] for m in members]))
                        if mean_ov > best_ov:
                            best_ov = mean_ov
                            best_target = mci
                if best_target >= 0:
                    clusters[best_target].append(u)
                    absorbed.add(sci)
            if absorbed:
                clusters = [cl for ci, cl in enumerate(clusters) if ci not in absorbed]

        return [[slices[i] for i in cl] for cl in clusters]

    # Scalable O(N * C) majority-representative clustering for large cohorts (>120 files)
    order = sorted(range(n), key=lambda i: (-slices[i].n_features, str(slices[i].feature_table)))
    clusters = []
    reps: list[list[int]] = []  # up to 6 representatives per cluster
    for idx in order:
        s = slices[idx]
        best_c = -1
        best_ov = -1.0
        for ci, r_list in enumerate(reps):
            n_ok = 0
            ov_sum = 0.0
            for r in r_list:
                ok, ov = _slice_pair_compatibility(s, slices[r], min_overlap=min_overlap)
                if ok:
                    n_ok += 1
                ov_sum += ov
            if n_ok * 2 >= len(r_list) and n_ok >= 1:
                mean_ov = ov_sum / float(len(r_list))
                if mean_ov > best_ov:
                    best_ov = mean_ov
                    best_c = ci
        if best_c < 0:
            clusters.append([idx])
            reps.append([idx])
        else:
            clusters[best_c].append(idx)
            if len(reps[best_c]) < 6:
                reps[best_c].append(idx)

    # Merge clusters only if >= 50% of quantile-stratified cross-representative pairs are compatible.
    # Quantile stratification across n_features avoids biasing reps exclusively toward extreme-density files.
    def _stratified_reps(cl: list[int], k_max: int = 8) -> list[int]:
        if len(cl) <= k_max:
            return list(cl)
        s_cl = sorted(cl, key=lambda i: (slices[i].n_features, str(slices[i].feature_table)))
        picks = np.linspace(0, len(s_cl) - 1, k_max, dtype=np.int64)
        return [s_cl[int(p)] for p in picks]

    merged = True
    while merged and len(clusters) > 1:
        merged = False
        s_reps = [_stratified_reps(cl) for cl in clusters]
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                ri_l, rj_l = s_reps[i], s_reps[j]
                n_pairs = len(ri_l) * len(rj_l)
                n_ok = sum(
                    1
                    for ri in ri_l
                    for rj in rj_l
                    if _slices_compatible(slices[ri], slices[rj], min_overlap=min_overlap)
                )
                if n_ok * 2 >= n_pairs and n_ok >= 1:
                    clusters[i].extend(clusters[j])
                    clusters.pop(j)
                    merged = True
                    break
            if merged:
                break
    return [[slices[i] for i in cl] for cl in clusters]


def _cohort_consensus_signature(
    slices: list[SliceSummary], *, max_peaks: int = 1500
) -> tuple[np.ndarray, np.ndarray, float]:
    """Aggregate a cohort's top consensus features for matching sparse blanks/standards."""
    if not slices:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0.0
    # Sample up to 15 richest slices using their deeper ref index so solvent background is preserved
    top_slices = sorted(slices, key=lambda s: -s.n_features)[:15]
    all_mz = np.concatenate(
        [
            (s.ref_mz if s.ref_mz is not None else s.sig_mz)
            for s in top_slices
            if s.sig_mz.size > 0
        ]
    )
    all_rt = np.concatenate(
        [
            (s.ref_rt if s.ref_rt is not None else s.sig_rt)
            for s in top_slices
            if s.sig_mz.size > 0
        ]
    )
    if all_mz.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0.0
    # Deduplicate/cluster within (0.01 Da, 15s) keeping most prevalent consensus peaks
    ord_m = np.argsort(all_mz, kind="mergesort")
    smz = all_mz[ord_m]
    srt = all_rt[ord_m]
    used = np.zeros(smz.size, dtype=np.bool_)
    c_mz = []
    c_rt = []
    c_cnt = []
    for i in range(smz.size):
        if used[i]:
            continue
        used[i] = True
        sum_m = float(smz[i])
        sum_r = float(srt[i])
        cnt = 1
        j = i + 1
        while j < smz.size and smz[j] - smz[i] <= 0.01:
            if not used[j] and abs(srt[j] - srt[i]) <= 15.0:
                used[j] = True
                sum_m += float(smz[j])
                sum_r += float(srt[j])
                cnt += 1
            j += 1
        c_mz.append(sum_m / cnt)
        c_rt.append(sum_r / cnt)
        c_cnt.append(cnt)
    cmz = np.asarray(c_mz, dtype=np.float64)
    crt = np.asarray(c_rt, dtype=np.float64)
    ccnt = np.asarray(c_cnt, dtype=np.int64)
    if cmz.size > max_peaks:
        top = np.argsort(-ccnt, kind="mergesort")[:max_peaks]
        cmz, crt = cmz[top], crt[top]
    ord_out = np.argsort(cmz, kind="mergesort")
    rt_max_med = float(np.median([s.rt_max for s in slices]))
    return np.ascontiguousarray(cmz[ord_out]), np.ascontiguousarray(crt[ord_out]), rt_max_med


def _slug(text: str, max_len: int = 24) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return s[:max_len].strip("_")


def partition_cohorts(
    feature_tables: Iterable[Path | str],
    *,
    cohort_mode: str = "polarity",
    sample_lookup: dict[str, SampleMetadataRow] | None = None,
    raw_root: Path | str | None = None,
    min_overlap: float = 0.15,
) -> CohortDiscoveryResult:
    """Inspect extracted feature tables and partition them into alignment-compatible cohorts.

    ``cohort_mode``:
    - ``"polarity"`` (default): partition strictly by explicit ``sample_table.cohort``
      and polarity (automatically splitting fast polarity-switching / mixed pos+neg
      files into independent positive and negative slices).
    - ``"auto"``: polarity + declared vendor/instrument + resolution tier + RT span +
      shifted chromatographic (m/z, RT) overlap + sparse blank attachment (without m/z
      range gating).
    - ``"none"``: keep all files together per polarity (never mixes pos/neg!).
    """
    if cohort_mode not in {"auto", "polarity", "none"}:
        raise ValueError("cohort_mode must be 'auto', 'polarity', or 'none'")

    table_paths = [Path(tp) for tp in feature_tables]
    all_slices: list[SliceSummary] = []
    excluded: list[dict[str, Any]] = []
    need_sigs = cohort_mode == "auto"
    n_threads = min(study_threads(), len(table_paths)) if len(table_paths) >= 4 else 1
    if n_threads > 1:
        def _inspect_one(tp: Path) -> tuple[list[SliceSummary], dict[str, Any] | None]:
            return inspect_feature_table_slices(
                tp, sample_lookup=sample_lookup, raw_root=raw_root, build_signatures=need_sigs
            )

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            for slices, err in pool.map(_inspect_one, table_paths):
                if err is not None:
                    excluded.append(err)
                all_slices.extend(slices)
    else:
        for table_path in table_paths:
            slices, err = inspect_feature_table_slices(
                table_path, sample_lookup=sample_lookup, raw_root=raw_root, build_signatures=need_sigs
            )
            if err is not None:
                excluded.append(err)
            all_slices.extend(slices)

    if not all_slices:
        return CohortDiscoveryResult(cohorts=[], excluded=excluded, cohort_mode=cohort_mode)

    # Hard partition 1: explicit sample_table cohort + strict polarity
    # In auto mode, vendor/instrument compatibility is checked softly per pair so
    # mzXML files missing instrument metadata are not falsely split from mzML files
    # acquired on the same instrument.
    hard_buckets: dict[tuple[str, str], list[SliceSummary]] = defaultdict(list)
    for s in all_slices:
        exp = s.explicit_cohort or ""
        hard_buckets[(exp, s.polarity)].append(s)

    raw_cohorts: list[tuple[list[SliceSummary], list[str], bool]] = []
    for (exp, pol), bucket in sorted(hard_buckets.items()):
        reasons = [f"polarity={pol}"]
        if exp:
            reasons.append(f"explicit_cohort={exp}")

        if cohort_mode != "auto" or len(bucket) <= 1:
            raw_cohorts.append((bucket, reasons, False))
            continue

        # Distinguish rich biological slices from sparse blanks/standards within this bucket
        med_n = float(np.median([s.n_features for s in bucket]))
        sparse_thresh = max(50, int(0.15 * med_n)) if med_n >= 100 else 0
        rich = [s for s in bucket if s.n_features >= sparse_thresh]
        sparse = [s for s in bucket if s.n_features < sparse_thresh]
        if not rich:
            rich, sparse = bucket, []

        rich_groups = _cluster_rich_slices(rich, min_overlap=min_overlap)
        rich_groups.sort(key=lambda g: (-len(g), -sum(s.n_features for s in g)))

        # Build consensus signatures to attach sparse slices (blanks/standards) cleanly
        sigs = [_cohort_consensus_signature(g) for g in rich_groups]
        unmatched_sparse: list[SliceSummary] = []

        for sp in sparse:
            sp_v = sp.vendor.strip().lower()
            sp_i = sp.instrument_model.strip().lower()
            best_gi = -1
            best_ov = 0.0
            for gi, (cmz, crt, c_rt_max) in enumerate(sigs):
                # Enforce declared vendor/instrument compatibility before attaching sparse slice
                grp_vs = {x.vendor.strip().lower() for x in rich_groups[gi] if x.vendor and x.vendor.lower() != "unknown"}
                grp_is = {x.instrument_model.strip().lower() for x in rich_groups[gi] if x.instrument_model}
                if sp_v and sp_v != "unknown" and grp_vs and sp_v not in grp_vs:
                    continue
                if sp_i and grp_is and sp_i not in grp_is:
                    continue
                if sp.rt_max > 1.25 * c_rt_max + 30.0:
                    continue
                span = max(c_rt_max, sp.rt_span, 60.0)
                ov, matches, _ = shifted_overlap_coefficient(
                    sp.sig_mz, sp.sig_rt, cmz, crt, rt_span=span
                )
                if matches >= 2 and ov > best_ov:
                    best_ov = ov
                    best_gi = gi
            if best_gi >= 0 and best_ov >= 0.08:
                rich_groups[best_gi].append(sp)
                continue
            # Clean solvent blank fallback when a single method cohort exists and RT span is compatible
            if len(rich_groups) == 1:
                grp_vs = {x.vendor.strip().lower() for x in rich_groups[0] if x.vendor and x.vendor.lower() != "unknown"}
                grp_is = {x.instrument_model.strip().lower() for x in rich_groups[0] if x.instrument_model}
                meta_ok = (not (sp_v and sp_v != "unknown" and grp_vs and sp_v not in grp_vs)) and (
                    not (sp_i and grp_is and sp_i not in grp_is)
                )
                _, _, c_rt_max = sigs[0]
                rt_ok = sp.rt_max <= 1.25 * c_rt_max + 30.0 and (
                    sp.rt_max >= 0.45 * c_rt_max or sp.n_features < 20
                )
                if meta_ok and rt_ok:
                    rich_groups[0].append(sp)
                    continue
            unmatched_sparse.append(sp)

        for gi, grp in enumerate(rich_groups):
            grp_reasons = list(reasons)
            g_vs = sorted({x.vendor.lower() for x in grp if x.vendor and x.vendor.lower() != "unknown"})
            g_is = sorted({x.instrument_model.lower() for x in grp if x.instrument_model})
            if len(g_vs) == 1:
                grp_reasons.append(f"vendor={g_vs[0]}")
            if len(g_is) == 1:
                grp_reasons.append(f"instrument={g_is[0]}")
            if len(rich_groups) > 1:
                grp_reasons.append(f"chromatographic_cluster={gi + 1}/{len(rich_groups)}")
            raw_cohorts.append((grp, grp_reasons, False))
        if unmatched_sparse:
            raw_cohorts.append(
                (unmatched_sparse, list(reasons) + ["sparse_unmatched"], True)
            )

    # Sort cohorts deterministically: largest first, then polarity, then vendor/instrument
    raw_cohorts.sort(
        key=lambda item: (
            item[2],  # matched cohorts before sparse_unmatched
            -len(item[0]),
            item[0][0].polarity,
            item[0][0].vendor.lower(),
            item[0][0].instrument_model.lower(),
            str(min(s.feature_table for s in item[0])),
        )
    )

    plans: list[CohortPlan] = []
    for idx, (grp, reasons, is_sparse) in enumerate(raw_cohorts, 1):
        grp.sort(key=lambda s: (str(s.source_file or s.feature_table), str(s.feature_table)))
        pol = grp[0].polarity
        vendors = sorted({s.vendor for s in grp if s.vendor and s.vendor != "unknown"})
        insts = sorted({s.instrument_model for s in grp if s.instrument_model})
        vend_str = vendors[0] if len(vendors) == 1 else ("mixed" if vendors else "unknown")
        inst_str = insts[0] if len(insts) == 1 else ("mixed" if insts else "")

        parts = [f"c{idx:02d}", pol]
        if grp[0].explicit_cohort:
            s_exp = _slug(grp[0].explicit_cohort)
            if s_exp:
                parts.append(s_exp)
        elif vend_str not in {"unknown", "mixed"}:
            parts.append(_slug(vend_str, 16))
        if inst_str and inst_str != "mixed":
            si = _slug(inst_str, 20)
            if si and si not in parts and si not in {"msmanufacturer_msmod", "msmanufacturer", "msmodel"}:
                parts.append(si)
        if is_sparse:
            parts.append("sparse")
        cid = "_".join(p for p in parts if p)

        plans.append(
            CohortPlan(
                cohort_id=cid,
                polarity=pol,
                vendor=vend_str,
                instrument_model=inst_str,
                slices=grp,
                split_reasons=reasons,
                rt_span_median=float(np.median([s.rt_span for s in grp])),
                mz_min_median=float(np.median([s.mz_min for s in grp])),
                mz_max_median=float(np.median([s.mz_max for s in grp])),
                is_sparse_unmatched=is_sparse,
            )
        )

    return CohortDiscoveryResult(cohorts=plans, excluded=excluded, cohort_mode=cohort_mode)
