"""Simple, fast, polarity-strict exact-match MS/MS spectral annotation (zero pickle, zero MSI level).

Features:
- Reads reference MS/MS libraries from ``.msp``, ``.mgf``, ``.json``, or
  ``.parquet`` (explicitly rejecting ``.pkl`` / ``.pickle``).
- Extracts each aligned feature's representative MS/MS spectrum on-demand using
  ``best_ms2_sample_id`` + ``best_ms2_spectrum_index``.
- Performs clean exact-match **identity search** only: strict polarity match +
  O(log L) precursor m/z lookup + 1-to-1 fragment matching.
- Computes and preserves BOTH ``entropy_similarity`` (default cutoff ``0.75``)
  AND ``cosine_similarity`` (default cutoff ``0.70``), with default ``OR``
  logic (``match_logic="any"`` or ``"all"``) and ``min_matched_peaks >= 3``.
- Optional secondary ``m/z``-RT table matching.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .ms2_io import MS2SpectrumCache, clean_ms2_spectrum, entropy_weight_intensities, spectral_similarity
from .native_pipeline import _get_native, native_available
from .study_io import (
    aligned_features_schema,
    discover_cohort_dirs,
    read_json,
    resolve_raw_file,
    study_threads,
    update_parquet_columns,
    write_json_atomic,
)


@dataclass
class AnnotateConfig:
    ms1_tol_da: float = 0.01
    ms1_tol_ppm: float = 15.0
    ms2_tol_da: float = 0.02
    ms2_tol_ppm: float = 0.0
    entropy_cutoff: float = 0.75
    cosine_cutoff: float = 0.70
    match_logic: str = "any"  # any (OR) | all (AND)
    min_matched_peaks: int = 3
    precursor_removal_da: float = 1.6
    mzrt_mz_tol_da: float = 0.01
    mzrt_mz_tol_ppm: float = 10.0
    mzrt_rt_tol_seconds: float = 15.0
    raw_root: Path | None = None
    raw_dir: Path | None = None
    decode_threads: int = 1

    def __post_init__(self):
        if self.match_logic not in {"any", "all"}:
            raise ValueError("match_logic must be 'any' or 'all'")
        if self.ms1_tol_da <= 0 or self.ms2_tol_da <= 0:
            raise ValueError("m/z tolerances must be positive")
        if self.ms1_tol_ppm < 0 or self.ms2_tol_ppm < 0 or self.mzrt_mz_tol_ppm < 0:
            raise ValueError("ppm tolerances must be nonnegative")
        if not (0.0 <= self.entropy_cutoff <= 1.0) or not (0.0 <= self.cosine_cutoff <= 1.0):
            raise ValueError("similarity cutoffs must be in [0, 1]")
        if self.min_matched_peaks < 1:
            raise ValueError("min_matched_peaks must be >= 1")


@dataclass(frozen=True, slots=True)
class LibrarySpectrum:
    library_id: str
    name: str
    polarity: str  # "positive" | "negative" | "unknown"
    precursor_mz: float
    adduct: str | None
    formula: str | None
    inchikey: str | None
    smiles: str | None
    mz: np.ndarray  # cleaned float64 ascending
    intensity: np.ndarray  # cleaned float64 L1-normalized


def _normalize_polarity(raw: Any, adduct: str | None = None) -> str:
    if raw is not None:
        s = str(raw).strip().lower()
        if s and s not in {"none", "null", "nan", "n/a"}:
            if s in {"positive", "pos", "p", "+", "1", "+1", "1+"} or s.startswith("pos"):
                return "positive"
            if s in {"negative", "neg", "n", "-", "-1", "1-"} or s.startswith("neg"):
                return "negative"
            if s.endswith("+") or (s.startswith("+") and s[1:].isdigit()):
                return "positive"
            if s.endswith("-") or (s.startswith("-") and s[1:].isdigit()):
                return "negative"
    if adduct:
        a = adduct.strip()
        if a.endswith("+"):
            return "positive"
        if a.endswith("-"):
            return "negative"
    return "unknown"


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null", "nan", "n/a"}:
        return None
    return s


_KEY_NORM_RE = re.compile(r"[\s_\-/]+")
_QUOTED_COMMENT_RE = re.compile(r'"[^"]*"')
# Also match non-KV quoted notes ("[^"]*") so they are skipped cleanly instead of stealing later quotes
_COMMENT_KV_RE = re.compile(r'"([^"=]+)=([^"]*)"|"[^"]*"|\b([A-Za-z][A-Za-z0-9_\-]*)=([^\s"]+)')


def _norm_key(key: str) -> str:
    return _KEY_NORM_RE.sub("", key.strip().lower())


def _parse_comments_kv(comments: str | None) -> dict[str, str]:
    """Extract key=value metadata commonly embedded in GNPS/MoNA/MassBank MSP Comments lines."""
    if not comments:
        return {}
    out: dict[str, str] = {}
    for m in _COMMENT_KV_RE.finditer(comments):
        k = m.group(1) or m.group(3)
        if not k:
            continue
        v = m.group(2) if m.group(1) is not None else m.group(4)
        if v:
            kn = _norm_key(k)
            if kn not in out:
                out[kn] = v.strip()
    return out


def _make_entry(
    idx: int,
    meta: dict[str, Any],
    mz_vals: list[float] | np.ndarray,
    int_vals: list[float] | np.ndarray,
    *,
    merge_tol_da: float,
    precursor_removal_da: float,
) -> LibrarySpectrum | None:
    low = {_norm_key(str(k)): v for k, v in meta.items()}
    cm_kv = _parse_comments_kv(_opt_str(low.get("comments")) or _opt_str(low.get("comment")))

    def _get(*keys: str) -> Any:
        for k in keys:
            val = _opt_str(low.get(k))
            if val is not None:
                return val
        for k in keys:
            val = _opt_str(cm_kv.get(k))
            if val is not None:
                return val
        return None

    name = _opt_str(_get("name", "compoundname", "title", "synon"))
    # Never fall back to neutral ExactMass (which differs from precursor m/z by >= 1 Da!)
    pmz_raw = _get("precursormz", "pepmass", "parentmass")
    if pmz_raw is None:
        return None
    try:
        pmz = float(str(pmz_raw).strip().split()[0])
    except (ValueError, IndexError):
        return None
    if not math.isfinite(pmz) or pmz <= 0.0:
        return None

    adduct = _opt_str(_get("precursortype", "adduct", "iontype"))
    pol = _normalize_polarity(_get("ionmode", "polarity", "ionpolarity", "charge"), adduct=adduct)
    formula = _opt_str(_get("formula", "molecularformula"))
    inchikey = _opt_str(_get("inchikey"))
    smiles = _opt_str(_get("smiles", "isomericsmiles", "canonicalsmiles"))
    lib_id = (
        _opt_str(_get("db#", "db", "spectrumid", "libraryid", "id", "nist#", "nistno", "accession"))
        or f"lib_{idx}"
    )

    cmz, cint = clean_ms2_spectrum(
        np.asarray(mz_vals, dtype=np.float64),
        np.asarray(int_vals, dtype=np.float64),
        precursor_mz=pmz,
        precursor_removal_da=precursor_removal_da,
        merge_tol_da=merge_tol_da,
    )
    if cmz.size == 0:
        return None
    return LibrarySpectrum(
        library_id=lib_id,
        name=name or lib_id,
        polarity=pol,
        precursor_mz=pmz,
        adduct=adduct,
        formula=formula,
        inchikey=inchikey,
        smiles=smiles,
        mz=cmz,
        intensity=cint,
    )


def _load_msp(path: Path, *, merge_tol_da: float, precursor_removal_da: float) -> list[LibrarySpectrum]:
    entries: list[LibrarySpectrum] = []
    meta: dict[str, Any] = {}
    mzs: list[float] = []
    ints: list[float] = []
    reading_peaks = False

    def _flush() -> None:
        nonlocal meta, mzs, ints, reading_peaks
        if meta and mzs:
            ent = _make_entry(
                len(entries) + 1,
                meta,
                mzs,
                ints,
                merge_tol_da=merge_tol_da,
                precursor_removal_da=precursor_removal_da,
            )
            if ent is not None:
                entries.append(ent)
        meta = {}
        mzs = []
        ints = []
        reading_peaks = False

    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                if reading_peaks or mzs:
                    _flush()
                continue
            if not reading_peaks and ":" in line:
                key, val = line.split(":", 1)
                knorm = _norm_key(key)
                if knorm == "name" and (meta or mzs):
                    _flush()
                if _opt_str(val) is not None:
                    meta[knorm] = val.strip()
                if knorm == "numpeaks":
                    reading_peaks = True
                continue
            cleaned_line = _QUOTED_COMMENT_RE.sub("", line) if '"' in line else line
            parts_sem = cleaned_line.split(";")
            parsed_any = False
            for chunk in parts_sem:
                toks = chunk.strip().split()
                if len(toks) >= 2:
                    try:
                        m = float(toks[0])
                        y = float(toks[1])
                        mzs.append(m)
                        ints.append(y)
                        parsed_any = True
                    except ValueError:
                        pass
            if not parsed_any and ":" in line:
                _flush()
                key, val = line.split(":", 1)
                knorm = _norm_key(key)
                if _opt_str(val) is not None:
                    meta[knorm] = val.strip()
                if knorm == "numpeaks":
                    reading_peaks = True
        _flush()
    return entries


def _load_mgf(path: Path, *, merge_tol_da: float, precursor_removal_da: float) -> list[LibrarySpectrum]:
    entries: list[LibrarySpectrum] = []
    in_ions = False
    meta: dict[str, Any] = {}
    mzs: list[float] = []
    ints: list[float] = []

    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper == "BEGIN IONS":
                in_ions = True
                meta = {}
                mzs = []
                ints = []
                continue
            if upper == "END IONS":
                if in_ions and mzs:
                    ent = _make_entry(
                        len(entries) + 1,
                        meta,
                        mzs,
                        ints,
                        merge_tol_da=merge_tol_da,
                        precursor_removal_da=precursor_removal_da,
                    )
                    if ent is not None:
                        entries.append(ent)
                in_ions = False
                continue
            if not in_ions:
                continue
            if "=" in line and not line[0].isdigit():
                key, val = line.split("=", 1)
                if _opt_str(val) is not None:
                    meta[key.strip().lower()] = val.strip()
            else:
                toks = line.split()
                if len(toks) >= 2:
                    try:
                        mzs.append(float(toks[0]))
                        ints.append(float(toks[1]))
                    except ValueError:
                        pass
    return entries


def _load_json_lib(
    path: Path, *, merge_tol_da: float, precursor_removal_da: float
) -> list[LibrarySpectrum]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("spectra", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"JSON MS/MS library must be a list of spectrum objects: {path}")
    entries: list[LibrarySpectrum] = []
    for idx, rec in enumerate(items, 1):
        if not isinstance(rec, dict):
            continue
        if "peaks" in rec and rec["peaks"] is not None:
            peaks = np.asarray(rec["peaks"], dtype=np.float64)
            if peaks.ndim == 2 and peaks.shape[1] >= 2:
                mz_v, int_v = peaks[:, 0], peaks[:, 1]
            else:
                continue
        elif "peaks_json" in rec and rec["peaks_json"] is not None:
            raw_pj = rec["peaks_json"]
            try:
                parsed_pj = json.loads(raw_pj) if isinstance(raw_pj, str) else raw_pj
                peaks = np.asarray(parsed_pj, dtype=np.float64)
            except (ValueError, TypeError):
                continue
            if peaks.ndim == 2 and peaks.shape[1] >= 2:
                mz_v, int_v = peaks[:, 0], peaks[:, 1]
            else:
                continue
        elif "mz" in rec and "intensity" in rec:
            mz_v, int_v = rec["mz"], rec["intensity"]
        else:
            continue
        ent = _make_entry(
            idx,
            rec,
            mz_v,
            int_v,
            merge_tol_da=merge_tol_da,
            precursor_removal_da=precursor_removal_da,
        )
        if ent is not None:
            entries.append(ent)
    return entries


def _load_parquet_lib(
    path: Path, *, merge_tol_da: float, precursor_removal_da: float
) -> list[LibrarySpectrum]:
    tbl = pq.read_table(path)
    entries: list[LibrarySpectrum] = []
    for idx, rec in enumerate(tbl.to_pylist(), 1):
        if "mz" in rec and "intensity" in rec and rec["mz"] is not None and rec["intensity"] is not None:
            mz_v, int_v = rec["mz"], rec["intensity"]
        elif "peaks" in rec and rec["peaks"] is not None:
            peaks = np.asarray(rec["peaks"], dtype=np.float64)
            if peaks.ndim == 2 and peaks.shape[1] >= 2:
                mz_v, int_v = peaks[:, 0], peaks[:, 1]
            else:
                continue
        else:
            continue
        ent = _make_entry(
            idx,
            rec,
            mz_v,
            int_v,
            merge_tol_da=merge_tol_da,
            precursor_removal_da=precursor_removal_da,
        )
        if ent is not None:
            entries.append(ent)
    return entries


class SpectralLibraryIndex:
    """Polarity-partitioned MS/MS library with O(log L) precursor exact-match identity search."""

    def __init__(
        self,
        entries: list[LibrarySpectrum] | None = None,
        *,
        _native_csr: dict[str, Any] | None = None,
    ):
        self._csr_by_pol: dict[str, dict[str, Any]] = {}
        self.pmz_sorted: dict[str, np.ndarray] = {}
        self._by_polarity_cache: dict[str, list[LibrarySpectrum]] | None = None

        if _native_csr is not None:
            pol_arr = np.asarray(_native_csr["polarity"], dtype=np.int8)
            pmz_arr = np.asarray(_native_csr["precursor_mz"], dtype=np.float64)
            offs_all = np.asarray(_native_csr["offsets"], dtype=np.int64)
            mz_all = np.asarray(_native_csr["mz"], dtype=np.float64)
            int_all = np.asarray(_native_csr["intensity"], dtype=np.float64)
            ew_all = np.asarray(_native_csr["ent_w"], dtype=np.float64)
            cw_all = np.asarray(_native_csr["cos_w"], dtype=np.float64)
            lib_ids = _native_csr["library_id"]
            names = _native_csr["name"]
            adducts = _native_csr["adduct"]
            formulas = _native_csr["formula"]
            inchikeys = _native_csr["inchikey"]
            smiles_l = _native_csr["smiles"]

            # C++ pre-sorts by (polarity_code in {-1, 0, 1}, precursor_mz, library_id) -> zero-copy contiguous slices!
            for code, pname in ((-1, "negative"), (0, "unknown"), (1, "positive")):
                lo_i = int(np.searchsorted(pol_arr, code, side="left"))
                hi_i = int(np.searchsorted(pol_arr, code, side="right"))
                if hi_i <= lo_i:
                    continue
                p_pmz = np.ascontiguousarray(pmz_arr[lo_i:hi_i], dtype=np.float64)
                pk0 = int(offs_all[lo_i])
                pk1 = int(offs_all[hi_i])
                p_offs = (offs_all[lo_i : hi_i + 1] - pk0).astype(np.int64, copy=False)
                self.pmz_sorted[pname] = p_pmz
                self._csr_by_pol[pname] = {
                    "pmz": p_pmz,
                    "offsets": p_offs,
                    "mz": np.ascontiguousarray(mz_all[pk0:pk1], dtype=np.float64),
                    "intensity": np.ascontiguousarray(int_all[pk0:pk1], dtype=np.float64),
                    "ent_w": np.ascontiguousarray(ew_all[pk0:pk1], dtype=np.float64),
                    "cos_w": np.ascontiguousarray(cw_all[pk0:pk1], dtype=np.float64),
                    "library_id": lib_ids[lo_i:hi_i],
                    "name": names[lo_i:hi_i],
                    "adduct": adducts[lo_i:hi_i],
                    "formula": formulas[lo_i:hi_i],
                    "inchikey": inchikeys[lo_i:hi_i],
                    "smiles": smiles_l[lo_i:hi_i],
                }
            return

        by_pol: dict[str, list[LibrarySpectrum]] = defaultdict(list)
        for ent in entries or ():
            by_pol[ent.polarity].append(ent)
        self._by_polarity_cache = by_pol
        for pol, items in by_pol.items():
            items.sort(key=lambda e: (e.precursor_mz, e.library_id))
            self.pmz_sorted[pol] = np.array([e.precursor_mz for e in items], dtype=np.float64)

    @property
    def by_polarity(self) -> dict[str, list[LibrarySpectrum]]:
        """Lazily materialize LibrarySpectrum objects only if inspected directly."""
        if self._by_polarity_cache is None:
            out: dict[str, list[LibrarySpectrum]] = {}
            for pol, c in self._csr_by_pol.items():
                offs = c["offsets"]
                mzs = c["mz"]
                ints = c["intensity"]
                pmzs = c["pmz"]
                out[pol] = [
                    LibrarySpectrum(
                        library_id=c["library_id"][i],
                        name=c["name"][i],
                        polarity=pol,
                        precursor_mz=float(pmzs[i]),
                        adduct=c["adduct"][i],
                        formula=c["formula"][i],
                        inchikey=c["inchikey"][i],
                        smiles=c["smiles"][i],
                        mz=mzs[int(offs[i]) : int(offs[i + 1])],
                        intensity=ints[int(offs[i]) : int(offs[i + 1])],
                    )
                    for i in range(len(c["library_id"]))
                ]
            self._by_polarity_cache = out
        return self._by_polarity_cache

    def _ensure_csr(self, polarity: str) -> dict[str, Any] | None:
        if polarity in self._csr_by_pol:
            return self._csr_by_pol[polarity]
        if self._by_polarity_cache is None or polarity not in self._by_polarity_cache:
            return None
        items = self._by_polarity_cache[polarity]
        n_p = len(items)
        offs = np.empty(n_p + 1, dtype=np.int64)
        offs[0] = 0
        for i, e in enumerate(items):
            offs[i + 1] = offs[i] + e.mz.size
        tot = int(offs[n_p])
        mzs = np.empty(tot, dtype=np.float64)
        ints = np.empty(tot, dtype=np.float64)
        ews = np.empty(tot, dtype=np.float64)
        cws = np.empty(tot, dtype=np.float64)
        for i, e in enumerate(items):
            d0, d1 = int(offs[i]), int(offs[i + 1])
            if d1 > d0:
                mzs[d0:d1] = e.mz
                ints[d0:d1] = e.intensity
                sa = float(np.sum(e.intensity))
                p = e.intensity / sa if sa > 0.0 else e.intensity
                ews[d0:d1] = entropy_weight_intensities(p)
                cws[d0:d1] = np.sqrt(np.maximum(p, 0.0))
        c = {
            "pmz": self.pmz_sorted[polarity],
            "offsets": offs,
            "mz": mzs,
            "intensity": ints,
            "ent_w": ews,
            "cos_w": cws,
            "library_id": [e.library_id for e in items],
            "name": [e.name for e in items],
            "adduct": [e.adduct for e in items],
            "formula": [e.formula for e in items],
            "inchikey": [e.inchikey for e in items],
            "smiles": [e.smiles for e in items],
        }
        self._csr_by_pol[polarity] = c
        return c

    def _hit_from_csr(
        self, c: dict[str, Any], li: int, ent_sim: float, cos_sim: float, n_pk: int, dmz: float
    ) -> dict[str, Any]:
        return {
            "name": c["name"][li],
            "search_mode": "identity",
            "entropy_similarity": round(float(ent_sim), 4),
            "cosine_similarity": round(float(cos_sim), 4),
            "matched_peaks": int(n_pk),
            "precursor_mz_diff": round(float(dmz), 5),
            "adduct": c["adduct"][li],
            "formula": c["formula"][li],
            "inchikey": c["inchikey"][li],
            "smiles": c["smiles"][li],
            "library_id": c["library_id"][li],
        }

    def _passes(self, ent_sim: float, cos_sim: float, n_matched: int, cfg: AnnotateConfig) -> bool:
        if n_matched < cfg.min_matched_peaks:
            return False
        e_ok = ent_sim >= cfg.entropy_cutoff
        c_ok = cos_sim >= cfg.cosine_cutoff
        return (e_ok and c_ok) if cfg.match_logic == "all" else (e_ok or c_ok)

    def search_batch(
        self,
        *,
        polarity: str,
        precursor_mzs: np.ndarray,
        query_mzs: list[np.ndarray],
        query_ints: list[np.ndarray],
        cfg: AnnotateConfig,
    ) -> list[dict[str, Any] | None]:
        """Parallel exact-match identity search for a batch of same-polarity queries."""
        n_q = len(query_mzs)
        if n_q == 0 or polarity not in self.pmz_sorted:
            return [None] * n_q

        if native_available():
            ext = _get_native()
            c = self._ensure_csr(polarity)
            if c is not None and ext is not None and callable(getattr(ext, "search_identity_batch", None)):
                q_offs = np.empty(n_q + 1, dtype=np.int64)
                q_offs[0] = 0
                for qi in range(n_q):
                    q_offs[qi + 1] = q_offs[qi] + query_mzs[qi].size
                tot_q = int(q_offs[n_q])
                q_mz_cat = np.concatenate(query_mzs) if tot_q > 0 else np.empty(0, dtype=np.float64)
                q_int_cat = np.concatenate(query_ints) if tot_q > 0 else np.empty(0, dtype=np.float64)
                best_li, best_ent, best_cos, best_npk, best_dmz = ext.search_identity_batch(
                    c["pmz"],
                    c["offsets"],
                    c["mz"],
                    c["ent_w"],
                    c["cos_w"],
                    np.ascontiguousarray(precursor_mzs, dtype=np.float64),
                    q_offs,
                    np.ascontiguousarray(q_mz_cat, dtype=np.float64),
                    np.ascontiguousarray(q_int_cat, dtype=np.float64),
                    float(cfg.ms1_tol_da),
                    float(cfg.ms1_tol_ppm),
                    float(cfg.ms2_tol_da),
                    float(cfg.ms2_tol_ppm),
                    float(cfg.entropy_cutoff),
                    float(cfg.cosine_cutoff),
                    1 if cfg.match_logic == "all" else 0,
                    int(cfg.min_matched_peaks),
                    study_threads(),
                )
                out: list[dict[str, Any] | None] = [None] * n_q
                for qi in range(n_q):
                    li = int(best_li[qi])
                    if li >= 0:
                        out[qi] = self._hit_from_csr(
                            c, li, float(best_ent[qi]), float(best_cos[qi]), int(best_npk[qi]), float(best_dmz[qi])
                        )
                return out

        return [
            self.search_one(
                polarity=polarity,
                precursor_mz=float(precursor_mzs[qi]),
                query_mz=query_mzs[qi],
                query_int=query_ints[qi],
                cfg=cfg,
            )
            for qi in range(n_q)
        ]

    def search_one(
        self,
        *,
        polarity: str,
        precursor_mz: float,
        query_mz: np.ndarray,
        query_int: np.ndarray,
        cfg: AnnotateConfig,
    ) -> dict[str, Any] | None:
        """Run polarity-strict exact-match MS/MS identity search."""
        if polarity not in self.pmz_sorted or query_mz.size < cfg.min_matched_peaks:
            return None
        if native_available() and polarity in self._csr_by_pol:
            hits = self.search_batch(
                polarity=polarity,
                precursor_mzs=np.array([precursor_mz], dtype=np.float64),
                query_mzs=[np.ascontiguousarray(query_mz, dtype=np.float64)],
                query_ints=[np.ascontiguousarray(query_int, dtype=np.float64)],
                cfg=cfg,
            )
            return hits[0]

        items = self.by_polarity[polarity]
        pmzs = self.pmz_sorted[polarity]
        ms1_tol = max(cfg.ms1_tol_da, precursor_mz * cfg.ms1_tol_ppm * 1e-6)

        lo = int(np.searchsorted(pmzs, precursor_mz - ms1_tol, side="left"))
        hi = int(np.searchsorted(pmzs, precursor_mz + ms1_tol, side="right"))
        best_hit: dict[str, Any] | None = None
        best_rank: tuple[float, float, int, float] | None = None

        for li in range(lo, hi):
            ent = items[li]
            ent_sim, cos_sim, n_pk = spectral_similarity(
                query_mz,
                query_int,
                ent.mz,
                ent.intensity,
                tol_da=cfg.ms2_tol_da,
                tol_ppm=cfg.ms2_tol_ppm,
                already_cleaned=True,
            )
            if not self._passes(ent_sim, cos_sim, n_pk, cfg):
                continue
            dmz = precursor_mz - ent.precursor_mz
            # Balanced ranking: mean(entropy, cosine) primary, min(entropy, cosine) tie-break, then peaks & |dmz|
            rank = (0.5 * (ent_sim + cos_sim), min(ent_sim, cos_sim), n_pk, -abs(dmz))
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_hit = {
                    "name": ent.name,
                    "search_mode": "identity",
                    "entropy_similarity": round(ent_sim, 4),
                    "cosine_similarity": round(cos_sim, 4),
                    "matched_peaks": n_pk,
                    "precursor_mz_diff": round(dmz, 5),
                    "adduct": ent.adduct,
                    "formula": ent.formula,
                    "inchikey": ent.inchikey,
                    "smiles": ent.smiles,
                    "library_id": ent.library_id,
                }
        return best_hit


def load_msms_library(
    path: Path | str,
    *,
    merge_tol_da: float = 0.02,
    precursor_removal_da: float = 1.6,
) -> SpectralLibraryIndex:
    """Load an MS/MS reference library (.msp, .mgf, .json, .parquet); explicitly reject pickle."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"MS/MS library not found: {p}")
    ext = p.suffix.lower()
    if ext in {".pkl", ".pickle"}:
        raise ValueError(
            f"Pickle MS/MS libraries are not supported for security and portability ({p}); "
            "provide .msp, .mgf, .json, or .parquet instead."
        )
    if ext in {".msp", ".mgf"} and native_available():
        native = _get_native()
        if native is not None and callable(getattr(native, "load_msms_text_library", None)):
            csr = native.load_msms_text_library(
                str(p),
                1 if ext == ".mgf" else 0,
                float(merge_tol_da),
                float(precursor_removal_da),
                study_threads(),
            )
            return SpectralLibraryIndex(_native_csr=csr)
    if ext == ".msp":
        entries = _load_msp(p, merge_tol_da=merge_tol_da, precursor_removal_da=precursor_removal_da)
    elif ext == ".mgf":
        entries = _load_mgf(p, merge_tol_da=merge_tol_da, precursor_removal_da=precursor_removal_da)
    elif ext == ".json":
        entries = _load_json_lib(
            p, merge_tol_da=merge_tol_da, precursor_removal_da=precursor_removal_da
        )
    elif ext == ".parquet":
        entries = _load_parquet_lib(
            p, merge_tol_da=merge_tol_da, precursor_removal_da=precursor_removal_da
        )
    else:
        raise ValueError(f"Unsupported MS/MS library format (use .msp, .mgf, .json, .parquet): {p}")
    return SpectralLibraryIndex(entries)


def _load_mzrt_library(path: Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"m/z-RT library not found: {p}")
    delim = "\t" if p.suffix.lower() in {".tsv", ".txt"} else ","
    rows = []
    with p.open("r", encoding="utf-8-sig", newline="") as stream:
        for idx, rec in enumerate(csv.DictReader(stream, delimiter=delim), 1):
            low = {str(k).strip().lower(): v for k, v in rec.items() if k is not None}
            name = (
                _opt_str(low.get("name"))
                or _opt_str(low.get("compound"))
                or _opt_str(low.get("annotation"))
            )
            mz_s = (
                _opt_str(low.get("mz"))
                or _opt_str(low.get("m/z"))
                or _opt_str(low.get("precursor_mz"))
            )
            if not name or not mz_s:
                continue
            mz_val = float(mz_s)
            if _opt_str(low.get("rt_seconds")):
                rt_sec = float(low["rt_seconds"])
            elif _opt_str(low.get("rt_minutes")):
                rt_sec = float(low["rt_minutes"]) * 60.0
            elif _opt_str(low.get("rt")):
                rt_sec = float(low["rt"])
            else:
                continue
            adduct = _opt_str(low.get("adduct"))
            pol = _normalize_polarity(
                _opt_str(low.get("polarity")) or _opt_str(low.get("ionmode")), adduct=adduct
            )
            rows.append(
                {
                    "library_id": _opt_str(low.get("id"))
                    or _opt_str(low.get("library_id"))
                    or f"mzrt_{idx}",
                    "name": name,
                    "mz": mz_val,
                    "rt_seconds": rt_sec,
                    "polarity": pol,
                    "adduct": adduct,
                    "formula": _opt_str(low.get("formula")),
                    "inchikey": _opt_str(low.get("inchikey")),
                    "smiles": _opt_str(low.get("smiles")),
                }
            )
    return rows


def _resolve_raw(
    source_file: str | None,
    raw_dir: Path | None,
    raw_root: Path | None = None,
) -> str | None:
    resolved = resolve_raw_file(source_file, raw_root=raw_root, raw_dir=raw_dir)
    return str(resolved) if resolved is not None else None


def annotate_cohort(
    cohort_dir: Path | str,
    *,
    msms_library: Path | str | SpectralLibraryIndex | None = None,
    mzrt_library: Path | str | None = None,
    config: AnnotateConfig | None = None,
) -> dict[str, Any]:
    """Annotate aligned features in one cohort using exact-match MS/MS identity search and/or m/z-RT."""
    t0 = time.perf_counter()
    cfg = config or AnnotateConfig()
    if msms_library is None and mzrt_library is None:
        raise ValueError("Provide msms_library and/or mzrt_library for annotation")

    cdir = Path(cohort_dir).resolve()
    samples_tbl = pq.read_table(cdir / "samples.parquet")
    features_tbl = pq.read_table(cdir / "aligned_features.parquet")
    meta = read_json(cdir / "workflow_metadata.json")
    n_feat = features_tbl.num_rows

    if n_feat == 0:
        return {"cohort_dir": str(cdir), "n_features": 0, "annotated_total": 0}

    lib_index = (
        msms_library
        if isinstance(msms_library, SpectralLibraryIndex)
        else load_msms_library(
            msms_library,
            merge_tol_da=cfg.ms2_tol_da,
            precursor_removal_da=cfg.precursor_removal_da,
        )
        if msms_library is not None
        else None
    )
    mzrt_entries = _load_mzrt_library(Path(mzrt_library)) if mzrt_library is not None else []

    sid_to_raw: dict[str, str] = {}
    for sid, src in zip(
        samples_tbl["sample_id"].to_pylist(), samples_tbl["source_file"].to_pylist()
    ):
        resolved = _resolve_raw(src, cfg.raw_dir, cfg.raw_root)
        if resolved is not None:
            sid_to_raw[str(sid)] = resolved

    polarities = features_tbl["polarity"].to_pylist()
    mzs = features_tbl["mz"].to_numpy(zero_copy_only=False).astype(np.float64)
    rts = features_tbl["rt_seconds"].to_numpy(zero_copy_only=False).astype(np.float64)
    best_sids = features_tbl["best_ms2_sample_id"].to_pylist()
    best_sidxs = features_tbl["best_ms2_spectrum_index"].to_pylist()
    best_pmzs = features_tbl["best_ms2_precursor_mz"].to_pylist()

    ann_name: list[str | None] = [None] * n_feat
    ann_mode: list[str | None] = [None] * n_feat
    ann_ent: list[float | None] = [None] * n_feat
    ann_cos: list[float | None] = [None] * n_feat
    ann_npk: list[int | None] = [None] * n_feat
    ann_dmz: list[float | None] = [None] * n_feat
    ann_adduct: list[str | None] = [None] * n_feat
    ann_formula: list[str | None] = [None] * n_feat
    ann_ik: list[str | None] = [None] * n_feat
    ann_smi: list[str | None] = [None] * n_feat
    ann_libid: list[str | None] = [None] * n_feat

    n_ms2_queried = 0
    n_identity = 0
    n_mzrt = 0
    missing_raw_ms2 = 0

    if lib_index is not None:
        requests: dict[str, set[int]] = defaultdict(set)
        feat_req: list[tuple[int, str, int]] = []
        for i in range(n_feat):
            sid = best_sids[i]
            sidx = best_sidxs[i]
            if sid is None or sidx is None:
                continue
            rpath = sid_to_raw.get(str(sid))
            if rpath is None:
                missing_raw_ms2 += 1
                continue
            requests[rpath].add(int(sidx))
            feat_req.append((i, rpath, int(sidx)))

        cache = MS2SpectrumCache(max_entries=max(4096, len(feat_req) + 64))
        cache.prefetch(requests, decode_threads=cfg.decode_threads)

        by_pol_q: dict[str, tuple[list[int], list[float], list[np.ndarray], list[np.ndarray]]] = defaultdict(
            lambda: ([], [], [], [])
        )
        for i, rpath, sidx in feat_req:
            spec = cache.get(rpath, sidx)
            if spec is None or spec.mz.size == 0:
                continue
            q_pmz = float(best_pmzs[i]) if best_pmzs[i] is not None else float(mzs[i])
            qmz, qint = clean_ms2_spectrum(
                spec.mz,
                spec.intensity,
                precursor_mz=q_pmz,
                precursor_removal_da=cfg.precursor_removal_da,
                merge_tol_da=cfg.ms2_tol_da,
            )
            if qmz.size < cfg.min_matched_peaks:
                continue
            n_ms2_queried += 1
            q_idxs, q_pmz_l, q_mzs_l, q_ints_l = by_pol_q[str(polarities[i])]
            q_idxs.append(i)
            q_pmz_l.append(float(mzs[i]))
            q_mzs_l.append(qmz)
            q_ints_l.append(qint)

        for pol_key, (q_idxs, q_pmz_l, q_mzs_l, q_ints_l) in by_pol_q.items():
            hits = lib_index.search_batch(
                polarity=pol_key,
                precursor_mzs=np.asarray(q_pmz_l, dtype=np.float64),
                query_mzs=q_mzs_l,
                query_ints=q_ints_l,
                cfg=cfg,
            )
            for i, hit in zip(q_idxs, hits):
                if hit is not None:
                    ann_name[i] = hit["name"]
                    ann_mode[i] = "identity"
                    ann_ent[i] = hit["entropy_similarity"]
                    ann_cos[i] = hit["cosine_similarity"]
                    ann_npk[i] = hit["matched_peaks"]
                    ann_dmz[i] = hit["precursor_mz_diff"]
                    ann_adduct[i] = hit["adduct"]
                    ann_formula[i] = hit["formula"]
                    ann_ik[i] = hit["inchikey"]
                    ann_smi[i] = hit["smiles"]
                    ann_libid[i] = hit["library_id"]
                    n_identity += 1

    # Optional secondary m/z-RT matching (fills unannotated features, polarity-strict when declared)
    if mzrt_entries:
        for i in range(n_feat):
            if ann_name[i] is not None:
                continue
            fpol = str(polarities[i])
            fmz = float(mzs[i])
            frt = float(rts[i])
            mz_tol = max(cfg.mzrt_mz_tol_da, fmz * cfg.mzrt_mz_tol_ppm * 1e-6)
            best_e = None
            best_dist = float("inf")
            for ent in mzrt_entries:
                if ent["polarity"] != "unknown" and fpol != "unknown" and ent["polarity"] != fpol:
                    continue
                dmz = abs(fmz - ent["mz"])
                drt = abs(frt - ent["rt_seconds"])
                if dmz <= mz_tol and drt <= cfg.mzrt_rt_tol_seconds:
                    dist = (dmz / mz_tol) ** 2 + (drt / cfg.mzrt_rt_tol_seconds) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        best_e = ent
            if best_e is not None:
                ann_name[i] = best_e["name"]
                ann_mode[i] = "mzrt"
                ann_dmz[i] = round(fmz - best_e["mz"], 5)
                ann_adduct[i] = best_e["adduct"]
                ann_formula[i] = best_e["formula"]
                ann_ik[i] = best_e["inchikey"]
                ann_smi[i] = best_e["smiles"]
                ann_libid[i] = best_e["library_id"]
                n_mzrt += 1

    update_parquet_columns(
        cdir / "aligned_features.parquet",
        {
            "annotation_name": ann_name,
            "annotation_search_mode": ann_mode,
            "annotation_entropy_similarity": ann_ent,
            "annotation_cosine_similarity": ann_cos,
            "annotation_matched_peaks": ann_npk,
            "annotation_precursor_mz_diff": ann_dmz,
            "annotation_adduct": ann_adduct,
            "annotation_formula": ann_formula,
            "annotation_inchikey": ann_ik,
            "annotation_smiles": ann_smi,
            "annotation_library_id": ann_libid,
        },
        aligned_features_schema(),
        table=features_tbl,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "cohort_dir": str(cdir),
        "n_features": n_feat,
        "ms2_features_queried": n_ms2_queried,
        "annotated_identity": n_identity,
        "annotated_mzrt": n_mzrt,
        "annotated_total": n_identity + n_mzrt,
        "missing_raw_ms2_files": missing_raw_ms2,
        "entropy_cutoff": cfg.entropy_cutoff,
        "cosine_cutoff": cfg.cosine_cutoff,
        "match_logic": cfg.match_logic,
        "min_matched_peaks": cfg.min_matched_peaks,
        "elapsed_seconds": round(elapsed, 4),
    }
    meta["annotation"] = summary
    write_json_atomic(cdir / "workflow_metadata.json", meta)
    return summary


def annotate_study(
    study_dir: Path | str,
    *,
    cohort_id: str | None = None,
    msms_library: Path | str | SpectralLibraryIndex | None = None,
    mzrt_library: Path | str | None = None,
    config: AnnotateConfig | None = None,
) -> dict[str, Any]:
    """Annotate one or all cohorts in a study directory (loads MS/MS library once)."""
    cfg = config or AnnotateConfig()
    dirs = discover_cohort_dirs(Path(study_dir), cohort_id=cohort_id)
    lib_index = (
        msms_library
        if isinstance(msms_library, SpectralLibraryIndex)
        else load_msms_library(
            msms_library,
            merge_tol_da=cfg.ms2_tol_da,
            precursor_removal_da=cfg.precursor_removal_da,
        )
        if msms_library is not None
        else None
    )
    results = [
        annotate_cohort(
            d,
            msms_library=lib_index,
            mzrt_library=mzrt_library,
            config=cfg,
        )
        for d in dirs
    ]
    return {
        "study_dir": str(Path(study_dir).resolve()),
        "cohorts_processed": len(results),
        "results": results,
    }
