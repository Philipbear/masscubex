"""Fast, zero-guessing MS/MS USI -> aligned feature & cohort quantification lookup.

Maps HUPO-PSI / GNPS / MASST Universal Spectrum Identifiers (USIs)::

    mzspec:<collection>:<ms_run>:(scan|index|nativeId):<value>[:<interpretation>]

back to aligned study features via each cohort's compact ``ms2_index.parquet``
and returns both the feature-level match table and full per-sample cohort
quantification from ``aligned_observations.parquet`` + ``samples.parquet``.

Semantics (strict zero-guessing):
- Relative paths containing ``/`` match exact path suffixes and NEVER fall back
  to bare basenames.
- Bare filenames match uniquely by basename (or extension-stripped stem when
  no MS extension is given); ambiguous files across distinct raw runs report
  ``status="ambiguous_file"`` unless disambiguated by collection accession.
- Polarity-switching files split across positive/negative cohorts share one
  physical source file and disambiguate cleanly by scan assignment.
- ``:scan:<N>`` NEVER substitutes ``spectrum_index`` for ``scan_number``;
  duplicate scan numbers within one file (e.g. Waters multi-function mzML)
  report ``status="ambiguous_scan"`` with all ``candidate_feature_ids``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .readers import _scan_number
from .study_io import (
    STUDY_SCHEMA_VERSION,
    discover_cohort_dirs,
    strip_ms_extensions,
    write_json_atomic,
    write_parquet_atomic,
)

_REPO_ACC_RE = re.compile(
    r"(?:^|/)(MSV\d{6,}|MTBLS\d+|ST\d{5,}|PXD\d{6,}|NORMAN-[A-Za-z0-9_-]+)(?:/|$)",
    re.IGNORECASE,
)
_NORMAN_DIR_RE = re.compile(r"(?:^|/)norman/(\d+)(?:/|$)", re.IGNORECASE)
_COLLECTION_ACC_RE = re.compile(
    r"^(MSV\d{6,}|MTBLS\d+|ST\d{5,}|PXD\d{6,}|NORMAN-[A-Za-z0-9_-]+)$",
    re.IGNORECASE,
)
_MS_EXT_RE = re.compile(r"\.(?:mzml|mzxml)(?:\.gz)?$", re.IGNORECASE)
_MULTI_FUNC_NATIVE_RE = re.compile(r"\b(?:function|experiment|period|controllerType)\s*=", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ParsedUSI:
    """Validated HUPO-PSI / MASST MS/MS Universal Spectrum Identifier."""

    raw: str
    collection: str
    ms_run: str
    index_flag: str  # "scan" | "index" | "nativeId"
    index_value: str
    index_int: int | None
    interpretation: str | None = None


def _normalize_run_path(raw: str) -> str:
    s = raw.strip().replace("\\", "/")
    while "//" in s:
        s = s.replace("//", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.lstrip("/")


def _has_ms_extension(name: str) -> bool:
    return bool(_MS_EXT_RE.search(name))


def _strip_run_ext(path_str: str) -> str:
    return _MS_EXT_RE.sub("", path_str)


def _extract_repo_accessions(path_str: str) -> set[str]:
    norm = path_str.replace("\\", "/")
    out = {m.group(1).upper() for m in _REPO_ACC_RE.finditer(norm)}
    for m in _NORMAN_DIR_RE.finditer(norm):
        out.add(f"NORMAN-{m.group(1)}")
    return out


def _canonical_collection(collection: str) -> str | None:
    s = collection.strip()
    if _COLLECTION_ACC_RE.match(s):
        return s.upper()
    return None


def parse_usi(usi: str) -> ParsedUSI:
    """Parse and strictly validate a HUPO-PSI / GNPS / MASST USI string."""
    if not isinstance(usi, str):
        raise ValueError("USI must be a string")
    raw = usi.strip()
    if not raw:
        raise ValueError("Empty USI")
    parts = raw.split(":", 5)
    if len(parts) < 5 or parts[0].lower() != "mzspec":
        raise ValueError(
            "Invalid USI format; expected mzspec:<collection>:<ms_run>:(scan|index|nativeId):<value>"
        )
    collection = parts[1].strip()
    ms_run = _normalize_run_path(parts[2])
    flag_raw = parts[3].strip().lower()
    idx_val = parts[4].strip()
    interp = parts[5].strip() if len(parts) == 6 and parts[5].strip() else None

    if not collection:
        raise ValueError("USI collection is empty")
    if not ms_run:
        raise ValueError("USI ms_run is empty")
    if not idx_val:
        raise ValueError("USI index value is empty")

    if flag_raw == "scan":
        if not idx_val.isdigit():
            raise ValueError(f"Invalid USI scan number (expected nonnegative integer): {idx_val!r}")
        return ParsedUSI(
            raw=raw,
            collection=collection,
            ms_run=ms_run,
            index_flag="scan",
            index_value=idx_val,
            index_int=int(idx_val),
            interpretation=interp,
        )
    if flag_raw == "index":
        if not idx_val.isdigit():
            raise ValueError(f"Invalid USI spectrum index (expected nonnegative integer): {idx_val!r}")
        return ParsedUSI(
            raw=raw,
            collection=collection,
            ms_run=ms_run,
            index_flag="index",
            index_value=idx_val,
            index_int=int(idx_val),
            interpretation=interp,
        )
    if flag_raw == "nativeid":
        return ParsedUSI(
            raw=raw,
            collection=collection,
            ms_run=ms_run,
            index_flag="nativeId",
            index_value=idx_val,
            index_int=None,
            interpretation=interp,
        )
    raise ValueError(f"Unsupported USI index flag {parts[3]!r} (expected scan, index, or nativeId)")


def load_usi_list(path: Path | str) -> list[str]:
    """Read USIs from a plain-text file (one per line) or a MASST CSV/TSV with a USI column."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"USI file not found: {p}")
    text = p.read_text(encoding="utf-8-sig")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return []
    # Plain text if first line already starts with mzspec:
    if lines[0].lower().startswith("mzspec:"):
        return lines
    # Otherwise try delimited table (MASST TSV/CSV) looking for a USI column
    delim = "\t" if ("\t" in lines[0] or p.suffix.lower() in {".tsv", ".txt"}) else ","
    reader = csv.DictReader(lines, delimiter=delim)
    if reader.fieldnames:
        low_map = {fn.strip().lower(): fn for fn in reader.fieldnames if fn is not None}
        usi_col = None
        for cand in ("usi", "spectrum_usi", "query_usi", "library_usi", "matched_usi"):
            if cand in low_map:
                usi_col = low_map[cand]
                break
        if usi_col is not None:
            return [str(r[usi_col]).strip() for r in reader if r.get(usi_col) and str(r[usi_col]).strip()]
    return lines


def _discover_all_cohort_dirs(
    study_dirs: Path | str | Iterable[Path | str],
    cohort_id: str | None = None,
) -> list[Path]:
    if isinstance(study_dirs, (Path, str)):
        roots = [Path(study_dirs)]
    else:
        roots = [Path(p) for p in study_dirs]
    if not roots:
        raise ValueError("Provide at least one aligned study or cohort directory")
    cdirs: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        rp = root.resolve()
        if (rp / "aligned_features.parquet").is_file() or (rp / "cohorts.json").is_file():
            found = discover_cohort_dirs(rp, cohort_id=cohort_id)
        elif rp.is_dir():
            found = []
            for child in sorted(rp.iterdir()):
                if not child.is_dir():
                    continue
                if (child / "aligned_features.parquet").is_file() or (child / "cohorts.json").is_file():
                    try:
                        found.extend(discover_cohort_dirs(child, cohort_id=cohort_id))
                    except ValueError:
                        pass
            if not found:
                raise ValueError(f"No MassCubeX aligned studies or cohorts found under: {rp}")
        else:
            raise ValueError(f"Study directory not found: {rp}")
        for cd in found:
            if cd not in seen:
                seen.add(cd)
                cdirs.append(cd)
    return cdirs


@dataclass(frozen=True, slots=True)
class _SampleRef:
    cohort_dir: Path
    cohort_id: str
    sample_index: int
    sample_id: str
    polarity: str
    source_file: str | None
    norm_source: str
    norm_source_no_ext: str
    basename: str
    stem: str
    accessions: frozenset[str]
    phys_key: str


class _CohortMS2Lookup:
    """Lazy per-cohort scan -> aligned_feature_id index loaded from ``ms2_index.parquet``."""

    def __init__(self, cohort_dir: Path, samples_tbl: pa.Table):
        self.cohort_dir = cohort_dir
        self.by_scan: dict[tuple[int, int], list[tuple[int, int | None, int | None, str | None]]] = defaultdict(list)
        self.by_index: dict[tuple[int, int], list[tuple[int, int | None, int | None, str | None]]] = defaultdict(list)
        self.by_native: dict[tuple[int, str], list[tuple[int, int | None, int | None, str | None]]] = defaultdict(list)
        self.sample_has_native: set[int] = set()
        self.has_ms2_index_file = False

        idx_path = cohort_dir / "ms2_index.parquet"
        if idx_path.is_file():
            self.has_ms2_index_file = True
            tbl = pq.read_table(idx_path)
            sidxs = tbl["sample_index"].to_pylist()
            spec_idxs = tbl["spectrum_index"].to_pylist()
            snums = tbl["scan_number"].to_pylist()
            afids = tbl["aligned_feature_id"].to_pylist()
            nids = (
                tbl["native_id"].to_pylist()
                if "native_id" in tbl.column_names
                else [None] * tbl.num_rows
            )
            for fi, si, sn, afid, nid in zip(sidxs, spec_idxs, snums, afids, nids):
                rec = (int(afid), si, sn, nid)
                if sn is not None:
                    self.by_scan[(int(fi), int(sn))].append(rec)
                if si is not None:
                    self.by_index[(int(fi), int(si))].append(rec)
                if nid is not None:
                    self.sample_has_native.add(int(fi))
                    self.by_native[(int(fi), str(nid))].append(rec)
        else:
            # Graceful fallback for older aligned studies without ms2_index.parquet: best_ms2 only
            ft = pq.read_table(
                cohort_dir / "aligned_features.parquet",
                columns=["aligned_feature_id", "best_ms2_sample_id", "best_ms2_spectrum_index", "best_ms2_scan_number"],
            )
            sid_to_fi = {
                str(sid): int(fi)
                for sid, fi in zip(
                    samples_tbl["sample_id"].to_pylist(),
                    samples_tbl["sample_index"].to_pylist(),
                )
            }
            for afid, bsid, bsi, bsn in zip(
                ft["aligned_feature_id"].to_pylist(),
                ft["best_ms2_sample_id"].to_pylist(),
                ft["best_ms2_spectrum_index"].to_pylist(),
                ft["best_ms2_scan_number"].to_pylist(),
            ):
                if bsid is None or str(bsid) not in sid_to_fi:
                    continue
                fi = sid_to_fi[str(bsid)]
                rec = (int(afid), bsi, bsn, None)
                if bsn is not None:
                    self.by_scan[(fi, int(bsn))].append(rec)
                if bsi is not None:
                    self.by_index[(fi, int(bsi))].append(rec)

    def match_scan(
        self, sample_index: int, parsed: ParsedUSI
    ) -> list[tuple[int, int | None, int | None, str | None]]:
        if parsed.index_flag == "scan":
            assert parsed.index_int is not None
            return list(self.by_scan.get((sample_index, parsed.index_int), ()))
        if parsed.index_flag == "index":
            assert parsed.index_int is not None
            return list(self.by_index.get((sample_index, parsed.index_int), ()))
        # nativeId: exact match first; otherwise resolve single-controller scan=<N> / scanId=<N>
        # ONLY when that scan_number is unique and had no fallback native_id stored.
        exact = self.by_native.get((sample_index, parsed.index_value))
        if exact:
            return list(exact)
        val = parsed.index_value
        if not _MULTI_FUNC_NATIVE_RE.search(val) or (
            "controllerType=0" in val and "scan=" in val
        ):
            sn = _scan_number(val)
            if sn is not None:
                cands = self.by_scan.get((sample_index, int(sn)), ())
                if len(cands) == 1 and cands[0][3] is None:
                    return list(cands)
        return []


def _usi_matches_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("usi", pa.string(), nullable=False),
            pa.field("status", pa.string(), nullable=False),
            pa.field("detail", pa.string(), nullable=True),
            pa.field("cohort_id", pa.string(), nullable=True),
            pa.field("cohort_dir", pa.string(), nullable=True),
            pa.field("aligned_feature_id", pa.int64(), nullable=True),
            pa.field("candidate_feature_ids", pa.list_(pa.int64()), nullable=True),
            pa.field("sample_id", pa.string(), nullable=True),
            pa.field("sample_index", pa.int32(), nullable=True),
            pa.field("source_feature_id", pa.int64(), nullable=True),
            pa.field("scan_number", pa.int64(), nullable=True),
            pa.field("spectrum_index", pa.int32(), nullable=True),
            pa.field("native_id", pa.string(), nullable=True),
            pa.field("is_best_ms2", pa.bool_(), nullable=True),
            pa.field("polarity", pa.string(), nullable=True),
            pa.field("mz", pa.float64(), nullable=True),
            pa.field("rt_seconds", pa.float64(), nullable=True),
            pa.field("quant_reliable", pa.bool_(), nullable=True),
            pa.field("ms1_quant_status", pa.string(), nullable=True),
            pa.field("detected_count", pa.int32(), nullable=True),
            pa.field("detected_rate", pa.float64(), nullable=True),
            pa.field("ms1_detected_count", pa.int32(), nullable=True),
            pa.field("gapfilled_count", pa.int32(), nullable=True),
            pa.field("median_peak_height", pa.float64(), nullable=True),
            pa.field("max_peak_height", pa.float64(), nullable=True),
            pa.field("median_peak_area", pa.float64(), nullable=True),
            pa.field("adduct", pa.string(), nullable=True),
            pa.field("charge", pa.int32(), nullable=True),
            pa.field("ion_group_id", pa.int64(), nullable=True),
            pa.field("annotation_name", pa.string(), nullable=True),
            pa.field("annotation_entropy_similarity", pa.float64(), nullable=True),
            pa.field("annotation_cosine_similarity", pa.float64(), nullable=True),
            pa.field("annotation_inchikey", pa.string(), nullable=True),
            pa.field("stats_p_value", pa.float64(), nullable=True),
            pa.field("stats_q_value", pa.float64(), nullable=True),
            pa.field("stats_log2_fc", pa.float64(), nullable=True),
        ],
        metadata={
            b"masscubex.study_schema": str(STUDY_SCHEMA_VERSION).encode(),
            b"masscubex.table_kind": b"usi_matches",
        },
    )


def _usi_quant_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("cohort_id", pa.string(), nullable=False),
            pa.field("aligned_feature_id", pa.int64(), nullable=False),
            pa.field("sample_index", pa.int32(), nullable=False),
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("source_file", pa.string(), nullable=True),
            pa.field("sample_type", pa.string(), nullable=True),
            pa.field("group", pa.string(), nullable=True),
            pa.field("batch", pa.string(), nullable=True),
            pa.field("injection_order", pa.int64(), nullable=True),
            pa.field("source_feature_id", pa.int64(), nullable=True),
            pa.field("peak_height", pa.float64(), nullable=False),
            pa.field("peak_area", pa.float64(), nullable=True),
            pa.field("norm_intensity", pa.float64(), nullable=True),
            pa.field("status", pa.string(), nullable=False),
            pa.field("ms1_quant_status", pa.string(), nullable=True),
            pa.field("gapfill_snr", pa.float64(), nullable=True),
        ],
        metadata={
            b"masscubex.study_schema": str(STUDY_SCHEMA_VERSION).encode(),
            b"masscubex.table_kind": b"usi_quantification",
        },
    )


@dataclass
class USILookupResult:
    """Result bundle from :func:`lookup_usis`."""

    matches: pa.Table
    quantification: pa.Table | None
    summary: dict[str, Any]

    def match_rows(self) -> list[dict[str, Any]]:
        return self.matches.to_pylist()

    def quant_rows(self) -> list[dict[str, Any]]:
        return self.quantification.to_pylist() if self.quantification is not None else []


def lookup_usis(
    study_dirs: Path | str | Iterable[Path | str],
    usis: Iterable[str],
    *,
    cohort_id: str | None = None,
    include_quant: bool = True,
    include_missing_samples: bool = False,
) -> USILookupResult:
    """Resolve one or more MS/MS USIs to aligned features and cohort-wide quantification."""
    t0 = time.perf_counter()
    usi_list = [str(u) for u in usis]
    cdirs = _discover_all_cohort_dirs(study_dirs, cohort_id=cohort_id)

    # Index sample tables across all target cohorts (fast: only reads tiny samples.parquet)
    cohort_samples_tbl: dict[Path, pa.Table] = {}
    all_refs: list[_SampleRef] = []
    by_basename: dict[str, list[_SampleRef]] = defaultdict(list)
    by_basename_low: dict[str, list[_SampleRef]] = defaultdict(list)
    by_stem: dict[str, list[_SampleRef]] = defaultdict(list)
    by_stem_low: dict[str, list[_SampleRef]] = defaultdict(list)

    for cd in cdirs:
        st = pq.read_table(cd / "samples.parquet")
        cohort_samples_tbl[cd] = st
        sids = st["sample_id"].to_pylist()
        sidxs = st["sample_index"].to_pylist()
        srcs = st["source_file"].to_pylist()
        ftabs = st["feature_table"].to_pylist()
        pols = st["polarity"].to_pylist()
        cids = st["cohort_id"].to_pylist()
        for sid, sidx, src, ftab, pol, cid in zip(sids, sidxs, srcs, ftabs, pols, cids):
            raw_path = str(src) if src else str(ftab)
            norm = _normalize_run_path(raw_path)
            bname = Path(norm).name
            stem = strip_ms_extensions(bname)
            ref = _SampleRef(
                cohort_dir=cd,
                cohort_id=str(cid),
                sample_index=int(sidx),
                sample_id=str(sid),
                polarity=str(pol),
                source_file=None if src is None else str(src),
                norm_source=norm,
                norm_source_no_ext=_strip_run_ext(norm),
                basename=bname,
                stem=stem,
                accessions=frozenset(_extract_repo_accessions(raw_path)),
                phys_key=norm,
            )
            all_refs.append(ref)
            by_basename[bname].append(ref)
            by_basename_low[bname.lower()].append(ref)
            by_stem[stem].append(ref)
            by_stem_low[stem.lower()].append(ref)

    def _match_refs(parsed: ParsedUSI) -> list[_SampleRef]:
        ms_run = parsed.ms_run
        has_dir = "/" in ms_run
        has_ext = _has_ms_extension(ms_run)
        if has_dir:
            suf = "/" + ms_run
            suf_low = suf.lower()
            cands = [r for r in all_refs if r.norm_source == ms_run or r.norm_source.endswith(suf)]
            if not cands:
                cands = [
                    r
                    for r in all_refs
                    if r.norm_source.lower() == ms_run.lower()
                    or r.norm_source.lower().endswith(suf_low)
                ]
            if not cands and not has_ext:
                suf_ne = "/" + ms_run
                suf_ne_low = suf_ne.lower()
                cands = [
                    r
                    for r in all_refs
                    if r.norm_source_no_ext == ms_run
                    or r.norm_source_no_ext.endswith(suf_ne)
                    or r.norm_source_no_ext.lower() == ms_run.lower()
                    or r.norm_source_no_ext.lower().endswith(suf_ne_low)
                ]
        else:
            if has_ext:
                cands = list(by_basename.get(ms_run, ()))
                if not cands:
                    cands = list(by_basename_low.get(ms_run.lower(), ()))
            else:
                cands = list(by_stem.get(ms_run, ()))
                if not cands:
                    cands = list(by_stem_low.get(ms_run.lower(), ()))

        if not cands:
            return []

        usi_acc = _canonical_collection(parsed.collection)
        if usi_acc is not None:
            # Never cross-match across two explicitly conflicting repository accessions
            filtered = [r for r in cands if (not r.accessions) or (usi_acc in r.accessions)]
            cands = filtered
            # If multiple physical files match, prefer those explicitly carrying this accession
            if len({r.phys_key for r in cands}) > 1:
                exact_acc = [r for r in cands if usi_acc in r.accessions]
                if exact_acc:
                    cands = exact_acc
        return cands

    # Lazy MS2 index cache per cohort
    ms2_cache: dict[Path, _CohortMS2Lookup] = {}

    def _get_ms2_lookup(cd: Path) -> _CohortMS2Lookup:
        lu = ms2_cache.get(cd)
        if lu is None:
            lu = _CohortMS2Lookup(cd, cohort_samples_tbl[cd])
            ms2_cache[cd] = lu
        return lu

    # Pass 1: Resolve each USI to (cohort_dir, cohort_id, sample_ref, afid, scan_info)
    raw_outcomes: list[dict[str, Any]] = []
    matched_fids_by_cohort: dict[Path, set[int]] = defaultdict(set)
    matched_obs_keys_by_cohort: dict[Path, set[tuple[int, int]]] = defaultdict(set)

    for u_str in usi_list:
        try:
            parsed = parse_usi(u_str)
        except ValueError as err:
            raw_outcomes.append({"usi": u_str, "status": "invalid_usi", "detail": str(err)})
            continue

        refs = _match_refs(parsed)
        if not refs:
            raw_outcomes.append(
                {
                    "usi": parsed.raw,
                    "status": "unmatched_file",
                    "detail": f"No sample matching {parsed.ms_run!r}",
                }
            )
            continue

        phys_keys = sorted({r.phys_key for r in refs})
        if len(phys_keys) > 1:
            raw_outcomes.append(
                {
                    "usi": parsed.raw,
                    "status": "ambiguous_file",
                    "detail": f"{len(phys_keys)} distinct files match {parsed.ms_run!r}; provide a relative path or collection",
                }
            )
            continue

        # Single physical file (may span 2 polarity slices for polarity-switching runs)
        scan_hits: list[tuple[_SampleRef, int, int | None, int | None, str | None]] = []
        for ref in refs:
            lu = _get_ms2_lookup(ref.cohort_dir)
            for afid, si, sn, nid in lu.match_scan(ref.sample_index, parsed):
                scan_hits.append((ref, afid, si, sn, nid))

        if not scan_hits:
            raw_outcomes.append(
                {
                    "usi": parsed.raw,
                    "status": "unmatched_scan",
                    "detail": f"No MS2 scan matching {parsed.index_flag}:{parsed.index_value} in {refs[0].basename}",
                    "cohort_id": refs[0].cohort_id if len(refs) == 1 else None,
                    "cohort_dir": str(refs[0].cohort_dir) if len(refs) == 1 else None,
                    "sample_id": refs[0].sample_id if len(refs) == 1 else None,
                    "sample_index": refs[0].sample_index if len(refs) == 1 else None,
                }
            )
            continue

        # Deduplicate hits by (cohort_dir, aligned_feature_id)
        uniq_feats: dict[tuple[Path, int], tuple[_SampleRef, int, int | None, int | None, str | None]] = {}
        for item in scan_hits:
            key = (item[0].cohort_dir, item[1])
            if key not in uniq_feats:
                uniq_feats[key] = item

        if len(uniq_feats) > 1:
            cand_ids = sorted({afid for _, afid, _, _, _ in uniq_feats.values()})
            first_ref = scan_hits[0][0]
            raw_outcomes.append(
                {
                    "usi": parsed.raw,
                    "status": "ambiguous_scan",
                    "detail": (
                        f"{len(uniq_feats)} features share {parsed.index_flag}:{parsed.index_value} "
                        "in this file; disambiguate with :index: or :nativeId:"
                    ),
                    "cohort_id": first_ref.cohort_id if len({r.cohort_dir for r, *_ in uniq_feats.values()}) == 1 else None,
                    "cohort_dir": str(first_ref.cohort_dir) if len({r.cohort_dir for r, *_ in uniq_feats.values()}) == 1 else None,
                    "candidate_feature_ids": cand_ids,
                    "sample_id": first_ref.sample_id,
                    "sample_index": first_ref.sample_index,
                }
            )
            continue

        ref, afid, si, sn, nid = next(iter(uniq_feats.values()))
        matched_fids_by_cohort[ref.cohort_dir].add(afid)
        matched_obs_keys_by_cohort[ref.cohort_dir].add((afid, ref.sample_index))
        raw_outcomes.append(
            {
                "usi": parsed.raw,
                "status": "matched",
                "detail": None,
                "cohort_id": ref.cohort_id,
                "cohort_dir": str(ref.cohort_dir),
                "aligned_feature_id": afid,
                "sample_id": ref.sample_id,
                "sample_index": ref.sample_index,
                "scan_number": sn,
                "spectrum_index": si,
                "native_id": nid,
                "_cohort_path": ref.cohort_dir,
            }
        )

    # Pass 2: Hydrate matched feature metadata & per-sample quantification only for touched cohorts
    feat_meta_map: dict[tuple[Path, int], dict[str, Any]] = {}
    obs_meta_map: dict[tuple[Path, int, int], tuple[int | None, str | None]] = {}
    quant_chunks: list[pa.Table] = []

    feat_cols_want = [
        "aligned_feature_id",
        "polarity",
        "mz",
        "rt_seconds",
        "quant_reliable",
        "detected_count",
        "detected_rate",
        "ms1_detected_count",
        "gapfilled_count",
        "median_peak_height",
        "max_peak_height",
        "median_peak_area",
        "best_ms2_sample_id",
        "best_ms2_spectrum_index",
        "best_ms2_scan_number",
        "adduct",
        "charge",
        "ion_group_id",
        "annotation_name",
        "annotation_entropy_similarity",
        "annotation_cosine_similarity",
        "annotation_inchikey",
        "stats_p_value",
        "stats_q_value",
        "stats_log2_fc",
    ]

    for cd, fids_set in matched_fids_by_cohort.items():
        if not fids_set:
            continue
        fids_arr = pa.array(sorted(fids_set), type=pa.int64())

        pf_f = pq.ParquetFile(cd / "aligned_features.parquet")
        avail_f = set(pf_f.schema_arrow.names)
        ft_sub = pf_f.read(columns=[c for c in feat_cols_want if c in avail_f])
        mask_f = pc.is_in(ft_sub["aligned_feature_id"], value_set=fids_arr)
        ft_sub = ft_sub.filter(mask_f)
        for rec in ft_sub.to_pylist():
            feat_meta_map[(cd, int(rec["aligned_feature_id"]))] = rec

        obs_tbl = pq.read_table(cd / "aligned_observations.parquet")
        obs_sub = obs_tbl.filter(pc.is_in(obs_tbl["aligned_feature_id"], value_set=fids_arr))

        # Capture (source_feature_id, ms1_quant_status) for the specific matched observation
        o_afids = obs_sub["aligned_feature_id"].to_pylist()
        o_sidxs = obs_sub["sample_index"].to_pylist()
        o_sfids = obs_sub["source_feature_id"].to_pylist()
        o_qsts = (
            obs_sub["ms1_quant_status"].to_pylist()
            if "ms1_quant_status" in obs_sub.column_names
            else [None] * obs_sub.num_rows
        )
        obs_by_fid_sidx: dict[tuple[int, int], int] = {}
        for pos_o, (af, si, sf, qs) in enumerate(zip(o_afids, o_sidxs, o_sfids, o_qsts)):
            key_o = (int(af), int(si))
            obs_by_fid_sidx[key_o] = pos_o
            if key_o in matched_obs_keys_by_cohort[cd]:
                obs_meta_map[(cd, int(af), int(si))] = (sf, qs)

        if include_quant:
            st = cohort_samples_tbl[cd]
            s_rows = st.to_pylist()
            s_by_idx = {int(r["sample_index"]): r for r in s_rows}
            cid_str = str(s_rows[0]["cohort_id"]) if s_rows else cd.name

            o_h = obs_sub["peak_height"].to_pylist()
            o_area = obs_sub["peak_area"].to_pylist() if "peak_area" in obs_sub.column_names else [None] * obs_sub.num_rows
            o_ni = obs_sub["norm_intensity"].to_pylist() if "norm_intensity" in obs_sub.column_names else [None] * obs_sub.num_rows
            o_st = obs_sub["status"].to_pylist()
            o_snr = obs_sub["gapfill_snr"].to_pylist() if "gapfill_snr" in obs_sub.column_names else [None] * obs_sub.num_rows

            q_cols: dict[str, list[Any]] = {f.name: [] for f in _usi_quant_schema()}
            if include_missing_samples:
                sorted_sidxs = sorted(s_by_idx.keys())
                for af in sorted(fids_set):
                    for si in sorted_sidxs:
                        sr = s_by_idx[si]
                        pos_o = obs_by_fid_sidx.get((af, si))
                        q_cols["cohort_id"].append(cid_str)
                        q_cols["aligned_feature_id"].append(af)
                        q_cols["sample_index"].append(si)
                        q_cols["sample_id"].append(str(sr["sample_id"]))
                        q_cols["source_file"].append(sr.get("source_file"))
                        q_cols["sample_type"].append(sr.get("sample_type"))
                        q_cols["group"].append(sr.get("group"))
                        q_cols["batch"].append(sr.get("batch"))
                        q_cols["injection_order"].append(sr.get("injection_order"))
                        if pos_o is not None:
                            q_cols["source_feature_id"].append(o_sfids[pos_o])
                            q_cols["peak_height"].append(float(o_h[pos_o]))
                            q_cols["peak_area"].append(o_area[pos_o])
                            q_cols["norm_intensity"].append(o_ni[pos_o])
                            q_cols["status"].append(str(o_st[pos_o]))
                            q_cols["ms1_quant_status"].append(o_qsts[pos_o])
                            q_cols["gapfill_snr"].append(o_snr[pos_o])
                        else:
                            q_cols["source_feature_id"].append(None)
                            q_cols["peak_height"].append(0.0)
                            q_cols["peak_area"].append(None)
                            q_cols["norm_intensity"].append(None)
                            q_cols["status"].append("missing")
                            q_cols["ms1_quant_status"].append(None)
                            q_cols["gapfill_snr"].append(None)
            else:
                for pos_o in range(obs_sub.num_rows):
                    si = int(o_sidxs[pos_o])
                    sr = s_by_idx.get(si, {})
                    q_cols["cohort_id"].append(cid_str)
                    q_cols["aligned_feature_id"].append(int(o_afids[pos_o]))
                    q_cols["sample_index"].append(si)
                    q_cols["sample_id"].append(str(sr.get("sample_id", "")))
                    q_cols["source_file"].append(sr.get("source_file"))
                    q_cols["sample_type"].append(sr.get("sample_type"))
                    q_cols["group"].append(sr.get("group"))
                    q_cols["batch"].append(sr.get("batch"))
                    q_cols["injection_order"].append(sr.get("injection_order"))
                    q_cols["source_feature_id"].append(o_sfids[pos_o])
                    q_cols["peak_height"].append(float(o_h[pos_o]))
                    q_cols["peak_area"].append(o_area[pos_o])
                    q_cols["norm_intensity"].append(o_ni[pos_o])
                    q_cols["status"].append(str(o_st[pos_o]))
                    q_cols["ms1_quant_status"].append(o_qsts[pos_o])
                    q_cols["gapfill_snr"].append(o_snr[pos_o])
            if q_cols["aligned_feature_id"]:
                quant_chunks.append(
                    pa.Table.from_pydict(q_cols, schema=_usi_quant_schema())
                )

    # Assemble matches table in exact input USI order
    m_schema = _usi_matches_schema()
    m_cols: dict[str, list[Any]] = {f.name: [] for f in m_schema}
    status_counts: Counter = Counter()

    for out in raw_outcomes:
        st_name = out["status"]
        status_counts[st_name] += 1
        cd_p = out.get("_cohort_path")
        afid = out.get("aligned_feature_id")
        fmeta = feat_meta_map.get((cd_p, afid), {}) if (cd_p is not None and afid is not None) else {}
        ometa = (
            obs_meta_map.get((cd_p, afid, out["sample_index"]), (None, None))
            if (cd_p is not None and afid is not None and out.get("sample_index") is not None)
            else (None, None)
        )
        is_best: bool | None = None
        if st_name == "matched" and fmeta:
            bsid = fmeta.get("best_ms2_sample_id")
            bsi = fmeta.get("best_ms2_spectrum_index")
            bsn = fmeta.get("best_ms2_scan_number")
            if bsid == out.get("sample_id"):
                if bsi is not None and out.get("spectrum_index") is not None:
                    is_best = int(bsi) == int(out["spectrum_index"])
                elif bsn is not None and out.get("scan_number") is not None:
                    is_best = int(bsn) == int(out["scan_number"])
                else:
                    is_best = False
            else:
                is_best = False

        m_cols["usi"].append(out["usi"])
        m_cols["status"].append(st_name)
        m_cols["detail"].append(out.get("detail"))
        m_cols["cohort_id"].append(out.get("cohort_id"))
        m_cols["cohort_dir"].append(out.get("cohort_dir"))
        m_cols["aligned_feature_id"].append(afid)
        m_cols["candidate_feature_ids"].append(out.get("candidate_feature_ids"))
        m_cols["sample_id"].append(out.get("sample_id"))
        m_cols["sample_index"].append(out.get("sample_index"))
        m_cols["source_feature_id"].append(ometa[0])
        m_cols["scan_number"].append(out.get("scan_number"))
        m_cols["spectrum_index"].append(out.get("spectrum_index"))
        m_cols["native_id"].append(out.get("native_id"))
        m_cols["is_best_ms2"].append(is_best)
        m_cols["polarity"].append(fmeta.get("polarity"))
        m_cols["mz"].append(fmeta.get("mz"))
        m_cols["rt_seconds"].append(fmeta.get("rt_seconds"))
        m_cols["quant_reliable"].append(fmeta.get("quant_reliable"))
        m_cols["ms1_quant_status"].append(ometa[1])
        m_cols["detected_count"].append(fmeta.get("detected_count"))
        m_cols["detected_rate"].append(fmeta.get("detected_rate"))
        m_cols["ms1_detected_count"].append(fmeta.get("ms1_detected_count"))
        m_cols["gapfilled_count"].append(fmeta.get("gapfilled_count"))
        m_cols["median_peak_height"].append(fmeta.get("median_peak_height"))
        m_cols["max_peak_height"].append(fmeta.get("max_peak_height"))
        m_cols["median_peak_area"].append(fmeta.get("median_peak_area"))
        m_cols["adduct"].append(fmeta.get("adduct"))
        m_cols["charge"].append(fmeta.get("charge"))
        m_cols["ion_group_id"].append(fmeta.get("ion_group_id"))
        m_cols["annotation_name"].append(fmeta.get("annotation_name"))
        m_cols["annotation_entropy_similarity"].append(fmeta.get("annotation_entropy_similarity"))
        m_cols["annotation_cosine_similarity"].append(fmeta.get("annotation_cosine_similarity"))
        m_cols["annotation_inchikey"].append(fmeta.get("annotation_inchikey"))
        m_cols["stats_p_value"].append(fmeta.get("stats_p_value"))
        m_cols["stats_q_value"].append(fmeta.get("stats_q_value"))
        m_cols["stats_log2_fc"].append(fmeta.get("stats_log2_fc"))

    matches_tbl = pa.Table.from_pydict(m_cols, schema=m_schema)
    quant_tbl: pa.Table | None = None
    if include_quant:
        quant_tbl = (
            pa.concat_tables(quant_chunks)
            if quant_chunks
            else pa.Table.from_pydict({f.name: [] for f in _usi_quant_schema()}, schema=_usi_quant_schema())
        )

    elapsed = time.perf_counter() - t0
    summary = {
        "total_usis": len(usi_list),
        "matched": int(status_counts["matched"]),
        "unique_matched_features": sum(len(s) for s in matched_fids_by_cohort.values()),
        "unmatched_file": int(status_counts["unmatched_file"]),
        "unmatched_scan": int(status_counts["unmatched_scan"]),
        "ambiguous_file": int(status_counts["ambiguous_file"]),
        "ambiguous_scan": int(status_counts["ambiguous_scan"]),
        "invalid_usi": int(status_counts["invalid_usi"]),
        "cohorts_searched": len(cdirs),
        "quant_rows": int(quant_tbl.num_rows) if quant_tbl is not None else 0,
        "elapsed_seconds": round(elapsed, 4),
    }
    return USILookupResult(matches=matches_tbl, quantification=quant_tbl, summary=summary)


def _write_table_tsv(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = table.column_names
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(cols)
        for row in table.to_pylist():
            out_row = []
            for c in cols:
                v = row[c]
                if v is None:
                    out_row.append("")
                elif isinstance(v, (list, dict)):
                    out_row.append(json.dumps(v, separators=(",", ":"), allow_nan=False))
                else:
                    out_row.append(v)
            writer.writerow(out_row)


def write_usi_lookup(
    result: USILookupResult,
    output_dir: Path | str,
    *,
    output_format: str = "parquet",
) -> dict[str, Any]:
    """Write USI lookup matches, quantification table, and JSON summary to ``output_dir``."""
    if output_format not in {"parquet", "tsv"}:
        raise ValueError("output_format must be 'parquet' or 'tsv'")
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "parquet" if output_format == "parquet" else "tsv"
    m_path = out_dir / f"usi_matches.{ext}"
    q_path = out_dir / f"usi_quantification.{ext}" if result.quantification is not None else None

    if output_format == "parquet":
        write_parquet_atomic(m_path, result.matches)
        if q_path is not None and result.quantification is not None:
            write_parquet_atomic(q_path, result.quantification)
    else:
        _write_table_tsv(m_path, result.matches)
        if q_path is not None and result.quantification is not None:
            _write_table_tsv(q_path, result.quantification)

    payload = {
        **result.summary,
        "matches_path": str(m_path),
        "quantification_path": str(q_path) if q_path is not None else None,
    }
    write_json_atomic(out_dir / "usi_lookup_summary.json", payload)
    return payload
