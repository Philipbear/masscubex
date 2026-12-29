"""Compact Zstd Parquet & JSON I/O and verified sample-table loading for study workflows.

All study-level outputs use minimal, self-describing Zstd Parquet tables plus
JSON metadata (zero pickle, zero MSP export, zero default TSV/PNG bloat).
Sample roles (sample/qc/blank/group/batch/injection_order) are NEVER guessed
from filenames; they are populated strictly from an explicitly supplied
``sample_table``.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .native_pipeline import _get_native, native_available

STUDY_SCHEMA_VERSION = 1
ROW_GROUP_SIZE = 32768
VALID_SAMPLE_TYPES = frozenset({"sample", "qc", "blank", "standard"})
UNQUANTIFIED_MS1_STATUSES = frozenset(
    {
        "poor_ms1_peak",
        "persistent_bleed",
        "no_ms1_signal",
        "no_local_ms1_signal",
        "no_local_peak",
        "imputed_noise",
        "sampling_limit",
        "ambiguous_polarity",
        "no_ms1_scans",
    }
)


def normalize_polarity_str(raw: Any) -> str:
    """Normalize polarity labels identically across cohorting, alignment, and ion networking."""
    s = str(raw or "unknown").strip().lower()
    if s in {"positive", "pos", "+", "+1", "1+", "p"}:
        return "positive"
    if s in {"negative", "neg", "-", "-1", "1-", "n"}:
        return "negative"
    return "unknown"


def arrow_dict_encode_safe(col: pa.Array | pa.ChunkedArray) -> tuple[list[Any], np.ndarray]:
    """Dictionary-encode an Arrow string column safely, mapping nulls to index ``-1`` (int32).

    Prevents ``indices.to_numpy()`` from upcasting nullable int32 indices to float64 with NaN.
    """
    import pyarrow.compute as pc

    enc = (
        col.combine_chunks()
        if pa.types.is_dictionary(col.type)
        else col.dictionary_encode().combine_chunks()
    )
    vals = enc.dictionary.to_pylist()
    if enc.indices.null_count > 0:
        idx = pc.fill_null(enc.indices, -1).to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    else:
        idx = enc.indices.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    return vals, idx


def study_threads(max_threads: int = 8) -> int:
    """Resolve worker thread count for in-process C++17 Stage 2 kernels."""
    raw = os.environ.get("MASSCUBEX_STUDY_THREADS", "").strip()
    if raw:
        try:
            return max(1, min(32, int(raw)))
        except ValueError:
            pass
    return max(1, min(max_threads, os.cpu_count() or 1))


def samples_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("sample_index", pa.int32(), nullable=False),
            pa.field("source_file", pa.string(), nullable=True),
            pa.field("feature_table", pa.string(), nullable=False),
            pa.field("polarity", pa.string(), nullable=False),
            pa.field("cohort_id", pa.string(), nullable=False),
            pa.field("vendor", pa.string(), nullable=True),
            pa.field("instrument_model", pa.string(), nullable=True),
            pa.field("acquisition_mode", pa.string(), nullable=True),
            pa.field("n_input_features", pa.int64(), nullable=False),
            pa.field("n_aligned_features", pa.int64(), nullable=False),
            pa.field("rt_min_seconds", pa.float64(), nullable=True),
            pa.field("rt_max_seconds", pa.float64(), nullable=True),
            pa.field("mz_min", pa.float64(), nullable=True),
            pa.field("mz_max", pa.float64(), nullable=True),
            pa.field("rt_warp_applied", pa.bool_(), nullable=False),
            pa.field("rt_warp_anchors", pa.int32(), nullable=False),
            pa.field("rt_warp_mae_before", pa.float64(), nullable=True),
            pa.field("rt_warp_mae_after", pa.float64(), nullable=True),
            pa.field("sample_type", pa.string(), nullable=True),
            pa.field("group", pa.string(), nullable=True),
            pa.field("batch", pa.string(), nullable=True),
            pa.field("injection_order", pa.int64(), nullable=True),
            pa.field("metadata_confidence", pa.float64(), nullable=True),
            pa.field("metadata_evidence", pa.string(), nullable=True),
            pa.field("norm_method", pa.string(), nullable=True),
            pa.field("norm_factor", pa.float64(), nullable=True),
            pa.field("norm_status", pa.string(), nullable=True),
            pa.field("pca_pc1", pa.float64(), nullable=True),
            pa.field("pca_pc2", pa.float64(), nullable=True),
            pa.field("pca_pc3", pa.float64(), nullable=True),
            pa.field("pca_pc4", pa.float64(), nullable=True),
            pa.field("pca_pc5", pa.float64(), nullable=True),
        ],
        metadata={
            b"masscubex.study_schema": str(STUDY_SCHEMA_VERSION).encode(),
            b"masscubex.table_kind": b"samples",
        },
    )


def aligned_features_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("aligned_feature_id", pa.int64(), nullable=False),
            pa.field("polarity", pa.string(), nullable=False),
            pa.field("mz", pa.float64(), nullable=False),
            pa.field("rt_seconds", pa.float64(), nullable=False),
            pa.field("rt_start_seconds", pa.float64(), nullable=False),
            pa.field("rt_end_seconds", pa.float64(), nullable=False),
            pa.field("fwhm_seconds", pa.float64(), nullable=True),
            pa.field("detected_count", pa.int32(), nullable=False),
            pa.field("detected_rate", pa.float64(), nullable=False),
            pa.field("ms1_detected_count", pa.int32(), nullable=True),
            pa.field("quant_reliable", pa.bool_(), nullable=True),
            pa.field("gapfilled_count", pa.int32(), nullable=False),
            pa.field("median_peak_height", pa.float64(), nullable=True),
            pa.field("max_peak_height", pa.float64(), nullable=True),
            pa.field("median_peak_area", pa.float64(), nullable=True),
            pa.field("ms2_sample_count", pa.int32(), nullable=False),
            pa.field("best_ms2_sample_id", pa.string(), nullable=True),
            pa.field("best_ms2_spectrum_index", pa.int64(), nullable=True),
            pa.field("best_ms2_scan_number", pa.int64(), nullable=True),
            pa.field("best_ms2_precursor_mz", pa.float64(), nullable=True),
            pa.field("best_ms2_peak_count", pa.int32(), nullable=True),
            pa.field("best_ms2_fragment_intensity", pa.float64(), nullable=True),
            pa.field("best_ms2_precursor_purity", pa.float64(), nullable=True),
            pa.field("ion_group_id", pa.int64(), nullable=True),
            pa.field("adduct", pa.string(), nullable=True),
            pa.field("adduct_evidence", pa.string(), nullable=True),
            pa.field("charge", pa.int32(), nullable=True),
            pa.field("neutral_mass", pa.float64(), nullable=True),
            pa.field("is_isotope", pa.bool_(), nullable=False),
            pa.field("isotope_state", pa.string(), nullable=True),
            pa.field("is_in_source_fragment", pa.bool_(), nullable=False),
            pa.field("parent_aligned_feature_id", pa.int64(), nullable=True),
            pa.field("ion_relation", pa.string(), nullable=True),
            pa.field("ion_group_confidence", pa.float64(), nullable=True),
            pa.field("blank_fold_change", pa.float64(), nullable=True),
            pa.field("qc_n", pa.int32(), nullable=True),
            pa.field("qc_rsd_before", pa.float64(), nullable=True),
            pa.field("qc_rsd_after", pa.float64(), nullable=True),
            pa.field("rlsc_applied", pa.bool_(), nullable=True),
            pa.field("annotation_name", pa.string(), nullable=True),
            pa.field("annotation_search_mode", pa.string(), nullable=True),
            pa.field("annotation_entropy_similarity", pa.float64(), nullable=True),
            pa.field("annotation_cosine_similarity", pa.float64(), nullable=True),
            pa.field("annotation_matched_peaks", pa.int32(), nullable=True),
            pa.field("annotation_precursor_mz_diff", pa.float64(), nullable=True),
            pa.field("annotation_adduct", pa.string(), nullable=True),
            pa.field("annotation_formula", pa.string(), nullable=True),
            pa.field("annotation_inchikey", pa.string(), nullable=True),
            pa.field("annotation_smiles", pa.string(), nullable=True),
            pa.field("annotation_library_id", pa.string(), nullable=True),
            pa.field("stats_test", pa.string(), nullable=True),
            pa.field("stats_p_value", pa.float64(), nullable=True),
            pa.field("stats_q_value", pa.float64(), nullable=True),
            pa.field("stats_nonparam_test", pa.string(), nullable=True),
            pa.field("stats_nonparam_p_value", pa.float64(), nullable=True),
            pa.field("stats_nonparam_q_value", pa.float64(), nullable=True),
            pa.field("stats_log2_fc", pa.float64(), nullable=True),
        ],
        metadata={
            b"masscubex.study_schema": str(STUDY_SCHEMA_VERSION).encode(),
            b"masscubex.table_kind": b"aligned_features",
            b"masscubex.retention_time_unit": b"second",
            b"masscubex.peak_area_unit": b"intensity * second",
        },
    )


def aligned_observations_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("aligned_feature_id", pa.int64(), nullable=False),
            pa.field("sample_index", pa.int32(), nullable=False),
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("source_feature_id", pa.int64(), nullable=True),
            pa.field("mz", pa.float64(), nullable=False),
            pa.field("rt_raw_seconds", pa.float64(), nullable=False),
            pa.field("rt_corrected_seconds", pa.float64(), nullable=False),
            pa.field("peak_height", pa.float64(), nullable=False),
            pa.field("peak_area", pa.float64(), nullable=True),
            pa.field("status", pa.string(), nullable=False),
            pa.field("ms1_quant_status", pa.string(), nullable=True),
            pa.field("gapfill_snr", pa.float64(), nullable=True),
            pa.field("norm_intensity", pa.float64(), nullable=True),
        ],
        metadata={
            b"masscubex.study_schema": str(STUDY_SCHEMA_VERSION).encode(),
            b"masscubex.table_kind": b"aligned_observations",
            b"masscubex.retention_time_unit": b"second",
            b"masscubex.peak_area_unit": b"intensity * second",
        },
    )


def ms2_index_schema(*, include_native_id: bool = False) -> pa.Schema:
    """Ultra-compact reverse index mapping every MS2 scan in a cohort to its aligned feature."""
    fields = [
        pa.field("sample_index", pa.int32(), nullable=False),
        pa.field("spectrum_index", pa.int32(), nullable=True),
        pa.field("scan_number", pa.int64(), nullable=True),
        pa.field("aligned_feature_id", pa.int64(), nullable=False),
    ]
    if include_native_id:
        fields.append(pa.field("native_id", pa.string(), nullable=True))
    return pa.schema(
        fields,
        metadata={
            b"masscubex.study_schema": str(STUDY_SCHEMA_VERSION).encode(),
            b"masscubex.table_kind": b"ms2_index",
        },
    )


def write_ms2_index_atomic(path: Path, table: pa.Table) -> None:
    """Write ``ms2_index.parquet`` atomically with Parquet v2 DELTA_BINARY_PACKED + Zstd-6."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dict_cols = ["sample_index"]
    if "native_id" in table.column_names:
        dict_cols.append("native_id")
    col_enc = {
        "spectrum_index": "DELTA_BINARY_PACKED",
        "scan_number": "DELTA_BINARY_PACKED",
        "aligned_feature_id": "DELTA_BINARY_PACKED",
    }
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix="." + path.name + ".",
            suffix=".partial",
            delete=False,
        ) as stream:
            tmp = Path(stream.name)
        pq.write_table(
            table,
            tmp,
            compression="zstd",
            compression_level=6,
            data_page_version="2.0",
            use_dictionary=dict_cols,
            column_encoding=col_enc,
            row_group_size=65536,
        )
        with open(tmp, "r+b" if os.name == "nt" else "rb") as fd:
            os.fsync(fd.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def write_parquet_atomic(path: Path, table: pa.Table) -> None:
    """Write a Zstd Parquet table atomically via temp file + fsync + replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    str_cols = [field.name for field in table.schema if pa.types.is_string(field.type)]
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix="." + path.name + ".",
            suffix=".partial",
            delete=False,
        ) as stream:
            tmp = Path(stream.name)
        pq.write_table(
            table,
            tmp,
            compression="zstd",
            compression_level=3,
            use_dictionary=str_cols,
            row_group_size=ROW_GROUP_SIZE,
        )
        with open(tmp, "r+b" if os.name == "nt" else "rb") as fd:
            os.fsync(fd.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write strict JSON (rejecting NaN/Inf) atomically via temp file + fsync + replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix="." + path.name + ".",
            suffix=".partial",
            delete=False,
        ) as stream:
            tmp = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_feature_sidecar(table_path: Path | str) -> dict[str, Any]:
    """Read a Stage 1 feature table's JSON sidecar.

    Supports both standard ``masscubex extract`` sidecars
    (``<table_path>.json``) and archive bundle sidecars
    (``<prefix>.metadata.json`` alongside ``<prefix>.parquet``).
    """
    p = Path(table_path)
    candidates = [Path(str(p) + ".json")]
    if p.suffix.lower() in {".parquet", ".tsv"}:
        candidates.append(p.with_suffix(".metadata.json"))
    for sidecar in candidates:
        if sidecar.is_file():
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
    return {}


def resolve_raw_file(
    source_file: str | None,
    *,
    raw_root: Path | str | None = None,
    raw_dir: Path | str | None = None,
) -> Path | None:
    """Resolve a raw mzML/mzXML file path against optional archive root or flat directory.

    Checks in order:
    1. ``source_file`` directly if it exists on disk.
    2. ``raw_root / source_file`` (when ``source_file`` is relative) and ``raw_root / basename``.
    3. ``raw_dir / source_file`` (when ``source_file`` is relative) and ``raw_dir / basename``.
    """
    if not source_file:
        return None
    p = Path(source_file)
    if p.is_file():
        return p
    norm_parts = Path(source_file.replace("\\", "/")).parts
    for base in (raw_root, raw_dir):
        if base is None:
            continue
        base_p = Path(base)
        if not p.is_absolute():
            cand = base_p / p
            if cand.is_file():
                return cand
        elif len(norm_parts) >= 2:
            # Try relocated relative suffixes (deepest suffix first, e.g. "batch1/QC.mzML")
            start_i = 1 if norm_parts[0] in {"/", "\\"} or norm_parts[0].endswith(":") else 0
            for i in range(start_i + 1, len(norm_parts)):
                cand = base_p.joinpath(*norm_parts[i:])
                if cand.is_file():
                    return cand
        alt = base_p / p.name
        if alt.is_file():
            return alt
    return None


def extract_source_file_from_sidecar(
    sidecar: dict[str, Any],
    *,
    raw_root: Path | str | None = None,
) -> str | None:
    """Extract permanent raw source path from a standard or archive JSON sidecar.

    Prefers ``archive_source.relative_path`` (avoiding deleted scratch temp paths in
    ``input.path`` when reading public-repository archive bundles), resolving against
    ``raw_root`` when provided and present on disk.
    """
    arch = sidecar.get("archive_source")
    if not isinstance(arch, dict):
        arch = sidecar.get("source") if isinstance(sidecar.get("source"), dict) else None
    if isinstance(arch, dict):
        rel = arch.get("relative_path")
        if rel:
            rel_s = str(rel).strip()
            if rel_s:
                resolved = resolve_raw_file(rel_s, raw_root=raw_root)
                return str(resolved.resolve()) if resolved is not None else rel_s
        apath = arch.get("path")
        if apath:
            ap_s = str(apath).strip()
            if ap_s:
                resolved = resolve_raw_file(ap_s, raw_root=raw_root)
                return str(resolved.resolve()) if resolved is not None else ap_s

    inp = sidecar.get("input")
    if isinstance(inp, dict) and inp.get("path"):
        inp_s = str(inp["path"]).strip()
        if inp_s:
            resolved = resolve_raw_file(inp_s, raw_root=raw_root)
            return str(resolved.resolve()) if resolved is not None else inp_s
    return None


def _as_schema_array(val: Any, dtype: pa.DataType) -> pa.Array | pa.ChunkedArray:
    """Accept an existing Arrow array/chunked array directly or convert sequence/NumPy array."""
    if isinstance(val, (pa.Array, pa.ChunkedArray)):
        return val if val.type == dtype else val.cast(dtype)
    return pa.array(val, type=dtype)


def table_from_columns(columns: dict[str, Any], schema: pa.Schema) -> pa.Table:
    """Build an Arrow table conforming strictly to ``schema`` (filling absent nullable columns)."""
    n = None
    for val in columns.values():
        n = len(val)
        break
    if n is None:
        n = 0
    arrays = []
    for field in schema:
        if field.name in columns:
            arr = _as_schema_array(columns[field.name], field.type)
        elif field.nullable:
            arr = pa.nulls(n, type=field.type)
        else:
            raise ValueError(f"Missing required non-nullable column: {field.name}")
        arrays.append(arr)
    return pa.Table.from_arrays(arrays, schema=schema)


def update_parquet_columns(
    path: Path,
    updates: dict[str, Any],
    schema: pa.Schema,
    *,
    table: pa.Table | None = None,
) -> pa.Table:
    """Replace or add columns in an existing study Parquet file atomically."""
    tbl = table if table is not None else pq.read_table(path)
    n = tbl.num_rows
    existing = {name: tbl.column(name) for name in tbl.column_names}
    arrays = []
    for field in schema:
        if field.name in updates:
            arrays.append(_as_schema_array(updates[field.name], field.type))
        elif field.name in existing:
            col = existing[field.name]
            if col.type != field.type:
                col = col.cast(field.type)
            arrays.append(col)
        elif field.nullable:
            arrays.append(pa.nulls(n, type=field.type))
        else:
            raise ValueError(f"Missing required non-nullable column: {field.name}")
    new_tbl = pa.Table.from_arrays(arrays, schema=schema)
    write_parquet_atomic(path, new_tbl)
    return new_tbl


def discover_cohort_dirs(study_dir: Path, cohort_id: str | None = None) -> list[Path]:
    """Locate one or more cohort directories under ``study_dir``.

    Supports both single-cohort layouts (``study_dir/aligned_features.parquet``)
    and multi-cohort layouts (``study_dir/cohorts.json`` + ``study_dir/cohorts/<id>/``).
    """
    study_dir = Path(study_dir).resolve()
    if (study_dir / "aligned_features.parquet").is_file():
        if cohort_id is not None:
            meta_path = study_dir / "workflow_metadata.json"
            if meta_path.is_file():
                meta = read_json(meta_path)
                cid = meta.get("cohort", {}).get("cohort_id")
                if cid and cid != cohort_id:
                    raise ValueError(f"Cohort {cohort_id!r} not found in {study_dir} (has {cid!r})")
        return [study_dir]
    manifest = study_dir / "cohorts.json"
    if manifest.is_file():
        data = read_json(manifest)
        dirs = []
        for entry in data.get("cohorts", []):
            cid = entry.get("cohort_id")
            rel = entry.get("relative_dir")
            if not rel:
                continue
            cdir = (study_dir / rel).resolve()
            if cohort_id is not None and cid != cohort_id:
                continue
            if (cdir / "aligned_features.parquet").is_file():
                dirs.append(cdir)
        if not dirs:
            raise ValueError(
                f"No matching cohort directories found in {study_dir}"
                + (f" for cohort_id={cohort_id!r}" if cohort_id else "")
            )
        return dirs
    raise ValueError(
        f"Not a MassCubeX study directory (missing aligned_features.parquet or cohorts.json): {study_dir}"
    )


def strip_ms_extensions(name: str) -> str:
    """Strip common mass-spectrometry and feature-table suffixes deterministically."""
    s = name
    for suffix in (
        ".features.parquet",
        ".features.tsv",
        ".parquet",
        ".tsv",
        ".mzml.gz",
        ".mzxml.gz",
        ".mzml",
        ".mzxml",
    ):
        if s.lower().endswith(suffix):
            s = s[: -len(suffix)]
    # Also strip trailing 32-hex path hash added by output_for() when present
    parts = s.rsplit(".", 1)
    if len(parts) == 2 and len(parts[1]) == 32 and all(c in "0123456789abcdef" for c in parts[1]):
        s = parts[0]
        for suffix in (".mzml.gz", ".mzxml.gz", ".mzml", ".mzxml"):
            if s.lower().endswith(suffix):
                s = s[: -len(suffix)]
    return s


def make_sample_ids(source_paths: list[str], table_paths: list[Path]) -> list[str]:
    """Generate clean, unique, deterministic sample IDs without colliding stems."""
    stems = []
    for src, tbl in zip(source_paths, table_paths):
        base = Path(src).name if src else tbl.name
        stems.append(strip_ms_extensions(base) or tbl.stem)
    counts: dict[str, int] = {}
    for st in stems:
        counts[st] = counts.get(st, 0) + 1
    result = []
    seen: set[str] = set()
    for st, src, tbl in zip(stems, source_paths, table_paths):
        if counts[st] == 1 and st not in seen:
            sid = st
        else:
            key = (src or str(tbl)).encode("utf-8", errors="surrogateescape")
            digest = hashlib.sha256(key).hexdigest()[:8]
            sid = f"{st}_{digest}"
            idx = 2
            while sid in seen:
                sid = f"{st}_{digest}_{idx}"
                idx += 1
        seen.add(sid)
        result.append(sid)
    return result


@dataclass(frozen=True)
class SampleMetadataRow:
    key: str
    sample_type: str | None = None
    group: str | None = None
    batch: str | None = None
    injection_order: int | None = None
    cohort: str | None = None
    confidence: float | None = None
    evidence: str | None = None


def _parse_optional_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _parse_optional_int(val: Any, col: str) -> int | None:
    s = _parse_optional_str(val)
    if s is None:
        return None
    try:
        f = float(s)
    except ValueError as err:
        raise ValueError(f"Invalid integer in sample_table column {col!r}: {val!r}") from err
    if not math.isfinite(f) or f != int(f):
        raise ValueError(f"Non-integer value in sample_table column {col!r}: {val!r}")
    return int(f)


def _parse_optional_float(val: Any, col: str) -> float | None:
    s = _parse_optional_str(val)
    if s is None:
        return None
    try:
        f = float(s)
    except ValueError as err:
        raise ValueError(f"Invalid number in sample_table column {col!r}: {val!r}") from err
    if not math.isfinite(f):
        raise ValueError(f"Non-finite number in sample_table column {col!r}: {val!r}")
    return f


def load_sample_table(
    path: Path | str,
    *,
    min_confidence: float = 0.8,
) -> dict[str, SampleMetadataRow]:
    """Load and validate an explicit sample_table (.csv, .tsv, or .parquet).

    Accepts key column ``sample_id``, ``filename``, or ``source_file``.
    Optional columns: ``sample_type`` (sample|qc|blank|standard), ``group``,
    ``batch``, ``injection_order``, ``cohort``, ``confidence``, ``evidence``.
    Rows whose ``confidence`` is explicitly below ``min_confidence`` are marked
    unverified (``sample_type`` and ``group`` cleared to None).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"sample_table not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        rows_raw = pq.read_table(path).to_pylist()
    elif suffix in {".tsv", ".txt"}:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows_raw = list(csv.DictReader(stream, delimiter="\t"))
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows_raw = list(csv.DictReader(stream))
    else:
        raise ValueError(f"Unsupported sample_table format (use .csv, .tsv, or .parquet): {path}")

    if not rows_raw:
        return {}
    cols = {str(k).strip().lower(): k for k in rows_raw[0].keys() if k is not None}
    key_col = None
    for cand in ("sample_id", "filename", "file", "source_file", "sample"):
        if cand in cols:
            key_col = cols[cand]
            break
    if key_col is None:
        raise ValueError(
            "sample_table must include one of: sample_id, filename, source_file, sample"
        )

    def get(row: dict[str, Any], name: str) -> Any:
        orig = cols.get(name)
        return row.get(orig) if orig is not None else None

    exact_lookup: dict[str, SampleMetadataRow] = {}
    fallback_lookup: dict[str, SampleMetadataRow | None] = {}
    for row in rows_raw:
        raw_key = _parse_optional_str(row.get(key_col))
        if not raw_key:
            continue
        conf = _parse_optional_float(get(row, "confidence"), "confidence")
        if conf is not None and not (0.0 <= conf <= 1.0):
            raise ValueError(f"sample_table confidence must be in [0, 1], got {conf}")
        stype = _parse_optional_str(get(row, "sample_type"))
        if stype is not None:
            stype = stype.lower()
            if stype not in VALID_SAMPLE_TYPES:
                raise ValueError(
                    f"Invalid sample_type {stype!r} for {raw_key!r}; "
                    f"expected one of {sorted(VALID_SAMPLE_TYPES)}"
                )
        group = _parse_optional_str(get(row, "group"))
        batch = _parse_optional_str(get(row, "batch"))
        order = _parse_optional_int(get(row, "injection_order"), "injection_order")
        cohort = _parse_optional_str(get(row, "cohort"))
        evidence = _parse_optional_str(get(row, "evidence"))

        if conf is not None and conf < min_confidence:
            # Unverified low-confidence label: do not treat as verified QC/blank/group/cohort
            stype = None
            group = None
            cohort = None

        rec = SampleMetadataRow(
            key=raw_key,
            sample_type=stype,
            group=group,
            batch=batch,
            injection_order=order,
            cohort=cohort,
            confidence=conf,
            evidence=evidence,
        )
        # Exact key collisions with conflicting metadata are always an error
        if raw_key in exact_lookup and exact_lookup[raw_key] != rec:
            raise ValueError(
                f"Ambiguous duplicate sample_table key {raw_key!r} matching both "
                f"{exact_lookup[raw_key].key!r} and {rec.key!r}"
            )
        exact_lookup[raw_key] = rec
        norm_rel = raw_key.replace("\\", "/")
        if norm_rel != raw_key:
            if norm_rel in exact_lookup and exact_lookup[norm_rel] != rec:
                raise ValueError(
                    f"Ambiguous duplicate sample_table key {norm_rel!r} matching both "
                    f"{exact_lookup[norm_rel].key!r} and {rec.key!r}"
                )
            exact_lookup[norm_rel] = rec

        # Derived fallback keys (basename & stripped stem): suppress if ambiguous across subdirs
        derived: list[str] = []
        base = Path(raw_key).name
        if base and base != raw_key:
            derived.append(base)
        stem = strip_ms_extensions(base)
        if stem and stem != raw_key and stem not in derived:
            derived.append(stem)
        for dk in derived:
            if dk not in fallback_lookup:
                fallback_lookup[dk] = rec
            elif fallback_lookup[dk] is not None and fallback_lookup[dk] != rec:
                fallback_lookup[dk] = None

    lookup: dict[str, SampleMetadataRow] = dict(exact_lookup)
    for dk, rec in fallback_lookup.items():
        if rec is not None and dk not in lookup:
            lookup[dk] = rec
    return lookup


def match_sample_metadata(
    sample_id: str,
    source_file: str | None,
    feature_table: str | None,
    lookup: dict[str, SampleMetadataRow] | None,
) -> SampleMetadataRow | None:
    """Resolve explicit sample_table row for a sample using exact keys or unique path suffix."""
    if not lookup:
        return None
    candidates = [sample_id]
    if source_file:
        candidates.append(source_file)
        candidates.append(source_file.replace("\\", "/"))
        candidates.append(Path(source_file).name)
        candidates.append(strip_ms_extensions(Path(source_file).name))
    if feature_table:
        candidates.append(feature_table)
        candidates.append(feature_table.replace("\\", "/"))
        candidates.append(Path(feature_table).name)
        candidates.append(strip_ms_extensions(Path(feature_table).name))
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]

    # Unambiguous relative-path suffix match (e.g., "batch1/QC_01.mzML" -> "/abs/batch1/QC_01.features.parquet")
    def _norm_parts_stem(raw_p: str) -> tuple[str, ...]:
        parts = Path(raw_p.replace("\\", "/")).parts
        if not parts:
            return ()
        return (*parts[:-1], strip_ms_extensions(parts[-1]))

    for pstr in (source_file, feature_table):
        if not pstr:
            continue
        p_parts = Path(pstr.replace("\\", "/")).parts
        p_stem_parts = _norm_parts_stem(pstr)
        if len(p_parts) < 2:
            continue
        suffix_hits: list[SampleMetadataRow] = []
        seen_recs: set[str] = set()
        for k, rec in lookup.items():
            if "/" not in k and "\\" not in k:
                continue
            k_parts = Path(k.replace("\\", "/")).parts
            k_stem_parts = _norm_parts_stem(k)
            if len(k_parts) >= 2 and len(k_parts) <= len(p_parts) and (
                p_parts[-len(k_parts) :] == k_parts
                or p_stem_parts[-len(k_stem_parts) :] == k_stem_parts
            ):
                if rec.key not in seen_recs:
                    seen_recs.add(rec.key)
                    suffix_hits.append(rec)
        if len(suffix_hits) == 1:
            return suffix_hits[0]
    return None


def observations_to_dense_matrix(
    obs_table: pa.Table,
    n_features: int,
    n_samples: int,
    *,
    value_col: str = "peak_height",
    feature_id_to_row: dict[int, int] | None = None,
    feature_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert sparse aligned_observations Parquet into dense float64 matrix (F x S).

    Returns ``(values, status_codes)`` where ``status_codes`` encodes:
    0 = absent/not_found, 1 = ms1_detected, 2 = ms2_seeded, 3 = gap_filled.
    """
    if obs_table.num_rows == 0 or n_features == 0 or n_samples == 0:
        return (
            np.zeros((n_features, n_samples), dtype=np.float64),
            np.zeros((n_features, n_samples), dtype=np.int8),
        )
    if value_col not in obs_table.column_names:
        raise ValueError(f"Column {value_col!r} not found in aligned_observations.parquet")

    fids = obs_table["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    sidx = obs_table["sample_index"].to_numpy(zero_copy_only=False)
    vals = obs_table[value_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

    # Fast dictionary-encoded status mapping (null-safe: maps null index -1 to code 0)
    lut_strs, st_idx = arrow_dict_encode_safe(obs_table["status"])
    lut = np.zeros(len(lut_strs) + 1, dtype=np.int8)
    for idx_s, s_val in enumerate(lut_strs):
        if s_val == "ms1_detected":
            lut[idx_s] = 1
        elif s_val == "ms2_seeded":
            lut[idx_s] = 2
        elif s_val == "gap_filled":
            lut[idx_s] = 3
    # Last slot lut[-1] == 0 handles null index -1 safely
    st_codes = lut[st_idx]

    # Fast C++17 path (handles arbitrary or contiguous 1-based afids with zero Python loops)
    if native_available():
        ext = _get_native()
        if ext is not None and callable(getattr(ext, "observations_to_dense", None)):
            if feature_ids is not None:
                faf = np.ascontiguousarray(feature_ids, dtype=np.int64)
            elif feature_id_to_row is None:
                faf = np.arange(1, n_features + 1, dtype=np.int64)
            else:
                faf = np.full(n_features, -1, dtype=np.int64)
                for fid_k, r_k in feature_id_to_row.items():
                    if 0 <= r_k < n_features:
                        faf[r_k] = int(fid_k)
            return ext.observations_to_dense(
                np.ascontiguousarray(fids, dtype=np.int64),
                np.ascontiguousarray(sidx, dtype=np.int32),
                np.ascontiguousarray(vals, dtype=np.float64),
                np.ascontiguousarray(st_codes, dtype=np.int8),
                faf,
                int(n_samples),
            )

    mat = np.zeros((n_features, n_samples), dtype=np.float64)
    st_mat = np.zeros((n_features, n_samples), dtype=np.int8)
    sidx_i64 = sidx.astype(np.int64, copy=False)
    if feature_id_to_row is not None:
        id_map = feature_id_to_row
    elif feature_ids is not None:
        faf_arr = np.asarray(feature_ids, dtype=np.int64)
        if faf_arr.size == n_features and np.array_equal(
            faf_arr, np.arange(1, n_features + 1, dtype=np.int64)
        ):
            id_map = None
        else:
            id_map = {int(fid_v): row_i for row_i, fid_v in enumerate(faf_arr.tolist())}
    else:
        id_map = None

    if id_map is None:
        rows = fids - 1
    else:
        rows = np.fromiter(
            (id_map.get(int(f), -1) for f in fids),
            dtype=np.int64,
            count=fids.size,
        )
    valid = (rows >= 0) & (rows < n_features) & (sidx_i64 >= 0) & (sidx_i64 < n_samples)
    if not np.any(valid):
        return mat, st_mat

    v_rows = rows[valid]
    v_cols = sidx_i64[valid]
    v_vals = vals[valid]
    pos = np.isfinite(v_vals) & (v_vals > 0.0)
    if np.any(pos):
        mat[v_rows[pos], v_cols[pos]] = v_vals[pos]
    st_mat[v_rows, v_cols] = st_codes[valid]
    return mat, st_mat


def load_feature_matrix(
    cohort_dir: Path | str,
    *,
    value_col: str = "auto",
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Load dense float64 (F x S) feature matrix and status codes from a cohort directory.

    Returns ``(aligned_feature_ids, sample_ids, values, status_codes)`` where
    ``status_codes`` is 0=missing, 1=ms1_detected, 2=ms2_seeded, 3=gap_filled.
    """
    cdir = Path(cohort_dir).resolve()
    samples_tbl = pq.read_table(cdir / "samples.parquet")
    features_tbl = pq.read_table(cdir / "aligned_features.parquet")
    obs_tbl = pq.read_table(cdir / "aligned_observations.parquet")
    sample_ids = [str(s) for s in samples_tbl["sample_id"].to_pylist()]
    afids = features_tbl["aligned_feature_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    if value_col == "auto":
        norm_col = obs_tbl["norm_intensity"] if "norm_intensity" in obs_tbl.column_names else None
        col_use = (
            "norm_intensity"
            if (norm_col is not None and norm_col.null_count < obs_tbl.num_rows)
            else "peak_height"
        )
    else:
        col_use = value_col
    mat, st_mat = observations_to_dense_matrix(
        obs_tbl,
        len(afids),
        len(sample_ids),
        value_col=col_use,
        feature_ids=afids,
    )
    return afids, sample_ids, mat, st_mat
