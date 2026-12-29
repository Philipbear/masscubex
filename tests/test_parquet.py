from copy import deepcopy
from dataclasses import replace
import csv
import json
from pathlib import Path
import struct

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from masscubex import Config, iter_feature_rows, process_file
from masscubex.cli import main
from masscubex.features import Feature
from masscubex.output import (
    DECIMAL_PLACES,
    FEATURE_COLUMNS,
    FLOAT_COLUMNS,
    OUTPUT_PRECISION,
    ROW_GROUP_SIZE,
    feature_columns,
    parquet_schema,
    write_features,
)


def example():
    return Feature(
        mz=100.12345678912345,
        rt_apex_seconds=12.000000000000003,
        rt_start_seconds=10.0,
        rt_end_seconds=14.0,
        peak_height=None,
        peak_area=None,
        scan_count=0,
        apex_noise_threshold=None,
        apex_threshold_ratio=None,
        polarity="positive",
        feature_origin="ms2_seeded",
        ms1_quant_status="no_ms1_signal",
        ms2_count=2,
        ms2_scan_numbers=(None, 9223372036854775807),
        ms2_native_ids=("spectrum=α", "scan=9223372036854775807"),
        ms2_spectrum_indices=(0, 1),
        best_ms2_scan_number=9223372036854775807,
        adduct="[M+H]+",
        group_id=1,
        is_isotope=False,
        isotope_state="M+0",
        is_in_source_fragment=True,
        ion_relations=(
            {
                "relation": "in_source_fragment",
                "status": "candidate",
                "partner_feature_id": 2,
                "parent_feature_id": 1,
                "fragment_feature_id": 2,
                "mass_error_ppm": -1.23456789012345,
                "correlation": 0.99,
                "shared_scans": 5,
                "role": "parent",
                "parent_ion": None,
                "fragment_ion": None,
                "ms2_supported": True,
                "evidence_ms2_scan_number": None,
                "evidence_ms2_native_id": "spectrum=α",
                "evidence_ms2_spectrum_index": 0,
                "fragment_mz": 80.0,
                "fragment_relative_intensity": 0.5,
            },
        ),
    )


def test_formats_round_measurements_preserve_identifiers_nulls_and_evidence(tmp_path):
    features = [
        example(),
        replace(
            example(),
            ion_relations=(),
            ms2_scan_numbers=(),
            adduct=None,
            is_in_source_fragment=False,
        ),
        replace(example(), is_in_source_fragment=None),
    ]
    a, b = tmp_path / "table.tsv", tmp_path / "table.parquet"
    config = Config(
        include_peak_area=True,
        include_ion_relations=True,
        include_apex_noise_threshold=True,
        include_gaussian_similarity=True,
    )
    assert (
        write_features(a, features, "tsv", config=config)
        == write_features(b, features, "parquet", config=config)
        == 3
    )
    assert list(iter_feature_rows(a)) == list(iter_feature_rows(b))
    table = pq.read_table(b)
    assert table.schema.field("mz").type == pa.float64()
    assert pa.types.is_list(table.schema.field("ms2_scan_numbers").type)
    assert pa.types.is_struct(table.schema.field("ion_relations").type.value_type)
    assert table.schema.field("adduct").type == pa.string()
    assert table.schema.field("is_in_source_fragment").type == pa.bool_()
    assert table["is_in_source_fragment"].to_pylist() == [True, False, None]
    assert table["adduct"][0].as_py() == "[M+H]+"
    assert table["mz"][0].as_py() == 100.12346
    assert table["peak_height"][0].as_py() is None
    assert table["ms2_scan_numbers"][0].as_py() == [None, 9223372036854775807]
    assert table["ms2_spectrum_indices"][0].as_py() == [0, 1]
    assert table.schema.field("ms2_spectrum_indices").type == pa.list_(pa.int32())
    assert pq.read_metadata(b).row_group(0).column(0).compression == "ZSTD"
    assert table.schema.metadata[b"masscubex.table_schema"] == b"16"
    assert json.loads(table.schema.metadata[b"masscubex.output_precision"]) == OUTPUT_PRECISION
    assert set(FEATURE_COLUMNS).isdisjoint(
        {
            "intensity",
            "quant_method",
            "best_ms2_selection_method",
            "best_ms2_score",
            "apex_threshold_ratio",
            "best_ms2_native_id",
            "gapfill_mz_radius_da",
            "best_ms2_precursor_intensity_source",
            "best_ms2_precursor_intensity",
            "seed_precursor_mz",
            "seed_rt_seconds",
            "ms2_count",
            "ms2_native_ids",
            "is_isotope",
            "segmentation_status",
            "ion_relations",
            "apex_noise_threshold",
        }
    )
    assert {"peak_area", "gaussian_similarity", "ms2_spectrum_indices"} <= set(FEATURE_COLUMNS)
    assert len(FEATURE_COLUMNS) == 30


def test_rounding_is_output_only_and_tsv_has_fixed_decimal_places(tmp_path):
    feature = replace(
        example(),
        rt_apex_seconds=12.3456789,
        peak_height=2.675,
        peak_area=123456789012.3456,
        seed_precursor_mz=999.999996,
        best_ms2_fragment_intensity=123.4567,
        best_ms2_precursor_intensity=5.125,
        gapfill_mz_radius_da=0.001234567,
        gaussian_similarity=0.9123456,
        ion_relations=(
            {
                **example().ion_relations[0],
                "correlation": 0.9876543,
                "fragment_relative_intensity": 0.56789,
            },
        ),
    )
    before = deepcopy(feature)
    config = Config(
        include_peak_area=True,
        include_ion_relations=True,
        include_apex_noise_threshold=True,
        include_gaussian_similarity=True,
    )
    tsv, parquet = tmp_path / "sample.tsv", tmp_path / "sample.parquet"
    write_features(tsv, [feature], "tsv", config=config)
    write_features(parquet, [feature], "parquet", config=config)
    assert feature == before
    assert FLOAT_COLUMNS == DECIMAL_PLACES.keys()
    with tsv.open() as stream:
        (row,) = csv.DictReader(stream, delimiter="\t")
    for name, digits in DECIMAL_PLACES.items():
        if row[name]:
            assert len(row[name].split(".")[1]) == digits
    assert row["mz"] == "100.12346"
    assert row["rt_apex_seconds"] == "12.35"
    assert row["peak_height"] == "2.6750"
    assert row["gaussian_similarity"] == "0.9123"
    relation = json.loads(row["ion_relations"])[0]
    assert relation["correlation"] == 0.9877
    assert relation["fragment_relative_intensity"] == 0.5679
    assert "seed_precursor_mz" not in row and "seed_rt_seconds" not in row
    assert list(iter_feature_rows(tsv)) == list(iter_feature_rows(parquet))


def test_empty_and_multiple_row_groups_have_identical_explicit_schema(tmp_path):
    empty, full = tmp_path / "empty.parquet", tmp_path / "full.parquet"
    write_features(empty, [], "parquet")
    write_features(full, (example() for _ in range(ROW_GROUP_SIZE + 1)), "parquet")
    assert pq.read_schema(empty) == pq.read_schema(full) == parquet_schema()
    assert list(iter_feature_rows(empty)) == []
    assert pq.read_metadata(full).num_row_groups == 2
    ids = [r["feature_id"] for r in iter_feature_rows(full)]
    assert ids == list(range(1, ROW_GROUP_SIZE + 2))


@pytest.mark.parametrize("output_format", ["tsv", "parquet"])
@pytest.mark.parametrize(
    "config,measurements,relations",
    [
        (Config(), {"peak_height", "peak_area"}, False),
        (Config(include_peak_area=False), {"peak_height"}, False),
        (Config(include_peak_area=True), {"peak_height", "peak_area"}, False),
        (Config(include_ion_relations=True), {"peak_height", "peak_area"}, True),
        (
            Config(include_peak_area=True, include_ion_relations=True),
            {"peak_height", "peak_area"},
            True,
        ),
        (Config(quant_method="peak_area"), {"peak_area"}, False),
        (Config(quant_method="peak_area", include_ion_relations=True), {"peak_area"}, True),
        (Config(include_apex_noise_threshold=True), {"peak_height", "peak_area"}, False),
        (Config(include_gaussian_similarity=False), {"peak_height", "peak_area"}, False),
        (
            Config(
                include_peak_area=True,
                include_ion_relations=True,
                include_apex_noise_threshold=True,
                include_gaussian_similarity=True,
            ),
            {"peak_height", "peak_area"},
            True,
        ),
    ],
)
def test_requested_columns_and_empty_schemas(
    tmp_path, output_format, config, measurements, relations
):
    feature = replace(
        example(),
        peak_height=12.34,
        peak_area=45.67,
        apex_noise_threshold=1.234,
        gaussian_similarity=0.8765432,
    )
    before = deepcopy(feature)
    path = tmp_path / ("selected." + output_format)
    assert write_features(path, [feature], output_format, config=config) == 1
    (row,) = iter_feature_rows(path)
    assert set(row) & {"peak_height", "peak_area"} == measurements
    assert ("ion_relations" in row) is relations
    assert "scan_count" in row
    assert ("apex_noise_threshold" in row) is config.include_apex_noise_threshold
    assert ("gaussian_similarity" in row) is config.include_gaussian_similarity
    if config.include_apex_noise_threshold:
        assert row["apex_noise_threshold"] == 1.234
    if config.include_gaussian_similarity:
        assert row["gaussian_similarity"] == 0.8765
    assert list(row) == feature_columns(config)
    for key, value in {"peak_height": 12.34, "peak_area": 45.67}.items():
        if key in measurements:
            assert row[key] == value
    assert feature == before

    empty = tmp_path / ("empty." + output_format)
    assert write_features(empty, [], output_format, config=config) == 0
    assert list(iter_feature_rows(empty)) == []
    if output_format == "parquet":
        assert pq.read_schema(path) == pq.read_schema(empty) == parquet_schema(config)
        assert json.loads(pq.read_schema(path).metadata[b"masscubex.output_columns"]) == list(row)
    else:
        with path.open() as a, empty.open() as b:
            assert a.readline() == b.readline()


@pytest.mark.parametrize("output_format", ["tsv", "parquet"])
def test_different_column_layouts_are_isolated_between_threads(tmp_path, output_format):
    from concurrent.futures import ThreadPoolExecutor

    configs = [Config(), Config(include_peak_area=True, include_ion_relations=True)]
    paths = [tmp_path / (f"layout-{i}." + output_format) for i in range(2)]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(write_features, path, [example()], output_format, config=config)
            for path, config in zip(paths, configs)
        ]
        assert [future.result() for future in futures] == [1, 1]
    for path, config in zip(paths, configs):
        (row,) = iter_feature_rows(path)
        assert list(row) == feature_columns(config)
    assert FEATURE_COLUMNS == feature_columns()


@pytest.mark.parametrize(
    "option",
    [
        "include_peak_area",
        "include_ion_relations",
        "quant_method",
        "include_apex_noise_threshold",
        "include_gaussian_similarity",
    ],
)
def test_resume_rebuilds_when_requested_columns_change(sample_file, tmp_path, option):
    path = tmp_path / "columns.parquet"
    process_file(sample_file, path)
    assert process_file(sample_file, path, resume=True).status == "skipped"
    default_cfg = Config()
    value = "peak_area" if option == "quant_method" else (not getattr(default_cfg, option))
    config = replace(default_cfg, **{option: value})
    assert process_file(sample_file, path, config=config, resume=True).status == "ok"
    (row,) = iter_feature_rows(path)
    assert list(row) == feature_columns(config)
    metadata = json.loads(Path(str(path) + ".json").read_text())
    assert metadata["output_columns"] == list(row)
    assert process_file(sample_file, path, config=config, resume=True).status == "skipped"
    assert process_file(sample_file, path, resume=True).status == "ok"
    (row,) = iter_feature_rows(path)
    assert list(row) == FEATURE_COLUMNS


def test_default_parquet_explicit_tsv_and_format_mismatch(sample_file, tmp_path):
    result = process_file(sample_file)
    assert result.output.endswith(".features.parquet")
    metadata = json.loads(Path(result.output + ".json").read_text())
    assert metadata["output_format"] == "parquet"
    assert metadata["schema_version"] == 16
    assert metadata["output_columns"] == FEATURE_COLUMNS
    assert metadata["output_precision"] == OUTPUT_PRECISION
    assert metadata["output_bytes"] == Path(result.output).stat().st_size
    assert len(metadata["output_sha256"]) == 64
    tsv = tmp_path / "explicit.tsv"
    process_file(sample_file, tsv)
    assert list(iter_feature_rows(result.output)) == list(iter_feature_rows(tsv))
    with pytest.raises(ValueError, match="does not match"):
        process_file(sample_file, tmp_path / "wrong.tsv", output_format="parquet")
    with pytest.raises(ValueError, match="Output format"):
        process_file(sample_file, output_format="unknown")


def test_parquet_resume_checks_content_format_and_configuration(sample_file, tmp_path):
    out = tmp_path / "features.parquet"
    process_file(sample_file, out)
    assert process_file(sample_file, out, resume=True).status == "skipped"
    out.write_bytes(b"PAR1truncated")
    assert process_file(sample_file, out, resume=True).status == "ok"
    metadata_path = Path(str(out) + ".json")
    data = json.loads(metadata_path.read_text())
    data["output_format"] = "tsv"
    metadata_path.write_text(json.dumps(data))
    assert process_file(sample_file, out, resume=True).status == "ok"
    assert process_file(sample_file, out, resume=True, config=Config(min_scans=20)).features == 0
    assert pq.read_table(out).num_rows == 0


def test_failed_parquet_write_keeps_prior_table_and_completion_marker(
    sample_file, tmp_path, monkeypatch
):
    from masscubex import pipeline

    out = tmp_path / "features.parquet"
    process_file(sample_file, out)
    sidecar = Path(str(out) + ".json")
    before = out.read_bytes(), sidecar.read_bytes()

    def fail(path, features, output_format, **writer_options):
        Path(path).write_bytes(b"PAR1incomplete")
        raise OSError("injected output failure")

    monkeypatch.setattr(pipeline, "write_features", fail)
    with pytest.raises(OSError, match="injected"):
        process_file(sample_file, out, overwrite=True)
    assert (out.read_bytes(), sidecar.read_bytes()) == before
    assert not list(tmp_path.glob("*.lock")) and not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("output_format", ["parquet", "tsv"])
def test_cli_format_and_nonfinite_validation(sample_file, tmp_path, capsys, output_format):
    assert (
        main(["extract", str(sample_file), "-o", str(tmp_path / "out"), "--format", output_format])
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["output"].endswith("." + output_format)
    assert len(list(iter_feature_rows(result["output"]))) == 1
    with pytest.raises(ValueError, match="Non-finite"):
        write_features(
            tmp_path / ("bad." + output_format),
            [replace(example(), peak_height=float("inf"))],
            output_format,
        )


def test_no_ms2_no_grouping_streams_to_parquet(sample_file, tmp_path):
    config = Config(associate_ms2=False, group_ions=False)
    out = tmp_path / "stream.parquet"
    process_file(sample_file, out, config=config)
    assert len(list(iter_feature_rows(out))) == 1
    data = json.loads(Path(str(out) + ".json").read_text())
    assert data["timings_seconds"]["feature_extraction"] > 0
    assert data["timings_seconds"]["table_write"] >= 0


def test_unknown_evidence_cannot_be_silently_dropped(tmp_path):
    feature = replace(example(), ion_relations=({"relation": "adduct", "future_field": 1},))
    with pytest.raises(ValueError, match="Unknown ion evidence"):
        write_features(
            tmp_path / "unknown.parquet",
            [feature],
            "parquet",
            config=Config(include_ion_relations=True),
        )


def test_rounding_handles_tiny_and_extreme_finite_floats_without_overflow(tmp_path):
    values = [-0.0, 5e-324, 1.7976931348623157e308]
    output = tmp_path / "precision.parquet"
    config = Config(quant_method="peak_area")
    write_features(
        output, [replace(example(), peak_area=v) for v in values], "parquet", config=config
    )
    actual = pq.read_table(output, columns=["peak_area"])["peak_area"].to_pylist()
    expected = [-0.0, 0.0, values[-1]]
    assert [struct.pack("d", v) for v in actual] == [struct.pack("d", v) for v in expected]
    tsv = tmp_path / "precision.tsv"
    write_features(tsv, [replace(example(), peak_area=v) for v in values], "tsv", config=config)
    assert list(iter_feature_rows(tsv)) == list(iter_feature_rows(output))


def test_legacy_tsv_reader_keeps_removed_measurements_typed(tmp_path):
    path = tmp_path / "legacy.tsv"
    path.write_text(
        "mz\tintensity\tbest_ms2_score\tquant_method\n100.123456789\t1.2345\t6.789\tpeak_height\n"
    )
    assert list(iter_feature_rows(path)) == [
        {
            "mz": 100.123456789,
            "intensity": 1.2345,
            "best_ms2_score": 6.789,
            "quant_method": "peak_height",
        }
    ]
    path.write_text(
        "best_ms2_native_id\tbest_ms2_spectrum_index\tbest_ms2_precursor_intensity\n"
        "scan=7\t6\t123.4567\n"
    )
    assert list(iter_feature_rows(path)) == [
        {
            "best_ms2_native_id": "scan=7",
            "best_ms2_spectrum_index": 6,
            "best_ms2_precursor_intensity": 123.4567,
        }
    ]
    path.write_text(
        "is_isotope\tms2_count\tms2_native_ids\tms2_spectrum_indices\tsegmentation_status\n"
        'false\t1\t["scan=7"]\t[6]\tguarded_unsplit\n'
        "true\t0\t[]\t[]\tunsplit\n"
    )
    assert list(iter_feature_rows(path)) == [
        {
            "is_isotope": False,
            "ms2_count": 1,
            "ms2_native_ids": ["scan=7"],
            "ms2_spectrum_indices": [6],
            "segmentation_status": "guarded_unsplit",
        },
        {
            "is_isotope": True,
            "ms2_count": 0,
            "ms2_native_ids": [],
            "ms2_spectrum_indices": [],
            "segmentation_status": "unsplit",
        },
    ]
