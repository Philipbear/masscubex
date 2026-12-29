import csv
import json
from pathlib import Path

import pytest

from masscubex import Config
from masscubex.cli import main


def test_default_quantification_and_numbered_catalog(capsys):
    assert main(["defaults"]) == 0
    config = json.loads(capsys.readouterr().out)
    assert config["quant_method"] == "peak_height"
    assert config["include_peak_area"] is True
    assert config["include_ion_relations"] is False
    assert config["include_apex_noise_threshold"] is False
    assert config["include_gaussian_similarity"] is True
    assert config["best_ms2"] == "purity_weighted"
    assert config["associate_ms2"] is True
    assert config["auto_tune"] is True
    assert config["profile_mode"] == "centroid"
    assert config["ms2_max_isolation_width"] == 0
    assert config["ms2_seeded_features"] is True
    assert config["ms2_gapfill_rt_window"] == 5
    assert config["noise_estimator"] == "robust"
    assert config["noise_fraction"] == 0.10
    assert config["noise_sigma"] == 3.5
    assert config["noise_window_da"] == 100
    assert config["noise_layout"] == "bins"
    assert config["gapfill_noise_fraction"] == 0.1
    assert config["noise_min_neighbors"] == 5
    assert Config.from_dict(config) == Config()
    assert main(["adducts", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in rows if r["enabled"]] == list(range(1, 16)) + [22, 23]
    assert main(["adducts", "--adducts", "1,5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    rows = list(csv.DictReader(lines, delimiter="\t"))
    assert [r["name"] for r in rows if r["enabled"] == "true"] == ["[M+H]+", "[M-H]-"]


def test_ms2_seeding_and_width_controls_override_saved_settings(tmp_path, capsys):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"ms2_max_isolation_width": 4}))
    assert (
        main(
            [
                "extract",
                "--config",
                str(path),
                "--ms2-max-isolation-width",
                "0",
                "--no-ms2-seeded-features",
                "--ms2-gapfill-rt-window",
                "8",
                "--print-config",
            ]
        )
        == 0
    )
    config = json.loads(capsys.readouterr().out)
    assert config["ms2_max_isolation_width"] == 0
    assert config["ms2_seeded_features"] is False
    assert config["ms2_gapfill_rt_window"] == 8


def test_json_configuration_explicit_flags_override_and_custom_ion(tmp_path, capsys):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {"quant_method": "peak_area", "noise_sigma": 5, "segment": False, "adduct_ids": [1, 5]}
        )
    )
    custom = tmp_path / "ions.json"
    custom.write_text(
        json.dumps(
            [{"id": 100, "name": "[M+Li]+", "charge": 1, "molecules": 1, "mass_shift": 7.015454857}]
        )
    )
    assert (
        main(
            [
                "extract",
                "--config",
                str(path),
                "--adduct-file",
                str(custom),
                "--adducts",
                "1,100",
                "--noise-sigma",
                "3",
                "--noise-estimator",
                "low_tail",
                "--noise-fraction",
                "0.05",
                "--noise-min-neighbors",
                "12",
                "--group-ions",
                "--no-isf",
                "--no-ms2",
                "--print-config",
            ]
        )
        == 0
    )
    values = json.loads(capsys.readouterr().out)
    assert values["quant_method"] == "peak_area"
    assert values["noise_sigma"] == 3 and values["segment"] is False
    assert values["noise_estimator"] == "low_tail"
    assert values["noise_fraction"] == 0.05 and values["noise_min_neighbors"] == 12
    assert values["adduct_ids"] == [1, 100]
    assert values["custom_adducts"][0]["name"] == "[M+Li]+"
    assert values["group_ions"] is True and values["group_isf"] is False
    assert values["associate_ms2"] is False
    assert Config.from_dict(values).to_dict() == values


@pytest.mark.parametrize(
    "flags",
    [
        ["--quant-method", "invalid"],
        ["--ms2-mz-da", "0", "--ms2-mz-ppm", "0"],
        ["--group-min-scans", "2"],
        ["--group-min-correlation", "1.1"],
        ["--adducts", "22"],
        ["--noise-estimator", "unknown"],
        ["--noise-fraction", "0"],
        ["--noise-fraction", "1.01"],
        ["--noise-sigma", "0"],
    ],
)
def test_cli_rejects_invalid_settings_before_processing(flags, capsys):
    with pytest.raises(SystemExit) as error:
        main(["extract", "--print-config", *flags])
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_cli_area_selection_reaches_output(sample_file, tmp_path, capsys):
    assert (
        main(
            [
                "extract",
                str(sample_file),
                "-o",
                str(tmp_path / "out"),
                "--quant-method",
                "peak_area",
                "--best-ms2",
                "apex",
                "--no-segment",
                "--format",
                "tsv",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    with Path(result["output"]).open() as stream:
        (row,) = csv.DictReader(stream, delimiter="\t")
    assert "quant_method" not in row and "intensity" not in row
    assert row["peak_area"] == "780.0000"
    assert "peak_height" not in row
    metadata = json.loads(Path(result["output"] + ".json").read_text())
    assert metadata["config"]["quant_method"] == "peak_area"
    assert metadata["config"]["best_ms2"] == "apex"
    assert metadata["config"]["segment"] is False


@pytest.mark.parametrize("output_format", ["tsv", "parquet"])
def test_cli_optional_columns(sample_file, tmp_path, capsys, output_format):
    from masscubex import iter_feature_rows

    assert (
        main(
            [
                "extract",
                str(sample_file),
                "-o",
                str(tmp_path / "out"),
                "--format",
                output_format,
                "--include-peak-area",
                "--include-ion-relations",
                "--include-apex-noise-threshold",
                "--include-gaussian-similarity",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    (row,) = iter_feature_rows(result["output"])
    assert row["peak_height"] == 100
    assert row["peak_area"] == 780
    assert row["ion_relations"] == []
    assert "apex_noise_threshold" in row and "gaussian_similarity" in row
    assert row["scan_count"] == 9
    metadata = json.loads(Path(result["output"] + ".json").read_text())
    assert metadata["config"]["include_peak_area"] is True
    assert metadata["config"]["include_ion_relations"] is True
    assert metadata["config"]["include_apex_noise_threshold"] is True
    assert metadata["config"]["include_gaussian_similarity"] is True


def test_cli_can_disable_optional_columns_from_config(tmp_path, capsys):
    path = tmp_path / "columns.json"
    path.write_text(
        json.dumps(
            {
                "include_peak_area": True,
                "include_ion_relations": True,
                "include_apex_noise_threshold": True,
                "include_gaussian_similarity": True,
            }
        )
    )
    assert (
        main(
            [
                "extract",
                "--config",
                str(path),
                "--no-include-peak-area",
                "--no-include-ion-relations",
                "--print-config",
                "--no-include-apex-noise-threshold",
                "--no-include-gaussian-similarity",
            ]
        )
        == 0
    )
    config = json.loads(capsys.readouterr().out)
    assert config["include_peak_area"] is False
    assert config["include_ion_relations"] is False
    assert config["include_apex_noise_threshold"] is False
    assert config["include_gaussian_similarity"] is False


def test_cli_defaults_to_parquet_with_compact_columns(sample_file, tmp_path, capsys):
    from masscubex import iter_feature_rows
    from masscubex.output import FEATURE_COLUMNS

    assert main(["extract", str(sample_file), "-o", str(tmp_path / "out")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["output"].endswith(".parquet")
    (row,) = iter_feature_rows(result["output"])
    assert len(row) == len(FEATURE_COLUMNS) == 30
    assert row["peak_height"] == 100
    assert row["peak_area"] == 780
    assert "gaussian_similarity" in row
    assert row["scan_count"] == 9
    assert {
        "ion_relations",
        "apex_noise_threshold",
    }.isdisjoint(row)


def test_cli_accepts_positive_noise_sigma_json_and_rejects_nonpositive(tmp_path, capsys):
    path = tmp_path / "custom_sigma.json"
    path.write_text(json.dumps({"noise_sigma": 4.5}))
    assert main(["extract", "--config", str(path), "--print-config"]) == 0
    assert json.loads(capsys.readouterr().out)["noise_sigma"] == 4.5
    bad = tmp_path / "bad_sigma.json"
    bad.write_text(json.dumps({"noise_sigma": -1}))
    with pytest.raises(SystemExit) as error:
        main(["extract", "--config", str(bad), "--print-config"])
    assert error.value.code == 2
    assert "Invalid noise_sigma" in capsys.readouterr().err
