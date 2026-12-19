import csv
import json

import numpy as np
import pytest

from diy_automl.cli import main
from diy_automl.physics.coordinate_csv import transform_coordinates_csv
from diy_automl.reporting import file_sha256
from diy_automl.validation import validate


def test_coordinate_cli_keeps_source_and_records_the_applied_transform(tmp_path, monkeypatch):
    source = tmp_path / "sensor.csv"
    rows = [["ID", "X", "Y", "Z", "メモ"], ["001", "1.000", "0", "0", "基準,観測"],
            ["002", "0", "2.0", "3", "別の点"]]
    with source.open("x", encoding="cp932", newline="") as stream:
        csv.writer(stream).writerows(rows)
    digest = file_sha256(source)
    output = tmp_path / "converted"
    monkeypatch.setattr("sys.argv", [
        "uc-automail", "transform-coordinates", "--csv", str(source), "--columns", "X", "Y", "Z",
        "--source-frame", "sensor", "--target-frame", "world", "--unit", "m",
        "--quaternion", "1", "0", "0", "1", "--quaternion-order", "wxyz",
        "--translation", "2", "3", "0", "--output", str(output),
    ])

    main()

    manifest = validate(output)
    assert manifest["rows"] == 2
    assert manifest["input_encoding"] == "cp932"
    assert manifest["input_sha256"] == file_sha256(source) == digest
    settings = manifest["settings"]
    assert (settings["source_frame"], settings["target_frame"], settings["unit"]) == ("sensor", "world", "m")
    assert settings["quaternion_order"] == "wxyz"
    assert settings["quaternion"] == [1.0, 0.0, 0.0, 1.0]
    assert settings["translation"] == [2.0, 3.0, 0.0]
    np.testing.assert_allclose(settings["rotation_matrix"], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    with (output / "transformed.csv").open(encoding="utf-8-sig", newline="") as stream:
        converted = list(csv.reader(stream))
    assert [row[:5] for row in converted] == rows
    assert converted[0][5:] == ["X_transformed", "Y_transformed", "Z_transformed"]
    np.testing.assert_allclose(np.array([row[5:] for row in converted[1:]], dtype=float), [[2, 4, 0], [0, 3, 3]],
                               atol=1e-12)


def test_coordinate_csv_vector_with_matrix_and_custom_output_columns(tmp_path):
    source = tmp_path / "sensor.csv"
    source.write_text("x,y,z\n1,2,3\n", encoding="utf-8-sig")
    output = transform_coordinates_csv(
        source, tmp_path / "converted", source_frame="sensor", target_frame="world", unit="m/s",
        rotation_matrix=[0, -1, 0, 1, 0, 0, 0, 0, 1], translation=[50, 60, 70], kind="vector",
        output_columns=("east", "north", "up"),
    )

    with (output / "transformed.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [["x", "y", "z", "east", "north", "up"],
                                            ["1", "2", "3", "-2.0", "1.0", "3.0"]]
    with (output / "transformed.csv").open("a", encoding="utf-8") as stream:
        stream.write("modified\n")
    with pytest.raises(ValueError, match="Artifact checksum mismatch"):
        validate(output)


def test_coordinate_csv_does_not_publish_a_partial_file(tmp_path):
    source = tmp_path / "sensor.csv"
    source.write_text("x,y,z\n" + "1,2,3\n" * 4096 + "2,inf,4\n", encoding="utf-8")
    output = tmp_path / "converted"

    with pytest.raises(ValueError, match="finite numbers at line 4098"):
        transform_coordinates_csv(source, output, source_frame="sensor", target_frame="world", unit="m",
                                  quaternion=[0, 0, 0, 1])

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert sorted(path.name for path in output.iterdir()) == ["manifest.json"]
