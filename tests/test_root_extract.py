import csv
import json

import numpy as np
import pytest

from diy_automl.cli import main
from diy_automl.data_extract import extract_data
from diy_automl.data_extract_validation import validate_data_extract
from diy_automl.reporting import file_sha256


@pytest.fixture
def root_tree(tmp_path):
    uproot = pytest.importorskip("uproot")
    source = tmp_path / "測定.root"
    branches = {
        "event": np.array([2**63 + 17, 2**53 + 1, 9, 12], dtype=np.uint64),
        "energy": np.array([1.25, np.nan, np.inf, -np.inf], dtype=np.float32),
        "x": np.array([1.000000000000003, 2, 3, 4], dtype=np.float64),
        "used": np.array([True, False, True, True]),
        "tracks": np.arange(12, dtype=np.int32).reshape(4, 3),
    }
    with uproot.recreate(source) as file:
        file.mktree("run/events", branches)
    return source, branches


@pytest.mark.parametrize("output_format", ["csv", "parquet"])
def test_extract_root_keeps_numeric_precision_and_records_quality(tmp_path, monkeypatch, root_tree, output_format):
    if output_format == "parquet":
        parquet = pytest.importorskip("pyarrow.parquet")
    source, branches = root_tree
    digest = file_sha256(source)
    requested = ["x", "energy", "event", "used"]
    monkeypatch.setattr("diy_automl.root_extract.ROOT_STEP_SIZE", 2)

    output = extract_data(source, tmp_path / "extracted", requested, tree="run/events", output_format=output_format)

    manifest = validate_data_extract(output, source=source)
    assert manifest["input_sha256"] == digest == file_sha256(source)
    assert manifest["rows"] == 4
    assert manifest["root_source"]["tree"] == "/run/events;1"
    assert manifest["root_source"]["class"] == "TTree"
    assert manifest["root_source"]["nonfinite"]["energy"] == {"nan": 1, "positive_infinity": 1, "negative_infinity": 1}
    assert [column["numpy_dtype"] for column in manifest["source_columns"]] == ["float64", "float32", "uint64", "bool"]

    if output_format == "csv":
        with (output / "data.csv").open(encoding="utf-8", newline="") as stream:
            table = list(csv.reader(stream))
        assert table[0] == requested
        assert [int(row[2]) for row in table[1:]] == branches["event"].tolist()
        np.testing.assert_array_equal([float(row[0]) for row in table[1:]], branches["x"])
        np.testing.assert_array_equal([float(row[1]) for row in table[1:]], branches["energy"])
    else:
        table = parquet.read_table(output / "data.parquet")
        assert table.column_names == requested
        for name in requested:
            values = table[name].to_numpy()
            assert values.dtype == branches[name].dtype
            np.testing.assert_array_equal(values, branches[name])


def test_root_extract_cli_can_select_a_tree_cycle_and_limit_rows(tmp_path, monkeypatch, root_tree):
    source, branches = root_tree
    uproot = pytest.importorskip("uproot")
    with uproot.update(source) as file:
        file.mktree("run/events", {"event": np.array([100])})
    output = tmp_path / "cli"
    monkeypatch.setattr("sys.argv", [
        "uc-automail", "extract-data", "--source", str(source), "--tree", "run/events;1",
        "--columns", "event", "--limit", "2", "--output", str(output),
    ])

    main()

    assert validate_data_extract(output)["rows"] == 2
    with (output / "data.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == [["event"], [str(branches["event"][0])], [str(branches["event"][1])]]

    empty = extract_data(source, tmp_path / "empty", ["event"], tree="run/events;1", limit=0)
    assert validate_data_extract(empty)["rows"] == 0


@pytest.mark.parametrize(("tree", "column", "error"), [
    ("unavailable", "event", "Available trees"),
    ("run/events", "tracks", "one number or boolean"),
])
def test_root_extract_rejects_unknown_trees_and_nonscalar_branches(tmp_path, root_tree, tree, column, error):
    source, _ = root_tree
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match=error):
        extract_data(source, output, [column], tree=tree)
    assert not (output / "data.csv").exists()
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8"))["status"] == "failed"
