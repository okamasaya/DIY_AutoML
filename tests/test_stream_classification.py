import csv
from hashlib import blake2b
import json
import sys

import numpy as np
import pytest

from diy_automl.cli import main
from diy_automl.reporting import file_sha256
from diy_automl.stream_classification import stream_classify
from diy_automl.validation import validate


@pytest.fixture
def events(tmp_path):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    event = np.uint64(2**54) + np.repeat(np.arange(60, dtype=np.uint64), 3)
    labels = np.arange(len(event)) % 2
    values = np.arange(len(event)) + 20 * labels
    source = tmp_path / "events.parquet"
    parquet.write_table(arrow.table({"value": values, "label": labels, "event": event,
                                     "unused": np.ones(len(event))}), source, row_group_size=19)
    return source, event, values, labels


def test_stream_classify_cli_records_group_holdout_and_training_only_scaler(events, tmp_path, monkeypatch):
    source, event, values, labels = events
    parquet = pytest.importorskip("pyarrow.parquet")
    open_parquet = parquet.ParquetFile

    def open_batches(path, **kwargs):
        assert kwargs["pre_buffer"] is False
        assert kwargs["memory_map"] is False
        return open_parquet(path, **kwargs)

    monkeypatch.setattr(parquet, "ParquetFile", open_batches)
    output = tmp_path / "grouped"
    monkeypatch.setattr(sys, "argv", [
        "uc-automail", "stream-classify", "--source", str(source), "--target", "label",
        "--features", "value", "--group-column", "event", "--batch-rows", "13", "--epochs", "2",
        "--output", str(output),
    ])
    main()

    def held_out(value):
        digest = blake2b(str(value).encode(), key=(42).to_bytes(4, "little"), digest_size=8).digest()
        return int.from_bytes(digest, "little") < 20 * 2**64 // 100

    holdout = np.fromiter(map(held_out, event), dtype=bool)
    manifest = validate(output)
    assert manifest["split"] == "blake2b_group"
    assert manifest["passes"] == 4
    assert manifest["input_sha256"] == file_sha256(source)
    assert manifest["rows"] == {"input": 180, "training": int((~holdout).sum()), "holdout": int(holdout.sum()),
                                "max_batch": 13}
    with np.load(output / "arrays.npz") as arrays:
        assert arrays["scaler_mean"][0] == pytest.approx(values[~holdout].mean())
        np.testing.assert_array_equal(arrays["holdout_counts"], np.bincount(labels[holdout], minlength=2))
        assert arrays["correct_counts"].sum() / holdout.sum() == manifest["metrics"]["accuracy"]
    assert set(path.name for path in output.iterdir()) == {"arrays.npz", "manifest.json", "report.xlsx"}


@pytest.mark.parametrize("output_format", ["csv", "parquet"])
def test_stream_classify_keeps_only_requested_prepared_columns(events, tmp_path, output_format):
    pytest.importorskip("duckdb")
    parquet = pytest.importorskip("pyarrow.parquet")
    source, event, _, _ = events
    output = stream_classify(source, "label", ["value"], tmp_path / "run",
                             group_column="event", save_prepared=output_format)
    manifest = validate(output)
    retained = output / f"prepared.{output_format}"
    assert manifest["artifacts"][retained.name] == file_sha256(retained)
    if output_format == "csv":
        with retained.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == ["value", "label", "event"]
            assert [int(row["event"]) for row in reader] == event.tolist()
    else:
        table = parquet.read_table(retained)
        assert table.column_names == ["value", "label", "event"]
        assert table["event"].to_pylist() == event.tolist()


def test_stream_classify_projects_a_root_tree(events, tmp_path):
    uproot = pytest.importorskip("uproot")
    _, event, values, labels = events
    source = tmp_path / "events.root"
    with uproot.recreate(source) as file:
        file.mktree("raw", {"event": event, "value": values, "label": labels.astype(np.float64)})
    output = stream_classify(source, "label", ["value"], tmp_path / "run", tree="raw;1",
                             group_column="event", batch_rows=21, save_prepared="parquet")
    manifest = validate(output)
    assert manifest["classes"] == [0, 1]
    assert manifest["preprocessing"]["projection"]["root_source"]["class"] == "TTree"
    assert manifest["rows"]["input"] == 180
    assert set(manifest["artifacts"]) == {"prepared.parquet", "arrays.npz", "report.xlsx"}


def test_stream_classify_rdataframe_snapshot_feeds_training(events, tmp_path, monkeypatch):
    from diy_automl import root_prepare

    uproot = pytest.importorskip("uproot")
    _, event, values, labels = events
    source = tmp_path / "events.root"
    source.touch()

    def prepare_root_data(source_path, tree, columns, output, *, filters, definitions):
        assert source_path == source
        assert tree == "raw"
        assert columns == ["scaled", "label", "event"]
        assert definitions == [("scaled", "value * 2")]
        assert filters == ["value >= 0"]
        output.mkdir()
        snapshot = output / "data.root"
        with uproot.recreate(snapshot) as file:
            file.mktree("events", {"event": event, "scaled": values * 2, "label": labels})
        record = {"input_sha256": file_sha256(source), "root_version": "test", "root_source": {"tree": "raw;1"},
                  "rows": len(values), "implicit_multithreading": False,
                  "artifacts": {"data.root": file_sha256(snapshot)}}
        (output / "manifest.json").write_text(json.dumps(record), encoding="ascii")
        return output

    monkeypatch.setattr(root_prepare, "prepare_root_data", prepare_root_data)
    output = stream_classify(source, "label", ["scaled"], tmp_path / "run", tree="raw", rdataframe=True,
                             definitions=[("scaled", "value * 2")], filters=["value >= 0"],
                             group_column="event", save_prepared="root")
    manifest = validate(output)
    assert manifest["preprocessing"]["rdataframe"]["rows"] == 180
    assert manifest["artifacts"]["prepared.root"] == manifest["preprocessing"]["projection"]["input_sha256"]
    assert manifest["rows"]["input"] == 180


def test_stream_classify_rejects_invalid_features_without_publishing_partial_results(events, tmp_path):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    source, _, values, labels = events
    invalid = values.astype(float)
    invalid[-1] = np.inf
    parquet.write_table(arrow.table({"value": invalid, "label": labels}), source)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="NaN or infinity"):
        stream_classify(source, "label", ["value"], output, batch_rows=12, save_prepared="parquet")
    assert set(path.name for path in output.iterdir()) == {"manifest.json"}
    manifest = json.loads((output / "manifest.json").read_text(encoding="ascii"))
    assert manifest["status"] == "failed"
