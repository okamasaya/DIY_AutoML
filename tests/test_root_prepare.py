from array import array
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from diy_automl.cli import main
from diy_automl import root_prepare
from diy_automl.reporting import file_sha256
from diy_automl.root_prepare import prepare_root_data
from diy_automl.validation import validate


def test_prepare_root_cli_explains_missing_pyroot(tmp_path, monkeypatch, capsys):
    source = tmp_path / "events.root"
    source.touch()
    output = tmp_path / "output"
    monkeypatch.setitem(sys.modules, "ROOT", None)
    monkeypatch.setattr("sys.argv", [
        "uc-automail", "prepare-root", "--source", str(source), "--tree", "events",
        "--columns", "x", "--output", str(output),
    ])

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert "environment with CERN PyROOT installed" in capsys.readouterr().err
    assert not output.exists()


def test_prepare_root_passes_iterable_options_to_snapshot(tmp_path, monkeypatch):
    source = tmp_path / "events.root"
    source.touch()
    root = SimpleNamespace(gROOT=SimpleNamespace(GetVersion=lambda: "fixture"),
                           IsImplicitMTEnabled=lambda: False)
    monkeypatch.setitem(sys.modules, "ROOT", root)

    def snapshot(root_module, source_path, destination, settings):
        assert root_module is root
        assert source_path == source
        assert settings["columns"] == ["scaled"]
        assert settings["definitions"] == [("scaled", "reading * 2.0")]
        assert settings["filters"] == ["scaled > 1.0"]
        destination.write_bytes(b"fixture")
        return 2, {"tree": "events;1", "class": "TTree", "entries": 4}

    monkeypatch.setattr(root_prepare, "snapshot_root", snapshot)
    output = prepare_root_data(source, "events", "scaled", tmp_path / "selected",
                               definitions=iter([("scaled", "reading * 2.0")]), filters=iter(["scaled > 1.0"]))
    manifest = validate(output)
    assert manifest["rows"] == 2
    assert manifest["settings"]["filters"] == ["scaled > 1.0"]


@pytest.fixture
def native_tree(tmp_path):
    root = pytest.importorskip("ROOT")
    source = tmp_path / "events.root"
    number, reading = array("Q", [0]), array("d", [0])
    with root.TFile(str(source), "RECREATE") as file:
        directory = file.mkdir("run")
        directory.cd()
        tree = root.TTree("raw", "Deterministic ROOT input")
        tree.Branch("event", number, "event/l")
        tree.Branch("reading", reading, "reading/D")
        for index, value in enumerate([-2., 0.5, 1.25, 2.5]):
            number[0] = 2**54 + index
            reading[0] = value
            tree.Fill()
        tree.Write()
    return root, source


def test_prepare_root_filters_defines_and_preserves_id_precision(tmp_path, native_tree):
    root, source = native_tree
    original_sha256 = file_sha256(source)

    output = prepare_root_data(source, "run/raw;1", ["event", "scaled"], tmp_path / "selected",
                               definitions=iter([("scaled", "reading * 2.0")]), filters=iter(["scaled > 1.0"]))

    manifest = validate(output)
    assert manifest["rows"] == 2
    assert manifest["input_sha256"] == file_sha256(source) == original_sha256
    assert manifest["root_source"] == {"tree": "run/raw;1", "class": "TTree", "entries": 4}
    assert manifest["settings"]["definitions"] == [["scaled", "reading * 2.0"]]
    assert manifest["settings"]["filters"] == ["scaled > 1.0"]
    data = root.RDataFrame("events", str(output / "data.root")).AsNumpy(["event", "scaled"])
    np.testing.assert_array_equal(data["event"], np.array([2**54 + 2, 2**54 + 3], dtype=np.uint64))
    np.testing.assert_array_equal(data["scaled"], [2.5, 5.0])


def test_prepare_root_keeps_empty_filtered_schema(tmp_path, native_tree):
    root, source = native_tree
    output = prepare_root_data(source, "run/raw", ["event"], tmp_path / "empty", filters=["reading > 100"])
    assert validate(output)["rows"] == 0
    with root.TFile.Open(str(output / "data.root")) as file:
        tree = file.Get("events")
        assert [branch.GetName() for branch in tree.GetListOfBranches()] == ["event"]
