import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diy_automl import bp_neural
from diy_automl.bp_preview import run_projection, save_audit
from diy_automl.validation import validate
from diy_automl.workflow import run_csv


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def selection(tmp_path):
    # Preserve the leading zero as part of the label in the audited workflow.
    csv = tmp_path / "small.csv"
    csv.write_text("x,label\n" + "".join(f"{i},{'001' if i < 18 else '1'}\n" for i in range(36)))
    audit = save_audit(csv, tmp_path / "audit", "label")
    return run_projection(audit, ["x"])


@pytest.mark.parametrize("backend,dependency", [("tensorflow", "tensorflow"), ("pytorch", "torch")])
def test_bp_neural_saves_labeled_holdout_and_history(tmp_path, monkeypatch, selection, backend, dependency):
    if importlib.util.find_spec(dependency) is None:
        pytest.skip(f"{dependency} is optional")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"), prepend=os.pathsep)
    folder, result = bp_neural.evaluate_neural_selection(selection, tmp_path / backend, backend)
    manifest = validate(folder, 2)
    assert manifest["input_sha256"] == selection.audit.profile["input_sha256"]
    assert manifest["dl_backend"] == result["backend"] == backend
    assert manifest["classes"] == ["001", "1"]
    assert result["epochs"] == 30
    assert result["correct"] + result["incorrect"] == result["test_rows"]
    assert result["f1_lower"] <= result["f1"] <= result["f1_upper"]
    with np.load(folder / "arrays.npz") as arrays:
        truth = arrays["target"][arrays["dl_test"]]
        assert result["correct"] == np.count_nonzero(truth == arrays["dl_predictions"])
        assert result["validation_rows"] == len(arrays["dl_validation"])
    with pd.ExcelFile(folder / "bp_report.xlsx") as workbook:
        assert workbook.sheet_names[:2] == ["まず読む", "ラベル別"]
        assert workbook.parse("DL_History")["Epoch"].tolist() == list(range(1, 31))
        assert workbook.parse("ラベル別", dtype=str)["正解ラベル"].tolist() == ["001", "1"]


def test_bp_neural_rejects_grouped_selection_before_launch(tmp_path, selection):
    from dataclasses import replace

    output = tmp_path / "grouped"
    with pytest.raises(ValueError, match="行単位"):
        bp_neural.evaluate_neural_selection(replace(selection, group_identical=True), output, "tensorflow")
    assert not output.exists()


def test_bp_neural_keeps_missing_dependency_optional(tmp_path, selection, monkeypatch):
    monkeypatch.setattr(bp_neural, "installed_backends", lambda: [])
    with pytest.raises(ImportError, match="PyTorch"):
        bp_neural.evaluate_neural_selection(selection, tmp_path / "missing", "pytorch")
    assert bp_neural.install_command("pytorch") == 'python -m pip install "uc-automail[dl-torch]"'


def test_bp_neural_does_not_train_with_edited_csv(tmp_path, selection):
    with selection.csv.open("a", encoding="utf-8") as stream:
        stream.write("36,1\n")
    output = tmp_path / "edited"
    with pytest.raises(ValueError, match="点検後に変更"):
        run_csv(selection.csv, "label", output, methods="dl", dl_backend="pytorch", bp_summary=True,
                expected_input_sha256=selection.audit.profile["input_sha256"])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert not (output / "bp_report.xlsx").exists()
