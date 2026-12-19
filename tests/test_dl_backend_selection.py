import json
from importlib.metadata import version
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

import uc_automail as uc_al
from diy_automl.data import load_csv
from diy_automl.deep_learning import fit_seed, prepare_data
from diy_automl.dl_repeat_validation import validate_dl_repeat


CSV = Path(__file__).resolve().parents[1] / "data" / "reference" / "iris.csv"


def test_backend_selection_rejects_invalid_options(tmp_path):
    with pytest.raises(ValueError, match="Unknown DL backend"):
        uc_al.run_csv(CSV, "target", tmp_path / "unknown", methods="dl", dl_backend="other")
    with pytest.raises(ValueError, match="requires the dl method"):
        uc_al.run_csv(CSV, "target", tmp_path / "unused", methods="sl", dl_backend="pytorch")


def test_missing_torch_names_install_extra(monkeypatch, tmp_path, capsys):
    from diy_automl import pytorch_backend
    from diy_automl.cli import main

    def missing(*args):
        raise ModuleNotFoundError("No module named torch", name="torch")

    monkeypatch.setattr(pytorch_backend, "pytorch_model", missing)
    data = load_csv(CSV, "target")
    with pytest.raises(ImportError, match=r'python -m pip install "uc-automail\[dl-torch\]"'):
        fit_seed(prepare_data(data.X, data.y), epochs=1, dl_backend="pytorch")
    monkeypatch.setattr(sys, "argv", ["uc-automail", "run", "--csv", str(CSV), "--target", "target",
                                     "--methods", "dl", "--dl-backend", "pytorch", "--epochs", "1",
                                     "--output", str(tmp_path / "missing-backend")])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert 'python -m pip install "uc-automail[dl-torch]"' in stderr
    assert "Traceback" not in stderr


def test_pytorch_single_and_repeat_save_matching_seed(tmp_path):
    torch = pytest.importorskip("torch")
    before = torch.random.get_rng_state()
    single = uc_al.run_csv(CSV, "target", tmp_path / "single", methods="dl",
                           epochs=2, dl_backend="pytorch")
    repeated = uc_al.repeat_deep_learning_csv(CSV, "target", tmp_path / "repeated",
                                               training_seeds=[43, 42], epochs=2, dl_backend="pytorch")
    assert torch.equal(before, torch.random.get_rng_state())
    single_manifest = json.loads((single / "manifest.json").read_text())
    repeat_manifest = validate_dl_repeat(repeated)
    for manifest in (single_manifest, repeat_manifest):
        assert manifest["dl_backend"] == "pytorch"
        assert manifest["dependencies"]["torch"] == version("torch")
    with np.load(single / "arrays.npz") as one, np.load(repeated / "arrays.npz") as many:
        np.testing.assert_array_equal(one["dl_predictions"], many["seed_42_predictions"])
        for index in range(8):
            np.testing.assert_array_equal(one[f"dl_weight_{index}"], many[f"seed_42_weight_{index}"])


def test_paired_backend_report_counts_actual_differences(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("tensorflow")
    # Child processes need the checkout as well when running tests before installation.
    source = Path(__file__).resolve().parents[1] / "src"
    monkeypatch.setenv("PYTHONPATH", str(source), prepend=os.pathsep)
    root = uc_al.compare_dl_backends_csv(CSV, "target", tmp_path / "compare",
                                        training_seeds=[42], epochs=2)
    report = pd.read_excel(root / "report.xlsx", sheet_name=None)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert set(report["Test_Scores"]["Backend"]) == {"tensorflow", "pytorch"}
    assert report["Forward_Parity"]["Max Absolute Probability Difference"].max() < 1e-6
    with np.load(root / "tensorflow.npz") as tf, np.load(root / "pytorch.npz") as torch:
        different = np.count_nonzero(tf["test_logits"].argmax(axis=-1) != torch["test_logits"].argmax(axis=-1))
        probability_gap = np.max(np.abs(tf["test_probabilities"] - torch["test_probabilities"]))
    agreement = manifest["classification_agreement"]
    assert agreement["different_labels_by_seed"] == {"42": different}
    assert agreement["labels_match_for_all_seeds"] == (different == 0)
    assert agreement["max_absolute_probability_difference"] == pytest.approx(probability_gap)
    assert report["Trained_Comparison"].loc[0, "Different Labels"] == different
