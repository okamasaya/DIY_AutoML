import csv
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "blind_validation" / "score.py"
INDEX = "condition,trial_id,sample_id,quantity,time,unit"
PREDICTION = f"{INDEX},method,estimate,lower,upper,unavailable_reason"
REFERENCE = f"{INDEX},truth"
FIRST = "fit,one,1,displacement,2,m"
SECOND = "fit,two,1,displacement,2,m"
PREDICTIONS = (f"{PREDICTION}\n{FIRST},soft,1.5,1,2,\n{SECOND},soft,4,3,4,\n"
               f"{FIRST},exact,1,0,2,\n{SECOND},exact,,,,observation missing\n")


@pytest.fixture
def study(tmp_path):
    observations = tmp_path / "observations.csv"
    observations.write_text("x0,x1\n0,1.5\n1,5\n", encoding="utf-8")
    (tmp_path / "index.csv").write_text(f"{INDEX}\n{FIRST}\n{SECOND}\n", encoding="utf-8")
    (tmp_path / "predictions.csv").write_text(PREDICTIONS, encoding="utf-8")
    (tmp_path / "protocol.json").write_text(json.dumps({
        "methods": ["soft", "exact"], "nominal_coverage": 0.95,
        "targets": [{
            "condition": "fit", "quantity": "displacement", "unit": "m",
            "min_scored": 2, "min_trials": 2, "min_availability": 1,
            "max_rmse": 0.5, "min_coverage": 0.9, "max_mean_width": 1,
        }],
    }), encoding="utf-8")

    def run(action, *options):
        command = [sys.executable, "-I", "-B", str(SCRIPT), action,
                   "--index", "index.csv", "--protocol", "protocol.json"]
        if action != "check-index":
            command += ["--observations", str(observations), "--predictions", "predictions.csv",
                        "--receipt", "receipt.json"]
        if action == "score":
            command += ["--reference", "reference.csv", "--output", "results.json"]
        return subprocess.run([*command, *options], cwd=tmp_path, check=False, capture_output=True, text=True)

    return run


def reveal_reference(tmp_path, rows=None):
    content = rows if rows is not None else f"{SECOND},4\n{FIRST},1\n"
    (tmp_path / "reference.csv").write_text(f"{REFERENCE}\n{content}", encoding="utf-8")


def test_score_checks_registered_reference_hash_before_parsing(study, tmp_path):
    assert study("freeze").returncode == 0
    reveal_reference(tmp_path)
    reference = tmp_path / "reference.csv"
    original = reference.read_bytes()
    expected = sha256(original).hexdigest()
    reference.write_bytes(b"not a valid reference\n")
    changed = study("score", "--reference-sha256", expected)
    assert changed.returncode != 0
    assert "does not match the evaluator's SHA-256" in changed.stderr
    assert not (tmp_path / "results.json").exists()

    reference.write_bytes(original)
    checked = study("score", "--reference-sha256", expected.upper())
    assert checked.returncode == 0, checked.stderr
    assert json.loads((tmp_path / "results.json").read_bytes())["reference_sha256"] == expected


def test_displacement_predictor_accepts_only_observations_and_keeps_missing_velocity_visible(study, tmp_path):
    protocol = tmp_path / "protocol.json"
    settings = json.loads(protocol.read_bytes())
    settings["methods"].insert(0, "unconstrained")
    settings["uc_automail_version"] = version("uc-automail")
    settings["displacement_models"] = {
        "fit": {"observation_covariance": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "constraint_sd_m": 1},
    }
    protocol.write_text(json.dumps(settings), encoding="utf-8")
    path = tmp_path / "observations.csv"
    header = f"{INDEX},x0_m,x1_m,v_m_per_s,dt_s"
    rows = [(FIRST, "0,4,1,1"), (SECOND, "1,5,,1")]
    prediction = tmp_path / "predictions.csv"
    prediction.unlink()
    command = [
        sys.executable, "-B", "-m", "experiments.blind_validation.predict_displacement",
        "--protocol", str(protocol), "--index", str(tmp_path / "index.csv"),
        "--observations", str(path), "--output", str(prediction), "--receipt", str(tmp_path / "receipt.json"),
    ]
    path.write_text(f"{header},truth\n" + "".join(f"{key},{values},3\n" for key, values in rows), encoding="utf-8")
    rejected = subprocess.run(command, cwd=SCRIPT.parents[2], capture_output=True, text=True)
    assert rejected.returncode != 0
    assert "observations columns must be" in rejected.stderr
    assert not prediction.exists()
    assert not (tmp_path / "receipt.json").exists()

    path.write_text(f"{header}\n" + "".join(f"{key},{values}\n" for key, values in rows), encoding="utf-8")
    predicted = subprocess.run(command, cwd=SCRIPT.parents[2], capture_output=True, text=True)
    assert predicted.returncode == 0, predicted.stderr
    assert not (tmp_path / "reference.csv").exists()
    with prediction.open(newline="", encoding="utf-8") as stream:
        results = {(row["trial_id"], row["method"]): row for row in csv.DictReader(stream)}
    assert {method: float(results[("one", method)]["estimate"]) for method in settings["methods"]} == pytest.approx({
        "unconstrained": 4, "exact": 2, "soft": 2.5,
    })
    assert float(results[("two", "unconstrained")]["estimate"]) == 4
    for method in ("exact", "soft"):
        assert results[("two", method)]["estimate"] == ""
        assert results[("two", method)]["unavailable_reason"] == "missing velocity or duration"
    receipt = json.loads((tmp_path / "receipt.json").read_bytes())
    assert receipt["sha256"]["observations"] == sha256(path.read_bytes()).hexdigest()
    assert receipt["sha256"]["predictions"] == sha256(prediction.read_bytes()).hexdigest()
    assert receipt["sha256"]["protocol"] == sha256(protocol.read_bytes()).hexdigest()
    reveal_reference(tmp_path)
    scored = study("score")
    assert scored.returncode == 0, scored.stderr


def test_check_index_reports_the_schedule_before_predictions_or_reference(study, tmp_path):
    (tmp_path / "predictions.csv").unlink()
    result = study("check-index")
    assert result.returncode == 0, result.stderr
    planned = json.loads(result.stdout)
    assert planned["targets"] == [{"condition": "fit", "quantity": "displacement", "unit": "m",
                                   "scheduled": 2, "scheduled_trials": 2}]
    assert planned["sha256"]["index"] == sha256((tmp_path / "index.csv").read_bytes()).hexdigest()
    assert planned["sha256"]["protocol"] == sha256((tmp_path / "protocol.json").read_bytes()).hexdigest()
    assert not (tmp_path / "receipt.json").exists()
    assert not (tmp_path / "reference.csv").exists()

    # Two samples from one trial cannot meet the independent-trial minimum.
    repeated_trial = SECOND.replace(",two,1,", ",one,2,")
    (tmp_path / "index.csv").write_text(f"{INDEX}\n{FIRST}\n{repeated_trial}\n", encoding="utf-8")
    insufficient = study("check-index")
    assert insufficient.returncode != 0
    assert "too few samples or trials" in insufficient.stderr


def test_freeze_then_score_same_trials_and_count_unavailable_predictions(study, tmp_path):
    frozen = study("freeze")
    assert frozen.returncode == 0, frozen.stderr
    assert not (tmp_path / "reference.csv").exists()
    reveal_reference(tmp_path)
    scored = study("score")
    assert scored.returncode == 0, scored.stderr

    output = tmp_path / "results.json"
    result = json.loads(output.read_bytes())["targets"][0]
    assert (result["scheduled"], result["scheduled_trials"], result["common_scored"]) == (2, 2, 1)
    soft, exact = (result["methods"][name] for name in ("soft", "exact"))
    assert soft["status"] == "pass"
    assert soft["scores"]["bias"] == 0.25
    assert soft["scores"]["rmse"] == pytest.approx(math.sqrt(0.125))
    assert soft["scores"]["covered"] == 2  # Both interval endpoints are inclusive.
    assert soft["common_scores"]["rmse"] == 0.5
    assert exact["status"] == "fail"
    assert exact["unavailable_reasons"] == {"observation missing": 1}
    assert set(exact["failed_limits"]) == {"min_scored", "min_trials", "min_availability", "max_mean_width"}

    before = output.read_bytes()
    assert study("score").returncode != 0
    assert output.read_bytes() == before


@pytest.mark.parametrize("name", ["protocol.json", "observations.csv", "index.csv", "predictions.csv"])
def test_score_rejects_changed_frozen_file_before_opening_reference(study, tmp_path, name):
    assert study("freeze").returncode == 0
    with (tmp_path / name).open("ab") as stream:
        stream.write(b"\n")
    result = study("score")
    assert result.returncode != 0
    assert "do not match the receipt" in result.stderr
    assert not (tmp_path / "results.json").exists()


@pytest.mark.parametrize("rows", [
    f"{FIRST},1\n",
    f"{FIRST},1\n{FIRST},1\n",
    f"{FIRST},1\n{SECOND.replace(',2,m', ',3,m')},4\n",
])
def test_score_requires_complete_unique_reference_with_matching_metadata(study, tmp_path, rows):
    assert study("freeze").returncode == 0
    reveal_reference(tmp_path, rows)
    assert study("score").returncode != 0
    assert not (tmp_path / "results.json").exists()


def test_prediction_rows_are_required_even_when_no_estimate_is_available(study, tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text("\n".join(PREDICTIONS.splitlines()[:-1]) + "\n", encoding="utf-8")
    assert "for every index row" in study("freeze").stderr
    assert not (tmp_path / "receipt.json").exists()

    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*SECOND.split(","), "exact", 4, 5, 3, ""])
    assert "invalid estimate or interval" in study("freeze").stderr
    assert not (tmp_path / "receipt.json").exists()


def test_no_shared_predictions_leaves_comparison_metrics_empty(study, tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text(PREDICTIONS.replace(f"{FIRST},exact,1,0,2,", f"{FIRST},exact,,,,observation missing"),
                    encoding="utf-8")
    assert study("freeze").returncode == 0
    reveal_reference(tmp_path)
    scored = study("score")
    assert scored.returncode == 0, scored.stderr
    result = json.loads((tmp_path / "results.json").read_bytes())["targets"][0]
    assert result["common_scored"] == 0
    assert result["methods"]["soft"]["common_scores"] is None
    exact = result["methods"]["exact"]
    assert exact["scores"] is None
    assert exact["availability"] == 0
    assert exact["status"] == "fail"
