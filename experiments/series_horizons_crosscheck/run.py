"""Compare TimeSeriesPredictor baselines at the saved UC_AutoMaiL forecast origins."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
import numpy as np
import pandas as pd

from diy_automl.reporting import file_sha256
from diy_automl.series_forecast import errors


def prefixes(observed, timestamps, origins):
    parts = [pd.DataFrame({"item_id": int(origin), "timestamp": timestamps[:origin + 1],
                           "target": observed[:origin + 1]}) for origin in origins]
    return TimeSeriesDataFrame.from_data_frame(pd.concat(parts, ignore_index=True))


def run(reference, output):
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    archive = reference / "arrays.npz"
    if (manifest["schema_version"] != 26 or manifest["status"] != "completed"
            or file_sha256(archive) != manifest["artifacts"]["arrays.npz"]):
        raise ValueError("Provide a completed multistep backtest with intact saved arrays")

    options = manifest["settings"]["backtest"]
    window_rows = options["window_rows"]
    steps = np.array(manifest["horizons"])
    with np.load(archive, allow_pickle=False) as saved:
        observed, time, origins = saved["observation"], saved["time"], saved["test_origins"]
        baselines = {"Naive": ("last", {"n_jobs": 1})}
        if "seasonal_forecast" in saved:
            baselines["SeasonalNaive"] = ("seasonal", {"seasonal_period": options["season_length"], "n_jobs": 1})
        expected = {name: saved[f"{model}_forecast"] for name, (model, _) in baselines.items()}

    # Each artificial date represents one observation, even when trade dates have gaps.
    timestamps = pd.date_range("2000-01-01", periods=len(time), freq="D")
    targets = origins[:, None] + steps
    first_test = len(time) - options["windows"] * window_rows
    test_data = prefixes(observed, timestamps, origins)
    output.mkdir(parents=True, exist_ok=False)
    predictor = TimeSeriesPredictor(prediction_length=int(steps[-1]), freq="D", eval_metric="RMSE",
                                    path=str(output / "models"), verbosity=1, log_to_file=False)
    predictor.fit(prefixes(observed, timestamps, [first_test - 1]),
                  hyperparameters={name: params for name, (_, params) in baselines.items()}, enable_ensemble=False)

    location = {"Window": np.repeat((origins + 1 - first_test) // window_rows + 1, len(steps)),
                "Step": np.tile(steps, len(origins)), "Origin": time[np.repeat(origins, len(steps))],
                "Time": time[targets].ravel(), "Observed": observed[targets].ravel()}
    target_index = pd.MultiIndex.from_arrays([np.repeat(origins, len(steps)), timestamps[targets.ravel()]],
                                            names=["item_id", "timestamp"])
    rows, scores = [], []
    for name, forecasts in expected.items():
        prediction = predictor.predict(test_data, model=name, use_cache=False)
        forecasts_external = prediction.loc[target_index, "mean"].to_numpy().reshape(targets.shape)
        difference = np.abs(forecasts_external - forecasts)
        rows.append(pd.DataFrame({"Model": name, **location, "UC_AutoMaiL": forecasts.ravel(),
                                  "AutoGluon": forecasts_external.ravel(), "Absolute difference": difference.ravel()}))
        for j, step in enumerate(steps):
            scores.append({"Model": name, "Step": int(step), "Rows": len(origins),
                           **errors(observed[targets[:, j]], forecasts_external[:, j]),
                           "Max absolute difference": float(difference[:, j].max())})
    comparison = pd.concat(rows, ignore_index=True)
    comparison.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False)
    (output / "reference.json").write_text(json.dumps({
        "reference": str(reference), "arrays_sha256": manifest["artifacts"]["arrays.npz"],
        "input_sha256": manifest["input_sha256"], "autogluon_timeseries": version("autogluon.timeseries"),
        "score": "Point forecast on the original scale, at the same origins and horizons",
    }, indent=2) + "\n", encoding="utf-8")
    np.testing.assert_allclose(comparison["AutoGluon"], comparison["UC_AutoMaiL"], rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.reference, args.output)
