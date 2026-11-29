"""Evaluate an installed wheel on NAB NYC Taxi and the official M4 Hourly split."""

import argparse
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import uc_automail as uc_al


OPTIONS = {
    "default": {},
    "adaptive": {"interval_method": "adaptive"},
    "tolerance": {"selection_tolerance": .02},
    "both": {"interval_method": "adaptive", "selection_tolerance": .02},
}
FIELDS = ("forecast", "lower", "upper")
M4_STEPS = tuple(range(1, 49))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def taxi_data(path):
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    expected = pd.date_range("2014-07-01", "2015-01-31 23:30", freq="30min")
    values = frame["value"].to_numpy(dtype=float)
    if not pd.DatetimeIndex(frame["timestamp"]).equals(expected) or not np.isfinite(values).all():
        raise ValueError("Expected the full NAB NYC Taxi series")
    return expected, values


def hourly_data(path):
    rows = pd.read_csv(path, dtype={"item_id": str}, parse_dates=["timestamp"])
    rows = rows.sort_values(["item_id", "timestamp"])
    return {item: group.set_index("timestamp")["target"] for item, group in rows.groupby("item_id")}


def m4_data(train_path, test_path):
    train, test = hourly_data(train_path), hourly_data(test_path)
    if train.keys() != test.keys() or len(train) != 200:
        raise ValueError("Expected the same 200 M4 items in train and test")
    series, scales = [], []
    for item, history in train.items():
        full = test[item]
        if not full.iloc[:-48].equals(history) or not (full.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
            raise ValueError(f"Expected 48 new hourly observations for {item}")
        values = full.to_numpy(dtype=float)
        scale_history = history.to_numpy(dtype=float)[:-12 * 48]
        if len(scale_history) <= 24 or not np.isfinite(values).all():
            raise ValueError(f"Missing or insufficient M4 observations for {item}")
        scale = np.abs(scale_history[24:] - scale_history[:-24]).mean()
        series.append(values)
        scales.append(scale if scale else 1.)
    return tuple(train), series, np.asarray(scales)[:, None]


def metrics(actual, trace, scale=1.):
    forecast, lower, upper = (trace[..., index] for index in range(len(FIELDS)))
    below, above = actual < lower, actual > upper
    width = (upper - lower) / scale
    missed = (np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0)) / scale
    return {
        "points": actual.size, "covered": int((~(below | above)).sum()),
        "below": int(below.sum()), "above": int(above.sum()),
        "rmse": float(np.sqrt(np.mean(((actual - forecast) / scale)**2))),
        "mean_width": float(width.mean()), "mean_interval_score_95": float((width + 40 * missed).mean()),
    }


def run_taxi(times, values, horizons, options):
    result = uc_al.backtest_horizons(values, horizons=horizons, window_rows=2096, windows=3,
                                   models=("seasonal", "ar", "kalman"), season_length=48, **options)
    targets = result["test_origins"][:, None] + result["horizons"]
    if targets.min() != len(values) - 6288 + horizons[0] - 1 or targets.max() != len(values) - 1:
        raise ValueError("Expected the archived NYC Taxi holdout span")
    actual = values[targets]
    trace = np.stack([result["forecasts"]["auto"][field] for field in FIELDS], axis=-1)
    selected = [
        {"first": times[fold["start"]].isoformat(), "last": times[fold["stop"] - 1].isoformat(),
         "models": fold["selected"]}
        for fold in result["folds"]
    ]
    report = {
        "by_step": {step: metrics(actual[:, j], trace[:, j]) for j, step in enumerate(horizons)},
        "selected": selected,
        "candidate_statuses": dict(Counter(row["Status"] for fold in result["folds"]
                                           for row in fold.get("selection_band", ()))),
    }
    return report, {"auto": trace, "actual": actual, "targets": targets}


def forecast_m4(values, options):
    result = uc_al.forecast_horizons(values, horizons=M4_STEPS, holdout_rows=48,
                                   models="seasonal", season_length=24, **options)
    if result["test_origins"].tolist() != [len(values) - 49]:
        raise ValueError("Expected one forecast origin per official 48-hour M4 holdout")
    selected = list(result["selected"].values())
    auto = [[result["forecasts"][model][field][0, j] for field in FIELDS] for j, model in enumerate(selected)]
    seasonal = np.stack([result["forecasts"]["seasonal"][field][0] for field in FIELDS], axis=-1)
    return auto, seasonal, selected, result


def run_m4(items, series, scales, options):
    auto, seasonal, selected, status, completed = [], [], [], Counter(), []
    for values in series:
        auto_path, seasonal_path, chosen, result = forecast_m4(values, options)
        auto.append(auto_path)
        seasonal.append(seasonal_path)
        selected.append(chosen)
        status.update(row["Status"] for row in result.get("selection_band", ()))
        if "interval_evidence" in result:
            completed.append(int(result["interval_evidence"]["completed_paths"][0]))

    actual = np.stack([values[-48:] for values in series])
    traces = {"auto": np.asarray(auto), "seasonal": np.asarray(seasonal)}
    report = {}
    for name, trace in traces.items():
        covered = (trace[..., 1] <= actual) & (actual <= trace[..., 2])
        report[name] = {
            **metrics(actual, trace, scales),
            "paths_fully_covered": int(covered.all(axis=1).sum()),
            "series_below_80pct_coverage": int((covered.mean(axis=1) < .8).sum()),
            "by_12_hour_group": {
                f"{start + 1}-{start + 12}": metrics(actual[:, start:start + 12], trace[:, start:start + 12], scales)
                for start in range(0, 48, 12)
            },
        }
    report.update(selected_counts=dict(Counter(np.asarray(selected).ravel())),
                  candidate_statuses=dict(status), completed_path_counts=dict(Counter(completed)))
    return report, {**traces, "actual": actual, "items": np.asarray(items), "selected": np.asarray(selected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("taxi", "m4-train", "m4-test", "wheel", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if not Path(uc_al.__file__).is_relative_to(sys.prefix):
        raise ValueError("Run with the installed wheel's Python environment")
    options_by_name = OPTIONS if "interval_method" in inspect.signature(uc_al.backtest_horizons).parameters else {
        "default": {},
    }
    args.output.mkdir(parents=True)
    times, taxi = taxi_data(args.taxi)
    items, series, scales = m4_data(args.m4_train, args.m4_test)
    report = {
        "version": uc_al.__version__, "wheel_sha256": digest(args.wheel),
        "input_sha256": {key: digest(getattr(args, key)) for key in ("taxi", "m4_train", "m4_test")},
        "cases": {},
    }
    for name, options in options_by_name.items():
        cases = {}
        for case, (summaries, arrays) in (
            ("taxi-30min", run_taxi(times, taxi, (1,), options)),
            ("taxi-multistep", run_taxi(times, taxi, (6, 24, 48), options)),
            ("m4-hourly", run_m4(items, series, scales, options)),
        ):
            np.savez_compressed(args.output / f"{case}-{name}.npz", **arrays)
            cases[case] = summaries
        report["cases"][name] = cases
        print(f"{uc_al.__version__}: {name} completed.", flush=True)
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
