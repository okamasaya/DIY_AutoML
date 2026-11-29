"""Evaluate new hourly-pattern data and rank all wheel interval comparisons."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import uc_automail as uc_al

from additional import FIELDS, OPTIONS, digest, metrics


STEPS = (1, 6, 24)
NAMES = {
    "air-passengers": "AirPassengers",
    "kioxia": "Kioxia",
    "stable": "Synthetic stable",
    "level-shift": "Synthetic level shift",
    "taxi": "NYC Taxi",
    "m4-hourly": "M4 Hourly",
    "appliances-energy": "Appliances Energy",
    "machine-temperature": "Machine Temperature",
}


def load_energy(path):
    with ZipFile(path) as archive:
        name, = [name for name in archive.namelist() if Path(name).name == "energydata_complete.csv"]
        with archive.open(name) as source:
            return pd.read_csv(source, usecols=["date", "Appliances"], parse_dates=["date"])


def regular_section(frame, time, column, minutes):
    times = frame[time]
    values = frame[column].to_numpy(dtype=float)
    if times.isna().any() or not np.isfinite(values).all():
        raise ValueError("Expected finite observations and valid timestamps")
    breaks = np.flatnonzero(times.diff().iloc[1:] != pd.Timedelta(minutes=minutes)) + 1
    edges = np.r_[0, breaks, len(frame)]
    first, limit = max(zip(edges[:-1], edges[1:], strict=True), key=lambda pair: (pair[1] - pair[0], pair[0]))
    return times.iloc[first:limit].reset_index(drop=True), values[first:limit], breaks.tolist()


def benchmark(times, values, minutes):
    day = 24 * 60 // minutes
    report = {}
    traces = {}
    for mode, options in OPTIONS.items():
        result = uc_al.backtest_horizons(
            values, horizons=STEPS, windows=3, window_rows=day * 7,
            models=("seasonal", "ar", "kalman"), season_length=day, **options,
        )
        actual = values[result["test_origins"][:, None] + result["horizons"]]
        trace = np.stack([result["forecasts"]["auto"][field] for field in FIELDS], axis=-1)
        if mode != "default":
            np.testing.assert_array_equal(traces["test_origins"], result["test_origins"])
            np.testing.assert_array_equal(traces["actual"], actual)
        if mode == "adaptive":
            np.testing.assert_array_equal(traces["default"][..., 0], trace[..., 0])
        traces[mode] = trace
        traces["actual"] = actual
        traces["test_origins"] = result["test_origins"]
        report[mode] = {
            "overall": metrics(actual, trace),
            "by_step": {step: metrics(actual[:, j], trace[:, j]) for j, step in enumerate(STEPS)},
            "windows": [
                {
                    "start": times.iloc[fold["start"]].isoformat(),
                    "end": times.iloc[fold["stop"] - 1].isoformat(),
                    "selected": fold["selected"],
                    "selection_rmse": [
                        {key: row[key] for key in ("Step", "Model", "Selection RMSE")} for row in fold["scores"]
                    ],
                }
                for fold in result["folds"]
            ],
        }
    return report, traces


def read_horizon_report(path):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["version"] != uc_al.__version__ or digest(path / "arrays.npz") != manifest["artifacts"]["arrays.npz"]:
        raise ValueError(f"Archived arrays or wheel version differ in {path}")
    with np.load(path / "arrays.npz", allow_pickle=False) as saved:
        steps = manifest["horizons"]
        actual = saved["observation"][saved["test_origins"][:, None] + steps]
        trace = np.stack([saved[f"auto_{field}"] for field in FIELDS], axis=-1)
    return metrics(actual, trace)


def read_taxi_report(path, mode):
    actual, trace = [], []
    for case in ("taxi-30min", "taxi-multistep"):
        with np.load(path / f"{case}-{mode}.npz", allow_pickle=False) as data:
            actual.append(data["actual"].ravel())
            trace.append(data["auto"].reshape(-1, len(FIELDS)))
    return metrics(np.concatenate(actual), np.concatenate(trace))


def comparison(case, default, adaptive):
    first, later = (row["mean_interval_score_95"] for row in (default, adaptive))
    return {"case": case, "name": NAMES[case], "default": default, "adaptive": adaptive,
            "score_change_pct": 100 * (later / first - 1) if first else None}


def plot(path, best, worst):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [worst, best]
    names = [row["name"] for row in rows]
    colors = ["#a14b30", "#166b83"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), layout="constrained")
    axes[0].barh(names, [100 + row["score_change_pct"] for row in rows], color=colors)
    axes[0].axvline(100, color="#444444", linestyle="--", linewidth=1)
    axes[0].set(xlabel="Updated interval score (% of baseline)")
    for index, (row, color) in enumerate(zip(rows, colors, strict=True)):
        a, b = (100 * row[mode]["covered"] / row[mode]["points"] for mode in ("default", "adaptive"))
        axes[1].plot([a, b], [index, index], color=color, linewidth=2)
        axes[1].scatter(a, index, facecolors="white", edgecolors=color, zorder=3,
                        label="Baseline" if index == 0 else None)
        axes[1].scatter(b, index, color=color, zorder=3, label="Updated" if index == 0 else None)
    axes[1].set(yticks=[0, 1], yticklabels=names, xlabel="Empirical coverage (%)")
    axes[1].axvline(95, color="#444444", linestyle="--", linewidth=1)
    axes[1].legend(loc="best", fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("energy", "temperature", "wheel", "previous-runs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if not Path(uc_al.__file__).is_relative_to(sys.prefix):
        raise ValueError("Run using the environment with the installed wheel")
    args.output.mkdir(parents=True)
    new_cases = {}
    inputs = (
        ("appliances-energy", args.energy, load_energy(args.energy), "date", "Appliances", 10),
        ("machine-temperature", args.temperature, pd.read_csv(args.temperature, parse_dates=["timestamp"]),
         "timestamp", "value", 5),
    )
    for case, path, frame, clock, target, minutes in inputs:
        times, values, breaks = regular_section(frame, clock, target, minutes)
        report, traces = benchmark(times, values, minutes)
        np.savez_compressed(args.output / f"{case}.npz", **traces)
        new_cases[case] = {
            "input_sha256": digest(path), "source_rows": len(frame), "rows_used": len(values),
            "sampling_minutes": minutes, "first": times.iloc[0].isoformat(), "last": times.iloc[-1].isoformat(),
            "timestamp_discontinuity_indices": breaks, "modes": report,
        }
        print(f"{case}: {len(values):,} rows, all four settings evaluated.", flush=True)

    ranked = []
    for case in ("air-passengers", "kioxia", "stable", "level-shift"):
        folder = args.previous_runs / "comparison" / case
        ranked.append(comparison(case, *(read_horizon_report(folder / mode) for mode in ("default", "adaptive"))))
    prior = args.previous_runs / "additional" / "current-replay"
    previous_report = json.loads((prior / "results.json").read_text())
    wheel_sha256 = digest(args.wheel)
    if previous_report["version"] != uc_al.__version__ or previous_report["wheel_sha256"] != wheel_sha256:
        raise ValueError("NYC Taxi and M4 Hourly must use the same wheel")
    ranked.append(comparison("taxi", *(read_taxi_report(prior, mode) for mode in ("default", "adaptive"))))
    prior_summary = previous_report["cases"]
    ranked.append(comparison("m4-hourly", *(prior_summary[mode]["m4-hourly"]["auto"]
                                           for mode in ("default", "adaptive"))))
    for name, data in new_cases.items():
        ranked.append(comparison(name, *(data["modes"][mode]["overall"] for mode in ("default", "adaptive"))))

    eligible = sorted((row for row in ranked if row["score_change_pct"] is not None),
                      key=lambda row: row["score_change_pct"])
    result = {"version": uc_al.__version__, "wheel_sha256": wheel_sha256,
              "new_cases": new_cases, "comparisons": ranked,
              "best": eligible[0]["case"], "worst": eligible[-1]["case"]}
    (args.output / "article-results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    plot(args.output / "contrast.png", eligible[0], eligible[-1])


if __name__ == "__main__":
    main()
