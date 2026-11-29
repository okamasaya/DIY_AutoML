"""Compare early wider forecast intervals on the official M4 Hourly holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HORIZON = 48
PERIOD = 24
ROUNDS = (1, 2, 4, 8, 12)
TARGET = 0.95
EARLY_QUANTILE = 0.99
RECENT_ROUNDS = 2
STRESS_ERROR_MULTIPLIER = 2.0


def load_series(path):
    rows = pd.read_csv(path, usecols=["item_id", "timestamp", "target"], dtype={"item_id": str})
    rows["timestamp"] = pd.to_datetime(rows["timestamp"])
    if rows.isna().any().any() or not np.isfinite(rows["target"]).all():
        raise ValueError(f"Missing or invalid observations in {path}")
    rows = rows.sort_values(["item_id", "timestamp"])
    intervals = rows.groupby("item_id")["timestamp"].diff().dropna()
    if not intervals.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(f"Expected contiguous hourly observations per item in {path}")
    return {item: group.set_index("timestamp")["target"] for item, group in rows.groupby("item_id")}


def seasonal_error(values, start):
    prediction = np.tile(values[start - PERIOD:start], HORIZON // PERIOD)
    return values[start:start + HORIZON] - prediction


def error_arrays(train, test):
    if train.keys() != test.keys():
        raise ValueError("The training and test CSVs must contain the same series")
    calibration, holdout = [], []
    for item, history in train.items():
        complete = test[item]
        if len(complete) != len(history) + HORIZON or not complete.iloc[:len(history)].equals(history):
            raise ValueError(f"{item} must retain the training history and add exactly 48 actual values")
        starts = np.arange(len(history) - max(ROUNDS) * HORIZON, len(history), HORIZON)
        if starts[0] <= PERIOD:
            raise ValueError(f"{item} needs enough history to scale the calibration errors")
        prefix = history.to_numpy()[:starts[0]]
        seasonal_change = np.mean(np.abs(prefix[PERIOD:] - prefix[:-PERIOD]))
        scale = seasonal_change if seasonal_change > 0 else 1.0
        values = complete.to_numpy()
        calibration.append([seasonal_error(values, start) / scale for start in starts])
        holdout.append(seasonal_error(values, len(history)) / scale)
    return np.asarray(calibration), np.asarray(holdout)


def quantile_radius(errors, quantile):
    return np.quantile(np.abs(errors), quantile, axis=(0, 1), method="higher")


def evaluate(errors, radius):
    outside = np.maximum(np.abs(errors) - radius, 0)
    covered = outside == 0
    return {
        "points_covered": int(covered.sum()),
        "coverage": float(covered.mean()),
        "paths_fully_covered": int(covered.all(axis=1).sum()),
        "series_below_80pct_coverage": int((covered.mean(axis=1) < 0.8).sum()),
        "points_below_lower": int((errors < -radius).sum()),
        "points_above_upper": int((errors > radius).sum()),
        "coverage_by_12_hour_group": covered.reshape(len(errors), -1, 12).mean(axis=(0, 2)).tolist(),
        "mean_scaled_width": float(2 * radius.mean()),
        "mean_scaled_interval_score": float(2 * radius.mean() + 2 / (1 - TARGET) * outside.mean()),
    }


def score_calibration(calibration, holdout):
    rounds = calibration.shape[1]
    early_quantile = TARGET + (EARLY_QUANTILE - TARGET) / np.sqrt(rounds)
    fixed = quantile_radius(calibration, TARGET)
    early = quantile_radius(calibration, early_quantile)
    recent_floor = quantile_radius(calibration[:, -RECENT_ROUNDS:], TARGET)
    guarded = np.maximum(early, recent_floor)
    return {
        "rounds": rounds,
        "early_quantile": float(early_quantile),
        "horizons_widened_by_recent_floor": int((guarded > early).sum()),
        "fixed": evaluate(holdout, fixed),
        "early_margin": evaluate(holdout, early),
        "early_margin_with_recent_floor": evaluate(holdout, guarded),
    }


def stress_check(calibration, holdout):
    # Change the size of existing residuals to isolate the calibration policy.
    # The original series and the point forecasts stay fixed.
    larger_errors = STRESS_ERROR_MULTIPLIER * holdout
    increased_recent_errors = calibration.copy()
    increased_recent_errors[:, -RECENT_ROUNDS:] *= STRESS_ERROR_MULTIPLIER
    return {
        "holdout_only": score_calibration(calibration, larger_errors),
        "also_visible_in_recent_rounds": score_calibration(increased_recent_errors, larger_errors),
    }


def plot(path, comparisons):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = (
        ("fixed", "Fixed 95th percentile", "#596472", "o"),
        ("early_margin_with_recent_floor", "Wider with recent-error floor", "#166b83", "D"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    for key, label, color, marker in methods:
        coverage = [100 * row[key]["coverage"] for row in comparisons]
        width = [row[key]["mean_scaled_width"] for row in comparisons]
        axes[0].plot(ROUNDS, coverage, label=label, color=color, marker=marker, markersize=4)
        axes[1].plot(ROUNDS, width, label=label, color=color, marker=marker, markersize=4)
    axes[0].axhline(100 * TARGET, color="#333333", linestyle=":", linewidth=1, label="95% target")
    axes[0].set(ylabel="Holdout point coverage (%)")
    axes[1].set(ylabel="Mean scaled interval width")
    for axis in axes:
        axis.set(xticks=ROUNDS, xlabel="Completed 48-hour calibration rounds per series")
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7, loc="best")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    calibration, holdout = error_arrays(load_series(args.train), load_series(args.test))
    comparisons = [score_calibration(calibration[:, -rounds:], holdout) for rounds in ROUNDS]
    results = {
        "input_sha256": {key: hashlib.sha256(getattr(args, key).read_bytes()).hexdigest() for key in ("train", "test")},
        "series": len(holdout),
        "holdout_points": holdout.size,
        "seasonal_period_hours": PERIOD,
        "horizon_hours": HORIZON,
        "target_point_coverage": TARGET,
        "early_quantile_at_one_round": EARLY_QUANTILE,
        "recent_rounds_for_width_floor": RECENT_ROUNDS,
        "point_forecast_mean_scaled_absolute_error": float(np.abs(holdout).mean()),
        "comparisons": comparisons,
        "residual_stress_check": {
            "error_multiplier": STRESS_ERROR_MULTIPLIER,
            **stress_check(calibration, holdout),
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    plot(args.output / "coverage-width.png", comparisons)
    print(f"Compared {len(comparisons)} calibration sizes on {holdout.size:,} holdout points.")


if __name__ == "__main__":
    main()
