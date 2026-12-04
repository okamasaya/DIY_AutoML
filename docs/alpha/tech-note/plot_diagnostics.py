"""Plot saved alpha evidence for the Tech. Note. Run from any directory."""

import csv
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "experiments/failure_cases/evidence"
FIGURES = Path(__file__).resolve().with_name("figures")
BLUE = "#1c455b"
ORANGE = "#b35b22"
TEAL = "#268276"


def read_rows(name):
    with (EVIDENCE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


def save(figure, name):
    figure.savefig(FIGURES / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def draw_air_passengers():
    rows = [row for row in read_rows("air-passengers.csv") if row["step"] == "3"]
    figure, axes = plt.subplots(1, 3, sharey=True, figsize=(8.2, 3.0), layout="constrained")
    for window, axis in enumerate(axes, start=1):
        block = [row for row in rows if int(row["window"]) == window]
        dates = [datetime.strptime(row["target"], "%Y-%m") for row in block]
        lower = column(block, "lower")
        upper = column(block, "upper")
        actual = column(block, "observed")
        axis.fill_between(dates, lower, upper, color=BLUE, alpha=0.16, label="Nominal 95%")
        axis.plot(dates, column(block, "selected_forecast"), color=BLUE, label="Forecast")
        axis.plot(dates, actual, ".-", color=ORANGE, label="Observed")
        covered = np.count_nonzero((lower <= actual) & (actual <= upper))
        axis.set_title(f"Window {window}: {covered}/{len(block)} covered")
        axis.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        axis.tick_params(axis="x", labelsize=7)
        axis.set_xlabel("Target month")
    axes[0].set_ylabel("Passengers (thousands)")
    axes[-1].legend(loc="lower right", fontsize=7)
    save(figure, "air-passengers-three-step.pdf")


def draw_level_shift():
    names = ("stable.csv", "level-shift.csv")
    figure, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(7.2, 4.3), layout="constrained")
    for axis, name, title in zip(axes, names, ("Stable control", "Level shift from row index 80")):
        rows = [
            row for row in read_rows(name)
            if row["step"] == "5" and row["window"] == "2"
        ]
        targets = column(rows, "target")
        observed = column(rows, "observed")
        lower = column(rows, "lower")
        upper = column(rows, "upper")
        axis.fill_between(targets, lower, upper, color=BLUE, alpha=0.18, label="Nominal 95%")
        axis.plot(targets, column(rows, "selected_forecast"), "s--", color=BLUE, label="Forecast")
        axis.plot(targets, observed, ".-", color=ORANGE, label="Observed")
        missed = (observed < lower) | (observed > upper)
        axis.scatter(targets[missed], observed[missed], facecolors="none", edgecolors=ORANGE, s=62)
        axis.axvline(80, color="#54616b", linestyle=":", linewidth=1)
        axis.set_title(title, loc="left")
        axis.set_ylabel("Synthetic value")
    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    axes[-1].set_xticks(targets[::2])
    axes[-1].set_xlabel("Target row index (zero-based)")
    save(figure, "level-shift-control.pdf")


def draw_ascent():
    rows = [row for row in read_rows("deep-discoverer-delay.csv") if row["segment"] == "ascent"]
    seconds = column(rows, "scored_second")
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(7.2, 4.9), layout="constrained")
    for axis, coordinate in zip(axes, ("east", "north", "depth")):
        reference = column(rows, "reference_" + coordinate)
        for method, color, marker, label in (
            ("keep_timestamps", BLUE, ".", "Time-aligned"),
            ("use_stale", ORANGE, "x", "Use stale at arrival"),
        ):
            error = column(rows, method + "_" + coordinate) - reference
            axis.scatter(seconds, error, color=color, marker=marker, s=8, label=label)
        axis.axhline(0, color="#54616b", linewidth=0.8)
        axis.set_ylabel(f"{coordinate.title()} error (m)")
    axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[-1].set_xlabel("Seconds since evaluation window began")
    save(figure, "deep-discoverer-ascent.pdf")


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False})
    draw_air_passengers()
    draw_level_shift()
    draw_ascent()


if __name__ == "__main__":
    main()
