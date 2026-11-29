"""Render the paper's AirPassengers figure from its three saved holdout rows."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def render(source, output, *, stacked=False):
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    periods = [row["period"] for row in rows]
    origins = np.array([int(row["origins"]) for row in rows])
    below, within, above = (
        np.array([int(row[key]) for row in rows]) for key in ("below", "within", "above")
    )
    if not np.array_equal(below + within + above, origins):
        raise ValueError("Coverage counts must sum to the number of origins in each period")

    position = np.arange(len(rows))
    colors = {"reference": "#c6d0d9", "selected": "#145b7f", "below": "#9ec4dc", "above": "#b95938"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    grid = (2, 1) if stacked else (1, 2)
    size = (5.25, 5.35) if stacked else (8.2, 3.05)
    figure, (error, coverage) = plt.subplots(*grid, figsize=size, layout="constrained")
    width = .34
    error.bar(position - width / 2, [float(row["last_rmse"]) for row in rows], width=width,
              label="Last observation", color=colors["reference"], edgecolor="#464f58", linewidth=.45)
    error.bar(position + width / 2, [float(row["selected_rmse"]) for row in rows], width=width,
              label="Selected model", color=colors["selected"])
    error.set_ylim(0, 110)
    error.set_ylabel("RMSE (thousand passengers)")
    error.set_title("(a) Point forecast error", loc="left", fontweight="bold")
    error.legend(loc="upper left", frameon=False, fontsize=8)

    bottom = np.zeros_like(origins)
    for counts, label, color, text_color, hatch in (
        (below, "Below", colors["below"], "#17252f", "///"),
        (within, "Within", colors["selected"], "white", None),
        (above, "Above", colors["above"], "white", "xx"),
    ):
        bars = coverage.bar(position, counts, bottom=bottom, width=.56, label=label, color=color,
                            hatch=hatch, edgecolor="#26313a", linewidth=.4)
        coverage.bar_label(bars, labels=[str(value) if value else "" for value in counts],
                           label_type="center", color=text_color, fontsize=9)
        bottom += counts
    coverage.set_ylim(0, 16.4)
    coverage.set_ylabel("Forecast origins")
    coverage.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    coverage.set_title("(b) Observations vs. 95% interval", loc="left", fontweight="bold")
    coverage.legend(loc="upper left", ncols=3, frameon=False, fontsize=8, columnspacing=.8, handlelength=1.2)

    for axis in (error, coverage):
        axis.set_xticks(position, periods)
        axis.set_xlabel("Holdout period")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.yaxis.grid(color="#dbe0e5", linewidth=.6)
    figure.savefig(output, dpi=240)
    plt.close(figure)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=directory / "airpassengers-diagnostics.pdf")
    parser.add_argument("--stacked", action="store_true", help="Stack the plots for a narrow column")
    args = parser.parse_args()
    render(directory / "airpassengers-diagnostics.csv", args.output, stacked=args.stacked)
