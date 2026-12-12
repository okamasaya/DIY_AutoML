"""Draw the English convergence figure from a saved benchmark run."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


PANELS = {
    "quadratic_2d": "Rotated quadratic (2D)",
    "rastrigin_2d": "Rastrigin (2D)",
    "rastrigin_6d": "Rastrigin (6D)",
    "kalman_qr": "Kalman Q and R (2D)",
}
METHODS = {
    "uniform": ("Uniform random", "#50596a", (0, (1, 1.5))),
    "greedy": ("Greedy", "#146b51", (0, (4, 2))),
    "annealing": ("Annealing", "#ad3f29", "solid"),
    "scipy_dual": ("SciPy dual annealing", "#2e55a5", "dashdot"),
}


def plot_panel(axis, traces, problem, name, budget, trials):
    calls = np.arange(1, budget + 1)
    for method, (label, color, style) in METHODS.items():
        scores = np.stack([traces[f"{name}__{budget}__{trial}__{method}__scores"] for trial in range(trials)])
        gaps = np.maximum(0, np.minimum.accumulate(scores, axis=1) - problem["reference_loss"])
        quartiles = np.quantile(gaps, [0.25, 0.50, 0.75], axis=0)
        lower, median, upper = np.where(quartiles > 0, quartiles, np.nan)
        axis.fill_between(calls, lower, upper, step="post", color=color, alpha=0.12, linewidth=0)
        axis.step(calls, median, where="post", color=color, linestyle=style, linewidth=1.25, label=label)
    axis.axhline(problem["tolerance"], color="#666666", linewidth=0.9, linestyle="--", label="Tolerance")
    axis.set(title=PANELS[name], yscale="log", xlim=(1, budget))
    axis.set_xticks([1, budget // 4, budget // 2, 3 * budget // 4, budget])
    axis.grid(axis="y", color="#dedede", linewidth=0.5)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Benchmark directory with results.json and traces.npz")
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True, help="Output figure, .pdf or .png")
    args = parser.parse_args()
    report = json.loads((args.run / "results.json").read_bytes())
    if args.budget not in report["budgets"]:
        parser.error("--budget must be present in the benchmark results")
    if args.output.suffix.lower() not in (".png", ".pdf"):
        parser.error("--output must have a .pdf or .png extension")

    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}), np.load(args.run / "traces.npz") as traces:
        fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), sharex=True)
        fig.subplots_adjust(left=0.12, right=0.975, top=0.865, bottom=0.245, hspace=0.38, wspace=0.25)
        fig.suptitle(f"Continuous search with {args.budget} objective calls", fontsize=12, weight="bold")
        fig.supylabel("Best loss minus reference", x=0.02, fontsize=9)
        fig.supxlabel("Objective calls", y=0.145, fontsize=9)
        for axis, name in zip(axes.flat, PANELS, strict=True):
            plot_panel(axis, traces, report["problems"][name], name, args.budget, report["trials"])
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.062), ncols=5, frameon=False)
        fig.text(0.5, 0.037, f"Median and middle 50% across {report['trials']} starts.", ha="center")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
