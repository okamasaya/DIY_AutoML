"""Stress-test the DS longitudinal simulator on fully specified virtual scenes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import numpy as np

import uc_automail as uc_al


SEED = 20261130
TRIALS = 64
SCENES = {
    "steady_lead": uc_al.LongitudinalScenario(40 / 3.6, 14, 40 / 3.6),
    "lead_brakes": uc_al.LongitudinalScenario(40 / 3.6, 19, 30 / 3.6, 1.1, 4.5),
    "weak_braking_and_bias": uc_al.LongitudinalScenario(40 / 3.6, 16, 30 / 3.6, 1.1, 4.5,
                                                        range_bias_m=2, brake_scale=0.65),
    "late_observation": uc_al.LongitudinalScenario(40 / 3.6, 16, 24 / 3.6, 0.4, 4.5,
                                                  visible_from_s=1.5, range_bias_m=2, brake_scale=0.65),
}
METHODS = {
    "emergency_only": {"policy": "emergency_only"},
    "progressive": {"policy": "progressive"},
    "progressive_guarded": {"policy": "progressive", "assumed_brake_scale": 0.65,
                            "range_bias_allowance_m": 2.0, "assumed_lead_deceleration_mps2": 4.5},
}
METHODS["progressive_confirmed"] = {**METHODS["progressive_guarded"], "confirm_lead_braking": True}


def metrics(result):
    trace = result["trace"]
    observations = [row for row in trace if row["decision_gap_lower_m"] is not None]
    gaps = [row["true_gap_m"] for row in trace if row["true_gap_m"] is not None]
    relative = result["contact_relative_speed_mps"]
    return {
        "contact": result["outcome"] == "contact", "emergency": result["emergency_time_s"] is not None,
        "contact_relative_speed_kmh": None if relative is None else 3.6 * relative,
        "min_gap_m": min(gaps), "last_gap_m": gaps[-1],
        "peak_decel_mps2": max(-row["acceleration_mps2"] for row in trace),
        "peak_jerk_mps3": max(abs(row["jerk_mps3"]) for row in trace),
        "lowest_speed_kmh": 3.6 * min(row["speed_mps"] for row in trace),
        "coverage_total": len(observations), "covered": sum(
            row["decision_true_gap_m"] >= row["decision_gap_lower_m"] for row in observations),
    }


def summarize(rows):
    values = {}
    for name in ("contact_relative_speed_kmh", "min_gap_m", "last_gap_m", "peak_decel_mps2", "peak_jerk_mps3", "lowest_speed_kmh"):
        data = [row[name] for row in rows if row[name] is not None]
        values["median_" + name] = float(np.median(data)) if data else None
    return {"trials": len(rows), "contacts": sum(row["contact"] for row in rows),
            "emergency_entries": sum(row["emergency"] for row in rows),
            "covered": int(sum(row["covered"] for row in rows)),
            "coverage_total": sum(row["coverage_total"] for row in rows), **values}


def run(*, profile):
    rng = np.random.default_rng(SEED)
    speed_jitter = rng.uniform(-0.45, 0.45, TRIALS)
    gap_jitter = rng.uniform(-1.2, 1.2, TRIALS)
    output = {}
    performance = {}
    for name, baseline in SCENES.items():
        output[name] = {}
        performance[name] = {}
        for policy, options in METHODS.items():
            outcomes = []
            timings = []
            for index, (speed, gap) in enumerate(zip(speed_jitter, gap_jitter, strict=True)):
                scenario = replace(baseline, ego_speed_mps=baseline.ego_speed_mps + speed, lead_gap_m=baseline.lead_gap_m + gap)
                result = uc_al.simulate_longitudinal_feedback(scenario, **options, seed=SEED + index, profile=profile)
                outcomes.append(metrics(result))
                timings.extend(result.get("update_elapsed_ms", ()))
            output[name][policy] = summarize(outcomes)
            if timings:
                p50, p95, p99 = np.percentile(timings, [50, 95, 99])
                performance[name][policy] = {"samples": len(timings), "p50_ms": float(p50), "p95_ms": float(p95),
                                             "p99_ms": float(p99), "max_ms": max(timings)}
    return {"seed": SEED, "trials_per_scene": TRIALS, "scenes": output}, performance


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
    indexes = np.arange(len(SCENES))
    width = 0.19
    labels = ("Emergency-only", "Progressive", "Progressive + wider bounds", "Wider bounds + braking confirmation")
    for index, (method, color, label) in enumerate(zip(METHODS, ("#8b9dae", "#185678", "#ad5524", "#3b826f"),
                                                       labels, strict=True)):
        values = [entry[method] for entry in report["scenes"].values()]
        position = indexes + (index - 1.5) * width
        axes[0].bar(position, [row["contacts"] for row in values], color=color, width=width, label=label)
        axes[1].bar(position, [row["emergency_entries"] for row in values], color=color, width=width)
    for axis, metric in zip(axes, ("Contacts", "Emergency entries"), strict=True):
        axis.set_ylabel(f"{metric} per {TRIALS} trials")
        axis.set_xticks(indexes, ["Steady\nlead", "Lead\nbrakes", "Weak brakes\n+ range bias", "Late view\n+ bias"])
        axis.set_ylim(0, TRIALS * 1.06)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e5ea")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Longitudinal feedback under simulated disturbances")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--timing-output", type=Path)
    args = parser.parse_args()
    main, timing = run(profile=args.timing_output is not None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(main, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.timing_output:
        args.timing_output.parent.mkdir(parents=True, exist_ok=True)
        environment = {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version()}
        args.timing_output.write_text(json.dumps({"environment": environment, "scenes": timing}, indent=2) + "\n", encoding="utf-8")
    if args.figure:
        plot(main, args.figure)
