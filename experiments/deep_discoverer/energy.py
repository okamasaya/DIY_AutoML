"""Compare straight transits and recorded Deep Discoverer tracks in a drag-work model."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay import load_track


TRANSITS = {
    "descent": ("2025-03-23T19:30:00Z", "2025-03-23T21:30:00Z"),
    "first_ascent": ("2025-03-23T23:22:00Z", "2025-03-23T23:54:00Z"),
    "second_ascent": ("2025-03-24T00:17:00Z", "2025-03-24T01:34:00Z"),
}
POSITION_MEDIAN_SECONDS = 31
VELOCITY_INTERVAL_SECONDS = 120
SENSITIVITY_SECONDS = (30, 60, 120, 240)
WATER_DENSITY_KG_M3 = 1027.0
PUBLISHED_VERTICAL_RATE_M_S = 30 / 60
PUBLISHED_MAX_DEPTH_M = 6000
SCENARIOS, SEED = 4000, 20261128
JOULES_PER_KWH = 3_600_000
HARDWARE_PARAMETERS = ("horizontal_drag_area_m2", "vertical_drag_area_m2", "effective_efficiency")

# Illustrative scenarios, expressed as minimum, mode, maximum.
PARAMETERS = {
    "horizontal_drag_area_m2": (1.0, 3.0, 6.0),
    "vertical_drag_area_m2": (2.0, 5.0, 9.0),
    "effective_efficiency": (0.25, 0.45, 0.65),
    "horizontal_current_m_s": (0.0, 0.05, 0.20),
    "downward_current_m_s": (-0.05, 0.0, 0.05),
}


def transit_track(track, start, end, interval_seconds):
    window = track.loc[start:end]
    if (len(window) < 2 or window.index[0] != pd.Timestamp(start) or window.index[-1] != pd.Timestamp(end)
            or not np.isfinite(window.to_numpy()).all()):
        raise ValueError(f"Incomplete track for {start} to {end}")
    duration = len(window) - 1
    checkpoints = np.r_[np.arange(0, duration, interval_seconds), duration]
    time = window.index[checkpoints]
    actual = window.iloc[checkpoints].to_numpy()
    displacement = actual[-1] - actual[0]
    planned = actual[0] + checkpoints[:, None] / duration * displacement
    seconds = np.diff(checkpoints)
    actual_speed = np.diff(actual, axis=0) / seconds[:, None]
    planned_speed = np.broadcast_to(displacement / duration, actual_speed.shape)
    return time, actual, planned, seconds, actual_speed, planned_speed


def scenario_currents(rng, count):
    direction = rng.uniform(0, 2 * np.pi, count)
    horizontal = rng.triangular(*PARAMETERS["horizontal_current_m_s"], count)
    down = rng.triangular(*PARAMETERS["downward_current_m_s"], count)
    return np.column_stack((horizontal * np.cos(direction), horizontal * np.sin(direction), down))


def drag_power(velocities, current, horizontal_area, vertical_area, efficiency):
    relative = velocities[None] - current[:, None]
    horizontal_speed = np.linalg.norm(relative[..., :2], axis=-1)
    vertical_speed = np.abs(relative[..., 2])
    watts = WATER_DENSITY_KG_M3 / (2 * efficiency[:, None]) * (
        horizontal_area[:, None] * horizontal_speed**3 + vertical_area[:, None] * vertical_speed**3
    )
    return watts


def energy_for_paths(seconds, recorded, straight, current, equipment):
    powers = {"recorded": drag_power(recorded, current, *equipment),
              "straight": drag_power(straight, current, *equipment)}
    energies = {name: power @ seconds / JOULES_PER_KWH for name, power in powers.items()}
    return energies, powers


def percentiles(values):
    return dict(zip(("p05", "p50", "p95"), np.quantile(values, (0.05, 0.50, 0.95)).tolist(), strict=True))


def compare(legs, budget, fuel_factor):
    rng = np.random.default_rng(SEED)
    equipment = tuple(np.r_[PARAMETERS[name][1], rng.triangular(*PARAMETERS[name], SCENARIOS)]
                      for name in HARDWARE_PARAMETERS)
    cumulative = {name: np.zeros(SCENARIOS + 1) for name in ("recorded", "straight")}
    output = {}
    trace = []
    for name, leg in legs.items():
        time, actual, ideal, seconds, actual_speed, ideal_speed = leg
        currents = np.vstack((np.zeros((1, 3)), scenario_currents(rng, SCENARIOS)))
        energy, power = energy_for_paths(seconds, actual_speed, ideal_speed, currents, equipment)
        np.testing.assert_array_less(energy["straight"] - 1e-12, energy["recorded"])
        for condition in cumulative:
            cumulative[condition] += energy[condition]
        vertical_rate = abs(float(ideal_speed[0, 2]))
        output[name] = {
            "start_utc": str(time[0]), "end_utc": str(time[-1]), "duration_seconds": int(seconds.sum()),
            "start_end_east_north_depth_m": actual[[0, -1]].tolist(), "mean_vertical_speed_m_s": vertical_rate,
            "nominal_vertical_rate_headroom_m_s": PUBLISHED_VERTICAL_RATE_M_S - vertical_rate,
            "horizontal_distance_m": {"recorded": float(np.linalg.norm(np.diff(actual[:, :2], axis=0), axis=1).sum()),
                                      "straight": float(np.linalg.norm(ideal[-1, :2] - ideal[0, :2]))},
            "nominal_energy_kwh": {condition: float(values[0]) for condition, values in energy.items()},
            "scenario_energy_kwh": {condition: percentiles(values[1:]) for condition, values in energy.items()},
        }
        trace.append(pd.DataFrame({"leg": name, "start_utc": time[:-1], "end_utc": time[1:], "seconds": seconds,
                                   "recorded_end_east_m": actual[1:, 0], "recorded_end_north_m": actual[1:, 1],
                                   "recorded_end_depth_m": actual[1:, 2], "straight_end_east_m": ideal[1:, 0],
                                   "straight_end_north_m": ideal[1:, 1], "straight_end_depth_m": ideal[1:, 2],
                                   "recorded_nominal_power_w": power["recorded"][0],
                                   "straight_nominal_power_w": power["straight"][0]}))
    totals = {}
    for name, energy in cumulative.items():
        limits = percentiles(energy[1:])
        totals[name] = {"nominal_energy_kwh": float(energy[0]), "scenario_energy_kwh": limits,
                        "nominal_fuel_equivalent_l": float(energy[0]) * fuel_factor,
                        "scenario_fuel_equivalent_l": {key: value * fuel_factor for key, value in limits.items()},
                        "energy_headroom_at_p95_kwh": budget - limits["p95"],
                        "scenario_fraction_over_budget": float((energy[1:] > budget).mean())}
    delta = cumulative["recorded"] - cumulative["straight"]
    totals["paired_difference"] = {"nominal_energy_kwh": float(delta[0]),
                                   "scenario_energy_kwh": percentiles(delta[1:]),
                                   "nominal_fuel_equivalent_l": float(delta[0]) * fuel_factor}
    return output, totals, pd.concat(trace, ignore_index=True)


def sensitivity(track):
    rows = {}
    equipment = tuple(np.array([PARAMETERS[name][1]]) for name in HARDWARE_PARAMETERS)
    for interval in SENSITIVITY_SECONDS:
        totals = {"recorded": 0.0, "straight": 0.0}
        for start, end in TRANSITS.values():
            _, _, _, seconds, recorded, straight = transit_track(track, start, end, interval)
            energy, _ = energy_for_paths(seconds, recorded, straight, np.zeros((1, 3)), equipment)
            for name in totals:
                totals[name] += float(energy[name][0])
        rows[interval] = {"nominal_energy_kwh": totals,
                          "recorded_excess_pct": 100 * (totals["recorded"] / totals["straight"] - 1)}
    return rows


def plot_results(summary, output):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.8, 4.1), layout="constrained")
    left, right = figure.subplots(1, 2)
    for row, title, key in ((1, "Straight reference", "straight"), (0, "Recorded track", "recorded")):
        values = summary["totals"][key]
        limits = values["scenario_energy_kwh"]
        left.hlines(row, limits["p05"], limits["p95"], color="#538aa2", linewidth=5,
                    label="Scenario P05–P95" if row == 1 else None)
        left.plot(values["nominal_energy_kwh"], row, "o", color="#103b55", label="Nominal estimate" if row == 1 else None)
    left.axvline(summary["example_budget_kwh"], color="#984ca2", linestyle="--", label="Example budget")
    left.set(yticks=[0, 1], yticklabels=["Recorded track", "Straight reference"], xlabel="Drag-equivalent energy (kWh)",
             title="Three transits, same endpoints and times", ylim=(-0.45, 1.45))
    left.legend(loc="best", fontsize=8)
    sensitivity_rows = summary["velocity_interval_sensitivity"]
    x = list(sensitivity_rows)
    y = [row["recorded_excess_pct"] for row in sensitivity_rows.values()]
    right.plot(x, y, "o-", color="#13706f")
    right.axvline(summary["velocity_interval_seconds"], color="0.4", linestyle="--", label="Main comparison")
    right.set(xticks=x, xlabel="Velocity interval (s)", ylabel="Recorded excess over straight (%)",
              title="Effect of velocity aggregation")
    right.legend(loc="best", fontsize=8)
    figure.suptitle("Deep Discoverer | NOAA EX2502 DIVE05 transit energy model")
    figure.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-kwh", type=float, default=4.0, help="Illustrative drag-equivalent energy budget")
    parser.add_argument("--fuel-liters-per-kwh", type=float, default=0.30, help="Illustrative marginal generator fuel factor")
    args = parser.parse_args()
    parameters = [args.budget_kwh, args.fuel_liters_per_kwh]
    if not np.isfinite(parameters).all() or min(parameters) <= 0:
        parser.error("Budget and fuel factor must be finite and positive")

    track, source = load_track(args.archive)
    smoothed = track.rolling(POSITION_MEDIAN_SECONDS, center=True).median()
    legs = {name: transit_track(smoothed, *times, VELOCITY_INTERVAL_SECONDS) for name, times in TRANSITS.items()}
    transits, totals, trace = compare(legs, args.budget_kwh, args.fuel_liters_per_kwh)
    summary = {
        "source": source, "position_median_seconds": POSITION_MEDIAN_SECONDS,
        "velocity_interval_seconds": VELOCITY_INTERVAL_SECONDS, "water_density_kg_m3": WATER_DENSITY_KG_M3,
        "nominal_vertical_rate_m_s": PUBLISHED_VERTICAL_RATE_M_S, "published_max_depth_m": PUBLISHED_MAX_DEPTH_M,
        "published_depth_headroom_at_dive_max_m": PUBLISHED_MAX_DEPTH_M - source["maximum_depth_m"],
        "example_budget_kwh": args.budget_kwh, "fuel_factor_l_per_kwh": args.fuel_liters_per_kwh,
        "triangular_scenario_parameters_min_mode_max": PARAMETERS, "scenarios": SCENARIOS, "seed": SEED,
        "transits": transits, "totals": totals, "velocity_interval_sensitivity": sensitivity(smoothed),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    trace.to_csv(args.output / "transit-intervals.csv", index=False, lineterminator="\n")
    plot_results(summary, args.output / "energy.png")


if __name__ == "__main__":
    main()
