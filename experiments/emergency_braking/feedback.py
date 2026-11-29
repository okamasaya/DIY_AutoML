"""Compare progressive and emergency-only feedback on virtual longitudinal motion."""

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

import uc_automail as uc_al
from diy_automl.longitudinal_feedback import _advance


DT = 0.1
DURATION_S = 12.0
SAMPLES = round(DURATION_S / DT)
SEED = 20261130
TRIALS = 80
CRUISE_MPS = 40 / 3.6
ACTUATION_STEPS = 2
SENSOR_STEPS = 3
RANGE_SD_M = 1.0
TARGET_PROCESS_SD_M = 0.03
LOWER_Z = 1.6448536269514722
COMFORT_DECEL = 1.6
COMFORT_ACCEL = 1.2
COMFORT_JERK = 1.0
EMERGENCY_DECEL = 5.5
EMERGENCY_JERK = 8.0
COMFORT_RESERVE_M = 4.0
EMERGENCY_RESERVE_M = 1.0
INTENDED_CLEARANCE_M = 3.0


@dataclass(frozen=True)
class Scene:
    initial_speed: float
    obstacle_x: float | None = None
    appears_s: float = 0.0
    clears_s: float = math.inf


SCENES = {
    "open_road": Scene(4.0),
    "visible_obstacle": Scene(CRUISE_MPS, 58.0),
    "late_obstacle": Scene(CRUISE_MPS, 42.0, appears_s=1.6),
    "very_late_obstacle": Scene(CRUISE_MPS, 42.0, appears_s=2.3),
    "clearing_obstacle": Scene(CRUISE_MPS, 58.0, clears_s=2.3),
}


def move(speed, acceleration, command):
    return _advance(speed, acceleration, command, step=DT, brake_cap=EMERGENCY_DECEL)


def predict_pending(speed, acceleration, pending):
    total = 0.0
    for command in pending:
        speed, acceleration, travel = move(speed, acceleration, command)
        total += travel
    return speed, acceleration, total


def stopping_travel(speed, acceleration, pending, brake):
    """Roll out the commands already in the actuator queue, then a braking command."""
    speed, acceleration, total = predict_pending(speed, acceleration, pending)
    while speed > 0:
        speed, acceleration, travel = move(speed, acceleration, brake)
        total += travel
    return total


class VisibleObstacle:
    """Estimate a stationary obstacle's position from timestamped range observations."""

    def __init__(self):
        self.tracker = None

    def lower_gap(self, sensor_origin, measured_range, current_position):
        measurement = [sensor_origin + measured_range]
        if self.tracker is None:
            self.tracker = uc_al.ExtendedKalmanFilter(
                initial_mean=measurement, initial_covariance=[[RANGE_SD_M**2]],
                transition=lambda state, _: state, transition_jacobian=lambda state, _: [[1.0]],
                measurement=lambda state, _: state, measurement_jacobian=lambda state, _: [[1.0]],
                process_covariance=[[TARGET_PROCESS_SD_M**2]], observation_covariance=[[RANGE_SD_M**2]],
            )
            mean, sd = measurement[0], RANGE_SD_M
        else:
            updated = self.tracker.step(measurement)
            mean = updated["filtered"][0]
            sd = math.sqrt(updated["filtered_covariance"][0, 0])
        return mean - current_position - LOWER_Z * sd


def simulate(scene, noise, *, progressive):
    position = acceleration = 0.0
    speed = scene.initial_speed
    pending = deque([(0.0, COMFORT_JERK)] * ACTUATION_STEPS)
    history = [position]
    rows = []
    tracker = VisibleObstacle()
    peak_jerk = peak_decel = peak_accel = 0.0
    emergency_time = None
    emergency = approaching = stopped = contact = False
    stop_gap = contact_speed = None
    comfort_brake = (-COMFORT_DECEL, COMFORT_JERK)
    emergency_brake = (-EMERGENCY_DECEL, EMERGENCY_JERK)

    for index, error in enumerate(noise):
        time = index * DT
        active = scene.obstacle_x is not None and scene.appears_s <= time < scene.clears_s
        capture = index - SENSOR_STEPS
        observed = active and capture >= 0 and capture * DT >= scene.appears_s
        gap_lower = None
        if observed:
            origin = history[capture]
            gap_lower = tracker.lower_gap(origin, scene.obstacle_x - origin + error * RANGE_SD_M, position)

        target = (float(np.clip(CRUISE_MPS - speed, -COMFORT_DECEL, COMFORT_ACCEL)), COMFORT_JERK)
        if gap_lower is not None and not emergency:
            if gap_lower <= stopping_travel(speed, acceleration, pending, emergency_brake) + EMERGENCY_RESERVE_M:
                emergency, emergency_time = True, time
            elif progressive and not approaching:
                approaching = gap_lower <= stopping_travel(speed, acceleration, pending, comfort_brake) + COMFORT_RESERVE_M
        if emergency:
            target = emergency_brake
        elif approaching and gap_lower is not None:
            delayed_speed, _, delayed_travel = predict_pending(speed, acceleration, pending)
            usable_gap = max(0.1, gap_lower - delayed_travel - INTENDED_CLEARANCE_M)
            requested_decel = max(0.35, min(COMFORT_DECEL, delayed_speed**2 / (2 * usable_gap)))
            target = (-requested_decel, COMFORT_JERK)

        pending.append(target)
        speed_before, accel_before = speed, acceleration
        speed, acceleration, travel = move(speed, acceleration, pending.popleft())
        position += travel
        history.append(position)
        next_time = time + DT
        peak_jerk = max(peak_jerk, abs(acceleration - accel_before) / DT)
        peak_decel = max(peak_decel, -acceleration)
        peak_accel = max(peak_accel, acceleration)
        # Evaluate a crossing at its time within this step; clearance may occur mid-step.
        if scene.obstacle_x is not None and position >= scene.obstacle_x > position - travel:
            distance = scene.obstacle_x - (position - travel)
            speed_at_contact = math.sqrt(max(0.0, speed_before**2 + 2 * acceleration * distance))
            crossing_time = time + 2 * distance / (speed_before + speed_at_contact)
            contact = bool(scene.appears_s <= crossing_time < scene.clears_s)
            if contact:
                contact_speed = 3.6 * speed_at_contact
                position, speed, next_time = scene.obstacle_x, speed_at_contact, crossing_time
        if speed == 0 and speed_before > 0 and not contact:
            next_time = time + min(DT, speed_before / -acceleration)
        if active and next_time < scene.clears_s and speed == 0 and not contact:
            stopped, stop_gap = True, scene.obstacle_x - position
        rows.append({"time_s": next_time, "decision_time_s": time, "speed_kmh": 3.6 * speed, "accel_mps2": acceleration,
                     "position_m": position, "gap_lower_m": gap_lower, "emergency": emergency})
        if stopped or contact:
            break

    return {"contact": contact, "stopped_for_obstacle": stopped, "emergency_time_s": emergency_time,
            "stop_gap_m": stop_gap, "contact_speed_kmh": contact_speed, "peak_decel_mps2": peak_decel,
            "peak_accel_mps2": peak_accel, "peak_jerk_mps3": peak_jerk,
            "lowest_speed_kmh": min(row["speed_kmh"] for row in rows), "trace": rows}


def summarize(rows):
    def median(label):
        values = [row[label] for row in rows if row[label] is not None]
        return float(np.median(values)) if values else None

    return {"trials": len(rows), "contacts": sum(row["contact"] for row in rows),
            "obstacle_stops": sum(row["stopped_for_obstacle"] for row in rows),
            "emergency_entries": sum(row["emergency_time_s"] is not None for row in rows),
            **{f"median_{label}": median(label) for label in (
                "stop_gap_m", "contact_speed_kmh", "peak_decel_mps2", "peak_accel_mps2", "peak_jerk_mps3",
                "lowest_speed_kmh", "emergency_time_s",
            )}}


def run():
    rng = np.random.default_rng(SEED)
    speed_delta = rng.uniform(-0.5, 0.5, TRIALS)
    position_delta = rng.uniform(-1.0, 1.0, TRIALS)
    errors = rng.standard_normal((TRIALS, SAMPLES))
    report = {}
    for label, nominal in SCENES.items():
        trial_scenes = [Scene(nominal.initial_speed + dv, None if nominal.obstacle_x is None else nominal.obstacle_x + dx,
                              nominal.appears_s, nominal.clears_s) for dv, dx in zip(speed_delta, position_delta, strict=True)]
        report[label] = {}
        for policy, progressive in (("emergency_only", False), ("progressive", True)):
            rows = [simulate(scene, noise, progressive=progressive) for scene, noise in zip(trial_scenes, errors, strict=True)]
            example = simulate(nominal, np.zeros(SAMPLES), progressive=progressive)
            report[label][policy] = {**summarize(rows), "example_without_noise": example}
    return {"seed": SEED, "decision_period_s": DT, "trials_per_scene": TRIALS,
            "sensor_delay_s": SENSOR_STEPS * DT, "actuator_delay_s": ACTUATION_STEPS * DT, "scenes": report}


def plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.7), layout="constrained", sharex="col")
    for index, (case, title) in enumerate((("visible_obstacle", "Obstacle visible early"), ("late_obstacle", "Obstacle appears late"))):
        for policy, label, color in (("emergency_only", "Emergency-only", "#ad5524"),
                                     ("progressive", "Progressive feedback", "#185678")):
            record = report[case][policy]["example_without_noise"]
            rows = record["trace"]
            times = [0, *(row["time_s"] for row in rows)]
            axes[0, index].plot(times, [40, *(row["speed_kmh"] for row in rows)], color=color, linewidth=2, label=label)
            axes[1, index].plot(times, [0, *(row["accel_mps2"] for row in rows)], color=color, linewidth=2)
        axes[0, index].set_title(title)
        axes[1, index].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Speed (km/h)")
    axes[1, 0].set_ylabel("Acceleration (m/s²)")
    for axis in axes.ravel():
        axis.grid(color="#e1e5ea")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Early, gradual braking and emergency override in simulation")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.figure:
        plot(result["scenes"], args.figure)
