"""Replay synthetic braking decisions with known state and known sensor delay."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

import uc_automail as uc_al


SEED = 20261129
TRIALS = 320  # Per obstacle outcome, in every sensor condition.
DT = 0.1
BRAKE_DELAY = 0.25
DECELERATION = 5.5
MARGIN_BUFFER = 0.8
LOWER_Z = float(norm.ppf(0.95))
ACCELERATION_SD = 0.65
CONDITIONS = {
    "clean": ((0.25, 0.12), 0.0, 0.0),
    "noisy": ((1.8, 0.70), 0.0, 0.0),
    "noisy_delayed": ((1.8, 0.70), 0.30, 0.0),
    "delayed_range_bias": ((1.8, 0.70), 0.30, 2.0),
}
POLICIES = ("arrival_as_capture", "timestamp_aligned", "timestamp_with_uncertainty")
FIXED_BUFFERS = (0.0, 0.8, 1.6, 2.0, 2.4, 2.8, 3.2, 4.0)


def transition_matrix(seconds):
    return np.array([[1.0, -seconds], [0.0, 1.0]])


def process_noise(seconds):
    influence = np.array([-0.5 * seconds**2, seconds])
    return ACCELERATION_SD**2 * np.outer(influence, influence)


def stopping_distance(speed):
    closing = np.maximum(0.0, speed)
    return BRAKE_DELAY * closing + closing**2 / (2 * DECELERATION)


def margin(mean, covariance):
    closing = mean[:, 1]
    derivative = np.where(closing > 0, -BRAKE_DELAY - closing / DECELERATION, 0.0)
    jacobian = np.column_stack((np.ones(len(mean)), derivative))
    variance = np.einsum("ni,nij,nj->n", jacobian, covariance, jacobian)
    return mean[:, 0] - stopping_distance(closing), np.sqrt(variance)


def observation_trace(gap, speed, active_until, errors, noise_sd, sensor_age, offset):
    # The filter sees only samples whose arrival precedes contact or clearance.
    capture = np.arange(len(errors)) * DT
    visible = capture + sensor_age < active_until
    capture, errors = capture[visible], errors[visible]
    arrival = capture + sensor_age
    measurement = np.column_stack((gap - capture * speed + offset, np.full(len(capture), speed))) + errors * noise_sd
    observation_cov = np.diag(np.asarray(noise_sd)**2)
    transition = transition_matrix(DT)
    identity = np.eye(2)
    tracker = uc_al.ExtendedKalmanFilter(
        initial_mean=measurement[0], initial_covariance=observation_cov,
        transition=lambda state, _: transition @ state, transition_jacobian=lambda state, _: transition,
        measurement=lambda state, _: state, measurement_jacobian=lambda state, _: identity,
        process_covariance=process_noise(DT), observation_covariance=observation_cov,
    )
    filtered = [tracker.step(row) for row in measurement[1:]]
    means = np.vstack([measurement[0], *(row["filtered"] for row in filtered)])
    covariances = np.stack([observation_cov, *(row["filtered_covariance"] for row in filtered)])
    aligned = transition_matrix(sensor_age)
    current = means @ aligned.T
    # The acquisition-time tracker remains causal. Project each posterior to its arrival time.
    projected = (aligned @ covariances) @ aligned.T + process_noise(sensor_age)
    assumed_now, _ = margin(means, covariances)
    center, sd = margin(current, projected)
    lower = center - LOWER_Z * sd
    truth = gap - arrival * speed - stopping_distance(speed)
    return {"arrival": arrival, "assumed_now": assumed_now, "center": center, "lower": lower, "truth": truth}


def apply_rule(candidate, arrival, gap, speed, retained, buffer):
    triggers = np.flatnonzero(candidate <= buffer)
    activated = bool(triggers.size)
    result = {"activated": activated, "contact": False, "contact_speed_kmh": 0.0, "stop_margin_m": None}
    if retained and activated:
        clearance = gap - speed * arrival[triggers[0]]
        true_margin = clearance - stopping_distance(speed)
        result["stop_margin_m"] = float(true_margin)
        result["contact"] = bool(true_margin < 0)
        if result["contact"]:
            usable_distance = max(0, clearance - speed * BRAKE_DELAY)
            result["contact_speed_kmh"] = float(3.6 * np.sqrt(max(0, speed**2 - 2 * DECELERATION * usable_distance)))
    elif retained:
        result.update(contact=True, contact_speed_kmh=float(speed * 3.6))
    return result


def event_outcome(trace, gap, speed, retained):
    margins = zip(POLICIES, (trace["assumed_now"], trace["center"], trace["lower"]), strict=True)
    return {policy: apply_rule(candidate, trace["arrival"], gap, speed, retained, MARGIN_BUFFER)
            for policy, candidate in margins}


def summarize(rows, policy):
    retained = [outcome[policy] for remains, outcome in rows if remains]
    cleared = [outcome[policy] for remains, outcome in rows if not remains]
    margins = [row["stop_margin_m"] for row in retained if row["stop_margin_m"] is not None]
    speeds = [row["contact_speed_kmh"] for row in retained if row["contact"]]
    return {"retained_trials": len(retained), "cleared_trials": len(cleared), "contacts": len(speeds),
            "no_activation_retained": sum(not row["activated"] for row in retained),
            "brake_commands_before_clearance": sum(row["activated"] for row in cleared),
            "median_contact_speed_kmh": float(np.median(speeds)) if speeds else None,
            "median_stop_margin_m_when_activated": float(np.median(margins)) if margins else None}


def run():
    rng = np.random.default_rng(SEED)
    speed = rng.uniform(28, 45, 2 * TRIALS) / 3.6
    gap = rng.uniform(34, 48, 2 * TRIALS)
    retained = np.arange(len(gap)) < TRIALS
    # For targets that leave the path, the unbraked vehicle is still 3–19 m away at clearance.
    clearance_gap = np.where(retained, 0.0, rng.uniform(3, 19, len(gap)))
    event_time = (gap - clearance_gap) / speed
    errors = rng.standard_normal((len(gap), int(np.ceil(event_time.max() / DT)), 2))
    result = {}
    for name, (noise_sd, sensor_age, offset) in CONDITIONS.items():
        outcomes = []
        boundary = []
        for g, v, until, sample, remains in zip(gap, speed, event_time, errors, retained, strict=True):
            trace = observation_trace(g, v, until, sample, noise_sd, sensor_age, offset)
            at_threshold = event_outcome(trace, g, v, remains)
            at_threshold.update({threshold: apply_rule(trace["center"], trace["arrival"], g, v, remains, threshold)
                                 for threshold in FIXED_BUFFERS})
            outcomes.append((remains, at_threshold))
            if remains:
                # One evaluation time per trial, selected by truth for scoring only.
                index = np.argmin(np.abs(trace["truth"] - MARGIN_BUFFER))
                boundary.append([trace[key][index] for key in ("truth", "center", "lower")])
        true_margin, center, lower = np.asarray(boundary).T
        result[name] = {
            "noise_sd_m_mps": list(noise_sd), "sensor_age_s": sensor_age, "range_bias_m": offset,
            "decision_boundary": {"trials": len(lower), "lower_bound_covered": int(np.sum(true_margin >= lower)),
                                  "average_margin_error_m": float(np.mean(center - true_margin)),
                                  "margin_rmse_m": float(np.sqrt(np.mean((center - true_margin)**2)))},
            "policies": {policy: summarize(outcomes, policy) for policy in POLICIES},
            "fixed_point_buffers_m": {str(threshold): summarize(outcomes, threshold) for threshold in FIXED_BUFFERS},
        }
    return {"seed": SEED, "decision_period_s": DT, "actuation_delay_s": BRAKE_DELAY,
            "synthetic_deceleration_mps2": DECELERATION, "margin_buffer_m": MARGIN_BUFFER,
            "one_sided_nominal_probability": 0.95, "conditions": result}


def plot(conditions, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    indices = np.arange(len(conditions))
    for index, (policy, color, label) in enumerate(zip(POLICIES, ("#8a9cac", "#185678", "#ad5524"),
        ("Treat old readings as current", "Align timestamps", "Align + uncertainty"), strict=True)):
        sample = [case["policies"][policy] for case in conditions.values()]
        axes[0].bar(indices + (index - 1) * 0.24, [100 * row["contacts"] / row["retained_trials"] for row in sample],
                    width=0.23, color=color, label=label)
        axes[1].bar(indices + (index - 1) * 0.24, [100 * row["brake_commands_before_clearance"] / row["cleared_trials"]
                                                 for row in sample], width=0.23, color=color)
    axes[0].set(ylabel="Share of trials (%)", title="Contact with an object that stays")
    axes[1].set(title="Brake command before the object clears")
    for axis in axes:
        axis.set_xticks(indices, ["Clean", "Noisy", "Noisy +\ndelay", "Delay +\nrange bias"])
        axis.set_ylim(0, 105)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e5ea")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Emergency braking on synthetic trajectories")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.figure:
        plot(report["conditions"], args.figure)
