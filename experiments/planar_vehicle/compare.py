"""Compare equalities in a planar simulation and, optionally, a KITTI pose replay."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import norm

import uc_automail as uc_al


SEED = 20261129
REPEATS = 96
DETECT_TRIALS = 6000
MEASUREMENT_SD = np.array([0.03, 0.03, np.deg2rad(0.5)])
FINE_BIN = (0.01, 0.01, np.deg2rad(0.1))
COARSE_BIN = (0.10, 0.10, np.deg2rad(1.0))
SOFT_SD_M = 0.04
MIN_TRAVEL_M = 0.50
DELAY_S = 0.25
ALARM_ALPHA = 0.01
MAX_FALSE_ALARM = 0.05
MIN_POWER = 0.80
Z95 = norm.ppf(0.975)


def lateral_constraint(values):
    """Project the displacement on the left axis at midpoint heading."""
    dx, dy, yaw = np.moveaxis(values, -1, 0)
    sine, cosine = np.sin(yaw), np.cos(yaw)
    lateral = -sine * dx + cosine * dy
    jacobian = np.stack((-sine, cosine, -cosine * dx - sine * dy), axis=-1)
    return lateral, jacobian


def simulated_track():
    """One-second chords for constant velocities and turn rate within each segment."""
    # Instantaneous changes between segments make the reference geometry explicit.
    group = np.repeat(["straight", "turn", "stop", "lateral_motion"], 8)
    forward = np.repeat([4.0, 4.0, 0.0, 4.0], 8)
    sideways = np.repeat([0.0, 0.0, 0.0, 0.15], 8)
    yaw_rate = np.repeat(np.deg2rad([0, 12, 0, 0]), 8)
    midpoint = np.cumsum(yaw_rate) - yaw_rate / 2 + np.deg2rad(155)
    chord_scale = np.sinc(yaw_rate / (2 * np.pi))
    dx = chord_scale * (np.cos(midpoint) * forward - np.sin(midpoint) * sideways)
    dy = chord_scale * (np.sin(midpoint) * forward + np.cos(midpoint) * sideways)
    truth = np.column_stack((dx, dy, midpoint))
    return truth, group, midpoint - DELAY_S * yaw_rate


def sensor(target, standard_normal, bins):
    widths = np.asarray(bins)
    perturbed = target + standard_normal * MEASUREMENT_SD
    return widths * np.rint(perturbed / widths)


def observation_covariance(bins):
    return uc_al.add_quantization_covariance(np.diag(MEASUREMENT_SD**2), resolution=bins)


def fit_observations(observations, covariance):
    lateral, jacobian = lateral_constraint(observations)
    eligible = np.linalg.norm(observations[:, :2], axis=1) >= MIN_TRAVEL_M
    exact = observations.copy()
    soft = observations.copy()
    base_covariance = np.broadcast_to(covariance, (len(observations), 3, 3))
    exact_covariance = base_covariance.copy()
    soft_covariance = base_covariance.copy()
    alarms = np.zeros(len(observations), dtype=bool)

    for index in np.flatnonzero(eligible):
        observed = observations[index]
        row = jacobian[index]
        target = [row @ observed - lateral[index]]
        state_covariance = base_covariance[index]
        hard_fit = uc_al.fit_linear_constraints(observed, state_covariance, [row], target)
        soft_fit = uc_al.fit_linear_constraints(observed, state_covariance, [row], target,
                                                constraint_covariance=[[SOFT_SD_M**2]])
        exact[index], exact_covariance[index] = hard_fit["estimate"], hard_fit["covariance"]
        soft[index], soft_covariance[index] = soft_fit["estimate"], soft_fit["covariance"]
        alarms[index] = hard_fit["p_value"] < ALARM_ALPHA

    estimates = {"unconstrained": (observations, base_covariance), "exact": (exact, exact_covariance),
                 "soft": (soft, soft_covariance)}
    return estimates, eligible, alarms


def score(truth, estimate, covariance):
    error = estimate - truth
    yaw_error = (error[:, 2] + np.pi) % (2 * np.pi) - np.pi
    lateral_axis = np.column_stack((-np.sin(truth[:, 2]), np.cos(truth[:, 2])))
    lateral_error = np.sum(error[:, :2] * lateral_axis, axis=1)
    lateral_sd = np.sqrt(np.einsum("ni,nij,nj->n", lateral_axis, covariance[:, :2, :2], lateral_axis))
    yaw_sd = np.sqrt(covariance[:, 2, 2])
    return {
        "displacement_rmse_m": float(np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))),
        "lateral_displacement_rmse_m": float(np.sqrt(np.mean(lateral_error**2))),
        "yaw_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(yaw_error**2)))),
        "lateral_coverage_95": float(np.mean(np.abs(lateral_error) <= Z95 * lateral_sd)),
        "mean_lateral_width_95_m": float(np.mean(2 * Z95 * lateral_sd)),
        "yaw_coverage_95": float(np.mean(np.abs(yaw_error) <= Z95 * yaw_sd)),
        "mean_yaw_width_95_deg": float(np.rad2deg(np.mean(2 * Z95 * yaw_sd))),
    }


def replay(truth, group, delayed_yaw, *, seed, include_bias=False):
    cases = {"synchronized": (FINE_BIN, truth[:, 2]), "coarse": (COARSE_BIN, truth[:, 2]),
             "stale_yaw": (FINE_BIN, delayed_yaw)}
    if include_bias:
        cases["biased_yaw"] = (FINE_BIN, truth[:, 2] + np.deg2rad(1.0))
    repeats = np.tile(truth, (REPEATS, 1))
    repeated_group = np.tile(group, REPEATS)
    errors = np.random.default_rng(seed).standard_normal(repeats.shape)
    rows = {}
    for case, (bins, yaw) in cases.items():
        target = repeats.copy()
        target[:, 2] = np.tile(yaw, REPEATS)
        observed = sensor(target, errors, bins)
        methods, eligible, alarms = fit_observations(observed, observation_covariance(bins))
        rows[case] = {}
        for name in dict.fromkeys(group.tolist()):
            mask = repeated_group == name
            tested = eligible & mask
            rows[case][name] = {
                "intervals": int(np.sum(group == name)),
                "replicates": int(mask.sum()),
                "tested": int(tested.sum()),
                "alarms": int((alarms & mask).sum()),
                "alarm_rate": float(alarms[tested].mean()) if tested.any() else None,
                "fits": {method: score(repeats[mask], estimate[mask], cov[mask])
                         for method, (estimate, cov) in methods.items()},
            }
    return rows


def detection_limits():
    rng = np.random.default_rng(SEED + 1)
    directions = rng.uniform(-np.pi, np.pi, DETECT_TRIALS)
    errors = rng.standard_normal((DETECT_TRIALS, 3))
    travel = 4.0
    forward = np.column_stack((np.cos(directions), np.sin(directions)))
    left = np.column_stack((-forward[:, 1], forward[:, 0]))
    signs = np.where(np.arange(DETECT_TRIALS) % 2 == 0, 1, -1)
    z_critical = norm.isf(ALARM_ALPHA / 2)
    results = {}
    for name, bins in {"fine": FINE_BIN, "coarse": COARSE_BIN}.items():
        covariance = observation_covariance(bins)

        def rejection_rate(displacement, yaw):
            observed = sensor(np.column_stack((displacement, yaw)), errors, bins)
            residual, jacobian = lateral_constraint(observed)
            # The exact fit's pre-update chi-square for one linearized constraint.
            scale = np.sqrt(np.einsum("ni,ij,nj->n", jacobian, covariance, jacobian))
            return float(np.mean(np.abs(residual) > z_critical * scale))

        false_alarm = rejection_rate(travel * forward, directions)
        lateral_steps = [0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24]
        yaw_steps = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        lateral = {str(step): rejection_rate(travel * forward + step * signs[:, None] * left, directions)
                   for step in lateral_steps}
        heading = {str(step): rejection_rate(travel * forward, directions + np.deg2rad(step) * signs)
                   for step in yaw_steps}
        results[name] = {
            "false_alarm_rate": false_alarm, "lateral_detection": lateral, "heading_mismatch_detection": heading,
            "first_lateral_m": next((v for v in lateral_steps if false_alarm <= MAX_FALSE_ALARM
                                     and lateral[str(v)] >= MIN_POWER), None),
            "first_heading_deg": next((v for v in yaw_steps if false_alarm <= MAX_FALSE_ALARM
                                       and heading[str(v)] >= MIN_POWER), None),
        }
    return results


def read_kitti_poses(pose_archive, calibration_archive, *, sequence="07"):
    with ZipFile(pose_archive) as poses:
        with poses.open(f"dataset/poses/{sequence}.txt") as member:
            pose = np.loadtxt(member).reshape(-1, 3, 4)
    with ZipFile(calibration_archive) as calibration:
        with calibration.open(f"dataset/sequences/{sequence}/times.txt") as member:
            timestamp = np.loadtxt(member)
        with calibration.open(f"dataset/sequences/{sequence}/calib.txt") as member:
            line = next(row for row in member if row.startswith(b"Tr:"))
            camera_from_lidar = np.fromstring(line.decode().partition(":")[2], sep=" ").reshape(3, 4)
    if len(pose) != len(timestamp) or len(pose) < 2 or (np.diff(timestamp) <= 0).any():
        raise ValueError(f"Expected consecutive, time-aligned poses and timestamps for KITTI sequence {sequence}")
    return pose, timestamp, camera_from_lidar


def kitti_track(pose_archive, calibration_archive):
    pose, timestamp, _ = read_kitti_poses(pose_archive, calibration_archive)
    if len(pose) < 301:
        raise ValueError("The replay requires the first 301 frames of KITTI sequence 07")

    endpoints = np.arange(0, 301, 10)
    times = timestamp[endpoints]
    centers = (times[:-1] + times[1:]) / 2
    # KITTI odometry poses map camera 0 into the initial camera 0 frame.
    # Use its z and negative x for forward and left on the projection plane.
    position = pose[endpoints][:, [2, 0], 3] * [1, -1]
    yaw = np.unwrap(np.arctan2(-pose[:, 0, 2], pose[:, 2, 2]))
    shifts = np.diff(position, axis=0)
    mid_yaw = np.interp(centers, timestamp, yaw)
    delayed_yaw = np.interp(centers - DELAY_S, timestamp, yaw)
    yaw_rate = np.abs(np.rad2deg(np.diff(yaw[endpoints])) / np.diff(times))
    travel = np.linalg.norm(shifts, axis=1)
    group = np.where(travel < MIN_TRAVEL_M, "low_travel", np.where(yaw_rate >= 5, "turn", "other"))
    truth = np.column_stack((shifts, mid_yaw))
    lateral, _ = lateral_constraint(truth)
    summary = {
        "sequence": "07", "frame_range_inclusive": [0, 300], "seconds": float(times[-1] - times[0]),
        "projected_distance_m": float(travel.sum()), "reference_lateral_rmse_m": float(np.sqrt(np.mean(lateral**2))),
        "reference_lateral_rmse_m_by_group": {name: float(np.sqrt(np.mean(lateral[group == name] ** 2)))
                                              for name in dict.fromkeys(group.tolist())},
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (pose_archive, calibration_archive)},
    }
    return truth, group, delayed_yaw, summary


def plot_detection(results, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained", sharey=True)
    for axis, key, scale, xlabel in (
        (axes[0], "lateral_detection", 100, "Injected lateral displacement (cm)"),
        (axes[1], "heading_mismatch_detection", 1, "Heading mismatch (degrees)"),
    ):
        for case, color, marker, label in (
            ("fine", "#185678", "o", "1 cm / 0.1 degrees"),
            ("coarse", "#ad5524", "s", "10 cm / 1 degree"),
        ):
            series = results[case][key]
            levels = [0, *(float(level) * scale for level in series)]
            rates = [results[case]["false_alarm_rate"], *series.values()]
            axis.plot(levels, rates, color=color, marker=marker, linewidth=1.9, markersize=4, label=label)
        axis.axhline(MIN_POWER, color="#586574", linestyle="--", linewidth=1.1)
        axis.set(xlabel=xlabel, ylim=(-0.02, 1.03))
        axis.grid(axis="y", color="#dce1e6")
    axes[0].set_ylabel("Share flagged")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[1].legend(loc="lower right", frameon=False, title="Position / heading bin")
    figure.suptitle("Detecting violations of the planar motion constraint · 4 m intervals")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kitti-poses", type=Path)
    parser.add_argument("--kitti-calibration", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if bool(args.kitti_poses) != bool(args.kitti_calibration):
        parser.error("supply both KITTI archives to enable the pose replay")

    results = {
        "settings": {"seed": SEED, "noise_repeats": REPEATS, "detection_trials_per_level": DETECT_TRIALS,
                     "position_sd_m": MEASUREMENT_SD[0], "yaw_sd_deg": float(np.rad2deg(MEASUREMENT_SD[2])),
                     "fine_bins_m_m_deg": [*FINE_BIN[:2], float(np.rad2deg(FINE_BIN[2]))],
                     "coarse_bins_m_m_deg": [*COARSE_BIN[:2], float(np.rad2deg(COARSE_BIN[2]))],
                     "min_travel_m": MIN_TRAVEL_M, "soft_constraint_sd_m": SOFT_SD_M, "yaw_delay_s": DELAY_S,
                     "nominal_alarm_alpha": ALARM_ALPHA, "max_false_alarm": MAX_FALSE_ALARM, "min_power": MIN_POWER},
        "simulated": replay(*simulated_track(), seed=SEED, include_bias=True),
        "detection_limits": detection_limits(),
    }
    if args.kitti_poses:
        truth, group, delayed_yaw, metadata = kitti_track(args.kitti_poses, args.kitti_calibration)
        results["kitti"] = {"metadata": metadata, "replay": replay(truth, group, delayed_yaw, seed=SEED + 2)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.figure:
        plot_detection(results["detection_limits"], args.figure)


if __name__ == "__main__":
    main()
