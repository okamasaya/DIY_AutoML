"""Measure how clock alignment, lever arms, and gating affect planar fits."""

import argparse
import json
from pathlib import Path

import numpy as np

from compare import DELAY_S, FINE_BIN, MEASUREMENT_SD, REPEATS, SEED
from compare import fit_observations, lateral_constraint, read_kitti_poses, score, simulated_track

import uc_automail as uc_al


BOOTSTRAPS = 4000
MAX_AGE_S = 0.05


def rotate(yaw, arm):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.stack((cosine * arm[0] - sine * arm[1], sine * arm[0] + cosine * arm[1]), axis=-1)


def at_base(measurement, covariance, arm):
    """Move a measured displacement from the sensor to a base using endpoint headings."""
    yaw_start, yaw_mid, yaw_end = measurement[:, 2:].T
    correction = rotate(yaw_end, arm) - rotate(yaw_start, arm)
    estimate = np.column_stack((measurement[:, :2] - correction, yaw_mid))
    perpendicular = np.array([-arm[1], arm[0]])
    jacobian = np.zeros((len(measurement), 3, 5))
    jacobian[:, :2, :2] = np.eye(2)
    jacobian[:, :2, 2] = rotate(yaw_start, perpendicular)
    jacobian[:, 2, 3] = 1
    jacobian[:, :2, 4] = -rotate(yaw_end, perpendicular)
    return estimate, (jacobian @ covariance) @ jacobian.swapaxes(1, 2)


def residuals(truth, estimate):
    error = estimate - truth
    _, lateral_axis = lateral_constraint(truth)
    signed_side = 100 * np.sum(lateral_axis[:, :2] * error[:, :2], axis=1)
    yaw = np.rad2deg((error[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    return np.column_stack((signed_side, yaw))


def paired_rmse_change(baseline, estimate, resamples):
    """Each row before resampling combines the same complete pass of the route."""
    changes = []
    for errors in (baseline, estimate):
        mse_per_pass = (errors.reshape(REPEATS, -1, 2)**2).mean(axis=1)
        changes.append(np.sqrt(mse_per_pass[resamples].mean(axis=1)))
    limits = np.quantile(changes[1] - changes[0], [0.025, 0.975], axis=0)
    return {"lateral_cm": limits[:, 0].tolist(), "yaw_deg": limits[:, 1].tolist()}


def run_cases(truth, labels, expected_sensor, delayed_yaw, arm, seed):
    repeats = np.tile(truth, (REPEATS, 1))
    mask_labels = np.tile(labels, REPEATS)
    reference_cov = np.diag(MEASUREMENT_SD[[0, 1, 2, 2, 2]] ** 2)
    bins = np.array([*FINE_BIN, FINE_BIN[2], FINE_BIN[2]])
    raw_cov = uc_al.add_quantization_covariance(reference_cov, resolution=bins)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((len(repeats), 5)) * MEASUREMENT_SD[[0, 1, 2, 2, 2]]
    resamples = rng.integers(REPEATS, size=(BOOTSTRAPS, REPEATS))
    observations = np.tile(expected_sensor, (REPEATS, 1))
    stale = observations.copy()
    stale[:, 3] = np.tile(delayed_yaw, REPEATS)
    queued = bins * np.rint((observations + noise) / bins)
    arrived = bins * np.rint((stale + noise) / bins)
    direct = [0, 1, 3]
    sensor_cov = raw_cov[np.ix_(direct, direct)]
    buffered, base_cov = at_base(queued, raw_cov, arm)
    stale_base, _ = at_base(arrived, raw_cov, arm)
    cases = {
        "sensor_point_as_base": (queued[:, direct], sensor_cov, 0),
        "aligned_point_stale_yaw": (stale_base, base_cov, DELAY_S),
        "aligned_point_buffered_yaw": (buffered, base_cov, 0),
    }
    report = {}
    for case, (value, covariance, age_s) in cases.items():
        estimates, eligible, alarm = fit_observations(value, covariance)
        accepted = eligible & ~alarm & (age_s <= MAX_AGE_S)
        ungated, base = estimates["unconstrained"]
        soft, soft_cov = estimates["soft"]
        estimates["gated_soft"] = (np.where(accepted[:, None], soft, ungated),
                                   np.where(accepted[:, None, None], soft_cov, base))
        report[case] = {}
        for label in dict.fromkeys(labels):
            mask = mask_labels == label
            reference = repeats[mask]
            baseline = residuals(reference, ungated[mask])
            methods = {}
            for method, (estimate, fit_covariance) in estimates.items():
                errors = residuals(reference, estimate[mask])
                row = score(reference, estimate[mask], fit_covariance[mask])
                row["lateral_bias_cm"], row["yaw_bias_deg"] = errors.mean(axis=0).tolist()
                if method != "unconstrained":
                    row["rmse_change_95_ci"] = paired_rmse_change(baseline, errors, resamples)
                methods[method] = row
            report[case][str(label)] = {"measurements": int(mask.sum()),
                                         "distance_eligible": int((mask & eligible).sum()),
                                         "residual_alarms": int((mask & alarm).sum()),
                                         "accepted": int((mask & accepted).sum()), "fits": methods}
    return report


def simulate():
    truth, labels, stale_yaw = simulated_track()
    half_turn = np.where(labels == "turn", np.deg2rad(6), 0)
    center = truth[:, 2]
    starts, ends = center - half_turn, center + half_turn
    arm = np.array([1.20, 0.15])
    sensor_shift = truth[:, :2] + rotate(ends, arm) - rotate(starts, arm)
    sensor = np.column_stack((sensor_shift, starts, center, ends))
    return truth, labels, sensor, stale_yaw, arm


def kitti_geometry(camera_pose, timestamps, camera_from_lidar):
    rotation = camera_pose[:, :, :3]
    translation = camera_pose[:, :, 3]
    lidar_origin = translation + rotation @ camera_from_lidar[:, 3]
    lidar_forward = rotation @ camera_from_lidar[:, 0]
    camera_forward = rotation[:, :, 2]
    projection = np.array([[0, 0, 1], [-1, 0, 0]])
    endpoints = np.arange(0, 301, 10)
    times = timestamps[endpoints]
    centers = (times[1:] + times[:-1]) / 2
    camera_displacement = np.diff(translation[endpoints] @ projection.T, axis=0)
    base_displacement = np.diff(lidar_origin[endpoints] @ projection.T, axis=0)
    forward_xy = lidar_forward @ projection.T
    yaw = np.unwrap(np.arctan2(forward_xy[:, 1], forward_xy[:, 0]))
    start, end = yaw[endpoints[:-1]], yaw[endpoints[1:]]
    middle = np.interp(centers, timestamps, yaw)
    stale_yaw = np.interp(centers - DELAY_S, timestamps, yaw)
    truth = np.column_stack((base_displacement, middle))
    camera_xy = camera_forward @ projection.T
    camera_yaw = np.unwrap(np.arctan2(camera_xy[:, 1], camera_xy[:, 0]))
    camera_state = np.column_stack((camera_displacement, np.interp(centers, timestamps, camera_yaw)))
    labels = np.where(np.abs(np.rad2deg(end - start) / np.diff(times)) >= 5, "turn", "other")
    arm = -(camera_from_lidar[:, :3].T @ camera_from_lidar[:, 3])[:2]
    sensor = np.column_stack((camera_displacement, start, middle, end))
    camera_side, _ = lateral_constraint(camera_state)
    lidar_side, _ = lateral_constraint(truth)
    reference = {
        "camera_lever_arm_in_lidar_frame_m": arm.tolist(),
        "reference_lateral_rms_cm": {
            name: {"camera": float(100 * np.sqrt(np.mean(camera_side[labels == name]**2))),
                   "lidar": float(100 * np.sqrt(np.mean(lidar_side[labels == name]**2)))}
            for name in dict.fromkeys(labels)
        },
    }
    return (truth, labels, sensor, stale_yaw, arm), reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kitti-poses", type=Path, required=True)
    parser.add_argument("--kitti-calibration", type=Path, required=True)
    args = parser.parse_args()
    synthetic = simulate()
    geometry, reference = kitti_geometry(*read_kitti_poses(args.kitti_poses, args.kitti_calibration))
    result = {
        "settings": {"seed": SEED + 3, "passes": REPEATS, "paired_bootstrap_resamples": BOOTSTRAPS,
                     "max_observation_age_s": MAX_AGE_S, "buffered_yaw_latency_s": DELAY_S,
                     "simulated_sensor_lever_arm_m": synthetic[-1].tolist()},
        "simulated": run_cases(*synthetic, seed=SEED + 3),
        "kitti_pose_replay": {"reference": reference, "cases": run_cases(*geometry, seed=SEED + 4)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
