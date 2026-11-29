"""Compose raw KITTI scan matches and compare held-out uncertainty models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

from compare import read_kitti_poses
from compare_raw_lidar import align, cloud, heading, read_manifest, scan_reference
import uc_automail as uc_al


HORIZONS = (1, 5, 10, 20, 36)
POSITION_LIMIT = chi2.ppf(0.95, df=2)
YAW_LIMIT = norm.ppf(0.975)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def planar_steps(rotation, position):
    """Project the reference into the starting LiDAR frame before differencing."""
    relative_rotation = rotation[0].T @ rotation
    heading_rad = np.unwrap(np.arctan2(relative_rotation[:, 1, 0], relative_rotation[:, 0, 0]))
    flat_position = ((position - position[0]) @ rotation[0])[:, :2]
    dx, dy = np.diff(flat_position, axis=0).T
    sine, cosine = np.sin(heading_rad[:-1]), np.cos(heading_rad[:-1])
    return np.column_stack((cosine * dx + sine * dy, -sine * dx + cosine * dy, np.diff(heading_rad)))


def compose(steps):
    """Return the accumulated planar pose and its Jacobian over all increments."""
    pose = np.zeros(3)
    jacobian = np.zeros((3, 3 * len(steps)))
    for index, (dx, dy, yaw) in enumerate(steps):
        sine, cosine = np.sin(pose[2]), np.cos(pose[2])
        change_x, change_y = cosine * dx - sine * dy, sine * dx + cosine * dy
        jacobian[0] -= change_y * jacobian[2]
        jacobian[1] += change_x * jacobian[2]
        jacobian[:, 3 * index:3 * index + 3] = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
        pose += [change_x, change_y, yaw]
    return pose, jacobian


def difference(estimate, reference):
    error = estimate - reference
    error[..., 2] = wrap(error[..., 2])
    return error


def position_error_terms(estimates, reference):
    """Decompose endpoint error into increment and heading-rotation terms."""
    def world_displacement(displacement, steps):
        yaw = np.r_[0, np.cumsum(steps[:-1, 2])]
        x, y = displacement.T
        sine, cosine = np.sin(yaw), np.cos(yaw)
        return np.array([cosine @ x - sine @ y, sine @ x + cosine @ y])

    increment = world_displacement(estimates[:, :2] - reference[:, :2], estimates)
    yaw = world_displacement(reference[:, :2], estimates) - world_displacement(reference[:, :2], reference)
    return {"increment_m": increment.tolist(), "heading_rotation_m": yaw.tolist()}


def read_drive(source, poses, calibration, *, min_steps=max(HORIZONS)):
    manifest = read_manifest(source)
    sequence = manifest["sequence"]
    start, end = manifest["window"]
    frames = np.arange(start, end + 1)
    if len(frames) <= min_steps:
        raise ValueError("Need enough consecutive frames for the largest requested horizon")

    observations = []
    match_quality = []
    previous = cloud(source / f"{frames[0]:010d}.bin")
    for frame in frames[1:]:
        current = cloud(source / f"{frame:010d}.bin")
        rotation, shift, nearest_rms, inliers = align(current, previous)
        observations.append([*shift[:2], heading(rotation)])
        match_quality.append([nearest_rms, inliers])
        previous = current

    pose, seconds, extrinsics = read_kitti_poses(poses, calibration, sequence=sequence)
    reference, _, time, time_offset = scan_reference(source, frames, pose, seconds, extrinsics)
    reference_steps = planar_steps(*reference)
    return {"sequence": sequence, "reference": reference_steps, "estimates": np.array(observations),
            "time": time - time[0], "scan_minus_camera_clock_ms": (1000 * time_offset).tolist(),
            "quality_columns": ["clipped_rms_m", "inlier_fraction"], "quality": match_quality,
            "manifest": manifest}


def calibration_model(drive):
    error = difference(drive["estimates"], drive["reference"])
    covariance = np.cov(error, rowvar=False)
    lag = np.array([np.corrcoef(component[:-1], component[1:])[0, 1] for component in error.T])
    rho = float(np.clip(lag.mean(), -0.9, 0.9))
    return covariance, {"sequence": drive["sequence"], "n_increments": len(error),
                        "mean_error_m_m_rad": error.mean(axis=0).tolist(),
                        "step_covariance_m_m_rad": covariance.tolist(),
                        "lag1_forward_lateral_yaw": lag.tolist(), "ar1_rho": rho}


def error_scores(error, covariance):
    normalized_xy = float(error[:2] @ np.linalg.solve(covariance[:2, :2], error[:2]) / POSITION_LIMIT)
    yaw_radius = YAW_LIMIT * np.sqrt(covariance[2, 2])
    return {"position_inside_95": normalized_xy <= 1.0, "yaw_inside_95": bool(abs(error[2]) <= yaw_radius),
            "position_score": np.sqrt(normalized_xy),
            "major_semiaxis_95_m": np.sqrt(np.linalg.eigvalsh(covariance[:2, :2])[-1] * POSITION_LIMIT),
            "yaw_half_width_95_deg": np.rad2deg(yaw_radius)}


def window_covariances(steps, covariance, rho):
    lag = np.abs(np.subtract.outer(np.arange(steps), np.arange(steps)))
    return {"independent": np.kron(np.eye(steps), covariance), "ar1": np.kron(rho**lag, covariance)}


def evaluate(drive, other):
    covariance, model = calibration_model(other)
    estimates, reference = drive["estimates"], drive["reference"]
    horizons = {}
    for length in HORIZONS:
        covariances = window_covariances(length, covariance, model["ar1_rho"])
        records = []
        for offset in range(len(estimates) - length + 1):
            window = slice(offset, offset + length)
            estimated, jacobian = compose(estimates[window])
            actual, _ = compose(reference[window])
            error = difference(estimated, actual)
            interval = {name: error_scores(error, uc_al.propagate_covariance(jacobian, joint))
                        for name, joint in covariances.items()}
            records.append({"start_index": offset,
                            "elapsed_s": float(drive["time"][offset + length] - drive["time"][offset]),
                            "reference_distance_m": float(np.linalg.norm(reference[window, :2], axis=1).sum()),
                            "error_m_m_rad": error.tolist(), "intervals": interval})
        errors = np.array([row["error_m_m_rad"] for row in records])
        xy = np.linalg.norm(errors[:, :2], axis=1)
        yaw = np.rad2deg(errors[:, 2])
        horizons[str(length)] = {"windows": len(records), "overlap": length > 1 and len(records) > 1,
                                 "xy_rmse_m": float(np.sqrt(np.mean(xy**2))),
                                 "xy_absolute_empirical_p95_m": float(np.percentile(xy, 95)),
                                 "yaw_rmse_deg": float(np.sqrt(np.mean(yaw**2))),
                                 "position_inside_counts": {name: sum(row["intervals"][name]["position_inside_95"]
                                                                     for row in records) for name in covariances},
                                 "yaw_inside_counts": {name: sum(row["intervals"][name]["yaw_inside_95"]
                                                                for row in records) for name in covariances},
                                 "details": records}

    trajectory = []
    for length in range(1, len(estimates) + 1):
        estimated, _ = compose(estimates[:length])
        actual, _ = compose(reference[:length])
        error = difference(estimated, actual)
        path_length = np.linalg.norm(reference[:length, :2], axis=1).sum()
        trajectory.append({"time_s": float(drive["time"][length]), "distance_m": float(path_length),
                           "x_error_m": float(error[0]), "y_error_m": float(error[1]),
                           "xy_error_m": float(np.linalg.norm(error[:2])), "yaw_error_deg": float(np.rad2deg(error[2]))})
    return {"calibration": model, "horizons": horizons, "accumulation_from_first_scan": trajectory,
            "endpoint_error_decomposition": position_error_terms(estimates, reference),
            "quality_columns": drive["quality_columns"], "registration_quality": drive["quality"],
            "scan_minus_camera_clock_ms": drive["scan_minus_camera_clock_ms"], "raw_inputs": drive["manifest"]}


def plot(result, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    for (sequence, drive), color, style in zip(result.items(), ("#185678", "#ad5524"), ("-", "--")):
        rows = drive["accumulation_from_first_scan"]
        times = [0, *(row["time_s"] for row in rows)]
        axes[0].plot(times, [0, *(100 * row["xy_error_m"] for row in rows)], style, color=color, linewidth=2,
                     label=f"Sequence {sequence}")
        axes[1].plot(times, [0, *(row["yaw_error_deg"] for row in rows)], style, color=color, linewidth=2)
    axes[0].set(ylabel="Horizontal position error (cm)", ylim=(0, None))
    axes[1].set(ylabel="Signed yaw error (degrees)")
    axes[1].axhline(0, linewidth=0.8, color="#717987")
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.set(xlabel="Time since first scan (s)", xlim=(0, None))
        axis.grid(color="#e1e5ea")
    figure.suptitle("Accumulated error from consecutive raw LiDAR scans")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, nargs=2, required=True)
    parser.add_argument("--kitti-poses", type=Path, required=True)
    parser.add_argument("--kitti-calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    drives = [read_drive(path, args.kitti_poses, args.kitti_calibration) for path in args.raw]
    if {drive["sequence"] for drive in drives} != {"05", "07"}:
        parser.error("provide one window from each of sequences 05 and 07")
    result = {drive["sequence"]: evaluate(drive, other) for drive, other in (drives, drives[::-1])}
    sources = {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
               for file in (args.kitti_poses, args.kitti_calibration)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"sources_sha256": sources, "sequences": result}, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    if args.figure:
        plot(result, args.figure)


if __name__ == "__main__":
    main()
