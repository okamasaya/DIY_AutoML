"""Test whether a LiDAR yaw-bias model transfers between KITTI drives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_lidar_chains import compose, difference, error_scores, read_drive, window_covariances
import uc_automail as uc_al


METHODS = ("raw", "constant_bias", "motion_bias")
HORIZONS = (10, 20)
RIDGE_PENALTY = 1.0


def observables(drive):
    duration = np.diff(drive["time"])
    steps = drive["estimates"]
    feature = np.column_stack((np.linalg.norm(steps[:, :2], axis=1), steps[:, 2])) / duration[:, None]
    return feature, duration


def train_bias(drives, method, *, component=2):
    bias_rate = np.concatenate([difference(drive["estimates"], drive["reference"])[:, component] /
                                observables(drive)[1] for drive in drives])
    features = np.concatenate([observables(drive)[0] for drive in drives])
    center, scale = features.mean(axis=0), features.std(axis=0)
    scale = np.where(scale > 0, scale, 1)
    design = (features - center) / scale
    intercept = 0.0 if method == "raw" else float(bias_rate.mean())
    slopes = np.zeros(2)
    if method == "motion_bias":
        slopes = np.linalg.solve(design.T @ design + RIDGE_PENALTY * np.eye(2), design.T @ (bias_rate - intercept))
    return {"intercept": intercept, "slopes": slopes.tolist(), "center": center.tolist(), "scale": scale.tolist(),
            "minimum": features.min(axis=0).tolist(), "maximum": features.max(axis=0).tolist()}


def predict_increment_bias(drive, model):
    features, dt = observables(drive)
    clipped = np.clip(features, model["minimum"], model["maximum"])
    predicted_bias_rate = model["intercept"] + ((clipped - model["center"]) / model["scale"]) @ model["slopes"]
    return predicted_bias_rate * dt, np.any(clipped != features, axis=1)


def correct(drive, model):
    bias, clipped = predict_increment_bias(drive, model)
    corrected = drive["estimates"].copy()
    corrected[:, 2] -= bias
    return corrected, clipped


def uncertainty_from_training(drives, method):
    # Cross-fit each training drive so the residuals also represent transfer to a new route.
    errors = []
    for index, drive in enumerate(drives):
        model = train_bias(drives[:index] + drives[index + 1:], method)
        estimate, _ = correct(drive, model)
        errors.append(difference(estimate, drive["reference"]))
    return residual_covariance(errors)


def residual_covariance(errors):
    means = np.array([error.mean(axis=0) for error in errors])
    centered = [error - mean for error, mean in zip(errors, means)]
    within_covariance = np.cov(np.concatenate(centered), rowvar=False)
    # Build only pairs within a drive; joins between drives have no time meaning.
    left = np.concatenate([error[:-1] for error in centered])
    right = np.concatenate([error[1:] for error in centered])
    denom = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
    lag = np.divide(np.sum(left * right, axis=0), denom, out=np.zeros(3), where=denom > 0)
    return {"rho": float(np.clip(lag.mean(), -0.9, 0.9)), "within_covariance": within_covariance.tolist(),
            "persistent_yaw_variance_rad2": float(np.var(means[:, 2], ddof=1)),
            "crossfit_mean_residuals_m_m_rad": means.tolist()}


def trajectory_scores(drive, steps, uncertainty, *, drive_covariance, drive_interval):
    reference = drive["reference"]
    single = difference(steps, reference)
    endpoint = difference(compose(steps)[0], compose(reference)[0])
    cov = np.array(uncertainty["within_covariance"])
    scores = {}
    for length in HORIZONS:
        window_cov = window_covariances(length, cov, uncertainty["rho"])["ar1"]
        made = {"ar1": window_cov, drive_interval: window_cov + np.kron(np.ones((length, length)), drive_covariance)}
        records = []
        for start in range(len(steps) - length + 1):
            selection = slice(start, start + length)
            pose, jacobian = compose(steps[selection])
            error = difference(pose, compose(reference[selection])[0])
            inside = {label: error_scores(error, uc_al.propagate_covariance(jacobian, joint))
                      for label, joint in made.items()}
            records.append((error, inside))
        errors = np.array([error for error, _ in records])
        scores[str(length)] = {"windows": len(records),
                               "xy_rmse_m": float(np.sqrt(np.mean(np.sum(errors[:, :2]**2, axis=1)))),
                               "yaw_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(errors[:, 2]**2)))),
                               "intervals": {label: {
                                   "position_inside": sum(row[label]["position_inside_95"] for _, row in records),
                                   "yaw_inside": sum(row[label]["yaw_inside_95"] for _, row in records),
                                   "mean_position_major_semiaxis_m": float(np.mean([
                                       row[label]["major_semiaxis_95_m"] for _, row in records])),
                                   "mean_yaw_half_width_deg": float(np.mean([
                                       row[label]["yaw_half_width_95_deg"] for _, row in records])),
                               } for label in made}}
    return {"step_yaw_bias_deg": float(np.rad2deg(single[:, 2].mean())),
            "step_yaw_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(single[:, 2]**2)))),
            "endpoint_xy_error_m": float(np.linalg.norm(endpoint[:2])),
            "endpoint_signed_yaw_error_deg": float(np.rad2deg(endpoint[2])), "fixed_windows": scores}


def score_drive(drive, model, uncertainty):
    steps, clipped = correct(drive, model)
    yaw_offset = np.diag([0, 0, uncertainty["persistent_yaw_variance_rad2"]])
    scores = trajectory_scores(drive, steps, uncertainty, drive_covariance=yaw_offset,
                               drive_interval="ar1_with_drive_yaw_offset")
    return {"model": model, "uncertainty": uncertainty, "feature_clip_count": int(clipped.sum()), **scores}


def evaluate(drives):
    output = {}
    for index, held in enumerate(drives):
        training = drives[:index] + drives[index + 1:]
        features, _ = observables(held)
        output[held["sequence"]] = {
            "training_sequences": [drive["sequence"] for drive in training], "raw_inputs": held["manifest"],
            "steps": len(features), "seconds": float(held["time"][-1]),
            "mean_lidar_speed_mps": float(features[:, 0].mean()),
            "mean_lidar_yaw_rate_degps": float(np.rad2deg(features[:, 1].mean())),
            "methods": {method: score_drive(held, train_bias(training, method),
                                            uncertainty_from_training(training, method)) for method in METHODS},
        }
    return output


def plot(result, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    labels = {"raw": "Raw LiDAR", "constant_bias": "Constant bias", "motion_bias": "Speed + yaw rate"}
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    indices = np.arange(len(result))
    width = 0.24
    for index, (method, color) in enumerate(zip(METHODS, ("#185678", "#8a9cac", "#ad5524"))):
        runs = [drive["methods"][method]["fixed_windows"]["20"] for drive in result.values()]
        for axis, attr, scale in zip(axes, ("xy_rmse_m", "yaw_rmse_deg"), (100, 1)):
            axis.bar(indices + (index - 1) * width, [run[attr] * scale for run in runs], width=width,
                     color=color, label=labels[method])
    axes[0].set_ylabel("Horizontal RMSE (cm)")
    axes[1].set_ylabel("Yaw RMSE (degrees)")
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.set_xticks(indices, list(result))
        axis.set_xlabel("Held-out KITTI sequence")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e5ea")
    figure.suptitle("Transfer of yaw-bias correction · 20 consecutive increments")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, nargs=4, required=True)
    parser.add_argument("--kitti-poses", type=Path, required=True)
    parser.add_argument("--kitti-calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    drives = []
    for path in args.raw:
        drive = read_drive(path, args.kitti_poses, args.kitti_calibration, min_steps=max(HORIZONS))
        drives.append(drive)
        print(f"Sequence {drive['sequence']}: {len(drive['reference'])} scan matches", flush=True)
    if {drive["sequence"] for drive in drives} != {"04", "05", "06", "07"}:
        parser.error("provide one window from each of sequences 04–07")
    drives.sort(key=lambda drive: drive["sequence"])
    sequences = evaluate(drives)
    sources = {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
               for file in (args.kitti_poses, args.kitti_calibration)}
    report = {"feature_units": ["m/s", "rad/s"], "bias_rate_unit": "rad/s", "ridge_penalty": RIDGE_PENALTY,
              "sources_sha256": sources, "sequences": sequences}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.figure:
        plot(sequences, args.figure)


if __name__ == "__main__":
    main()
