"""Test motion-range gating and longitudinal bias on untouched KITTI drives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_lidar_chains import difference, read_drive
from compare_yaw_bias import predict_increment_bias, residual_covariance, train_bias, trajectory_scores


TRAIN_SEQUENCES = {"04", "05", "06", "07"}
TEST_SEQUENCES = {"09", "10"}
INTERVAL = "ar1_with_drive_forward_yaw_offset"


def fit_models(drives):
    return {"yaw": train_bias(drives, "motion_bias"), "forward": train_bias(drives, "motion_bias", component=0)}


def apply_models(drive, models):
    yaw_bias, outside = predict_increment_bias(drive, models["yaw"])
    forward_bias, _ = predict_increment_bias(drive, models["forward"])
    raw = drive["estimates"]
    yaw_clipped, yaw_gated = raw.copy(), raw.copy()
    yaw_clipped[:, 2] -= yaw_bias
    yaw_gated[~outside, 2] -= yaw_bias[~outside]
    joint_clipped, joint_gated = yaw_clipped.copy(), yaw_gated.copy()
    joint_clipped[:, 0] -= forward_bias
    joint_gated[~outside, 0] -= forward_bias[~outside]
    return {"raw": raw, "yaw_clipped": yaw_clipped, "yaw_gated": yaw_gated,
            "joint_clipped": joint_clipped, "joint_gated": joint_gated}, outside


def calibrate_intervals(drives):
    crossfit = []
    for index, held in enumerate(drives):
        estimates, _ = apply_models(held, fit_models(drives[:index] + drives[index + 1:]))
        crossfit.append({method: difference(steps, held["reference"]) for method, steps in estimates.items()})
    intervals = {}
    for method in crossfit[0]:
        report = residual_covariance([fold[method] for fold in crossfit])
        averages = np.array(report["crossfit_mean_residuals_m_m_rad"])
        persistent = np.zeros((3, 3))
        persistent[np.ix_([0, 2], [0, 2])] = np.cov(averages[:, [0, 2]], rowvar=False)
        intervals[method] = (report, persistent)
    return intervals


def evaluate(drives, held_out):
    models = fit_models(drives)
    intervals = calibrate_intervals(drives)
    tests = {}
    for drive in held_out:
        estimates, outside = apply_models(drive, models)
        methods = {}
        for method, steps in estimates.items():
            uncertainty, persistent = intervals[method]
            errors = difference(steps, drive["reference"])
            score = trajectory_scores(drive, steps, uncertainty, drive_covariance=persistent, drive_interval=INTERVAL)
            methods[method] = {"step_forward_bias_cm": float(100 * errors[:, 0].mean()),
                               "step_forward_rmse_cm": float(100 * np.sqrt(np.mean(errors[:, 0]**2))), **score}
        tests[drive["sequence"]] = {"raw_inputs": drive["manifest"], "increments": len(outside),
                                    "outside_calibration": int(outside.sum()), "outside_indices": np.flatnonzero(outside).tolist(),
                                    "duration_s": float(drive["time"][-1]), "methods": methods}
    return {"training": {drive["sequence"]: drive["manifest"] for drive in drives}, "models": models,
            "uncertainty": {method: {**report, "persistent_forward_yaw_covariance": persistent.tolist()}
                            for method, (report, persistent) in intervals.items()}, "held_out": tests}


def plot(test, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    series = {
        "raw": ("Raw", "#185678"), "yaw_clipped": ("Yaw, clipped", "#91a2b2"),
        "yaw_gated": ("Yaw, gated", "#3b826f"), "joint_clipped": ("Yaw + forward, clipped", "#d19a5d"),
        "joint_gated": ("Yaw + forward, gated", "#ad5524"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    indices = np.arange(len(test))
    for index, (method, (label, color)) in enumerate(series.items()):
        windows = [drive["methods"][method]["fixed_windows"]["20"] for drive in test.values()]
        for axis, metric, scale in zip(axes, ("xy_rmse_m", "yaw_rmse_deg"), (100, 1)):
            axis.bar(indices + (index - 2) * 0.15, [window[metric] * scale for window in windows],
                     width=0.145, color=color, label=label)
    axes[0].set_ylabel("Horizontal RMSE (cm)")
    axes[1].set_ylabel("Yaw RMSE (degrees)")
    for axis in axes:
        axis.set_xticks(indices, list(test))
        axis.set_xlabel("Held-out KITTI sequence")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e5ea")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Yaw and longitudinal correction on held-out drives · 20 increments")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-raw", type=Path, nargs=4, required=True)
    parser.add_argument("--held-out-raw", type=Path, nargs=2, required=True)
    parser.add_argument("--kitti-poses", type=Path, required=True)
    parser.add_argument("--kitti-calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    drives = []
    for source in args.calibration_raw + args.held_out_raw:
        drive = read_drive(source, args.kitti_poses, args.kitti_calibration, min_steps=20)
        print(f"Sequence {drive['sequence']}: {len(drive['reference'])} scan matches", flush=True)
        drives.append(drive)
    if {drive["sequence"] for drive in drives[:4]} != TRAIN_SEQUENCES or (
        {drive["sequence"] for drive in drives[4:]} != TEST_SEQUENCES
    ):
        parser.error("use sequences 04–07 for calibration and 09–10 for held-out evaluation")
    report = evaluate(drives[:4], drives[4:])
    report["sources_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (args.kitti_poses, args.kitti_calibration)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.figure:
        plot(report["held_out"], args.figure)


if __name__ == "__main__":
    main()
