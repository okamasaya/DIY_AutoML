"""Audit joint calibration support and the geometry of the lateral constraint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from compare import ALARM_ALPHA, FINE_BIN, lateral_constraint, observation_covariance, sensor
from compare_held_out_corrections import apply_models, fit_models
from compare_lidar_chains import compose, difference, read_drive
from compare_yaw_bias import observables
from validate_alignment import rotate


RADIUS = np.array([2.0, np.deg2rad(10.0)])
MIN_NEIGHBORS = 5
SEED = 20261201


def pose_scores(steps, reference):
    length = 20
    errors = np.array([difference(compose(steps[i:i + length])[0], compose(reference[i:i + length])[0])
                       for i in range(len(steps) - length + 1)])
    return {"windows": len(errors), "xy_rmse_m": float(np.sqrt(np.mean(np.sum(errors[:, :2]**2, axis=1)))),
            "yaw_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(errors[:, 2]**2))))}


def audit_support(training, audit):
    calibration = np.concatenate([observables(drive)[0] for drive in training])
    models = fit_models(training)
    report = {}
    for drive in audit:
        features, _ = observables(drive)
        estimates, outside = apply_models(drive, models)
        scaled = np.abs((features[:, None, :] - calibration[None, :, :]) / RADIUS)
        # A neighbor must meet both physical tolerances in the same increment.
        counts = np.sum(np.all(scaled <= 1, axis=2), axis=1)
        supported = ~outside & (counts >= MIN_NEIGHBORS)
        estimates["yaw_joint_support"] = np.where(supported[:, None], estimates["yaw_clipped"], estimates["raw"])
        estimates["joint_supported_correction"] = np.where(supported[:, None], estimates["joint_clipped"], estimates["raw"])
        methods = ("raw", "yaw_gated", "joint_gated", "yaw_joint_support", "joint_supported_correction")
        report[drive["sequence"]] = {
            "raw_inputs": drive["manifest"], "increments": len(counts), "marginally_supported": int((~outside).sum()),
            "jointly_supported": int(supported.sum()), "neighbor_counts": counts.tolist(),
            "methods": {method: pose_scores(estimates[method], drive["reference"]) for method in methods},
        }
    return {"speed_tolerance_mps": RADIUS[0], "yaw_rate_tolerance_degps": float(np.rad2deg(RADIUS[1])),
            "min_neighbors": MIN_NEIGHBORS, "calibration": {drive["sequence"]: drive["manifest"] for drive in training},
            "audit": report}


def audit_constraint():
    rng = np.random.default_rng(SEED)
    count = 4000
    midpoint = rng.uniform(-np.pi, np.pi, count)
    errors = rng.standard_normal((count, 3))
    arm = (1.2, 0.15)
    covariance = observation_covariance(FINE_BIN)
    limit = norm.isf(ALARM_ALPHA / 2)
    output = {}
    for duration in (0.5, 1.0, 2.0):
        turn = np.deg2rad(12) * duration
        chord = np.sinc(turn / (2 * np.pi)) * duration
        lever = rotate(midpoint + turn / 2, arm) - rotate(midpoint - turn / 2, arm)
        rows = {}
        for lateral_speed in (0.0, 0.15):
            base = chord * rotate(midpoint, (4.0, lateral_speed))
            measured = sensor(np.column_stack((base + lever, midpoint)), errors, FINE_BIN)
            at_vehicle_base = measured.copy()
            at_vehicle_base[:, :2] -= lever  # Known endpoints isolate the change of reference point.
            counts = {}
            for name, state in {"sensor_point_as_base": measured, "corrected_vehicle_base": at_vehicle_base}.items():
                residual, jacobian = lateral_constraint(state)
                scale = np.sqrt(np.einsum("ni,ij,nj->n", jacobian, covariance, jacobian))
                counts[name] = int(np.sum(np.abs(residual) > limit * scale))
            rows[str(lateral_speed)] = counts
        output[str(duration)] = rows
    return {"seed": SEED, "samples_per_condition": count, "alarm_alpha": ALARM_ALPHA,
            "lateral_mps": [0.0, 0.15], "alarm_counts_by_duration_s": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_dir
    poses, calibration = root / "data_odometry_poses.zip", root / "data_odometry_calib.zip"
    drives = {}
    for name in ("04", "05", "06", "07", "09", "10", "02"):
        drive = read_drive(root / f"kitti-chain-{name}", poses, calibration, min_steps=20)
        if drive["sequence"] != name:
            raise ValueError(f"incorrect raw manifest for sequence {name}")
        drives[name] = drive
        print(f"Sequence {name}: {len(drive['reference'])} scan matches", flush=True)
    report = {"pose_archives_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (poses, calibration)},
              "support": audit_support([drives[name] for name in ("04", "05", "06", "07")],
                                       [drives[name] for name in ("09", "10", "02")]),
              "constraint": audit_constraint()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
