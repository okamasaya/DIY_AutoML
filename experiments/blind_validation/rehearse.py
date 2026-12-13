"""Rehearse the freeze and score workflow with publicly known synthetic truth."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm

import uc_automail as uc_al

from . import score


Z95 = norm.ppf(0.975)


def write_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def rehearse(folder, methods, target, index, observations, predictions, reference):
    folder.mkdir()
    files = SimpleNamespace(**{name: folder / f"{name}.csv" for name in
                               ("observations", "index", "predictions", "reference")},
                            protocol=folder / "protocol.json", receipt=folder / "receipt.json",
                            output=folder / "results.json", action="freeze")
    score.write_json(files.protocol, {"methods": list(methods), "nominal_coverage": 0.95, "targets": [target]})
    write_csv(files.observations, *observations)
    write_csv(files.index, score.INDEX_FIELDS, index)
    write_csv(files.predictions, score.PREDICTION_FIELDS, predictions)
    score.run(files)
    write_csv(files.reference, score.REFERENCE_FIELDS, reference)
    files.action = "score"
    score.run(files)


def pendulum(source, output):
    settings = json.loads((source / "results.json").read_bytes())
    methods = {"nonlinear_ekf": "large_matched.npz", "linearized_ekf": "large_linearized.npz"}
    with np.load(source / methods["nonlinear_ekf"]) as data:
        truth = data["truth"][..., 0]
        measurements = data["observations"][..., 0]
        controls = data["controls"]
    warmup, step_seconds = settings["warmup_steps"], settings["step_seconds"]
    trials, steps = truth.shape
    index = [("large_amplitude", trial, step, "angle", f"{step * step_seconds:.6f}", "rad")
             for trial in range(trials) for step in range(warmup, steps)]
    observations = ((trial, step, f"{step * step_seconds:.6f}", measurements[trial, step], controls[step])
                    for trial in range(trials) for step in range(steps))
    predictions = []
    for method, name in methods.items():
        with np.load(source / name) as data:
            np.testing.assert_array_equal(data["observations"][..., 0], measurements)
            np.testing.assert_array_equal(data["controls"], controls)
            np.testing.assert_array_equal(data["truth"][..., 0], truth)
            estimate = data["estimates"][..., 0]
            radius = Z95 * np.sqrt(data["variances"][..., 0])
        for row in index:
            trial, step = row[1:3]
            point, half_width = estimate[trial, step], radius[trial, step]
            predictions.append((*row, method, point, point - half_width, point + half_width, ""))
    target = dict(condition="large_amplitude", quantity="angle", unit="rad", min_scored=len(index),
                  min_trials=trials, min_availability=1, max_rmse=0.015, min_coverage=0.90, max_mean_width=0.04)
    rehearse(output, methods, target, index, (("trial_id", "sample_id", "time", "angle_rad", "control"), observations),
             predictions, ((*row, truth[row[1], row[2]]) for row in index))


def displacement(output):
    rng = np.random.default_rng(20261205)
    count, seconds, constraint_sd = 1000, 1.5, 0.06
    covariance = np.diag(np.square([0.025, 0.035, 0.012]))
    positions_velocity = np.tile([10.0, 10.0 + 0.22 * seconds, 0.22], (count, 1))
    positions_velocity[:, 1] += rng.normal(0, constraint_sd, count)
    measurements = positions_velocity + rng.multivariate_normal(np.zeros(3), covariance, size=count)
    projection = np.array([[-1, 1, 0]])
    methods = {"unconstrained": None, "exact": [[0]], "soft": [[constraint_sd**2]]}
    index = [("variable_speed", trial, 0, "displacement", seconds, "m") for trial in range(count)]
    predictions = []
    for method, weight in methods.items():
        estimates, posterior = measurements, covariance
        if weight is not None:
            fits = [uc_al.fit_linear_constraints(row, covariance, [[-1, 1, -seconds]], [0],
                                                  constraint_covariance=weight) for row in measurements]
            estimates = np.stack([fit["estimate"] for fit in fits])
            posterior = fits[0]["covariance"]
        radius = Z95 * np.sqrt(uc_al.propagate_covariance(projection, posterior)[0, 0])
        predictions.extend((*row, method, estimate, estimate - radius, estimate + radius, "")
                           for row, estimate in zip(index, (estimates @ projection.T).ravel(), strict=True))
    target = dict(condition="variable_speed", quantity="displacement", unit="m", min_scored=count,
                  min_trials=count, min_availability=1, max_rmse=0.05, min_coverage=0.90, max_mean_width=0.2)
    observations = ((trial, *values) for trial, values in enumerate(measurements))
    reference = ((*row, value) for row, value in zip(index, (positions_velocity @ projection.T).ravel(), strict=True))
    rehearse(output, methods, target, index, (("trial_id", "x0_m", "x1_m", "v_m_per_s"), observations),
             predictions, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pendulum-source", type=Path, required=True, help="Output directory of parameter_recovery.py")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the rehearsal files")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    pendulum(args.pendulum_source, args.output / "pendulum")
    displacement(args.output / "displacement")


if __name__ == "__main__":
    main()
