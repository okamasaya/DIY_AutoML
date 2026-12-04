"""Check the released EKF against a known trajectory and isolate two sources of error."""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.stats import norm

import uc_automail as uc_al


SEED = 20261204
DT = 0.05
OMEGA = 2.1
TRAJECTORIES = 16
STEPS = 320
WARMUP = 40
SENSOR_SD = 0.02
SENSOR_BIAS = 0.08
INITIAL_COVARIANCE = np.diag([0.15**2, 0.3**2])
PROCESS_COVARIANCE = np.diag([3e-7, 1.2e-5])
OBSERVATION_COVARIANCE = np.array([[SENSOR_SD**2]])
MEASUREMENT = np.array([[1.0, 0.0]])
POSITION_LIMIT = norm.ppf(0.975)
ORACLE_ATOL = 1e-12


def analytical_models():
    """Exact discrete transitions for constant input over one step."""
    cos, sin = np.cos(OMEGA * DT), np.sin(OMEGA * DT)
    oscillation = np.array([[cos, sin / OMEGA], [-OMEGA * sin, cos]])
    oscillation_input = np.array([(1 - cos) / OMEGA**2, sin / OMEGA])
    zero_stiffness = np.array([[1.0, DT], [0.0, 1.0]])
    zero_stiffness_input = np.array([DT**2 / 2, DT])
    return {"restoring_force": (oscillation, oscillation_input),
            "no_restoring_force": (zero_stiffness, zero_stiffness_input)}


def generate_trajectory(controls, initial_states, process_error):
    """Reference for x'' = -omega^2*x + u from an independent matrix exponential."""
    generator = np.array([[0, 1, 0], [-OMEGA**2, 0, 1], [0, 0, 0]])
    discrete = expm(generator * DT)
    states = initial_states.copy()
    truth = np.empty_like(process_error)
    for step, control in enumerate(controls):
        states = states @ discrete[:2, :2].T + discrete[:2, 2] * control + process_error[:, step]
        truth[:, step] = states
    return truth


def settings(model, initial_mean):
    transition, input_matrix = model
    return dict(
        initial_mean=initial_mean,
        initial_covariance=INITIAL_COVARIANCE,
        transition=lambda x, k, u: transition @ x + input_matrix * u,
        transition_jacobian=lambda x, k, u: transition,
        measurement=lambda x, k: MEASUREMENT @ x,
        measurement_jacobian=lambda x, k: MEASUREMENT,
        process_covariance=PROCESS_COVARIANCE,
        observation_covariance=OBSERVATION_COVARIANCE,
    )


def filter_steps(model, controls, observations, initial_mean):
    estimator = uc_al.ExtendedKalmanFilter(**settings(model, initial_mean))
    rows = [estimator.step(z, control=u) for z, u in zip(observations, controls, strict=True)]
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def verify(model, controls, sample_observations):
    initial_mean = [0.2, -0.1]
    truth = generate_trajectory(controls, np.array([initial_mean]), np.zeros((1, STEPS, 2)))[0]
    prediction = filter_steps(model, controls, np.full((STEPS, 1), np.nan), initial_mean)
    np.testing.assert_allclose(prediction["filtered"], truth, rtol=0, atol=ORACLE_ATOL)
    np.testing.assert_array_equal(prediction["filtered"], prediction["forecast"])

    step_result = filter_steps(model, controls, sample_observations, [0, 0])
    batch_result = uc_al.extended_kalman_filter(
        sample_observations, controls=controls, **settings(model, [0, 0]),
    )
    assert step_result.keys() == batch_result.keys()
    for key, values in batch_result.items():
        np.testing.assert_array_equal(step_result[key], values)

    return {
        "steps_per_check": STEPS,
        "analytic_oracle_atol": ORACLE_ATOL,
        "max_position_difference_m": float(np.max(np.abs(prediction["filtered"][:, 0] - truth[:, 0]))),
        "max_velocity_difference_m_s": float(np.max(np.abs(prediction["filtered"][:, 1] - truth[:, 1]))),
        "step_and_batch_exact_keys": list(batch_result),
    }


def evaluate(model, model_name, sensor_name, observations, controls, truth, writer):
    errors, widths, covered, mean_nis, lag_one = [], [], [], [], []
    window = slice(WARMUP, None)
    for trial, (measurements, reference) in enumerate(zip(observations, truth, strict=True)):
        result = filter_steps(model, controls, measurements, [0, 0])
        scored = {key: values[window] for key, values in result.items()}
        diagnostics = uc_al.filter_diagnostics(scored, measurements[window], max_lag=3)
        positions = scored["filtered"][:, 0]
        position_sd = np.sqrt(scored["filtered_covariance"][:, 0, 0])
        error = positions - reference[window, 0]
        half_width = POSITION_LIMIT * position_sd
        inside = np.abs(error) <= half_width
        errors.append(error)
        widths.append(2 * half_width)
        covered.append(inside)
        mean_nis.append(np.mean(diagnostics["nis"]))
        lag_one.append(diagnostics["autocorrelation"][0, 0])
        writer.writerows(
            (model_name, sensor_name, trial, i, (i + 1) * DT, controls[i], measurements[i, 0],
             reference[i, 0], position, residual, sd,
             result["predicted_observation"][i, 0], nis, int(in_interval))
            for i, (position, residual, sd, nis, in_interval) in enumerate(
                zip(positions, error, position_sd, diagnostics["nis"], inside, strict=True), start=WARMUP,
            )
        )

    return {
        "position_rmse_m": float(np.sqrt(np.mean(np.square(errors)))),
        "position_mean_error_m": float(np.mean(errors)),
        "position_covered": int(np.count_nonzero(covered)),
        "scored_positions": int(np.size(covered)),
        "mean_position_interval_width_m": float(np.mean(widths)),
        "mean_nis": float(np.mean(mean_nis)),
        "mean_lag_one_innovation_correlation": float(np.mean(lag_one)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results.json and rows.csv")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    time = np.arange(STEPS) * DT
    controls = 0.65 * np.sin(1.05 * time) + 0.35 * np.cos(3.1 * time)
    initial_states = rng.multivariate_normal(np.zeros(2), INITIAL_COVARIANCE, TRAJECTORIES)
    process_error = rng.multivariate_normal(np.zeros(2), PROCESS_COVARIANCE, (TRAJECTORIES, STEPS))
    truth = generate_trajectory(controls, initial_states, process_error)
    sensor_a = truth[..., :1] + rng.normal(0, SENSOR_SD, (TRAJECTORIES, STEPS, 1))
    sensor_b = truth[..., :1] + rng.normal(0, SENSOR_SD, (TRAJECTORIES, STEPS, 1))
    sensors = {"a_clean": sensor_a, "a_biased": sensor_a + SENSOR_BIAS, "b_clean": sensor_b}
    models = analytical_models()
    result = {
        "environment": {"platform": platform.system(), "python": platform.python_version(),
                        "uc_automail": uc_al.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "seed": SEED,
        "step_seconds": DT,
        "angular_frequency_rad_s": OMEGA,
        "trajectories": TRAJECTORIES,
        "steps_per_trajectory": STEPS,
        "warmup_steps_per_trajectory": WARMUP,
        "sensor_standard_deviation_m": SENSOR_SD,
        "sensor_a_bias_m": SENSOR_BIAS,
        "initial_covariance": INITIAL_COVARIANCE.tolist(),
        "process_covariance": PROCESS_COVARIANCE.tolist(),
        "verification": verify(models["restoring_force"], controls, sensor_a[0]),
        "conditions": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("model", "sensor", "trajectory", "step", "time_s", "control_m_s2", "observation_m",
                         "truth_m", "estimate_m", "signed_error_m", "estimate_sd_m",
                         "predicted_observation_m", "nis", "covered"))
        for model_name, model in models.items():
            result["conditions"][model_name] = {
                sensor_name: evaluate(model, model_name, sensor_name, readings, controls, truth, writer)
                for sensor_name, readings in sensors.items()
            }
    (args.output / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
