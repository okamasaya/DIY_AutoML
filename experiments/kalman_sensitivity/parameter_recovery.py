"""Measure state calibration and recovery of an unknown pendulum coefficient."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import approx_fprime
from scipy.stats import norm

import uc_automail as uc_al


SEED = 20261205
DT = 0.04
STEPS = 320
WARMUP = 40
TRIALS = 32
SENSOR_SD = 0.025
SENSOR_BIAS = 0.06
PRIOR = np.diag([.08**2, .12**2, .15**2])
Q = np.diag([2e-7, 8e-6, 0.])
R = np.array([[SENSOR_SD**2]])
H = np.array([[1., 0., 0.]])
LIMIT = norm.ppf(.975)


def truth_trajectories(initial, coefficients, controls, process_errors):
    """Integrate the nonlinear reference with independent, adaptive DOP853 steps."""
    states = initial.copy()
    truth = np.empty_like(process_errors)
    for index, (control, error) in enumerate(zip(controls, process_errors, strict=True)):
        def derivative(_time, flat):
            angle, velocity = flat.reshape(-1, 2).T
            return np.column_stack((velocity, control - coefficients * np.sin(angle))).ravel()

        solution = solve_ivp(derivative, (0., DT), states.ravel(), method="DOP853", t_eval=[DT],
                             rtol=1e-11, atol=1e-13)
        if not solution.success:
            raise RuntimeError(solution.message)
        states = solution.y[:, -1].reshape(-1, 2) + error
        truth[index] = states
    return truth.transpose(1, 0, 2)


def filter_model(nonlinear):
    """Use velocity Verlet and its analytic Jacobian in [theta, theta_dot, log(w)] coordinates."""
    force = np.sin if nonlinear else lambda angle: angle
    slope = np.cos if nonlinear else lambda angle: 1.
    position_row = np.array([1., DT, 0.])
    velocity_row = np.array([0., 1., 0.])
    coefficient_row = np.array([0., 0., 1.])

    def transition(state, _step, control):
        angle, speed, log_coefficient = state
        coefficient = np.exp(log_coefficient)
        first = control - coefficient * force(angle)
        next_angle = angle + DT * speed + .5 * DT**2 * first
        last = control - coefficient * force(next_angle)
        return np.array([next_angle, speed + .5 * DT * (first + last), log_coefficient])

    def jacobian(state, _step, control):
        angle, speed, log_coefficient = state
        coefficient = np.exp(log_coefficient)
        first_force = coefficient * force(angle)
        next_angle = angle + DT * speed + .5 * DT**2 * (control - first_force)
        first = np.array([-coefficient * slope(angle), 0., -first_force])
        next_angle_gradient = position_row + .5 * DT**2 * first
        last = -coefficient * slope(next_angle) * next_angle_gradient - coefficient * force(next_angle) * coefficient_row
        return np.stack((next_angle_gradient, velocity_row + .5 * DT * (first + last), coefficient_row))

    state = np.array([1.35, -.21, np.log(4.7)])
    numeric = approx_fprime(state, lambda x: transition(x, 1, .23))
    np.testing.assert_allclose(jacobian(state, 1, .23), numeric, rtol=1e-6, atol=5e-8)
    return transition, jacobian


def score_errors(errors, inside, widths):
    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mean_error": float(np.mean(errors)),
        "covered": int(np.count_nonzero(inside)),
        "scored": int(inside.size),
        "mean_interval_width": float(np.mean(widths)),
    }


def evaluate(controls, truth, measurements, initial_means, true_coefficients, *, nonlinear=True,
             q_scale=1., r_scale=1., bias=0., fixed_coefficient_scale=None):
    transition, jacobian = filter_model(nonlinear)
    prior = PRIOR.copy()
    if fixed_coefficient_scale is not None:
        prior[2, 2] = 0.
    estimates, forecast, variances, nis, lag_one = [], [], [], [], []
    used_measurements = measurements + bias
    for reference_coefficient, initial, observations in zip(
        true_coefficients, initial_means, used_measurements, strict=True,
    ):
        starting_state = initial.copy()
        if fixed_coefficient_scale is not None:
            starting_state[2] = np.log(reference_coefficient * fixed_coefficient_scale)
        result = uc_al.extended_kalman_filter(
            observations, initial_mean=starting_state, initial_covariance=prior,
            transition=transition, transition_jacobian=jacobian,
            measurement=lambda x, k: H @ x, measurement_jacobian=lambda x, k: H,
            process_covariance=Q * q_scale, observation_covariance=R * r_scale, controls=controls,
        )
        scored = {key: value[WARMUP:] for key, value in result.items()}
        diagnostics = uc_al.filter_diagnostics(scored, observations[WARMUP:], max_lag=1)
        estimates.append(result["filtered"])
        forecast.append(result["forecast"])
        variances.append(np.diagonal(result["filtered_covariance"], axis1=1, axis2=2))
        nis.append(diagnostics["nis"])
        lag_one.append(diagnostics["autocorrelation"][0, 0])

    estimates, forecast, variances = map(np.stack, (estimates, forecast, variances))
    assert np.isfinite(estimates).all() and np.isfinite(variances).all() and (variances >= 0).all()
    errors = estimates[:, WARMUP:, :2] - truth[:, WARMUP:]
    half_width = LIMIT * np.sqrt(variances[:, WARMUP:, :2])
    ratio = np.exp(estimates[:, -1, 2]) / true_coefficients
    report = {
        name: score_errors(errors[..., axis], np.abs(errors[..., axis]) <= half_width[..., axis], 2 * half_width[..., axis])
        for axis, name in enumerate(("angle_rad", "rate_rad_s"))
    }
    report.update(
        angle_forecast_rmse_rad=float(np.sqrt(np.mean((forecast[:, WARMUP:, 0] - truth[:, WARMUP:, 0])**2))),
        final_mean_coefficient_ratio=float(np.mean(ratio)),
        final_coefficient_relative_rmse=float(np.sqrt(np.mean((ratio - 1)**2))),
        mean_nis=float(np.mean(nis)), mean_innovation_lag_one=float(np.mean(lag_one)),
    )
    if fixed_coefficient_scale is None:
        half_width_log = LIMIT * np.sqrt(variances[:, -1, 2])
        lower, upper = np.exp(estimates[:, -1, 2] - half_width_log), np.exp(estimates[:, -1, 2] + half_width_log)
        report["final_coefficient_per_s2"] = score_errors(
            np.exp(estimates[:, -1, 2]) - true_coefficients,
            (lower <= true_coefficients) & (true_coefficients <= upper), upper - lower,
        )
    arrays = dict(truth=truth, observations=used_measurements, estimates=estimates,
                  forecast=forecast, variances=variances, nis=np.stack(nis))
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results.json and evaluation data")
    output = parser.parse_args().output
    if output.exists():
        parser.error("--output must name a new directory")

    rng = np.random.default_rng(SEED)
    time = np.arange(STEPS) * DT
    controls = .35 * np.sin(1.03 * time) + .18 * np.cos(2.89 * time)
    initial_errors = rng.multivariate_normal(np.zeros(3), PRIOR, TRIALS)
    process_errors = rng.multivariate_normal(np.zeros(2), Q[:2, :2], (STEPS, TRIALS))
    sensor_error = rng.normal(0., SENSOR_SD, (TRIALS, STEPS, 1))
    true_coefficients = np.exp(np.log(2.1**2) + initial_errors[:, 2])
    signs = np.where(np.arange(TRIALS) % 2 == 0, -1., 1.)
    conditions = {
        "small_matched": (.22, {}), "small_linearized": (.22, {"nonlinear": False}),
        "large_matched": (1.40, {}), "large_linearized": (1.40, {"nonlinear": False}),
        "large_Q_quarter": (1.40, {"q_scale": .25}), "large_Q_fourfold": (1.40, {"q_scale": 4.}),
        "large_R_quarter": (1.40, {"r_scale": .25}), "large_R_fourfold": (1.40, {"r_scale": 4.}),
        "large_sensor_bias": (1.40, {"bias": SENSOR_BIAS}),
        "large_fixed_true": (1.40, {"fixed_coefficient_scale": 1.}),
        "large_fixed_low": (1.40, {"fixed_coefficient_scale": .81}),
    }
    references = {}
    for amplitude in (.22, 1.40):
        initial_means = np.column_stack((amplitude * signs, np.zeros(TRIALS), np.full(TRIALS, np.log(2.1**2))))
        states = initial_means[:, :2] + initial_errors[:, :2]
        truth = truth_trajectories(states, true_coefficients, controls, process_errors)
        references[amplitude] = (truth, truth[..., :1] + sensor_error, initial_means)

    report = dict(environment=dict(platform=platform.system(), python=platform.python_version(),
                                   numpy=np.__version__, scipy=scipy.__version__, uc_automail=uc_al.__version__),
                  seed=SEED, trials=TRIALS, steps=STEPS, step_seconds=DT, warmup_steps=WARMUP,
                  prior_covariance=PRIOR.tolist(), process_covariance=Q.tolist(), observation_covariance=R.tolist(),
                  conditions={})
    output.mkdir(parents=True)
    for name, (amplitude, options) in conditions.items():
        truth, observations, initial_means = references[amplitude]
        scored, arrays = evaluate(controls, truth, observations, initial_means, true_coefficients, **options)
        angles = truth[:, WARMUP:, 0]
        projection_ratio = np.sum(angles * np.sin(angles), axis=1) / np.sum(angles**2, axis=1)
        report["conditions"][name] = dict(initial_amplitude_rad=amplitude, options=options,
                                          projected_linear_coefficient_ratio=float(np.mean(projection_ratio)), **scored)
        np.savez_compressed(output / f"{name}.npz", controls=controls, true_coefficients=true_coefficients,
                            initial_means=initial_means, **arrays)
        print(name, flush=True)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
