"""Compare bounded continuous searches under the same objective-call budget."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
from math import log
from pathlib import Path
import platform
from typing import Callable

import numpy as np
import scipy
from scipy.linalg import cholesky_banded, solve_banded
from scipy.optimize import dual_annealing, minimize
from scipy.stats import norm
import uc_automail as uc_al


SEED = 20261205
TRIALS = 24
BUDGETS = (64, 256)
METHODS = ("uniform", "greedy", "annealing", "scipy_dual")
WIDTHS = (.20, .008)
PRIOR_VARIANCE = .25
TRUE_Q, TRUE_R = .02, .20
STEPS = 160
CALIBRATION_ROWS, VALIDATION_ROWS = 10, 24
CALIBRATION_SEED, VALIDATION_SEED = 2026120501, 2026120502
LOG_LOW, LOG_HIGH = np.array([-4., -3.]), np.array([0., 1.])
LIMIT = norm.ppf(.975)


@dataclass(frozen=True)
class Problem:
    objective: Callable[[np.ndarray], float]
    optimum: np.ndarray
    minimum: float
    temperatures: tuple[float, float]
    tolerance: float


class Evaluations:
    """Count every call, including the shared initial point and any duplicate."""

    def __init__(self, objective, budget):
        self.objective = objective
        self.budget = budget
        self.points = []
        self.scores = []

    def __call__(self, point):
        if len(self.scores) == self.budget:
            raise RuntimeError("The objective-call budget was exceeded")
        if not np.isfinite(point).all() or np.any((point < 0) | (point > 1)):
            raise ValueError("A candidate is outside the unit box")
        score = float(self.objective(point))
        if not np.isfinite(score):
            raise ValueError("The objective returned a nonfinite score")
        self.points.append(point.copy())
        self.scores.append(score)
        return score


def generator(trial, stream):
    return np.random.default_rng(np.random.SeedSequence([SEED, trial, stream]))


def search(problem, method, initial, budget, trial):
    evaluate = Evaluations(problem.objective, budget)
    dimension = len(initial)
    bounds = [(0., 1.)] * dimension
    steps = {}
    if method == "scipy_dual":
        solution = dual_annealing(evaluate, bounds, x0=initial, maxfun=budget, maxiter=budget,
                                  no_local_search=True, rng=generator(trial, 3))
        assert solution.nfev == budget and solution.fun == min(evaluate.scores)
    elif method == "uniform":
        evaluate(initial)
        for point in generator(trial, 2).random((budget - 1, dimension)):
            evaluate(point)
    else:
        current, score = initial, evaluate(initial)
        proposals, acceptance = generator(trial, 1), generator(trial, 4)
        widths = np.geomspace(*WIDTHS, budget - 1)
        temperatures = np.geomspace(*problem.temperatures, budget - 1)
        accepted = [True]
        for width, temperature in zip(widths, temperatures, strict=True):
            reflected = np.mod(current + width * proposals.normal(size=dimension), 2.)
            candidate = np.minimum(reflected, 2. - reflected)
            candidate_score = evaluate(candidate)
            delta = candidate_score - score
            move = delta < 0 or (method == "annealing" and np.log1p(-acceptance.random()) <= -delta / temperature)
            accepted.append(bool(move))
            if move:
                current, score = candidate, candidate_score
        steps = dict(accepted=np.array(accepted), width=widths)
        if method == "annealing":
            steps["temperature"] = temperatures
    points, scores = np.stack(evaluate.points), np.array(evaluate.scores)
    assert len(scores) == budget
    np.testing.assert_array_equal(points[0], initial)
    return dict(points=points, scores=scores, **steps)


def synthetic_problems():
    target = np.array([.237, .713, .419, .671, .296, .569])

    def quadratic(point):
        along_ridge = (point - target[:2]) @ np.array([[.8, -.6], [.6, .8]])
        return along_ridge**2 @ np.array([1., 64.])

    def rastrigin(point):
        residual = 10.24 * (point - target[:len(point)])
        return np.sum(residual**2 + 20 * np.sin(np.pi * residual)**2)

    return {
        "quadratic_2d": Problem(quadratic, target[:2], 0., (.5, .002), .01),
        "rastrigin_2d": Problem(rastrigin, target[:2], 0., (8., .02), .5),
        "rastrigin_6d": Problem(rastrigin, target, 0., (8., .02), .5),
    }


def observations(seed, trajectories):
    rng = np.random.default_rng(seed)
    start = rng.normal(0, np.sqrt(PRIOR_VARIANCE), (trajectories, 1))
    truth = start + np.cumsum(rng.normal(0, np.sqrt(TRUE_Q), (trajectories, STEPS)), axis=1)
    return truth + rng.normal(0, np.sqrt(TRUE_R), truth.shape), truth


def noise(point):
    return 10 ** (LOG_LOW + (LOG_HIGH - LOG_LOW) * point)


def likelihood(observed):
    """Factor the exact covariance of the first reading and successive differences."""
    increments = np.diff(observed, axis=1, prepend=0.).T

    def objective(point):
        q, r = noise(point)
        covariance = np.full((2, STEPS), q + 2 * r)
        covariance[0, 0] = PRIOR_VARIANCE + q + r
        covariance[1] = -r
        factor = cholesky_banded(covariance, lower=True, check_finite=False)
        whitened = solve_banded((1, 0), factor, increments, check_finite=False)
        return .5 * (np.mean(whitened**2) + 2 * np.log(factor[0]).mean() + log(2 * np.pi))

    return objective


def verify_likelihood(observed):
    objective = likelihood(observed[:1])
    comparisons = []
    for point in ([.3, .7], [.6, .4], [.9, .8]):
        q, r = noise(np.array(point))
        batch = uc_al.extended_kalman_filter(
            observed[0, :, None], initial_mean=[0.], initial_covariance=[[PRIOR_VARIANCE]],
            transition=lambda x, k: x, transition_jacobian=lambda x, k: [[1.]],
            measurement=lambda x, k: x, measurement_jacobian=lambda x, k: [[1.]],
            process_covariance=[[q]], observation_covariance=[[r]],
        )
        variance = batch["predicted_observation_covariance"][:, 0, 0]
        error = observed[0] - batch["predicted_observation"][:, 0]
        innovation_loss = .5 * np.mean(error**2 / variance + np.log(2 * np.pi * variance))
        difference = abs(objective(point) - innovation_loss)
        assert difference <= 1e-12
        comparisons.append(float(difference))
    return max(comparisons)


def calibration_reference(objective):
    starts = [(x, y) for x in (.15, .5, .85) for y in (.15, .5, .85)]
    methods = {"L-BFGS-B": {"ftol": 1e-14, "gtol": 1e-8}, "Powell": {"xtol": 1e-10, "ftol": 1e-12}}
    fits = {method: [minimize(objective, start, method=method, bounds=[(0., 1.)] * 2, options=options)
                     for start in starts] for method, options in methods.items()}
    assert all(fit.success for fit in fits["Powell"])
    best = min(fits["Powell"], key=lambda fit: fit.fun)
    records = {method: [dict(start=list(start), point=fit.x.tolist(), loss=float(fit.fun), calls=fit.nfev,
                             success=bool(fit.success), message=str(fit.message).strip())
                        for start, fit in zip(starts, results, strict=True)] for method, results in fits.items()}
    max_gap = max(abs(fit.fun - best.fun) for results in fits.values() for fit in results)
    assert max_gap <= 1e-8
    return best, {"reference_method": "Powell", "max_loss_gap": float(max_gap), "fits": records}


def validation_metrics(point, observed, truth, objective):
    q, r = noise(point)
    level = np.zeros(len(observed))
    variance = PRIOR_VARIANCE
    square_error = 0.
    covered = 0
    width = 0.
    for value, target in zip(observed.T, truth.T, strict=True):
        predicted_variance = variance + q
        gain = predicted_variance / (predicted_variance + r)
        level += gain * (value - level)
        variance = (1 - gain) * predicted_variance
        error = level - target
        half_width = LIMIT * np.sqrt(variance)
        square_error += error @ error
        covered += int(np.count_nonzero(np.abs(error) <= half_width))
        width += 2 * half_width
    return dict(q=float(q), r=float(r), mean_nll=objective(point), rmse=float(np.sqrt(square_error / truth.size)),
                covered=covered, scored=truth.size, mean_interval_width=float(width / STEPS))


def aggregate(trials, tolerance):
    gaps = np.array([trial["gap"] for trial in trials])
    return dict(gap_p25_median_p75=np.quantile(gaps, [.25, .5, .75]).tolist(),
                within_tolerance=int(np.count_nonzero(gaps <= tolerance)))


def compare(trials, baseline):
    differences = np.array([a["loss"] - b["loss"] for a, b in zip(trials, baseline, strict=True)])
    return dict(wins=int(np.count_nonzero(differences < -1e-10)), ties=int(np.count_nonzero(np.abs(differences) <= 1e-10)),
                losses=int(np.count_nonzero(differences > 1e-10)), median_difference=float(np.median(differences)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the report and raw histories")
    output = parser.parse_args().output
    if output.exists():
        parser.error("--output must name a new directory")

    calibration, calibration_truth = observations(CALIBRATION_SEED, CALIBRATION_ROWS)
    heldout, heldout_truth = observations(VALIDATION_SEED, VALIDATION_ROWS)
    objective, heldout_loss = likelihood(calibration), likelihood(heldout)
    numerical, oracle = calibration_reference(objective)
    problems = synthetic_problems()
    problems["kalman_qr"] = Problem(objective, numerical.x, numerical.fun, (.08, .0002), .001)
    for name, problem in problems.items():
        if name != "kalman_qr":
            assert problem.objective(problem.optimum) == 0.

    report = dict(environment=dict(platform=platform.system(), python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__, uc_automail=uc_al.__version__), seed=SEED,
                  trials=TRIALS, budgets=list(BUDGETS), proposal_widths=list(WIDTHS), problems={},
                  kalman=dict(calibration_seed=CALIBRATION_SEED, heldout_seed=VALIDATION_SEED,
                              calibration_trajectories=CALIBRATION_ROWS, heldout_trajectories=VALIDATION_ROWS,
                              steps=STEPS, prior_variance=PRIOR_VARIANCE, q=TRUE_Q, r=TRUE_R,
                              log10_box=[LOG_LOW.tolist(), LOG_HIGH.tolist()], oracle=oracle,
                              max_likelihood_error_against_ekf=verify_likelihood(calibration),
                              oracle_heldout=validation_metrics(numerical.x, heldout, heldout_truth, heldout_loss),
                              true_noise_heldout=validation_metrics(
                                  (np.log10([TRUE_Q, TRUE_R]) - LOG_LOW) / (LOG_HIGH - LOG_LOW),
                                  heldout, heldout_truth, heldout_loss)))
    raw = {"kalman_calibration_observed": calibration, "kalman_calibration_truth": calibration_truth,
           "kalman_heldout_observed": heldout, "kalman_heldout_truth": heldout_truth}
    for name, problem in problems.items():
        by_budget = {}
        report["problems"][name] = dict(dimension=len(problem.optimum), reference_point=problem.optimum.tolist(),
                                        reference_loss=float(problem.minimum), tolerance=problem.tolerance,
                                        annealing_temperatures=list(problem.temperatures), by_budget=by_budget)
        for budget in BUDGETS:
            results = {method: [] for method in METHODS}
            for trial in range(TRIALS):
                initial = generator(trial, 0).random(len(problem.optimum))
                for method, trials in results.items():
                    trace = search(problem, method, initial, budget, trial)
                    prefix = f"{name}__{budget}__{trial}__{method}"
                    raw.update({f"{prefix}__{field}": value for field, value in trace.items()})
                    index = np.argmin(trace["scores"])
                    point, loss = trace["points"][index], float(trace["scores"][index])
                    gap = loss - problem.minimum
                    assert gap >= -1e-8
                    entry = dict(trial=trial, loss=loss, gap=float(max(0., gap)), point=point.tolist(), calls=budget)
                    if name == "kalman_qr":
                        entry["heldout"] = validation_metrics(point, heldout, heldout_truth, heldout_loss)
                    trials.append(entry)
            by_budget[str(budget)] = dict(methods={method: dict(**aggregate(trials, problem.tolerance), trials=trials)
                                                   for method, trials in results.items()},
                                          paired_annealing_vs={method: compare(results["annealing"], results[method])
                                                               for method in METHODS if method != "annealing"})
            print(f"{name} at {budget} calls", flush=True)
    output.mkdir(parents=True)
    traces = output / "traces.npz"
    np.savez_compressed(traces, **raw)
    with traces.open("rb") as stream:
        report["traces_sha256"] = file_digest(stream, "sha256").hexdigest()
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
