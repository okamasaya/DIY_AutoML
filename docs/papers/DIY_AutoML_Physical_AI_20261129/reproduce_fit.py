"""Reproduce the manuscript's four-thousand-case linear constraint comparison."""

import json

import numpy as np
from scipy.stats import norm

import uc_automail as uc_al


def main():
    rng = np.random.default_rng(20261128)
    count = 4000
    base = np.array([[0.0004, 0.00024, 0], [0.00024, 0.0004, 0], [0, 0, 0.000225]])
    resolution = np.array([0.01, 0.01, 0.005])
    covariance = uc_al.add_quantization_covariance(base, resolution=resolution)
    error = rng.multivariate_normal(np.zeros(3), base, size=count)
    error += rng.uniform(-resolution / 2, resolution / 2, size=(count, 3))
    truth = np.tile([10.0, 10.44, 0.22], (count, 1))
    truth[:, 1] += rng.normal(0, 0.04, count)
    observations = truth + error
    displacement = np.array([[-1, 1, 0]])
    results = {}
    for label, fit_covariance in (("unconstrained", False), ("exact", None), ("soft", [[0.04**2]])):
        estimates, posterior = observations, covariance
        if fit_covariance is not False:
            fits = [uc_al.fit_linear_constraints(y, covariance, [[-1, 1, -2]], [0],
                                                  constraint_covariance=fit_covariance) for y in observations]
            estimates = np.stack([fit["estimate"] for fit in fits])
            posterior = fits[0]["covariance"]
        sd = float(np.sqrt(uc_al.propagate_covariance(displacement, posterior)[0, 0]))
        residual = (estimates - truth) @ displacement.T
        results[label] = {"rmse_m": float(np.sqrt(np.mean(residual**2))), "standard_uncertainty_m": sd,
                          "coverage_95": float(np.mean(np.abs(residual) <= norm.ppf(0.975) * sd))}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
