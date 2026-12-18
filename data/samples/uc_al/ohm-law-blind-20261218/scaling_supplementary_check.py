"""Post-unseal check of constraint prescaling, outside the product implementation."""

import json
import sys
from pathlib import Path

import numpy as np
import uc_automail as uc


INVARIANT_FIELDS = (
    "estimate", "covariance", "standard_deviation", "adjustment",
    "correction_pull", "chi_square", "p_value", "degrees_of_freedom",
)
ORIGINAL_UNIT_FIELDS = ("residual_before", "residual_after", "constraint_residual_sd")


def fit_prescaled(observations, covariance, matrix, target, noise):
    scales = np.abs(matrix).max(axis=1)
    if (scales == 0).any():
        raise ValueError("Zero constraint row is outside this prescaling experiment")
    scaled_noise = None if noise is None else (noise / scales[:, None]) / scales[None, :]
    fit = uc.fit_linear_constraints(
        observations, covariance, matrix / scales[:, None], target / scales,
        constraint_covariance=scaled_noise,
    )
    for field in ORIGINAL_UNIT_FIELDS:
        fit[field] = fit[field] * scales
    return fit


def check(name, case, external_scale):
    observations, covariance, matrix, target = (
        np.asarray(case[key], dtype=float)
        for key in ("observations", "covariance", "constraint_matrix", "constraint_target")
    )
    raw_noise = case["constraint_covariance"]
    noise = None if raw_noise is None else np.asarray(raw_noise, dtype=float)
    reference = uc.fit_linear_constraints(
        observations, covariance, matrix, target, constraint_covariance=noise,
    )
    scales = np.asarray(external_scale)
    expanded_noise = None if noise is None else (noise * scales[:, None]) * scales[None, :]
    expanded = fit_prescaled(
        observations, covariance, matrix * scales[:, None], target * scales, expanded_noise,
    )
    for field in INVARIANT_FIELDS:
        np.testing.assert_allclose(
            expanded[field], reference[field], rtol=1e-12, atol=1e-12, equal_nan=True,
        )
    for field in ORIGINAL_UNIT_FIELDS:
        np.testing.assert_allclose(
            expanded[field] / scales, reference[field], rtol=1e-12, atol=1e-12, equal_nan=True,
        )
    print(name, "all 11 returned fields equivalent with expected units; external scales =", scales)


def main(scoring_directory):
    cases_path = Path(scoring_directory) / "round7/public/api_cases.json"
    cases = {
        case["case_id"]: case
        for case in json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    }
    check("A005 exact", cases["A005"], [1e160])
    check("A006 soft", cases["A006"], [1e150])
    check("A013 two soft constraints", cases["A013"], [1e150, 1e-150])
    correlated = {
        **cases["A013"],
        "constraint_covariance": [[.04, .01], [.01, .09]],
        "constraint_target": [.05, -.02],
    }
    check("Supplementary correlated soft constraints, nonzero targets", correlated, [1e150, 1e-150])


if __name__ == "__main__":
    main(sys.argv[1])
