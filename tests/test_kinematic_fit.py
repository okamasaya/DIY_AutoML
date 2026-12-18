import numpy as np
import pytest
from scipy.stats import chi2

import uc_automail as uc_al


def test_quantization_adds_variance_and_retains_correlations():
    covariance = [[4.0, 1.2], [1.2, 1.0]]
    expected = [[7.0, 1.2], [1.2, 1.0]]
    np.testing.assert_allclose(uc_al.add_quantization_covariance(covariance, resolution=[6, 0]), expected)
    np.testing.assert_allclose(uc_al.add_quantization_covariance(np.zeros((2, 2)), resolution=3), 0.75 * np.eye(2))
    assert covariance == [[4.0, 1.2], [1.2, 1.0]]
    with pytest.raises(ValueError, match="resolution"):
        uc_al.add_quantization_covariance(covariance, resolution=[0, -1])


def test_difference_uncertainty_preserves_cross_covariance():
    covariance = [[9, 4], [4, 9]]
    jacobian = [[-1, 1], [0.5, 0.5]]
    np.testing.assert_allclose(uc_al.propagate_covariance(jacobian, covariance), [[10, 0], [0, 6.5]], atol=1e-14)
    np.testing.assert_allclose(uc_al.propagate_covariance([[1, -1]], [[1, 1], [1, 1]]), [[0]], atol=1e-14)


def test_exact_constraint_matches_analytic_weighted_fit():
    result = uc_al.fit_linear_constraints([0, 3, 4], np.diag([4, 1, 9]), [[1, -1, 0]], [0])
    np.testing.assert_allclose(result["estimate"], [2.4, 2.4, 4])
    np.testing.assert_allclose(result["covariance"], [[0.8, 0.8, 0], [0.8, 0.8, 0], [0, 0, 9]])
    np.testing.assert_allclose(result["standard_deviation"], np.sqrt([0.8, 0.8, 9]))
    np.testing.assert_allclose(result["residual_before"], [-3])
    np.testing.assert_allclose(result["residual_after"], [0], atol=1e-14)
    np.testing.assert_allclose(result["correction_pull"], [3 / np.sqrt(5), -3 / np.sqrt(5), np.nan])
    assert result["chi_square"] == pytest.approx(1.8)
    assert result["degrees_of_freedom"] == 1
    assert result["p_value"] == pytest.approx(chi2.sf(1.8, 1))


def test_soft_constraints_preserve_model_uncertainty_and_mixed_units():
    observations = np.array([0.0, 1.6, 0.5])
    covariance = np.array([[0.4, 0.14, 0.07], [0.14, 0.5, 0.11], [0.07, 0.11, 0.3]])
    constraints = np.array([[-1, 1, -2], [1, 0, 1]])
    targets = np.array([0.0, 0.4])
    noise = np.array([[0.25, 0.05], [0.05, 0.04]])
    result = uc_al.fit_linear_constraints(observations, covariance, constraints, targets, constraint_covariance=noise)

    prior_precision = np.linalg.inv(covariance)
    target_precision = np.linalg.solve(noise, constraints).T
    expected_covariance = np.linalg.inv(prior_precision + target_precision @ constraints)
    expected_estimate = expected_covariance @ (prior_precision @ observations + target_precision @ targets)
    np.testing.assert_allclose(result["estimate"], expected_estimate)
    np.testing.assert_allclose(result["covariance"], expected_covariance)
    np.testing.assert_allclose(result["residual_after"], constraints @ expected_estimate - targets)
    assert np.linalg.norm(result["residual_after"]) > 0

    scales = np.diag([1e-8, 1e8])
    rescaled = uc_al.fit_linear_constraints(observations, covariance, scales @ constraints, scales @ targets,
                                            constraint_covariance=scales @ noise @ scales)
    for field in ("estimate", "covariance", "chi_square", "correction_pull"):
        np.testing.assert_allclose(rescaled[field], result[field], atol=1e-14)


def test_singular_state_covariance_and_redundant_constraints():
    result = uc_al.fit_linear_constraints([1, 2], np.diag([0, 4]), [[0, 1]], [3])
    np.testing.assert_allclose(result["estimate"], [1, 3])
    np.testing.assert_allclose(result["covariance"], np.zeros((2, 2)), atol=1e-14)
    assert np.isnan(result["correction_pull"][0])
    with pytest.raises(ValueError, match="positive definite residual covariance"):
        uc_al.fit_linear_constraints([1, 2], np.eye(2), [[1, 1], [2, 2]], [0, 0])
    with pytest.raises(ValueError, match="positive definite residual covariance"):
        uc_al.fit_linear_constraints([1, 2], np.diag([0, 4]), [[1, 0]], [3])


def test_extreme_constraint_scales_keep_outputs_and_original_units():
    values = [0.12, 1.37]
    covariance = np.diag([0.0001, 0.04])
    matrix = np.array([[-12.0, 1.0]])
    target = np.array([0.0])
    reference = uc_al.fit_linear_constraints(values, covariance, matrix, target)
    for factor in (1e160, 1e-160):
        scaled = uc_al.fit_linear_constraints(values, covariance, matrix * factor, target * factor)
        for field in ("estimate", "covariance", "standard_deviation", "adjustment",
                      "correction_pull", "chi_square", "p_value", "degrees_of_freedom"):
            np.testing.assert_allclose(scaled[field], reference[field], rtol=1e-12, atol=1e-12)
        for field in ("residual_before", "residual_after", "constraint_residual_sd"):
            np.testing.assert_allclose(scaled[field] / factor, reference[field], rtol=1e-12, atol=1e-12)

    matrix = np.array([[-12.0, 1.0], [-12.0, 1.0]])
    target = np.array([0.05, -0.02])
    noise = np.array([[0.04, 0.01], [0.01, 0.09]])
    reference = uc_al.fit_linear_constraints(values, covariance, matrix, target, constraint_covariance=noise)
    factors = np.array([1e150, 1e-150])
    scaled = uc_al.fit_linear_constraints(
        values, covariance, matrix * factors[:, None], target * factors,
        constraint_covariance=(noise * factors[:, None]) * factors[None, :],
    )
    for field in ("estimate", "covariance", "standard_deviation", "adjustment",
                  "correction_pull", "chi_square", "p_value", "degrees_of_freedom"):
        np.testing.assert_allclose(scaled[field], reference[field], rtol=1e-12, atol=1e-12)
    for field in ("residual_before", "residual_after", "constraint_residual_sd"):
        np.testing.assert_allclose(scaled[field] / factors, reference[field], rtol=1e-12, atol=1e-12)


def test_constraint_errors_name_the_input_and_reason():
    with pytest.raises(ValueError, match=r"observations.*index 0"):
        uc_al.fit_linear_constraints([np.nan, 1], np.eye(2), [[1, -1]], [0])
    with pytest.raises(ValueError, match=r"constraint_target.*shape"):
        uc_al.fit_linear_constraints([1, 2], np.eye(2), [[1, -1]], [])
    with pytest.raises(ValueError, match=r"zero coefficients"):
        uc_al.fit_linear_constraints([1, 2], np.eye(2), [[0, 0]], [0])
    with pytest.raises(ValueError, match=r"numerical rank 1 of 2"):
        uc_al.fit_linear_constraints([1, 2], np.eye(2), [[1, 1], [1, 1]], [0, 0])
    fit = uc_al.fit_linear_constraints([1, 2], np.eye(2), [[0, 0]], [3], constraint_covariance=[[4]])
    np.testing.assert_allclose(fit["estimate"], [1, 2])
    np.testing.assert_allclose(fit["covariance"], np.eye(2))
    assert fit["chi_square"] == pytest.approx(2.25)
