"""Covariance handling and linear equality fits for measured kinematics."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2

from .state_space import check_covariance, check_initial_mean, covariance_factor, eigenvalue_tolerance, finite_array


def add_quantization_covariance(covariance, *, resolution):
    """Add independent rounding variance for a scalar or per-component bin width.

    Rounding is modeled as uniform over half a bin on either side of zero.
    Pass a covariance that excludes this contribution. A zero width leaves
    that component unchanged. The input covariance can be semidefinite.
    """
    base = np.asarray(covariance, dtype=float)
    if base.ndim != 2 or not base.shape[0]:
        raise ValueError("covariance must be a nonempty square matrix")
    dimensions = base.shape[0]
    base = check_covariance(base, dimensions, "covariance")
    widths = np.asarray(resolution, dtype=float)
    if widths.ndim == 0:
        widths = np.full(dimensions, widths)
    if widths.shape != (dimensions,) or not np.isfinite(widths).all() or (widths < 0).any():
        raise ValueError("resolution must be a finite nonnegative scalar or one width per component")
    with np.errstate(over="raise", invalid="raise"):
        return base + np.diag((widths / np.sqrt(12))**2)


def propagate_covariance(jacobian, covariance):
    """Propagate a full covariance through a linear map or a local Jacobian.

    Rows of the Jacobian correspond to derived quantities, columns to inputs.
    For nonlinear quantities this is a first-order approximation at the point
    where the caller evaluates the Jacobian.
    """
    matrix = np.asarray(jacobian, dtype=float)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("jacobian must be a nonempty finite matrix")
    base = check_covariance(covariance, matrix.shape[1], "covariance")
    with np.errstate(over="raise", invalid="raise"):
        projected = matrix @ covariance_factor(base)
        return projected @ projected.T


def fit_linear_constraints(observations, covariance, constraint_matrix, constraint_target, *, constraint_covariance=None):
    """Fit measured quantities to linear equalities A @ x = b.

    Pass all measured quantities and their joint covariance. By default the
    equalities are exact. For uncertain targets, pass their covariance, with
    target errors independent of the observation errors. The combined residual
    covariance must be positive definite, so exact redundant constraints or
    constraints on directions already fixed by the input covariance raise.

    Residuals use A @ x - b. Correction pulls use fitted minus measured,
    standardized by the SD of the correction. Unchanged directions have an
    undefined pull (NaN). The chi-square p-value assumes Gaussian errors and
    the supplied covariances. The returned fitted covariance may be singular.
    """
    values = check_initial_mean(observations, "observations")
    state_covariance = check_covariance(covariance, values.size, "covariance")
    targets = check_initial_mean(constraint_target, "constraint_target")
    matrix = finite_array(constraint_matrix, (targets.size, values.size), "constraint_matrix")
    noise = np.zeros((targets.size, targets.size)) if constraint_covariance is None else check_covariance(
        constraint_covariance, targets.size, "constraint_covariance",
    )

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        state_factor = covariance_factor(state_covariance)
        noise_factor = covariance_factor(noise)
        # Remove the arbitrary scale of each equality before products and norms.
        # Scaling the noise factor also transforms its covariance, including
        # correlations between constraint rows.
        row_scale = np.maximum(np.max(np.abs(matrix), axis=1), np.max(np.abs(noise_factor), axis=1))
        zero_rows = np.flatnonzero(row_scale == 0)
        if zero_rows.size:
            raise ValueError(
                "Constraints must have a positive definite residual covariance; "
                f"constraint rows {zero_rows.tolist()} have zero coefficients and no constraint uncertainty"
            )
        normalized_matrix = matrix / row_scale[:, None]
        normalized_targets = targets / row_scale
        normalized_noise = noise_factor / row_scale[:, None]
        mapped = normalized_matrix @ state_factor
        scales = np.hypot.reduce(np.hstack((mapped, normalized_noise)), axis=1)
        if (scales == 0).any():
            fixed_rows = np.flatnonzero(scales == 0)
            raise ValueError(
                "Constraints must have a positive definite residual covariance; "
                f"constraint rows {fixed_rows.tolist()} have zero residual uncertainty (already fixed directions)"
            )
        # Standardize each constraint before checking its rank to allow mixed units.
        scaled_state = mapped / scales[:, None]
        scaled_noise = normalized_noise / scales[:, None]
        residual_covariance = scaled_state @ scaled_state.T + scaled_noise @ scaled_noise.T
        eigenvalues = np.linalg.eigvalsh(residual_covariance)
        rank = np.count_nonzero(eigenvalues > eigenvalue_tolerance(eigenvalues))
        if rank != targets.size:
            raise ValueError(
                "Constraints must have a positive definite residual covariance; "
                f"numerical rank {rank} of {targets.size} (dependent or nearly dependent constraint rows)"
            )
        factor = np.linalg.cholesky(residual_covariance)
        whitened_cross = solve_triangular(factor, scaled_state @ state_factor.T, lower=True)
        normalized_residual = normalized_matrix @ values - normalized_targets
        whitened = solve_triangular(factor, normalized_residual / scales, lower=True)
        adjustment = -whitened_cross.T @ whitened
        estimate = values + adjustment

        gain = solve_triangular(factor.T, whitened_cross).T
        remaining_state = state_factor - gain @ scaled_state
        remaining_noise = gain @ scaled_noise
        fit_covariance = remaining_state @ remaining_state.T + remaining_noise @ remaining_noise.T
        correction_sd = np.hypot.reduce(whitened_cross, axis=0)
        pull = np.divide(adjustment, correction_sd, out=np.full(values.size, np.nan), where=correction_sd > 0)
        statistic = float(whitened @ whitened)
        residual_before = normalized_residual * row_scale
        residual_after = (normalized_matrix @ estimate - normalized_targets) * row_scale
        constraint_residual_sd = scales * row_scale

    return {"estimate": estimate, "covariance": fit_covariance,
            "standard_deviation": np.sqrt(np.diag(fit_covariance)), "adjustment": adjustment,
            "correction_pull": pull, "residual_before": residual_before, "residual_after": residual_after,
            "constraint_residual_sd": constraint_residual_sd, "chi_square": statistic, "degrees_of_freedom": targets.size,
            "p_value": float(chi2.sf(statistic, targets.size))}
