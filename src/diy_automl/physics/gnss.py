"""Single-epoch code-pseudorange positioning from prepared measurements."""

import numpy as np
from scipy.linalg import solve_triangular

from ..kinematic_fit import propagate_covariance
from ..state_space import check_covariance, finite_array
from .coordinates import WGS84, ecef_to_enu_rotation, ecef_to_geodetic


def _linearize(receiver_ecef_m, satellite_ecef_m):
    offsets = receiver_ecef_m - satellite_ecef_m
    distances = np.linalg.norm(offsets, axis=1)
    if np.any(distances == 0):
        raise ValueError("A satellite position coincides with the receiver estimate")
    design = np.column_stack((offsets / distances[:, None], np.ones(len(distances))))
    return distances, design


def _parameter_covariance(design):
    _, singular_values, directions = np.linalg.svd(design, full_matrices=False)
    if singular_values[-1] <= max(design.shape) * np.finfo(float).eps * singular_values[0]:
        raise ValueError("Satellite geometry cannot determine position and receiver clock")
    factor = directions.T / singular_values
    return factor @ factor.T


def solve_pseudoranges(
    satellite_ecef_m,
    pseudorange_m,
    *,
    initial_ecef_m,
    range_covariance_m2,
    additive_range_bias_m=None,
    ellipsoid=WGS84,
):
    """Estimate receiver ECEF position and clock offset in meters using weighted least squares.

    Satellite positions are for transmission time, expressed in reception-time
    ECEF coordinates. Supply any known measurement biases as signed additive
    terms in the *observed* range. The receiver clock term is estimated jointly.
    The positive definite range covariance describes the remaining errors.
    Returned position covariances are the formal linearized estimates.
    """
    satellites = np.asarray(satellite_ecef_m, dtype=float)
    if satellites.ndim != 2 or satellites.shape[1] != 3 or len(satellites) < 4 or not np.isfinite(satellites).all():
        raise ValueError("satellite_ecef_m must contain at least four finite 3D positions")
    count = len(satellites)
    observations = finite_array(pseudorange_m, (count,), "pseudorange_m")
    if np.any(observations <= 0):
        raise ValueError("pseudorange_m must be positive")
    if additive_range_bias_m is not None:
        observations = observations - finite_array(additive_range_bias_m, (count,), "additive_range_bias_m")
        if not np.isfinite(observations).all() or np.any(observations <= 0):
            raise ValueError("Bias-corrected pseudoranges must be finite and positive")
    cov = check_covariance(range_covariance_m2, count, "range_covariance_m2", positive=True)
    cholesky = np.linalg.cholesky(cov)
    state = np.r_[finite_array(initial_ecef_m, (3,), "initial_ecef_m"), 0.0]

    for iterations in range(1, 21):
        distances, design = _linearize(state[:3], satellites)
        residual = observations - (distances + state[3])
        weighted_design = solve_triangular(cholesky, design, lower=True)
        weighted_residual = solve_triangular(cholesky, residual, lower=True)
        step, _, rank, _ = np.linalg.lstsq(weighted_design, weighted_residual, rcond=None)
        if rank < 4:
            raise ValueError("Satellite geometry cannot determine position and receiver clock")
        state += step
        if np.linalg.norm(step) <= 1e-4:
            break
    else:
        raise ValueError("Pseudorange solution did not converge")

    distances, design = _linearize(state[:3], satellites)
    weighted_design = solve_triangular(cholesky, design, lower=True)
    parameter_covariance = _parameter_covariance(weighted_design)
    geodetic = ecef_to_geodetic(state[:3], ellipsoid=ellipsoid)
    rotation = ecef_to_enu_rotation(geodetic)
    enu_covariance = propagate_covariance(rotation, parameter_covariance[:3, :3])
    unit_enu_covariance = propagate_covariance(rotation, _parameter_covariance(design)[:3, :3])
    return {
        "receiver_ecef_m": state[:3],
        "receiver_geodetic": geodetic,
        "clock_bias_m": float(state[3]),
        "residual_m": observations - (distances + state[3]),
        "position_clock_covariance_m2": parameter_covariance,
        "enu_covariance_m2": enu_covariance,
        "hdop": float(np.sqrt(unit_enu_covariance[0, 0] + unit_enu_covariance[1, 1])),
        "vdop": float(np.sqrt(unit_enu_covariance[2, 2])),
        "iterations": iterations,
    }
