"""Array validation shared by the Gaussian state-space filters."""

import numpy as np


FILTER_RESULT_FIELDS = (
    "forecast", "forecast_covariance", "filtered", "filtered_covariance",
    "predicted_observation", "predicted_observation_covariance",
)


def finite_array(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return array


def symmetric(matrix):
    return 0.5 * matrix + 0.5 * matrix.swapaxes(-1, -2)


def eigenvalue_tolerance(eigenvalues):
    dimension = eigenvalues.shape[-1]
    return dimension * np.finfo(float).eps * np.max(np.abs(eigenvalues), axis=-1)


def covariance_factor(covariance):
    """Return a factor L of a covariance matrix with L L.T equal to the covariance."""
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[0] < -eigenvalue_tolerance(eigenvalues):
            raise ValueError("State covariance is not positive semidefinite") from error
        return eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))


def check_covariance(value, dimension, name, *, steps=None, positive=False):
    value = np.asarray(value, dtype=float)
    shape = (dimension, dimension)
    if steps is not None and value.shape == (steps, *shape):
        shape = value.shape
    value = finite_array(value, shape, name)
    if not np.allclose(value, value.swapaxes(-1, -2), rtol=1e-12, atol=0):
        raise ValueError(f"{name} must be symmetric")
    value = symmetric(value)
    if positive:
        try:
            np.linalg.cholesky(value)
        except np.linalg.LinAlgError as error:
            raise ValueError(f"{name} must be positive definite") from error
    else:
        eigenvalues = np.linalg.eigvalsh(value)
        if np.any(eigenvalues[..., 0] < -eigenvalue_tolerance(eigenvalues)):
            raise ValueError(f"{name} must be positive semidefinite")
    return np.broadcast_to(value, (steps, dimension, dimension)) if steps is not None else value


def check_initial_mean(value, name="Initial mean"):
    try:
        mean = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a nonempty finite state vector; {error}") from error
    if mean.ndim != 1 or not mean.size:
        raise ValueError(f"{name} must be a nonempty finite state vector; got shape {mean.shape}")
    invalid = np.flatnonzero(~np.isfinite(mean))
    if invalid.size:
        index = invalid[0]
        reason = "NaN" if np.isnan(mean[index]) else "infinite"
        raise ValueError(f"{name} must be a nonempty finite state vector; index {index} is {reason}")
    return mean


def gaussian_filter_initial(initial_mean, initial_covariance, process_covariance, observation_covariance):
    mean = check_initial_mean(initial_mean)
    noise = np.asarray(observation_covariance, dtype=float)
    if noise.ndim != 2 or not noise.size:
        raise ValueError("Observation covariance must be a nonempty matrix")
    covariance = check_covariance(initial_covariance, mean.size, "Initial covariance")
    process = check_covariance(process_covariance, mean.size, "Process covariance")
    noise = check_covariance(noise, noise.shape[0], "Observation covariance", positive=True)
    return mean.copy(), covariance, process, noise


def filter_step_inputs(observation, shape, control):
    observed = np.asarray(observation, dtype=float)
    if observed.shape != shape or np.isinf(observed).any():
        raise ValueError(f"Observation must have shape {shape} and contain finite values or NaN")
    if control is not None:
        control = np.asarray(control, dtype=float)
        if control.ndim > 1 or not control.size or not np.isfinite(control).all():
            raise ValueError("Control must be a finite scalar or nonempty vector")
        control = control[()]
    return observed, control


def filter_controls(controls, steps):
    if controls is not None:
        controls = np.asarray(controls, dtype=float)
        if (controls.ndim not in (1, 2) or len(controls) != steps
                or not controls.size or not np.isfinite(controls).all()):
            raise ValueError("Controls must contain one finite scalar or nonempty vector per observation row")
    return controls


def gaussian_filter_inputs(observations, initial_mean, initial_covariance, process_covariance, observation_covariance):
    observations = np.asarray(observations, dtype=float)
    mean = check_initial_mean(initial_mean)
    if observations.ndim != 2 or not observations.size or np.isinf(observations).any():
        raise ValueError("Observations must be a nonempty (steps, measurements) array of finite values or NaN")
    steps, sensors = observations.shape
    states = len(mean)
    covariance = check_covariance(initial_covariance, states, "Initial covariance")
    process = check_covariance(process_covariance, states, "Process covariance", steps=steps)
    noise = check_covariance(observation_covariance, sensors, "Observation covariance", steps=steps, positive=True)
    return observations, mean, covariance, process, noise
