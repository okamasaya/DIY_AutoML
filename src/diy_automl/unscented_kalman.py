"""Scaled unscented Kalman filtering for additive Gaussian noise."""

from math import isfinite
from threading import Lock

import numpy as np

from .state_space import (
    FILTER_RESULT_FIELDS, check_covariance, covariance_factor, filter_controls, filter_step_inputs,
    finite_array, gaussian_filter_initial, gaussian_filter_inputs, symmetric,
)


def _sigma_parameters(states, alpha, beta, kappa):
    try:
        alpha, beta, kappa = map(float, (alpha, beta, kappa))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Alpha, beta, and kappa must be finite numbers") from error
    if not all(map(isfinite, (alpha, beta, kappa))) or alpha <= 0 or beta < 0:
        raise ValueError("Alpha, beta, and kappa must be finite, with alpha > 0 and beta >= 0")
    alpha_squared = alpha * alpha
    scale = alpha_squared * (states + kappa)
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Alpha and kappa must give a finite positive sigma-point scale")
    side_weight = 0.5 / scale
    center_weight = (scale - states) / scale
    center_covariance_weight = center_weight + (1 - alpha_squared + beta)
    if not all(map(isfinite, (side_weight, center_weight, center_covariance_weight))):
        raise ValueError("Alpha, beta, and kappa must give finite sigma-point weights")
    mean_weights = np.full(2 * states + 1, side_weight)
    mean_weights[0] = center_weight
    covariance_weights = mean_weights[:, None].copy()
    covariance_weights[0, 0] = center_covariance_weight
    return np.sqrt(scale), mean_weights, covariance_weights


def _sigma_points(mean, covariance, spread):
    offsets = spread * covariance_factor(covariance).T
    return np.concatenate([mean[None, :], mean + offsets, mean - offsets])


def _transform(points, function, args, shape, name, mean_weights):
    values = np.stack([finite_array(function(point, *args), shape, name) for point in points])
    center = values[0]
    mean = center + mean_weights @ (values - center)
    return mean, values - mean


def _filter_step(observed, mean, covariance, process, noise, step, model, sigma, control):
    transition, measurement = model
    spread, mean_weights, covariance_weights = sigma
    args = (step,) if control is None else (step, control)
    predicted, state_residuals = _transform(_sigma_points(mean, covariance, spread), transition, args,
                                           mean.shape, "Transition result", mean_weights)
    prediction_covariance = symmetric(state_residuals.T @ (covariance_weights * state_residuals) + process)

    # Regenerate points after adding Q so measurement moments include process noise.
    points = _sigma_points(predicted, prediction_covariance, spread)
    expected, observation_residuals = _transform(points, measurement, (step,), observed.shape,
                                                 "Measurement result", mean_weights)
    weighted_observation_residuals = covariance_weights * observation_residuals
    innovation_covariance = symmetric(observation_residuals.T @ weighted_observation_residuals + noise)
    # A negative central weight can make a nonlinear transform's covariance invalid.
    negative_weight = covariance_weights[0, 0] < 0
    if negative_weight:
        check_covariance(innovation_covariance, observed.size, "Predicted observation covariance", positive=True)

    available = np.flatnonzero(np.isfinite(observed))
    mean, covariance = predicted, prediction_covariance
    if available.size:
        selection = np.ix_(available, available)
        state_residuals = points - predicted
        cross = state_residuals.T @ weighted_observation_residuals[:, available]
        gain = np.linalg.solve(innovation_covariance[selection], cross.T).T
        mean = predicted + gain @ (observed[available] - expected[available])
        # Sum weighted residual outer products and measurement noise without covariance subtraction.
        residuals = state_residuals - observation_residuals[:, available] @ gain.T
        covariance = symmetric(residuals.T @ (covariance_weights * residuals) + gain @ noise[selection] @ gain.T)
        if negative_weight:
            check_covariance(covariance, mean.size, "Filtered covariance")
    return predicted, prediction_covariance, mean, covariance, expected, innovation_covariance


class UnscentedKalmanFilter:
    """Maintain a UKF state for observations that arrive in time order.

    The initial state describes step 0. Q and R are fixed matrices. By default,
    the sigma points use alpha=1, beta=2, kappa=0. Transition callbacks receive
    (state, step), or (state, step, control) when control is supplied. Measurement
    callbacks receive (state, step). Steps start at 1.
    """

    def __init__(self, *, initial_mean, initial_covariance, transition, measurement, process_covariance,
                 observation_covariance, alpha=1.0, beta=2.0, kappa=0.0):
        self._mean, self._covariance, self._process, self._noise = gaussian_filter_initial(
            initial_mean, initial_covariance, process_covariance, observation_covariance,
        )
        self._sigma = _sigma_parameters(self._mean.size, alpha, beta, kappa)
        self._model = transition, measurement
        self._observation_shape = (self._noise.shape[0],)
        self._step = 0
        self._lock = Lock()

    def step(self, observation, *, control=None):
        """Process one observation and optional finite scalar or vector control.

        NaN skips an observation component. The result has the batch keys without
        the leading time axis. The internal state advances after a successful update.
        """
        observed, control = filter_step_inputs(observation, self._observation_shape, control)
        with self._lock, np.errstate(over="raise", invalid="raise", divide="raise"):
            step = self._step + 1
            result = _filter_step(
                observed, self._mean, self._covariance, self._process, self._noise, step,
                self._model, self._sigma, control,
            )
            self._mean, self._covariance = result[2].copy(), result[3].copy()
            self._step = step
        return dict(zip(FILTER_RESULT_FIELDS, result, strict=True))


def unscented_kalman_filter(observations, *, initial_mean, initial_covariance, transition, measurement,
                            process_covariance, observation_covariance, controls=None,
                            alpha=1.0, beta=2.0, kappa=0.0):
    """Filter one sequence with scaled sigma points and additive noise.

    The initial state describes step 0. Callbacks receive (state, step) with steps
    starting at 1. With controls, the transition receives (state, step, control).
    Supply one finite scalar or nonempty vector per observation row. Q and R can
    be fixed or specified per row. NaN observation components are skipped.
    """
    observations, mean, covariance, process, noise = gaussian_filter_inputs(
        observations, initial_mean, initial_covariance, process_covariance, observation_covariance,
    )
    steps, sensors = observations.shape
    states = mean.size
    controls = filter_controls(controls, steps)
    sigma = _sigma_parameters(states, alpha, beta, kappa)
    model = transition, measurement
    shapes = ((states,), (states, states), (states,), (states, states), (sensors,), (sensors, sensors))
    outputs = tuple(np.empty((steps, *shape)) for shape in shapes)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for index, observed in enumerate(observations):
            control = None if controls is None else controls[index]
            result = _filter_step(observed, mean, covariance, process[index], noise[index], index + 1, model, sigma, control)
            for output, value in zip(outputs, result, strict=True):
                output[index] = value
            mean, covariance = result[2:4]
    return dict(zip(FILTER_RESULT_FIELDS, outputs, strict=True))
