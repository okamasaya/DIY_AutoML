"""First-order extended Kalman filtering with additive Gaussian noise."""

from inspect import signature
from threading import RLock

import numpy as np

from .state_space import (
    FILTER_RESULT_FIELDS, check_covariance, filter_controls, filter_step_inputs, finite_array,
    gaussian_filter_initial, gaussian_filter_inputs, symmetric,
)


def _call_transition(function, args, name):
    try:
        return function(*args)
    except TypeError as error:
        # Inspect only on failure, and preserve errors raised inside the callback.
        try:
            parameters = signature(function)
        except (TypeError, ValueError):
            parameters = None
        if parameters is not None:
            try:
                parameters.bind(*args)
            except TypeError:
                expected = "(state, step, control) when a control is supplied" if len(args) == 3 else (
                    "(state, step) when no control is supplied"
                )
                raise TypeError(f"{name} must accept {expected}") from error
        raise


def _filter_step(observed, mean, covariance, process, noise, step, model, identity, control, diagnostics=False):
    transition, transition_jacobian, measurement, measurement_jacobian = model
    transition_args = (mean, step) if control is None else (mean, step, control)
    predicted = finite_array(_call_transition(transition, transition_args, "transition"),
                             mean.shape, "Transition result")
    f_jacobian = finite_array(_call_transition(transition_jacobian, transition_args, "transition_jacobian"),
                             covariance.shape, "Transition Jacobian")
    prediction_covariance = symmetric(f_jacobian @ covariance @ f_jacobian.T + process)
    expected = finite_array(measurement(predicted, step), observed.shape, "Measurement result")
    h_jacobian = finite_array(
        measurement_jacobian(predicted, step), (observed.size, mean.size), "Measurement Jacobian"
    )
    cross = prediction_covariance @ h_jacobian.T
    innovation_covariance = symmetric(h_jacobian @ cross + noise)

    innovation = observed - expected
    available = ~np.isnan(observed)
    has_observation = available.any()
    mean, covariance = predicted, prediction_covariance
    if has_observation:
        update_covariance = innovation_covariance
        update_innovation = innovation
        if not available.all():
            selection = np.ix_(available, available)
            update_covariance = innovation_covariance[selection]
            noise = noise[selection]
            h_jacobian = h_jacobian[available]
            cross = cross[:, available]
            update_innovation = innovation[available]
        gain = np.linalg.solve(update_covariance, cross.T).T
        mean = predicted + gain @ update_innovation
        residual = identity - gain @ h_jacobian
        # Joseph form for the covariance update with the observed components.
        covariance = symmetric(residual @ prediction_covariance @ residual.T + gain @ noise @ gain.T)
    result = predicted, prediction_covariance, mean, covariance, expected, innovation_covariance
    if diagnostics:
        nis = np.nan
        if has_observation:
            whitened = np.linalg.solve(np.linalg.cholesky(update_covariance), update_innovation)
            nis = float(whitened @ whitened)
        return (*result, innovation, nis, int(available.sum()))
    return result


class ExtendedKalmanFilter:
    """Maintain one EKF state for observations that arrive in time order.

    The initial mean and covariance describe step 0. The process and observation
    covariances are validated at construction and can be overridden per step. Model
    callbacks receive (state, step), with step starting at 1. If a step supplies
    a control, the transition and its Jacobian receive (state, step, control).
    Measurement callbacks keep the two-argument signature.
    """

    def __init__(self, *, initial_mean, initial_covariance, transition, transition_jacobian,
                 measurement, measurement_jacobian, process_covariance, observation_covariance):
        self._mean, self._covariance, self._process, self._noise = gaussian_filter_initial(
            initial_mean, initial_covariance, process_covariance, observation_covariance,
        )
        self._initial = self._mean.copy(), self._covariance.copy()
        self._model = transition, transition_jacobian, measurement, measurement_jacobian
        self._identity = np.eye(self._mean.size)
        self._observation_shape = (self._noise.shape[0],)
        self._step = 0
        self._lock = RLock()
        self._updating = False

    @property
    def mean(self):
        """A copy of the current state estimate."""
        with self._lock:
            return self._mean.copy()

    @property
    def covariance(self):
        """A copy of the current state covariance."""
        with self._lock:
            return self._covariance.copy()

    @property
    def step_count(self):
        """Number of updates completed since construction or the last reset."""
        with self._lock:
            return self._step

    def reset(self, mean=None, covariance=None):
        """Start at step 0 with both supplied values or the constructor's initial state."""
        with self._lock:
            if self._updating:
                raise RuntimeError("Cannot reset the filter from a model callback")
            if mean is None and covariance is None:
                mean, covariance = self._initial
            elif mean is None or covariance is None:
                raise ValueError("Reset requires both a mean and a covariance")
            else:
                mean = finite_array(mean, self._mean.shape, "Reset mean")
                covariance = check_covariance(covariance, self._mean.size, "Reset covariance")
            self._mean, self._covariance = mean.copy(), covariance.copy()
            self._step = 0

    def step(self, observation, *, control=None, process_covariance=None, observation_covariance=None,
             diagnostics=False):
        """Process one observation vector, optionally with a finite scalar or vector control.

        NaN skips an observation component. Q and R overrides apply to this step.
        The default result uses the six batch fields. With diagnostics, include
        innovation, NIS and the number of observed components. With all components
        missing, NIS is NaN. The state advances after a successful update. Submit
        observations in chronological order.
        """
        observed, control = filter_step_inputs(observation, self._observation_shape, control)
        process = self._process if process_covariance is None else check_covariance(
            process_covariance, self._process.shape[0], "Process covariance",
        )
        noise = self._noise if observation_covariance is None else check_covariance(
            observation_covariance, self._noise.shape[0], "Observation covariance", positive=True,
        )

        with self._lock, np.errstate(over="raise", invalid="raise", divide="raise"):
            if self._updating:
                raise RuntimeError("Cannot advance the filter from a model callback")
            self._updating = True
            try:
                step = self._step + 1
                result = _filter_step(
                    observed, self._mean.copy(), self._covariance, process, noise,
                    step, self._model, self._identity, control, diagnostics,
                )
                self._mean, self._covariance = result[2].copy(), result[3].copy()
                self._step = step
            finally:
                self._updating = False
        fields = FILTER_RESULT_FIELDS + ("innovation", "nis", "observed_dimensions") if diagnostics else FILTER_RESULT_FIELDS
        return dict(zip(fields, result, strict=True))


def extended_kalman_filter(observations, *, initial_mean, initial_covariance, transition, transition_jacobian,
                           measurement, measurement_jacobian, process_covariance, observation_covariance,
                           controls=None):
    """Filter one sequence with known nonlinear models and their analytic Jacobians.

    The initial mean and covariance describe step 0. Observation rows correspond
    to steps 1 onward. Model callbacks receive (state, step), where step is the
    destination for a transition. With controls, the transition and its Jacobian
    receive (state, step, control). Supply controls with shape (steps,) for scalar
    controls or (steps, control_dimensions) for vector controls. Covariances Q and
    R can be fixed matrices or one matrix per observation row. NaN observation
    components are skipped.
    """
    observations, mean, covariance, process, noise = gaussian_filter_inputs(
        observations, initial_mean, initial_covariance, process_covariance, observation_covariance,
    )
    steps, sensors = observations.shape
    states = mean.size
    controls = filter_controls(controls, steps)

    shapes = ((states,), (states, states), (states,), (states, states), (sensors,), (sensors, sensors))
    outputs = tuple(np.empty((steps, *shape)) for shape in shapes)
    model = transition, transition_jacobian, measurement, measurement_jacobian
    identity = np.eye(states)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for index, observed in enumerate(observations):
            control = None if controls is None else controls[index]
            result = _filter_step(
                observed, mean, covariance, process[index], noise[index], index + 1, model, identity, control,
            )
            for output, value in zip(outputs, result, strict=True):
                output[index] = value
            mean, covariance = result[2:4]
    return dict(zip(FILTER_RESULT_FIELDS, outputs, strict=True))
