"""Scalar Kalman filter with a random-walk level and additive measurement noise."""

import numpy as np


def local_level_filter(time, observation, *, observation_sd, process_noise):
    """Predict before each update; process_noise is variance per unit of time."""
    time = np.asarray(time, dtype=float)
    observation = np.asarray(observation, dtype=float)
    if (time.ndim != 1 or not len(time) or observation.shape != time.shape
            or not np.isfinite(time).all() or not np.all(time[1:] > time[:-1])):
        raise ValueError("Provide a scalar observation slot for each strictly increasing finite time")
    observed = np.flatnonzero(np.isfinite(observation))
    if not observed.size or np.isinf(observation).any():
        raise ValueError("Provide at least one finite observation; use NaN for missing observations")
    measurement = float(observation_sd)**2
    process = float(process_noise)
    if observation_sd <= 0 or measurement <= 0 or process < 0 or not np.isfinite([measurement, process]).all():
        raise ValueError("Use positive finite measurement variance and nonnegative finite process noise")

    forecast, prior, filtered, posterior = (np.full(len(time), np.nan) for _ in range(4))
    first = observed[0]
    filtered[first], posterior[first] = observation[first], measurement
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i in range(first + 1, len(time)):
            forecast[i] = filtered[i - 1]
            prior[i] = posterior[i - 1] + process * (time[i] - time[i - 1])
            if np.isnan(observation[i]):
                filtered[i], posterior[i] = forecast[i], prior[i]
                continue
            gain = prior[i] / (prior[i] + measurement)
            filtered[i] = forecast[i] + gain * (observation[i] - forecast[i])
            posterior[i] = measurement * gain
        observation_variance = prior + measurement
    return {"forecast": forecast, "forecast_variance": prior,
            "forecast_observation_variance": observation_variance,
            "filtered": filtered, "filtered_variance": posterior}
