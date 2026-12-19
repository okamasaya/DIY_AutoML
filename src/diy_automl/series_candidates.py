"""Additional single-series models with fixed fit parameters and causal updates."""

import json
import warnings
from functools import partial

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

from .dl_contract import MissingOptionalDependency
from .sl_compute import limit_sl_threads


STATE_SPACE = ("ma", "arma", "arima", "sarima", "ets")
ADDITIONAL_METHODS = ("moving_average", *STATE_SPACE, "theta", "croston", "lag_gbr")


def configurations(method, fit_rows, season):
    if method == "moving_average":
        return [{"window": width} for width in (3, 6, 12) if width <= fit_rows]
    if method == "croston":
        return [{"alpha": alpha} for alpha in (.05, .1, .2, .3)]
    if method == "lag_gbr":
        lag_sets = [(1, 2, 3), tuple(range(1, min(12, fit_rows // 4) + 1))]
        if season is not None:
            lag_sets.append(tuple(sorted({1, 2, 3, season})))
        return [{"lags": list(lags)} for lags in dict.fromkeys(lag_sets)
                if len(lags) >= 3 and fit_rows - max(lags) >= 20]
    if method == "theta":
        periods = [None, season] if season is not None and fit_rows >= 2 * season else [None]
        return [{"season_length": period} for period in periods]
    if method == "ets":
        choices = [{"damped": damped, "season_length": None} for damped in (False, True)]
        if season is not None and fit_rows >= 2 * season:
            choices += [{"damped": damped, "season_length": season} for damped in (False, True)]
        return choices
    if method == "sarima":
        if season is None or fit_rows < 2 * season + 1:
            return []
        return [{"order": [1, 0, 0], "seasonal_order": [1, 0, 0, season]},
                {"order": [0, 1, 1], "seasonal_order": [0, 1, 1, season]},
                {"order": [0, 0, 1], "seasonal_order": [0, 1, 1, season]}]
    orders = {"ma": ((0, 0, 1), (0, 0, 2)), "arma": ((1, 0, 1), (2, 0, 1), (1, 0, 2)),
              "arima": ((1, 1, 0), (0, 1, 1), (1, 1, 1))}
    return [{"order": list(order)} for order in orders[method] if fit_rows >= 8]


def level_paths(level, origins, steps):
    return np.broadcast_to(level[origins, None], (len(origins), len(steps)))


def moving_average_paths(window, values, origins, steps):
    means = np.full(len(values), np.nan)
    means[window - 1:] = sliding_window_view(values, window).mean(axis=1)
    return level_paths(means, origins, steps)


def croston_paths(alpha, values, origins, steps):
    # Syntetos–Boylan adjustment for Croston's positive-demand rate.
    level = np.zeros(len(values))
    nonzero = np.flatnonzero(values > 0)
    if len(nonzero):
        sizes = values[nonzero]
        gaps = np.diff(nonzero, prepend=-1).astype(float)
        size = lfilter([alpha], [1., alpha - 1], sizes, zi=[(1 - alpha) * sizes[0]])[0]
        gap = lfilter([alpha], [1., alpha - 1], gaps, zi=[(1 - alpha) * gaps[0]])[0]
        level[nonzero[0]:] = np.repeat((1 - alpha / 2) * size / gap, np.diff(nonzero, append=len(values)))
    return level_paths(level, origins, steps)


def lag_paths(estimator, lags, values, origins, steps):
    path = np.empty((len(origins), int(steps[-1])))
    design = np.empty((len(origins), len(lags)))
    with limit_sl_threads({"cpu_threads": 1}):
        for step in range(1, path.shape[1] + 1):
            for column, lag in enumerate(lags):
                design[:, column] = (values[origins + step - lag] if step <= lag else path[:, step - lag - 1])
            path[:, step - 1] = estimator.predict(design)
    return path[:, steps - 1]


def theta_paths(alpha, slope, seasonal, values, origins, steps):
    # Reuse the fitting-prefix SES parameter and drift. Update SES with each observation as it arrives.
    period = len(seasonal)
    adjusted = values - seasonal[np.arange(len(values)) % period]
    level = lfilter([alpha], [1., alpha - 1], adjusted, zi=[(1 - alpha) * adjusted[0]])[0]
    drift_time = steps[None, :] - 1. + np.zeros((len(origins), 1))
    if alpha > 0:
        drift_time += ((1 - (1 - alpha) ** (origins + 1)) / alpha)[:, None]
    return (level[origins, None] + slope / 2 * drift_time
            + seasonal[(origins[:, None] + steps) % period])


def state_space_paths(fitted, offset, scale, values, origins, steps):
    from statsmodels.tsa.statespace import kalman_filter as kf

    # Keep predicted state means. The other per-row state arrays can be large for seasonal models.
    memory = (kf.MEMORY_NO_PREDICTED_COV | kf.MEMORY_NO_FILTERED | kf.MEMORY_NO_SMOOTHING
              | kf.MEMORY_NO_GAIN | kf.MEMORY_NO_FORECAST_COV)
    model = fitted.model.clone((values - offset) / scale)
    paths = np.empty((len(origins), len(steps)))
    with limit_sl_threads({"cpu_threads": 1}):
        result = model.filter(fitted.params, return_ssm=True, conserve_memory=memory)
        design = result.design[0, :, 0]
        transition = result.transition[:, :, 0]
        intercept = result.state_intercept[:, 0]
        observation_intercept = result.obs_intercept[0, 0]
        state = result.predicted_state[:, origins + 1]
        previous = 1
        for index, step in enumerate(steps):
            for _ in range(previous, step):
                state = transition @ state + intercept[:, None]
            paths[:, index] = design @ state + observation_intercept
            previous = step
    return paths * scale + offset


def fit_candidate(method, prefix, setting):
    if method == "moving_average":
        return partial(moving_average_paths, setting["window"]), setting["window"] - 1
    if method == "croston":
        return partial(croston_paths, setting["alpha"]), 0
    if method == "lag_gbr":
        from sklearn.ensemble import HistGradientBoostingRegressor

        lags = np.asarray(setting["lags"])
        warmup = int(lags[-1])
        design = sliding_window_view(prefix, warmup)[:-1, warmup - lags]
        estimator = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=5,
                                                  l2_regularization=1., early_stopping=False, random_state=42)
        with limit_sl_threads({"cpu_threads": 1}):
            estimator.fit(design, prefix[warmup:])
        return partial(lag_paths, estimator, lags), warmup - 1

    try:
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
    except ModuleNotFoundError as error:
        if error.name not in ("statsmodels", "statsmodels.tools", "statsmodels.tools.sm_exceptions"):
            raise
        raise MissingOptionalDependency(
            'Run python -m pip install "uc-automail[forecast]" to use MA, ARMA, ARIMA, SARIMA, ETS or Theta.'
        ) from error

    if method == "theta":
        from statsmodels.tsa.forecasting.theta import ThetaModel

        period = setting["season_length"]
        with limit_sl_threads({"cpu_threads": 1}), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            fitted = ThetaModel(prefix, period=period, deseasonalize=period is not None, method="add").fit()
        if any(issubclass(warning.category, ConvergenceWarning) for warning in caught):
            raise ValueError("Optimizer did not converge")
        seasonal = fitted.forecast_components(period or 1)["seasonal"].to_numpy()
        seasonal = np.roll(seasonal, len(prefix) % len(seasonal))
        return partial(theta_paths, fitted.params["alpha"], fitted.params["b0"], seasonal), 0

    offset, scale = float(prefix.mean()), float(prefix.std())
    if scale == 0:
        raise ValueError("The fitting series is constant")
    values = (prefix - offset) / scale
    if method == "ets":
        from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing

        season = setting["season_length"]
        model = ExponentialSmoothing(values, trend=True, damped_trend=setting["damped"], seasonal=season)
        warmup = season or 0
    else:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        seasonal_order = setting.get("seasonal_order", (0, 0, 0, 0))
        model = SARIMAX(values, order=setting["order"], seasonal_order=seasonal_order, trend="n")
        warmup = setting["order"][1] + seasonal_order[1] * seasonal_order[3]
    with limit_sl_threads({"cpu_threads": 1}), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.filterwarnings("ignore", message=r"Non-(stationary|invertible) starting .*Using zeros.*",
                                module=r"statsmodels\.tsa\.statespace\.sarimax")
        fitted = model.fit(disp=False, maxiter=80, low_memory=True, cov_type="none")
    if not fitted.mle_retvals["converged"] or not np.isfinite(fitted.params).all():
        raise ValueError("Optimizer did not converge")
    return partial(state_space_paths, fitted, offset, scale), max(0, warmup - 1)


def fit_additional(method, values, fit_end, select_end, season, observed, inverse, *, moving_average_window=None,
                   selection_targets=None):
    """Choose one configuration per family on one-step error in the selection period."""
    trials, successful = [], []
    targets = np.arange(fit_end, select_end) if selection_targets is None else selection_targets
    origins = targets - 1
    settings = configurations(method, fit_end, season)
    if method == "moving_average" and moving_average_window is not None:
        settings = [{"window": moving_average_window}] if moving_average_window <= fit_end else []
    for setting in settings:
        row = {"Model": method, "Settings": json.dumps(setting, sort_keys=True), "Status": "ok",
               "Selection RMSE": None, "Selected settings": False, "Reason": None}
        trials.append(row)
        try:
            predict, warmup = fit_candidate(method, values[:fit_end], setting)
            forecast = inverse(predict(values[:select_end], origins, np.array([1]))[:, 0])
            rmse = float(np.sqrt(np.mean((observed[targets] - forecast)**2)))
            if not np.isfinite(rmse):
                raise ValueError("Nonfinite selection forecast or RMSE")
        except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
            row.update(Status="failed", Reason=str(error))
        else:
            row["Selection RMSE"] = rmse
            successful.append((rmse, setting, predict, warmup, row))
    if not trials:
        reason = ("SARIMA requires a season_length and at least two cycles plus one fitting observation"
                  if method == "sarima" else "Too few fitting observations for this model")
        trials.append({"Model": method, "Settings": None, "Status": "unavailable", "Selection RMSE": None,
                       "Selected settings": False, "Reason": reason})
    if not successful:
        return None, None, None, trials

    _, setting, predict, warmup, row = min(successful, key=lambda item: item[0])
    row["Selected settings"] = True
    trace = np.full(len(values) + 1, np.nan)
    trace[warmup + 1:] = predict(values, np.arange(warmup, len(values)), np.array([1]))[:, 0]
    if not np.isfinite(trace[fit_end:]).all():
        raise ValueError(f"{method} returned nonfinite forecasts with its selected settings")
    return setting, predict, trace, trials
