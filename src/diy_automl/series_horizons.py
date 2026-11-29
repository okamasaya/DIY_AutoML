"""Compare several forecast steps, using the same forecast origins for each step."""

import numpy as np

from .dl_contract import integer
from .kalman import filter_series
from .series_forecast import SEASONAL, errors, interval_scores, prepare_forecasts, select_model
from .series_lags import fit_autoregression


def autoregressive_paths(values, fit_end, lags, warmup, origins, horizons):
    offset, coefficients = fit_autoregression(values, fit_end, lags, warmup)
    centered = values - offset
    path = np.empty((len(origins), int(horizons[-1])))
    design = np.ones((len(origins), len(lags) + 1))
    for step in range(1, path.shape[1] + 1):
        for column, lag in enumerate(lags, start=1):
            design[:, column] = (centered[origins + step - lag] if step <= lag
                                 else path[:, step - lag - 1])
        path[:, step - 1] = design @ coefficients
    return path[:, horizons - 1] + offset


def model_paths(prepared, method, origins, horizons):
    values = prepared["model_values"]
    first = prepared["traces"][method][origins + 1]
    if horizons[-1] == 1 or method in ("last", "ses", "kalman"):
        # These level forecasts hold the most recent estimated level at every step.
        return np.broadcast_to(first[:, None], (len(origins), len(horizons)))
    settings = prepared["settings"][method]
    if method in SEASONAL:
        season = settings["season_length"]
        lagged_indices = origins[:, None] + (horizons - 1) % season + 1 - season
        return values[lagged_indices] + settings.get("drift", 0.) * ((horizons - 1) // season + 1)
    if method == "trend":
        time = np.arange(len(values), dtype=float)
        state = filter_series(time, values, np.zeros_like(time), observation_sd=settings["observation_sd"],
                              process_noise=settings["process_noise"], initial_rate_sd=settings["observation_sd"])
        level, slope = state["filtered"][origins].T
        return level[:, None] + slope[:, None] * horizons
    if method == "ar":
        order = settings["order"]
        lags, warmup = range(order, 0, -1), order
    else:
        lags, warmup = settings["lags"], settings["max_lag"]
    return autoregressive_paths(values, prepared["fit_end"], lags, warmup, origins, horizons)


def section_origins(start, stop, longest, label, minimum):
    if stop - start < longest + minimum - 1:
        raise ValueError(f"The {label} section needs {longest + minimum - 1} rows for step {longest}")
    return np.arange(start - 1, stop - longest)


def forecast_horizons(values, *, horizons=(1, 3, 5), holdout_rows=None, models=None, season_length=None,
                      ar_order=None, transform="identity", min_rmse_gain=.05,
                      lag_max=None, lag_budget=16, lag_seed=42):
    """Select models per step before holdout and issue forecasts from the last origin."""
    steps = [integer(h, "horizon", minimum=1) for h in horizons]
    if not steps or len(set(steps)) != len(steps):
        raise ValueError("Provide one or more distinct forecast steps")
    prepared = prepare_forecasts(values, holdout_rows=holdout_rows, models=models, season_length=season_length,
                                 ar_order=ar_order, transform=transform, min_rmse_gain=min_rmse_gain,
                                 lag_max=lag_max, lag_budget=lag_budget, lag_seed=lag_seed)
    observed, transformed = prepared["observed"], prepared["model_values"]
    n = len(observed)
    fit_end, selection_end, test_start = (prepared[key] for key in ("fit_end", "selection_end", "test_start"))
    longest = max(steps)
    select = section_origins(fit_end, selection_end, longest, "selection", 2)
    calibrate = section_origins(selection_end, test_start, longest, "calibration", 2)
    test = section_origins(test_start, n, longest, "holdout", 1)
    steps = np.asarray(sorted(steps))
    origins = np.r_[select, calibrate, test, n-1]
    select_slice = slice(0, len(select))
    calibrate_slice = slice(len(select), len(select) + len(calibrate))
    saved_slice = slice(len(select) + len(calibrate), None)
    actual_selection, actual_test = observed[select[:, None] + steps], observed[test[:, None] + steps]
    inverse = np.exp if transform == "log" else np.asarray
    scores, forecasts = [], {}
    with np.errstate(over="raise", invalid="raise"):
        for method in prepared["models"]:
            path = model_paths(prepared, method, origins, steps)
            center = inverse(path)
            if method == "last":
                center = np.broadcast_to(observed[origins, None], path.shape)
            elif method == "seasonal":
                season = prepared["settings"][method]["season_length"]
                center = observed[origins[:, None] + (steps - 1) % season + 1 - season]
            residual = transformed[calibrate[:, None] + steps] - path[calibrate_slice]
            offsets = np.quantile(residual, [.025, .975], axis=0)
            lower = inverse(path[saved_slice] + offsets[0])
            upper = inverse(path[saved_slice] + offsets[1])
            saved_center = center[saved_slice].copy()
            forecasts[method] = {"forecast": saved_center, "lower": lower, "upper": upper}
            for j, horizon in enumerate(steps):
                scores.append({"Step": int(horizon), "Model": method,
                               "Selection RMSE": errors(actual_selection[:, j], center[select_slice, j])["RMSE"],
                               **interval_scores(actual_test[:, j], saved_center[:-1, j], lower[:-1, j], upper[:-1, j])})

    selected, gains = {}, {}
    for horizon in steps.tolist():
        candidates = [row for row in scores if row["Step"] == horizon]
        selected[horizon], gains[horizon] = select_model(candidates, prepared["min_rmse_gain"])
    return {"horizons": steps.tolist(), "models": prepared["models"], "selected": selected,
            "selection_gain": gains, "fit_end": fit_end, "selection_end": selection_end, "test_start": test_start,
            "selection_origins": select, "calibration_origins": calibrate, "test_origins": test,
            "settings": prepared["settings"], "forecasts": forecasts, "scores": scores,
            "tuning": prepared["tuning"], "search_trials": prepared["search_trials"]}
