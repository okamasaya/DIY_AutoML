"""Compare several forecast steps, using the same forecast origins for each step."""

import numpy as np

from .dl_contract import integer
from .kalman import filter_series
from .series_forecast import (FINITE_SAMPLE_INTERVAL, SEASONAL, errors, interval_scores, prepare_forecasts,
                              residual_interval, select_model)
from .series_horizon_policy import adaptive_offsets, asymmetric_offsets, selection_band, tail_counts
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
    if method in prepared["predictors"]:
        return prepared["predictors"][method](values, origins, horizons)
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
                      lag_max=None, lag_budget=16, lag_seed=42, interval_method="empirical",
                      selection_tolerance=None, moving_average_window=None, evaluation_stop=None, measured=None,
                      one_step_interval_method=FINITE_SAMPLE_INTERVAL):
    """Select before holdout. For time-causal repairs, measured identifies real observations."""
    steps = [integer(h, "horizon", minimum=1) for h in horizons]
    if not steps or len(set(steps)) != len(steps):
        raise ValueError("Provide one or more distinct forecast steps")
    if interval_method not in ("empirical", "adaptive", "asymmetric", "asymmetric_stress"):
        raise ValueError("Unknown prediction interval method")
    empirical_one_step = steps == [1] and interval_method == "empirical"
    asymmetric = interval_method in ("asymmetric", "asymmetric_stress")
    if selection_tolerance is not None:
        selection_tolerance = float(selection_tolerance)
        if not 0 <= selection_tolerance <= 1:
            raise ValueError("selection_tolerance must be between 0 and 1")
    prepared = prepare_forecasts(values, holdout_rows=holdout_rows, models=models, season_length=season_length,
                                 ar_order=ar_order, transform=transform, min_rmse_gain=min_rmse_gain,
                                 lag_max=lag_max, lag_budget=lag_budget, lag_seed=lag_seed,
                                 moving_average_window=moving_average_window, measured=measured,
                                 include_seasonal_drift=empirical_one_step and one_step_interval_method == FINITE_SAMPLE_INTERVAL)
    observed, transformed = prepared["observed"], prepared["model_values"]
    n = len(observed)
    fit_end, selection_end, test_start = (prepared[key] for key in ("fit_end", "selection_end", "test_start"))
    longest = max(steps)
    select = section_origins(fit_end, selection_end, longest, "selection", 2)
    calibrate = section_origins(selection_end, test_start, longest, "calibration", 2)
    test = section_origins(test_start, n, longest, "holdout", 1)
    steps = np.asarray(sorted(steps))
    if measured is not None:
        measured = np.asarray(measured, dtype=bool)
        filtered = []
        for section, origins, minimum in (("selection", select, 2), ("calibration", calibrate, 2), ("holdout", test, 1)):
            origins = origins[measured[origins] & measured[origins[:, None] + steps].all(axis=1)]
            if len(origins) < minimum:
                raise ValueError(f"Too few measured forecast paths in the {section} section")
            filtered.append(origins)
        select, calibrate, test = filtered
    if evaluation_stop is None:
        evaluated = test
    else:
        evaluation_stop = integer(evaluation_stop, "evaluation_stop", minimum=test_start + longest, maximum=n)
        evaluated = test[test + longest < evaluation_stop]
        if not len(evaluated):
            raise ValueError("Too few measured forecast paths in the chosen evaluation period")
    origins = np.r_[select, calibrate, test, n-1]
    select_slice = slice(0, len(select))
    calibrate_slice = slice(len(select), len(select) + len(calibrate))
    saved_slice = slice(len(select) + len(calibrate), None)
    actual_selection, actual_test = observed[select[:, None] + steps], observed[evaluated[:, None] + steps]
    score_slice = slice(0, len(evaluated))
    inverse = np.exp if transform == "log" else np.asarray
    scores, forecasts = [], {}
    selection_errors = []
    evidence = {}
    if interval_method == "adaptive" or asymmetric:
        # Anchor the historical paths at the latest eligible one. Following paths
        # are spaced by the longest step and only enter after their last target.
        historical = np.arange(len(calibrate) - 1, -1, -longest)[::-1]
        sampled_paths = np.r_[len(select) + historical, saved_slice.start + np.arange(0, len(test), longest)]
        completed = np.searchsorted(origins[sampled_paths] + longest, origins[saved_slice], side="right")
        sample_actual = transformed[origins[sampled_paths, None] + steps]
        evidence = {"completed_paths": completed, "recent_floor_used": {}}
    with np.errstate(over="raise", invalid="raise"):
        for method in prepared["models"]:
            path = model_paths(prepared, method, origins, steps)
            center = inverse(path)
            if method == "last":
                center = np.broadcast_to(observed[origins, None], path.shape)
            elif method == "seasonal":
                season = prepared["settings"][method]["season_length"]
                center = observed[origins[:, None] + (steps - 1) % season + 1 - season]
            if asymmetric:
                down, up = asymmetric_offsets(sample_actual - path[sampled_paths], completed,
                                              lower_stress=interval_method == "asymmetric_stress")
                lower, upper = inverse(path[saved_slice] - down), inverse(path[saved_slice] + up)
            elif evidence:
                radius, widened = adaptive_offsets(sample_actual - path[sampled_paths], completed)
                evidence["recent_floor_used"][method] = widened
                lower, upper = inverse(path[saved_slice] - radius), inverse(path[saved_slice] + radius)
            else:
                residual = transformed[calibrate[:, None] + steps] - path[calibrate_slice]
                offsets = (residual_interval(residual, one_step_interval_method) if empirical_one_step
                           else np.quantile(residual, [.025, .975], axis=0))
                lower = inverse(path[saved_slice] + offsets[0])
                upper = inverse(path[saved_slice] + offsets[1])
            saved_center = center[saved_slice].copy()
            forecasts[method] = {"forecast": saved_center, "lower": lower, "upper": upper}
            if selection_tolerance is not None:
                selection_errors.append(center[select_slice] - actual_selection)
            for j, horizon in enumerate(steps):
                actual = actual_test[:, j]
                low, high = lower[score_slice, j], upper[score_slice, j]
                scores.append({"Step": int(horizon), "Model": method,
                               "Selection RMSE": errors(actual_selection[:, j], center[select_slice, j])["RMSE"],
                               **interval_scores(actual, saved_center[score_slice, j], low, high)})
                if asymmetric:
                    scores[-1].update(tail_counts(actual, observed[evaluated], low, high))

    selected, gains = {}, {}
    band = []
    for j, horizon in enumerate(steps.tolist()):
        candidates = [row for row in scores if row["Step"] == horizon]
        selected[horizon], gains[horizon] = select_model(candidates, prepared["min_rmse_gain"])
        if selection_tolerance is not None:
            residuals = np.column_stack([error[:, j] for error in selection_errors])
            rows = selection_band(horizon, residuals, prepared["models"], selection_tolerance)
            if rows[0]["Status"] == "within_tolerance":
                selected[horizon] = "last"
            for row in rows:
                row["Selected"] = row["Model"] == selected[horizon]
                row["Retained"] = row["Selected"] or row["Status"] != "outside_tolerance"
            band.extend(rows)
    return {"horizons": steps.tolist(), "models": prepared["models"], "selected": selected,
            "selection_gain": gains, "fit_end": fit_end, "selection_end": selection_end, "test_start": test_start,
            "selection_origins": select, "calibration_origins": calibrate, "test_origins": test,
            **({"evaluation_origins": evaluated} if evaluation_stop is not None else {}),
            "settings": prepared["settings"], "forecasts": forecasts, "scores": scores,
            "tuning": prepared["tuning"], "search_trials": prepared["search_trials"],
            **({"one_step_interval_method": one_step_interval_method} if empirical_one_step else {}),
            **({"model_trials": prepared["model_trials"]} if prepared["model_trials"] else {}),
            **({"interval_evidence": evidence} if evidence else {}),
            **({"selection_band": band} if band else {})}
