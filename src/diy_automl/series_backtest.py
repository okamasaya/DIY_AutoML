"""Repeat model selection and evaluation over chronological, disjoint holdouts."""

import numpy as np

from .dl_contract import integer
from .series_forecast import FINITE_SAMPLE_INTERVAL, forecast_series, interval_scores


def backtest_windows(values, window_rows, windows):
    observed = np.asarray(values, dtype=float)
    if observed.ndim != 1 or not np.isfinite(observed).all():
        raise ValueError("Provide one ordered series of finite values")
    windows = integer(windows, "windows", minimum=2)
    window_rows = integer(window_rows, "window_rows", minimum=1)
    first = len(observed) - windows * window_rows
    if first < 8:
        raise ValueError("Leave at least eight observations before the first holdout")
    return observed, range(first, len(observed), window_rows)


def pool_window_forecasts(paths):
    """Keep available predictions even when a candidate is absent from another window."""
    models = dict.fromkeys(model for window in paths for model in window)
    pooled = {}
    for model in models:
        pooled[model] = {
            field: np.concatenate([window[model][field] if model in window else np.full_like(window["auto"][field], np.nan)
                                   for window in paths])
            for field in ("forecast", "lower", "upper")
        }
    return pooled


def backtest_series(values, *, window_rows, windows=3, models=None, season_length=None, ar_order=None,
                    transform="identity", min_rmse_gain=.05, lag_max=None, lag_budget=16, lag_seed=42,
                    interval_method=FINITE_SAMPLE_INTERVAL):
    """Evaluate expanding input prefixes with nonoverlapping held-out windows."""
    observed, starts = backtest_windows(values, window_rows, windows)
    first = starts.start
    # Materialize iterable model arguments once for all windows.
    if models is not None and not isinstance(models, str):
        models = tuple(models)
    folds = []
    paths = []
    for start in starts:
        stop = start + starts.step
        result = forecast_series(observed[:stop], holdout_rows=starts.step, models=models,
                                 season_length=season_length, ar_order=ar_order, transform=transform,
                                 min_rmse_gain=min_rmse_gain, lag_max=lag_max, lag_budget=lag_budget, lag_seed=lag_seed,
                                 interval_method=interval_method)
        folds.append({"start": start, "stop": stop, "selected": result["selected"],
                      "selection_gain": result["selection_gain"], "fit_end": result["fit_end"],
                      "selection_end": result["selection_end"], "model_settings": result["settings"],
                      "scores": result["scores"], "comparisons": result["comparisons"],
                      "fit_scores": result["fit_scores"], "search_trials": result["search_trials"],
                      **({"model_trials": result["model_trials"]} if "model_trials" in result else {})})
        paths.append({method: {field: column[start:stop] for field, column in trace.items()}
                      for method, trace in result["forecasts"].items()})
        paths[-1]["auto"] = paths[-1][result["selected"]]

    forecast = pool_window_forecasts(paths)
    final = observed[first:]
    aggregate = [{"Model": model, **interval_scores(final, **trace)} for model, trace in forecast.items()
                 if np.isfinite(trace["forecast"]).all()]
    return {"first_test": first, "folds": folds, "forecasts": forecast, "aggregate": aggregate,
            "interval_method": interval_method}


def horizon_diagnostics(result, observed, policy):
    steps = result["horizons"]
    actual = observed[result["test_origins"][:, None] + steps]
    forecast, lower, upper = (policy[field] for field in ("forecast", "lower", "upper"))
    signed_error = (actual - forecast).mean(axis=0)
    below = (actual < lower).sum(axis=0)
    above = (actual > upper).sum(axis=0)
    outside = ((forecast < lower) | (forecast > upper)).sum(axis=0)
    scores = {(row["Step"], row["Model"]): row for row in result["scores"]}
    rows = []
    for j, step in enumerate(steps):
        model = result["selected"][step]
        rows.append({"Step": step, "Selected model": model, "Test origins": len(actual),
                     "Calibration origins": len(result["calibration_origins"]),
                     "Mean signed error": float(signed_error[j]),
                     "Below lower": int(below[j]), "Above upper": int(above[j]),
                     "Forecast outside interval": int(outside[j]),
                     "RMSE minus last": scores[step, model]["RMSE"] - scores[step, "last"]["RMSE"]})
    return rows


def backtest_horizons(values, *, horizons=(1, 3, 5), window_rows, windows=3, models=None, season_length=None,
                      ar_order=None, transform="identity", min_rmse_gain=.05, lag_max=None, lag_budget=16, lag_seed=42,
                      interval_method="empirical", selection_tolerance=None, one_step_interval_method=FINITE_SAMPLE_INTERVAL):
    """Repeat model selection and interval calibration before each multistep holdout."""
    from .series_horizons import forecast_horizons

    observed, starts = backtest_windows(values, window_rows, windows)
    horizons = tuple(horizons)
    if models is not None and not isinstance(models, str):
        models = tuple(models)
    folds = []
    paths = []
    for number, start in enumerate(starts, start=1):
        stop = start + starts.step
        try:
            result = forecast_horizons(observed[:stop], horizons=horizons, holdout_rows=starts.step, models=models,
                                       season_length=season_length, ar_order=ar_order, transform=transform,
                                       min_rmse_gain=min_rmse_gain, lag_max=lag_max, lag_budget=lag_budget, lag_seed=lag_seed,
                                       interval_method=interval_method, selection_tolerance=selection_tolerance,
                                       one_step_interval_method=one_step_interval_method)
        except ValueError as error:
            raise ValueError(f"Window {number} (rows {start + 1}–{stop}): {error}") from error
        candidates = result["forecasts"]
        policy = {field: np.column_stack([candidates[method][field][:-1, j]
                                         for j, method in enumerate(result["selected"].values())])
                  for field in ("forecast", "lower", "upper")}
        folds.append({"start": start, "stop": stop, **{key: result[key] for key in (
            "fit_end", "selection_end", "selection_origins", "calibration_origins", "test_origins",
            "selected", "selection_gain", "settings", "scores", "tuning", "search_trials")},
                      **{key: result[key] for key in ("interval_evidence", "selection_band", "model_trials") if key in result},
                      "diagnostics": horizon_diagnostics(result, observed, policy)})
        paths.append({**{model: {field: column[:-1] for field, column in trace.items()}
                         for model, trace in candidates.items()}, "auto": policy})

    steps = result["horizons"]
    origins = np.concatenate([fold["test_origins"] for fold in folds])
    actual = observed[origins[:, None] + steps]
    forecasts = pool_window_forecasts(paths)
    aggregate = [
        {"Step": step, "Model": model, **interval_scores(actual[:, j], **{field: path[:, j] for field, path in trace.items()})}
        for j, step in enumerate(steps) for model, trace in forecasts.items() if np.isfinite(trace["forecast"]).all()
    ]
    return {"first_test": starts.start, "horizons": steps, "test_origins": origins,
            "folds": folds, "forecasts": forecasts, "aggregate": aggregate,
            **({"one_step_interval_method": result["one_step_interval_method"]} if "one_step_interval_method" in result else {})}
