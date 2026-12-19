"""Causal next-observation model selection, calibration, and evaluation."""

from math import ceil, floor

import numpy as np

from .dl_contract import integer
from .kalman import filter_series
from .local_level import local_level_filter
from .series_candidates import ADDITIONAL_METHODS, fit_additional
from .series_lags import autoregression, search_lags


METHODS = ("last", "kalman", "trend", "ar", "seasonal", "ses", "seasonal_drift", "ar_anneal", "ar_random",
           *ADDITIONAL_METHODS)
SPARSE_AR = ("ar_anneal", "ar_random")
SEASONAL = ("seasonal", "seasonal_drift")
NOISE_RATIOS = (0., .001, .01, .1, 1., 10.)
SMOOTHING_ALPHAS = (.05, .15, .3, .5, .7, .9, 1.)
CONFIDENCE = .95
FINITE_SAMPLE_INTERVAL = "finite_sample_order_statistics"
LEGACY_INTERVAL = "linear_quantiles"


def residual_interval(residual, method):
    """Use equal-tailed order statistics with a finite calibration sample."""
    if method == LEGACY_INTERVAL:
        return np.quantile(residual, [.025, .975], axis=0)
    if method != FINITE_SAMPLE_INTERVAL:
        raise ValueError("Unknown one-step prediction interval method")
    # Under exchangeability, ranks in the n+1 pooled observations are uniform.
    # For fewer than 39 calibration rows no finite equal-tailed 95% bound is
    # available distribution-free. Use the widest finite observed bounds.
    ordered = np.sort(residual, axis=0)
    rank = max(1, floor((len(ordered) + 1) * (1 - CONFIDENCE) / 2))
    return ordered[rank - 1], ordered[-rank]


def paired_mae_intervals(actual, baseline, candidate):
    """Moving-block sensitivity of the paired MAE difference, in input units."""
    differences = np.abs(candidate - actual) - np.abs(baseline - actual)
    n = len(differences)
    cumulative = np.r_[0., np.cumsum(differences)]
    rows = []
    for block in (3, 5):
        if block >= n:
            continue
        count = ceil(n / block)
        tail = n - (count - 1) * block
        rng = np.random.default_rng(43)
        draws = np.empty(4000)
        # Limit memory use when evaluating long held-out intervals.
        for start in range(0, len(draws), 64):
            batch = draws[start:start+64]
            origins = rng.integers(0, n-block+1, size=(len(batch), count))
            full, last = origins[:, :-1], origins[:, -1]
            batch[:] = ((cumulative[full+block] - cumulative[full]).sum(axis=1)
                        + cumulative[last+tail] - cumulative[last]) / n
        lower, upper = np.quantile(draws, [.025, .975])
        rows.append({"Block sessions": block, "MAE difference": differences.mean(),
                     "Lower 95%": lower, "Upper 95%": upper})
    return rows


def errors(actual, forecast):
    residual = forecast - actual
    return {"MAE": float(np.mean(np.abs(residual))), "RMSE": float(np.sqrt(np.mean(residual**2)))}


def interval_scores(actual, forecast, lower, upper):
    covered = int(np.count_nonzero((lower <= actual) & (actual <= upper)))
    return {**errors(actual, forecast), "Rows": len(actual), "Covered": covered,
            "Coverage": covered / len(actual), "Mean interval width": float(np.mean(upper - lower))}


def select_model(scores, minimum_gain):
    baseline = scores[0]["Selection RMSE"]
    winner = min(scores, key=lambda row: row["Selection RMSE"])
    gain = (baseline - winner["Selection RMSE"]) / baseline if baseline else 0.
    model = winner["Model"] if gain > 0 and gain >= minimum_gain else "last"
    return model, gain


def exponential_smoothing(values, alpha):
    forecasts = np.empty(len(values) + 1)
    forecasts[:2] = (np.nan, values[0])
    for i, value in enumerate(values[1:], start=1):
        forecasts[i + 1] = forecasts[i] + alpha * (value - forecasts[i])
    return forecasts


def kalman_forecasts(values, scale, ratio, method):
    observations = np.r_[values, np.nan]
    time = np.arange(len(observations), dtype=float)
    noise = scale**2 * ratio
    if method == "kalman":
        return local_level_filter(time, observations, observation_sd=scale, process_noise=noise)["forecast"]
    return filter_series(time, observations, np.zeros_like(time), observation_sd=scale,
                         process_noise=noise, initial_rate_sd=scale)["forecast"][:, 0]


def fitting_boundary(test_start, measured=None):
    fit_end = test_start // 2
    if measured is None:
        return fit_end
    candidates = np.flatnonzero(measured[:fit_end])
    if not len(candidates) or candidates[-1] < 3:
        raise ValueError("Too few measured time slots for model fitting")
    return int(candidates[-1]) + 1


def prepare_forecasts(values, *, holdout_rows, models, season_length, ar_order, transform, min_rmse_gain,
                      lag_max, lag_budget, lag_seed, moving_average_window=None, measured=None,
                      include_seasonal_drift=False):
    """Fit and tune the shared candidates using the ordered pre-holdout sections."""
    observed = np.asarray(values, dtype=float)
    if observed.ndim != 1 or not np.isfinite(observed).all():
        raise ValueError("Provide one ordered series of finite values")
    n = len(observed)
    holdout = integer(ceil(.2*n) if holdout_rows is None else holdout_rows, "holdout_rows", minimum=1)
    test_start = n - holdout
    if test_start < 8:
        raise ValueError("Leave at least eight observations before the holdout for fitting, selection and calibration")
    if transform not in ("identity", "log") or (transform == "log" and not (observed > 0).all()):
        raise ValueError("Use identity, or log with strictly positive observations")
    threshold = float(min_rmse_gain)
    if not 0 <= threshold <= 1:
        raise ValueError("min_rmse_gain must be between 0 and 1")
    if measured is not None:
        measured = np.asarray(measured, dtype=bool)
        if measured.shape != observed.shape or not measured[-1]:
            raise ValueError("Provide measured slots for the prepared series, including its last value")
    fit_end, select_end = fitting_boundary(test_start, measured), 3 * test_start // 4
    selection = np.arange(fit_end, select_end)
    if measured is not None:
        selection = selection[measured[selection] & measured[selection - 1]]
        if len(selection) < 2:
            raise ValueError("Too few measured time slots for model selection")
    if season_length is not None:
        season_length = integer(season_length, "season_length", minimum=2)
    default_models = ("kalman", "ar") if season_length is None else ("kalman", "ar", "seasonal")
    if models is None and include_seasonal_drift and season_length is not None and season_length < fit_end:
        default_models = (*default_models, "seasonal_drift")
    models = default_models if models is None else (models,) if isinstance(models, str) else tuple(models)
    if models == ("expanded",):
        models = (*default_models, "trend", "ses",
                  *(method for method in ADDITIONAL_METHODS if method != "croston"
                    and (method != "sarima" or season_length is not None)))
    if any(method not in METHODS for method in models) or len(set(models)) != len(models):
        raise ValueError(f"Choose distinct models from {', '.join(METHODS)}, or use expanded alone")
    methods = ("last", *(method for method in models if method != "last"))
    if "croston" in methods and (transform != "identity" or np.any(observed < 0)):
        raise ValueError("Croston requires nonnegative observations with the identity transform")
    if moving_average_window is not None:
        moving_average_window = integer(moving_average_window, "moving_average_window", minimum=2)
    if set(SEASONAL).intersection(methods) and (season_length is None or season_length > fit_end):
        raise ValueError("The seasonal model needs a season_length within the fitting prefix")
    if "seasonal_drift" in methods and season_length == fit_end:
        raise ValueError("Seasonal drift needs more fitting observations than season_length")
    maximum_order = (fit_end - 1) // 2
    if "ar" in methods:
        ar_order = min(3, maximum_order) if ar_order is None else integer(
            ar_order, "ar_order", minimum=1, maximum=maximum_order)
    if set(SPARSE_AR).intersection(methods):
        lag_max = min(8, maximum_order) if lag_max is None else integer(
            lag_max, "lag_max", minimum=1, maximum=maximum_order)
        lag_budget = integer(lag_budget, "lag_budget", minimum=1)
        lag_seed = integer(lag_seed, "lag_seed")

    model_values = np.log(observed) if transform == "log" else observed
    inverse = np.exp if transform == "log" else np.asarray
    prefix = model_values[:fit_end]
    scale = max(float(np.std(np.diff(prefix), ddof=1)), np.sqrt(np.finfo(float).tiny),
                np.finfo(float).eps * float(np.max(np.abs(prefix))))
    traces = {}
    tuning = []
    search_trials = []
    model_trials = []
    predictors = {}
    settings = {}

    def selection_rmse(trace):
        return errors(observed[selection], inverse(trace[selection]))["RMSE"]

    with np.errstate(over="raise", invalid="raise"):
        baseline_rmse = errors(observed[selection], observed[selection - 1])["RMSE"]
        for method in methods:
            if method == "last":
                traces[method] = np.r_[np.nan, model_values]
            elif method in SEASONAL:
                previous_season = model_values[:n+1-season_length]
                settings[method] = {"season_length": season_length}
                if method == "seasonal_drift":
                    drift = float(np.mean(prefix[season_length:] - prefix[:-season_length]))
                    previous_season = previous_season + drift
                    settings[method]["drift"] = drift
                traces[method] = np.r_[np.full(season_length, np.nan), previous_season]
            elif method == "ses":
                _, alpha = min((selection_rmse(exponential_smoothing(model_values[:select_end], candidate)), candidate)
                               for candidate in SMOOTHING_ALPHAS)
                traces[method] = exponential_smoothing(model_values, alpha)
                settings[method] = {"alpha": alpha}
            elif method == "ar":
                traces[method] = autoregression(model_values, fit_end, range(ar_order, 0, -1), ar_order)
                settings[method] = {"order": ar_order}
            elif method in SPARSE_AR:
                lags, trials = search_lags(model_values[:select_end], fit_end, lag_max, lag_budget, lag_seed,
                                           method, selection_rmse, baseline_rmse)
                traces[method] = autoregression(model_values, fit_end, lags, lag_max)
                settings[method] = {"lags": lags, "max_lag": lag_max, "evaluations": len(trials)}
                search_trials.extend(trials)
            elif method in ADDITIONAL_METHODS:
                setting, predictor, trace, trials = fit_additional(
                    method, model_values, fit_end, select_end, season_length, observed, inverse,
                    moving_average_window=moving_average_window, selection_targets=selection)
                model_trials.extend(trials)
                if predictor is not None:
                    settings[method], predictors[method], traces[method] = setting, predictor, trace
            else:
                candidates = []
                for ratio in NOISE_RATIOS:
                    trace = kalman_forecasts(model_values[:select_end], scale, ratio, method)
                    rmse = selection_rmse(trace)
                    candidates.append((rmse, ratio))
                    tuning.append({"Model": method, "Process ratio": ratio, "Selection RMSE": rmse})
                _, best_ratio = min(candidates)
                traces[method] = kalman_forecasts(model_values, scale, best_ratio, method)
                settings[method] = {"observation_sd": scale, "process_ratio": best_ratio,
                                    "process_noise": scale**2 * best_ratio}

    return {"observed": observed, "model_values": model_values, "fit_end": fit_end,
            "selection_end": select_end, "test_start": test_start, "models": tuple(traces),
            "min_rmse_gain": threshold, "traces": traces, "settings": settings,
            "tuning": tuning, "search_trials": search_trials, "predictors": predictors,
            "requested_models": methods, "model_trials": model_trials}


def forecast_series(values, *, holdout_rows=None, models=None, season_length=None, ar_order=None,
                    transform="identity", min_rmse_gain=.05, lag_max=None, lag_budget=16, lag_seed=42,
                    interval_method=FINITE_SAMPLE_INTERVAL):
    """Select a model before the test and forecast one observation beyond the input."""
    prepared = prepare_forecasts(values, holdout_rows=holdout_rows, models=models, season_length=season_length,
                                 ar_order=ar_order, transform=transform, min_rmse_gain=min_rmse_gain,
                                 lag_max=lag_max, lag_budget=lag_budget, lag_seed=lag_seed,
                                 include_seasonal_drift=True)
    observed, model_values = prepared["observed"], prepared["model_values"]
    n, test_start = len(observed), prepared["test_start"]
    fit_end, select_end = prepared["fit_end"], prepared["selection_end"]
    holdout = n - test_start
    selection, calibration = slice(fit_end, select_end), slice(select_end, test_start)
    inverse = np.exp if transform == "log" else np.asarray
    traces, settings, methods = prepared["traces"], prepared["settings"], prepared["models"]
    with np.errstate(over="raise", invalid="raise"):
        forecasts = {}
        scores = []
        fit_scores = []
        fit_mask = np.logical_and.reduce([np.isfinite(trace[:fit_end]) for trace in traces.values()])
        fit_observed = observed[:fit_end][fit_mask]
        for method, prediction in traces.items():
            center = inverse(prediction)
            if method == "last":
                center = np.r_[np.nan, observed]
            elif method == "seasonal":
                season_length = settings[method]["season_length"]
                center = np.r_[np.full(season_length, np.nan), observed[:n+1-season_length]]
            fit_forecast = center[:fit_end][fit_mask]
            fit_scores.append({"Model": method, "Rows": len(fit_observed),
                               **(errors(fit_observed, fit_forecast) if len(fit_observed) else {"MAE": None, "RMSE": None})})
            low, high = residual_interval(model_values[calibration] - prediction[calibration], interval_method)
            lower, upper = inverse(prediction + low), inverse(prediction + high)
            holdout_values = observed[test_start:]
            holdout_forecast, band = center[test_start:n], slice(test_start, n)
            covered = ((lower[band] <= holdout_values) & (holdout_values <= upper[band])).sum()
            scores.append({"Model": method, "Selection RMSE": errors(observed[selection], center[selection])["RMSE"],
                           **errors(holdout_values, holdout_forecast), "Rows": holdout,
                           "Covered": int(covered), "Coverage": float(covered / holdout),
                           "Mean interval width": float(np.mean(upper[band] - lower[band]))})
            for values in (center, lower, upper):
                values[:test_start] = np.nan
            forecasts[method] = {"forecast": center, "lower": lower, "upper": upper}

    selected, gain = select_model(scores, prepared["min_rmse_gain"])
    comparisons = [
        {"Model": method, **row} for method in methods if method != "last"
        for row in paired_mae_intervals(observed[test_start:], forecasts["last"]["forecast"][test_start:n],
                                        forecasts[method]["forecast"][test_start:n])
    ]
    return {"selected": selected, "selection_gain": gain, "fit_end": fit_end,
            "selection_end": select_end, "test_start": test_start, "models": methods,
            "interval_method": interval_method,
            "settings": settings, "forecasts": forecasts, "scores": scores,
            "fit_scores": fit_scores, "tuning": prepared["tuning"], "comparisons": comparisons,
            "search_trials": prepared["search_trials"],
            **({key: prepared[key] for key in ("requested_models", "model_trials")} if prepared["model_trials"] else {})}
