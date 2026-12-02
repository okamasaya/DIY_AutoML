"""Fill bounded interior gaps and compare imputation at historical forecast origins."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .dl_contract import integer
from .local_level import local_level_filter
from .series_forecast import errors


IMPUTATION_METHODS = ("linear", "pchip", "regression")


def observations(values):
    series = np.asarray(values, dtype=float)
    if series.ndim != 1 or not len(series) or np.isinf(series).any():
        raise ValueError("Provide one nonempty series with finite numbers and NaN for missing observations")
    return series


def missing_runs(missing):
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def bounded_gaps(missing, max_gap):
    fill = np.zeros(len(missing), dtype=bool)
    for start, stop in missing_runs(missing):
        if start > 0 and stop < len(missing) and stop - start <= max_gap:
            fill[start:stop] = True
    return fill


def regression_fill(series, positions, known, fill, season_length):
    columns = [np.ones(len(series)), positions / max(1, len(series) - 1)]
    if season_length == 2:
        columns += [(-1.) ** positions]
    elif season_length is not None:
        phase = 2 * np.pi * (positions % season_length) / season_length
        columns += [np.cos(phase), np.sin(phase)]
    design = np.column_stack(columns)
    if len(known) < design.shape[1]:
        return
    weights, _, rank, _ = np.linalg.lstsq(design[known], series[known], rcond=None)
    if rank == design.shape[1]:
        series[fill] = design[fill] @ weights


def imputation_settings(method, max_gap, season_length):
    if method not in IMPUTATION_METHODS:
        raise ValueError(f"Choose an imputation method from {', '.join(IMPUTATION_METHODS)}")
    max_gap = integer(max_gap, "max_gap", minimum=1)
    if season_length is not None:
        season_length = integer(season_length, "season_length", minimum=2)
    return max_gap, season_length


def impute_series(values, *, method="linear", max_gap=2, season_length=None):
    """Return a copy, filling only bounded gaps of at most max_gap scheduled steps."""
    max_gap, season_length = imputation_settings(method, max_gap, season_length)
    series = observations(values).copy()
    missing = np.isnan(series)
    fill = bounded_gaps(missing, max_gap)
    if not fill.any():
        return series
    positions = np.arange(len(series))
    known = positions[~missing]
    if method == "linear":
        series[fill] = np.interp(positions[fill], known, series[known])
    elif method == "pchip":
        series[fill] = PchipInterpolator(known, series[known], extrapolate=False)(positions[fill])
    else:
        regression_fill(series, positions, known, fill, season_length)
    if np.isinf(series).any():
        raise ValueError("Imputation produced a value outside the finite numeric range")
    return series


def impute_as_available(values, *, method, max_gap, season_length=None):
    """Freeze each repair when the first real observation after its gap arrives."""
    if method == "linear":
        return impute_series(values, method=method, max_gap=max_gap, season_length=season_length)
    max_gap, season_length = imputation_settings(method, max_gap, season_length)
    series = observations(values)
    prepared = series.copy()
    for start, stop in missing_runs(np.isnan(series)):
        if 0 < start and stop < len(series) and stop - start <= max_gap:
            filled = impute_series(series[:stop + 1], method=method, max_gap=max_gap, season_length=season_length)
            prepared[start:stop] = filled[start:stop]
    return prepared


def compare_series_imputation(values, *, evaluation_rows=20, gap_length=1, max_gap=2, season_length=None, horizon=1,
                              as_available=False):
    """Compare local-level forecasts for a common horizon and simulated gap."""
    series = observations(values)
    evaluation_rows = integer(evaluation_rows, "evaluation_rows", minimum=1)
    max_gap = integer(max_gap, "max_gap", minimum=1)
    gap_length = integer(gap_length, "gap_length", minimum=1, maximum=max_gap)
    horizon = integer(horizon, "horizon", minimum=1)
    first_target = max(gap_length + horizon + 1, len(series) - evaluation_rows)
    positions = np.arange(len(series))
    completed = {method: impute_as_available(series, method=method, max_gap=max_gap, season_length=season_length)
                 for method in IMPUTATION_METHODS} if as_available else {}
    traces = []
    for target in range(first_target, len(series)):
        origin = target - horizon
        start = origin - gap_length
        if np.isnan(series[start - 1:origin + 1]).any() or np.isnan(series[target]):
            continue
        history = series[:origin + 1].copy()
        history[start:origin] = np.nan
        candidates = {"none": history}
        for method in IMPUTATION_METHODS:
            masked_fill = impute_series(history, method=method, max_gap=max_gap, season_length=season_length)
            if as_available:
                repaired = completed[method][:origin + 1].copy()
                repaired[start:origin] = masked_fill[start:origin]
                masked_fill = repaired
            candidates[method] = masked_fill
        for method, candidate in candidates.items():
            estimate = candidate[start:origin]
            realized = np.isfinite(estimate)
            reconstruction = np.abs(estimate[realized] - series[start:origin][realized])
            trace = local_level_filter(positions[:origin + 1], candidate, observation_sd=1., process_noise=1.)
            traces.append({"method": method, "origin": origin, "target": target, "gap_start": start,
                           "actual": float(series[target]), "forecast": float(trace["filtered"][-1]),
                           "reconstructed": int(realized.sum()), "reconstruction_abs_error": float(reconstruction.sum())})

    scores = []
    for method in ("none", *IMPUTATION_METHODS):
        rows = [row for row in traces if row["method"] == method]
        reconstructed = sum(row["reconstructed"] for row in rows)
        reconstruction_mae = sum(row["reconstruction_abs_error"] for row in rows) / reconstructed if reconstructed else None
        forecast_scores = errors(np.array([row["actual"] for row in rows]),
                                 np.array([row["forecast"] for row in rows])) if rows else {"MAE": None, "RMSE": None}
        scores.append({"method": method, "origins": len(rows), "reconstructed": reconstructed,
                       "reconstruction_mae": reconstruction_mae,
                       "forecast_mae": forecast_scores["MAE"], "forecast_rmse": forecast_scores["RMSE"]})
    return {"scores": scores, "traces": traces}
