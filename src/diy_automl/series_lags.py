"""Sparse autoregression and budget-matched search over lag subsets."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .annealing import ANNEALING, RANDOM, SubsetSpace, columns, search_subsets


def fit_autoregression(values, fit_end, lags, warmup):
    offset = values[:fit_end].mean()
    centered = values[:fit_end] - offset
    design = lagged_design(centered, lags, warmup)
    coefficients = np.linalg.lstsq(design[:-1], centered[warmup:], rcond=None)[0]
    return offset, coefficients


def lagged_design(centered, lags, warmup):
    windows = sliding_window_view(centered, warmup)
    return np.column_stack((np.ones(len(windows)), windows[:, warmup - np.asarray(lags)]))


def autoregression(values, fit_end, lags, warmup):
    offset, coefficients = fit_autoregression(values, fit_end, lags, warmup)
    design = lagged_design(values - offset, lags, warmup)
    return np.r_[np.full(warmup, np.nan), design @ coefficients + offset]


def search_lags(values, fit_end, lag_max, budget, seed, method, score, baseline_rmse):
    """Search using only the fitting and selection prefix supplied by the caller."""
    space = SubsetSpace(lag_max, min(lag_max, 4), budget)
    settings = {"search_seed": seed, "budget": budget, "initial_temperature": .25, "final_temperature": .01}
    scale = baseline_rmse if baseline_rmse > 0 else 1.
    rmse = {}

    def lags(mask):
        return [index + 1 for index in columns(mask, lag_max)]

    def evaluate(mask):
        rmse[mask] = score(autoregression(values, fit_end, lags(mask), lag_max))
        return -rmse[mask] / scale, 0.

    mode = ANNEALING if method == "ar_anneal" else RANDOM
    history = search_subsets(space, mode, settings, evaluate)
    best = history[-1].best
    rows = [{"Model": method, "Trial": index + 1, "Lags": ", ".join(map(str, lags(trial.mask))),
             "Selection RMSE": rmse[trial.mask], "Move": trial.move, "Temperature": trial.temperature,
             "Accepted": trial.accepted, "Best trial": index == best}
            for index, trial in enumerate(history)]
    return lags(history[best].mask), rows
