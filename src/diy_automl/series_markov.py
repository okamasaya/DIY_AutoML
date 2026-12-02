"""First-order transitions between observed categorical states."""

from math import ceil

import numpy as np
import pandas as pd

from .dl_contract import integer


MAX_STATES = 100
DEFAULT_HORIZONS = (1, 3, 5)


def encode_states(states):
    values = np.asarray(states, dtype=object)
    if values.ndim != 1 or len(values) < 3:
        raise ValueError("Supply a one-dimensional series with at least three observation slots")
    labels = np.full(len(values), "", dtype=object)
    for slot in np.flatnonzero(~pd.isna(values)):
        value = values[slot]
        if not isinstance(value, str):
            raise ValueError("State labels must be strings; use None or a blank label for missing observations")
        labels[slot] = value.strip()
    observed = labels != ""
    names, indices = np.unique(labels[observed], return_inverse=True)
    if len(names) > MAX_STATES:
        raise ValueError(f"Use at most {MAX_STATES} distinct state labels")
    codes = np.full(len(values), -1, dtype=int)
    codes[observed] = indices
    return names.astype(str), codes


def fit_transitions(codes, n_states):
    present = codes >= 0
    adjacent = present[:-1] & present[1:]
    if not adjacent.any():
        raise ValueError("The training period needs at least one pair of consecutive observed states")
    known = np.unique(codes[present])
    # Map absent states and the missing code (-1) to -1 in the fitted model.
    indices = np.full(n_states + 1, -1, dtype=int)
    indices[known] = np.arange(len(known))
    counts = np.zeros((len(known), len(known)), dtype=int)
    np.add.at(counts, (indices[codes[:-1][adjacent]], indices[codes[1:][adjacent]]), 1)
    totals = counts.sum(axis=1, keepdims=True)
    probabilities = np.divide(counts, totals, out=np.eye(len(known)), where=totals > 0)
    return {"known": known, "indices": indices, "counts": counts, "probabilities": probabilities}


def transition_power(probabilities, horizon):
    matrix = np.linalg.matrix_power(probabilities, horizon)
    return matrix / matrix.sum(axis=1, keepdims=True)


def evaluate_horizon(codes, holdout_start, training, horizon):
    targets = np.arange(max(holdout_start, horizon), len(codes))
    origins = targets - horizon
    present = (codes[origins] >= 0) & (codes[targets] >= 0)
    known_origin = training["indices"][codes[origins]] >= 0
    comparable = present & known_origin
    from_state = training["indices"][codes[origins[comparable]]]
    to_state = training["indices"][codes[targets[comparable]]]
    seen_target = to_state >= 0

    matrix = transition_power(training["probabilities"], horizon)
    actual_probability = np.zeros(len(from_state))
    actual_probability[seen_target] = matrix[from_state[seen_target], to_state[seen_target]]
    squared_mass = np.square(matrix).sum(axis=1)
    markov_brier = np.maximum(0, squared_mass[from_state] + 1 - 2 * actual_probability)
    persistence_probability = from_state == to_state
    persistence_brier = 2.0 * (~persistence_probability)
    return {
        "candidates": len(targets), "missing_endpoints": int((~present).sum()),
        "unseen_origins": int((present & ~known_origin).sum()),
        "origins": origins[comparable], "targets": targets[comparable], "unseen_targets": ~seen_target,
        "markov_probability": actual_probability, "persistence_probability": persistence_probability.astype(float),
        "markov_brier": markov_brier, "persistence_brier": persistence_brier,
    }


def forecast_markov(states, *, horizons=DEFAULT_HORIZONS, holdout_rows=None):
    """Forecast one categorical series on an already aligned observation schedule.

    Each position is one scheduled slot. Leave gaps as missing values. The
    returned transition counts and probabilities use the order of ``states``
    labels in the result, indexed by each fit's ``known`` array.
    """
    labels, codes = encode_states(states)
    steps = tuple(integer(step, "horizon", minimum=1, maximum=1_000_000) for step in horizons)
    if not steps or len(set(steps)) != len(steps):
        raise ValueError("Supply at least one forecast horizon, without duplicates")
    if holdout_rows is None:
        holdout_rows = ceil(len(codes) / 5)
    holdout_rows = integer(holdout_rows, "holdout_rows", minimum=1, maximum=len(codes) - 2)
    holdout_start = len(codes) - holdout_rows

    training = fit_transitions(codes[:holdout_start], len(labels))
    fitted = fit_transitions(codes, len(labels))
    origin = int(np.flatnonzero(codes >= 0)[-1])
    origin_state = fitted["indices"][codes[origin]]
    return {
        "states": labels, "codes": codes, "horizons": steps, "holdout_start": holdout_start,
        "training": training, "fitted": fitted, "origin": origin,
        "forecast": np.stack([transition_power(fitted["probabilities"], step)[origin_state] for step in steps]),
        "backtests": [evaluate_horizon(codes, holdout_start, training, step) for step in steps],
    }
