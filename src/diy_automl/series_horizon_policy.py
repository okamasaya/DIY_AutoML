"""Optional empirical interval updates and paired model-selection evidence."""

from math import ceil

import numpy as np

from .series_forecast import CONFIDENCE


def adaptive_offsets(residuals, completed):
    """Use only fully observed, disjoint forecast paths at each origin."""
    scores = np.abs(residuals)
    radius = np.empty((len(completed), scores.shape[1]))
    widened = np.empty(radius.shape, dtype=bool)
    counts, starts = np.unique(completed, return_index=True)
    for count, start, stop in zip(counts, starts, np.r_[starts[1:], len(completed)], strict=True):
        available = scores[:count]
        level = CONFIDENCE + .04 / np.sqrt(count)
        historical = np.quantile(available, level, axis=0, method="higher")
        recent = np.quantile(available[-2:], CONFIDENCE, axis=0, method="higher")
        radius[start:stop] = np.maximum(historical, recent)
        widened[start:stop] = recent > historical
    return radius, widened


def paired_rmse_draws(residuals, block):
    """Resample the same contiguous blocks for all candidates."""
    size = len(residuals)
    count = ceil(size / block)
    tail = size - (count - 1) * block
    cumulative = np.vstack((np.zeros(residuals.shape[1]), np.cumsum(residuals**2, axis=0)))
    rng = np.random.default_rng(43)
    draws = np.empty((2000, residuals.shape[1]))
    for start in range(0, len(draws), 64):
        batch = draws[start:start + 64]
        origins = rng.integers(0, size - block + 1, size=(len(batch), count))
        full, last = origins[:, :-1], origins[:, -1]
        sums = (cumulative[full + block] - cumulative[full]).sum(axis=1)
        sums += cumulative[last + tail] - cumulative[last]
        batch[:] = np.sqrt(sums / size)
    return draws


def selection_band(step, residuals, methods, tolerance):
    """Assess a fixed validation leader using a pointwise bootstrap sensitivity band."""
    rmse = np.sqrt(np.mean(residuals**2, axis=0))
    leader = int(rmse.argmin())
    block = max(3, step)
    blocks = len(residuals) // block
    lower = upper = np.full(len(methods), np.nan)
    if blocks >= 4:
        draws = paired_rmse_draws(residuals, block)
        adjusted = draws - (1 + tolerance) * draws[:, [leader]]
        lower, upper = np.quantile(adjusted, [.025, .975], axis=0)

    rows = []
    for index, method in enumerate(methods):
        if index == leader:
            status = "reference"
        elif lower[index] > 0:
            status = "outside_tolerance"
        elif upper[index] <= 0:
            status = "within_tolerance"
        else:
            status = "undecided"
        rows.append({"Step": step, "Model": method, "Reference": methods[leader],
                     "Status": status, "Selection RMSE": float(rmse[index]),
                     "Tolerance": tolerance, "Block rows": block, "Complete blocks": blocks,
                     "Lower adjusted RMSE gap": float(lower[index]),
                     "Upper adjusted RMSE gap": float(upper[index])})
    return rows
