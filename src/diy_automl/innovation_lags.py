"""Pair-based serial diagnostics on the observed innovation schedule."""

import numpy as np


def observation_clock(times, rows, lag_width):
    """Return elapsed times and a bin width in the same units."""
    if times is None:
        if lag_width is not None:
            raise ValueError("lag_width requires times")
        return None, None
    elapsed = np.asarray(times, dtype=float)
    if elapsed.shape != (rows,) or not np.isfinite(elapsed).all():
        raise ValueError("times must contain one finite time per observation row")
    with np.errstate(over="ignore", invalid="ignore"):
        elapsed = elapsed - elapsed[0]
        gaps = np.diff(elapsed)
    if not np.isfinite(elapsed).all() or (gaps <= 0).any():
        raise ValueError("times must be strictly increasing within a finite time span")
    if lag_width is None and rows == 1:
        return elapsed, None
    width = float(np.median(gaps) if lag_width is None else lag_width)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("lag_width must be finite and positive")
    return elapsed, width


def lag_pairs(rows, lags, elapsed, width):
    """Return origin and target indices for each lag, plus physical bin edges."""
    if elapsed is None:
        return [(np.arange(rows - lag), np.arange(lag, rows)) for lag in lags], None
    if not len(lags):
        return [], np.empty((0, 2))
    with np.errstate(over="ignore"):
        edges = (np.arange(len(lags) + 1, dtype=float) + 0.5) * width
    if not np.isfinite(edges).all() or (np.diff(edges) <= 0).any():
        raise ValueError("max_lag and lag_width must give distinct finite bin edges")
    indices = np.arange(rows)
    groups = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        with np.errstate(over="ignore"):
            lower_times = np.nextafter(elapsed + lower, -np.inf)
            upper_times = np.nextafter(elapsed + upper, np.inf)
            first = np.maximum(indices + 1, np.searchsorted(elapsed, lower_times))
            stop = np.searchsorted(elapsed, upper_times)
        sizes = np.maximum(stop - first, 0)
        origins = np.repeat(indices, sizes)
        offsets = np.cumsum(sizes) - sizes
        targets = np.repeat(first - offsets, sizes) + np.arange(sizes.sum())
        # The addition used for the search rounds independently of the actual gap.
        gaps = elapsed[targets] - elapsed[origins]
        inside = (lower <= gaps) & (gaps < upper)
        groups.append((origins[inside], targets[inside]))
    return groups, np.column_stack((edges[:-1], edges[1:]))


def _correlations(centered, groups, by_time):
    values = np.full(len(groups), np.nan)
    for k, (left, right) in enumerate(groups):
        if not len(left) or (by_time and len(left) < 2):
            continue
        a, b = centered[left], centered[right]
        denominator = np.linalg.norm(a) * np.linalg.norm(b) if by_time else 1.0
        if denominator > 0:
            correlation = (a @ b) / denominator
            values[k] = min(1.0, max(-1.0, correlation)) if by_time else correlation
    return values


def _permutation_score(centered, groups, counts, by_time):
    values = _correlations(centered, groups, by_time)
    # A recomputed correlation with zero endpoint variance contributes zero.
    return float(np.nansum(counts * values**2))


def pair_diagnostics(normalized, groups, elapsed, permutations, random_seed):
    """Summarize usable pairs and test their correlations on a fixed schedule."""
    channels = normalized.shape[1]
    correlations = np.full((len(groups), channels), np.nan)
    counts = np.zeros(correlations.shape, dtype=int)
    bounds = np.full((*correlations.shape, 2), np.nan)
    statistic = np.full(channels, np.nan)
    pvalue = np.full(channels, np.nan)
    status = ["no_lags"] * channels
    by_time = elapsed is not None
    rng = np.random.default_rng(random_seed) if permutations else None

    for channel, series in enumerate(normalized.T):
        if not groups:
            continue
        observed = ~np.isnan(series)
        values = series[observed]
        pairs = []
        for k, (left, right) in enumerate(groups):
            keep = observed[left] & observed[right]
            a, b = left[keep], right[keep]
            counts[k, channel] = len(a)
            pairs.append((a, b))
            if by_time and len(a):
                gaps = elapsed[b] - elapsed[a]
                bounds[k, channel] = gaps.min(), gaps.max()
        if not len(values):
            status[channel] = "missing_observations"
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            shifted = values - values[0]
            shifted -= shifted.mean()
            variation = float(shifted @ shifted)
        if not np.isfinite(variation):
            status[channel] = "nonfinite_variation"
            continue
        if variation == 0:
            status[channel] = "constant_series"
            continue

        centered = np.zeros(len(series))
        unit_values = shifted / np.sqrt(variation)
        centered[observed] = unit_values
        correlations[:, channel] = _correlations(centered, pairs, by_time)
        usable = counts[:, channel] >= 2
        if not usable.any():
            status[channel] = "insufficient_pairs"
            continue
        status[channel] = "ok"
        if permutations:
            tested_pairs = [pair for pair, use in zip(pairs, usable, strict=True) if use]
            tested_counts = counts[usable, channel]
            observed_score = _permutation_score(centered, tested_pairs, tested_counts, by_time)
            threshold = observed_score * (1 - 100 * np.finfo(float).eps)
            shuffled = centered.copy()
            exceedances = 0
            for _ in range(permutations):
                shuffled[observed] = rng.permutation(unit_values)
                exceedances += _permutation_score(shuffled, tested_pairs, tested_counts, by_time) >= threshold
            statistic[channel] = observed_score
            pvalue[channel] = (exceedances + 1) / (permutations + 1)

    return correlations, counts, bounds, statistic, pvalue, tuple(status)
