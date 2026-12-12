"""Compare the released Markov API with independent reference calculations."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pymc as pm
from quantecon.markov import estimate_mc
from scipy.stats import beta

from uc_automail import forecast_markov


SEED = 20261205
HORIZONS = (1, 2, 5)
TOLERANCE = 1e-12
DRAWS = 60_000


def reference_fit(slots):
    names = sorted({slot for slot in slots if slot})
    pairs = Counter(zip(slots, slots[1:]))
    counts = np.array([[pairs[source, target] for target in names] for source in names])
    probabilities = np.eye(len(names))
    for i, row in enumerate(counts):
        if row.sum():
            probabilities[i] = row / row.sum()
    return names, counts, probabilities


def distribution(probabilities, start, steps):
    row = np.eye(len(probabilities))[start]
    for _ in range(steps):
        row = row @ probabilities
    return row


def check_fit(result, key, slots, use_quantecon):
    names, counts, probabilities = reference_fit(slots)
    model = result[key]
    np.testing.assert_array_equal(result["states"][model["known"]], names)
    np.testing.assert_array_equal(model["counts"], counts)
    np.testing.assert_allclose(model["probabilities"], probabilities, rtol=0, atol=TOLERANCE)
    reference_difference = None
    if use_quantecon:
        assert (counts.sum(axis=1) > 0).all()
        independent = estimate_mc(np.asarray(slots))
        np.testing.assert_array_equal(independent.state_values, names)
        np.testing.assert_allclose(model["probabilities"], independent.P, rtol=0, atol=TOLERANCE)
        reference_difference = float(np.max(np.abs(model["probabilities"] - independent.P)))
    return names, probabilities, {
        "states": names,
        "adjacent_pairs": int(counts.sum()),
        "counts": counts.tolist(),
        "transition_probabilities": probabilities.tolist(),
        "zero_outgoing_states": [name for name, row in zip(names, counts, strict=True) if not row.sum()],
        "quantecon_max_absolute_difference": reference_difference,
    }


def check_holdout(slots, start, names, probabilities, step, observed):
    rows, missing, unseen_origins, crossing_gaps = [], 0, 0, 0
    all_names = sorted({slot for slot in slots if slot})
    for target in range(max(start, step), len(slots)):
        origin = target - step
        source, truth = slots[origin], slots[target]
        if not source or not truth:
            missing += 1
            continue
        if source not in names:
            unseen_origins += 1
            continue
        crossing_gaps += any(not slot for slot in slots[origin + 1:target])
        predict = dict(zip(names, distribution(probabilities, names.index(source), step), strict=True))
        brier = sum((predict.get(label, 0) - (label == truth)) ** 2 for label in all_names)
        baseline = sum(((label == source) - (label == truth)) ** 2 for label in all_names)
        rows.append((origin, target, truth not in names, predict.get(truth, 0), float(source == truth), brier, baseline))

    assert observed["candidates"] == max(0, len(slots) - max(start, step))
    assert observed["missing_endpoints"] == missing
    assert observed["unseen_origins"] == unseen_origins
    for i, field in enumerate(("origins", "targets", "unseen_targets", "markov_probability",
                               "persistence_probability", "markov_brier", "persistence_brier")):
        expected = [row[i] for row in rows]
        np.testing.assert_allclose(observed[field], expected, rtol=0, atol=TOLERANCE)
    return {
        "horizon": step,
        "scored": len(rows),
        "missing_endpoints": missing,
        "unseen_origins": unseen_origins,
        "unseen_targets": sum(row[2] for row in rows),
        "scored_across_interior_gaps": crossing_gaps,
    }


def check_case(label, slots, holdout, use_quantecon):
    normalized = [slot.strip() if slot is not None else "" for slot in slots]
    start = len(slots) - holdout
    result = forecast_markov(slots, horizons=HORIZONS, holdout_rows=holdout)
    assert result["holdout_start"] == start
    train_names, train_matrix, training = check_fit(result, "training", normalized[:start], use_quantecon)
    names, matrix, fitted = check_fit(result, "fitted", normalized, use_quantecon)
    origin = max(i for i, slot in enumerate(normalized) if slot)
    assert result["origin"] == origin
    expected = [distribution(matrix, names.index(normalized[origin]), step) for step in HORIZONS]
    np.testing.assert_allclose(result["forecast"], expected, rtol=0, atol=TOLERANCE)
    scored = [
        check_holdout(normalized, start, train_names, train_matrix, step, backtest)
        for step, backtest in zip(HORIZONS, result["backtests"], strict=True)
    ]
    return {"case": label, "slots": len(slots), "holdout_start": start,
            "training": training, "fitted": fitted, "holdout": scored}


def check_posterior(counts, prior, seed):
    concentration = np.asarray(counts) + prior
    total = concentration.sum()
    means = concentration / total
    lower, upper = beta.ppf(.025, concentration, total - concentration), beta.ppf(.975, concentration, total - concentration)
    samples = pm.draw(pm.Dirichlet.dist(a=concentration), draws=DRAWS, random_seed=seed)
    np.testing.assert_allclose(samples.sum(axis=1), 1, rtol=0, atol=TOLERANCE)
    draw_means = samples.mean(axis=0)
    draw_lower, draw_upper = np.quantile(samples, [.025, .975], axis=0)
    mean_difference = float(np.max(np.abs(means - draw_means)))
    interval_difference = float(np.max(np.abs(np.stack((lower, upper)) - np.stack((draw_lower, draw_upper)))))
    assert mean_difference <= .005 and interval_difference <= .012
    return {
        "counts": counts, "prior_per_category": prior, "seed": seed,
        "posterior_mean": means.tolist(),
        "central_95_percent_bounds": np.column_stack((lower, upper)).tolist(),
        "pymc_mean_max_absolute_difference": mean_difference,
        "pymc_interval_endpoint_max_absolute_difference": interval_difference,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new results JSON path.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new file")
    if version("uc-automail") != "0.4.1a3":
        parser.error("Install the published uc-automail 0.4.1a3 baseline")

    rng = np.random.default_rng(SEED)
    gaps = ["正常", " 注意 ", "正常", None, "正常", "注意", "要確認",
            "注意", "停止", None, "未登場", "正常", "", "注意"]
    cases = [
        check_case("three_states", list("ABACBCAACABCAB"), 4, True),
        check_case("one_state", ["待機"] * 12, 4, True),
        check_case("seeded_four_states", list("ABCDABCD") + rng.choice(list("ABCD"), 112).tolist(), 24, True),
        check_case("gaps_zero_count_and_unseen", gaps, 7, False),
    ]
    edge = cases[-1]
    assert edge["training"]["zero_outgoing_states"] == ["要確認"]
    assert all(sum(item[key] for item in edge["holdout"]) > 0 for key in
               ("missing_endpoints", "unseen_origins", "unseen_targets", "scored_across_interior_gaps"))

    scenarios = [([2 * factor, factor, 0], 1.0) for factor in (1, 10, 100)] + [([2, 1, 0], .5)]
    posterior = [check_posterior(counts, prior, SEED + index)
                 for index, (counts, prior) in enumerate(scenarios)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "environment": {"python": platform.python_version(), "platform": platform.system(),
                        **{name: version(name) for name in ("uc-automail", "quantecon", "pymc", "numpy", "scipy")}},
        "seed": SEED,
        "numerical_absolute_tolerance": TOLERANCE,
        "horizons": HORIZONS,
        "transition_checks": cases,
        "posterior_draws_per_case": DRAWS,
        "posterior_sensitivity": posterior,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
