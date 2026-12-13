"""Produce predictions for a displacement study using only its registered observations."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

import uc_automail as uc_al

from . import score


METHODS = ("unconstrained", "exact", "soft")
MEASUREMENT_FIELDS = ("x0_m", "x1_m", "v_m_per_s", "dt_s")
OBSERVATION_FIELDS = (*score.INDEX_FIELDS, *MEASUREMENT_FIELDS)
DISPLACEMENT = np.array([[-1.0, 1.0, 0.0]])


def models_for(protocol, targets):
    if protocol.get("uc_automail_version") != uc_al.__version__:
        raise ValueError(f"protocol must register the installed UC_AutoMaiL version {uc_al.__version__}")
    if any((quantity, unit) != ("displacement", "m") for _, quantity, unit in targets):
        raise ValueError("the displacement predictor requires quantity=displacement and unit=m")
    models = protocol.get("displacement_models")
    if not isinstance(models, dict) or set(models) != {condition for condition, _, _ in targets}:
        raise ValueError("register one displacement model for each condition")
    result = {}
    for condition, model in models.items():
        if not isinstance(model, dict) or set(model) != {"observation_covariance", "constraint_sd_m"}:
            raise ValueError(f"register observation_covariance and constraint_sd_m for {condition}")
        deviation = model["constraint_sd_m"]
        if type(deviation) not in (int, float) or not math.isfinite(deviation) or deviation <= 0:
            raise ValueError(f"constraint_sd_m must be positive and finite for {condition}")
        covariance = np.asarray(model["observation_covariance"], dtype=float)
        baseline_variance = uc_al.propagate_covariance(DISPLACEMENT, covariance)[0, 0]
        constraint_variance = deviation**2
        if not math.isfinite(constraint_variance) or constraint_variance == 0:
            raise ValueError(f"constraint variance is outside the representable range for {condition}")
        result[condition] = (covariance, baseline_variance, constraint_variance)
    return result


def measurements(row, key):
    values = []
    for name in MEASUREMENT_FIELDS:
        text = row[name].strip()
        try:
            number = float(text) if text else None
        except ValueError as error:
            raise ValueError(f"invalid measurement {name} for {key}") from error
        if number is not None and (not math.isfinite(number) or (name == "dt_s" and number <= 0)):
            raise ValueError(f"invalid measurement {name} for {key}")
        values.append(number)
    return values


def estimate_rows(values, model, quantile):
    x0, x1, velocity, seconds = values
    if x0 is None or x1 is None:
        for method in METHODS:
            yield method, "", "", "", "missing position"
        return
    covariance, baseline_variance, constraint_variance = model
    displacement = x1 - x0
    radius = quantile * math.sqrt(baseline_variance)
    yield "unconstrained", displacement, displacement - radius, displacement + radius, ""
    for method, variance in (("exact", 0.0), ("soft", constraint_variance)):
        if velocity is None or seconds is None:
            yield method, "", "", "", "missing velocity or duration"
            continue
        try:
            fit = uc_al.fit_linear_constraints(
                [x0, x1, velocity], covariance, [[-1, 1, -seconds]], [0], constraint_covariance=[[variance]],
            )
            displacement = (DISPLACEMENT @ fit["estimate"])[0]
            projected_variance = uc_al.propagate_covariance(DISPLACEMENT, fit["covariance"])[0, 0]
            radius = quantile * math.sqrt(projected_variance)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            yield method, "", "", "", "constraint estimate unavailable"
            continue
        yield method, displacement, displacement - radius, displacement + radius, ""


def predict(protocol_data, index_data, observation_data):
    methods, nominal, targets = score.read_protocol(protocol_data)
    if set(methods) != set(METHODS):
        raise ValueError("register unconstrained, exact and soft for displacement prediction")
    models = models_for(score.read_json(protocol_data), targets)
    index, _ = score.read_index(index_data, targets)
    quantile = norm.isf((1.0 - nominal) / 2.0)
    seen = set()
    with StringIO(newline="") as text:
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(score.PREDICTION_FIELDS)
        for row in score.csv_rows(observation_data, OBSERVATION_FIELDS, "observations"):
            key = score.match_index(row, index)
            if key in seen:
                raise ValueError(f"duplicate observation for {key}")
            seen.add(key)
            values = measurements(row, key)
            context = (*key, *index[key])
            writer.writerows((*context, *item) for item in estimate_rows(values, models[key[0]], quantile))
        if len(seen) != len(index):
            raise ValueError("supply one observation row for each registered index row, using blanks for missing values")
        output = text.getvalue().encode("utf-8")
    score.read_predictions(output, index, methods)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, help="Freeze the exact inputs used to generate these predictions")
    args = parser.parse_args()
    try:
        protocol, index, observations = (getattr(args, name).read_bytes()
                                         for name in ("protocol", "index", "observations"))
        output = predict(protocol, index, observations)
        stream = args.output.open("xb")
        try:
            with stream:
                stream.write(output)
            if args.receipt is not None:
                score.write_json(args.receipt, score.make_receipt(protocol, index, output, sha256(observations).hexdigest()))
        except OSError:
            args.output.unlink(missing_ok=True)
            raise
    except (OSError, TypeError, ValueError, OverflowError, FloatingPointError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
