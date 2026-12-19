"""Freeze a study's inputs and predictions, then score them against a revealed reference."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import StringIO
import json
import math
from pathlib import Path
import re


KEY_FIELDS = ("condition", "trial_id", "sample_id", "quantity")
INDEX_FIELDS = (*KEY_FIELDS, "time", "unit")
PREDICTION_FIELDS = (*INDEX_FIELDS, "method", "estimate", "lower", "upper", "unavailable_reason")
REFERENCE_FIELDS = (*INDEX_FIELDS, "truth")
TARGET_FIELDS = ("condition", "quantity", "unit")
LIMIT_FIELDS = ("min_scored", "min_trials", "min_availability", "max_rmse", "min_coverage", "max_mean_width")


@dataclass(frozen=True)
class Prediction:
    estimate: float
    lower: float
    upper: float


def distinct_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON contains duplicate keys")
    return obj


def read_json(data):
    return json.loads(data, object_pairs_hook=distinct_object)


def write_json(path, data):
    report = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(report + "\n")


def make_receipt(protocol, index, predictions, observations_sha256):
    return {"schema_version": 1, "sha256": {
        "protocol": sha256(protocol).hexdigest(), "index": sha256(index).hexdigest(),
        "predictions": sha256(predictions).hexdigest(), "observations": observations_sha256,
    }}


def fields(row, names):
    values = tuple(row[name] for name in names)
    if any(not isinstance(value, str) or not value or value != value.strip() for value in values):
        raise ValueError(f"{', '.join(names)} must contain nonempty text without surrounding whitespace")
    return values


def csv_rows(data, columns, label):
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    headers = reader.fieldnames or ()
    if set(headers) != set(columns) or len(headers) != len(columns):
        raise ValueError(f"{label} columns must be {', '.join(columns)}")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{label} line {reader.line_num} has the wrong number of columns")
        yield row


def read_protocol(data):
    protocol = read_json(data)
    if not isinstance(protocol, dict) or not {"methods", "nominal_coverage", "targets"} <= protocol.keys():
        raise ValueError("protocol requires methods, nominal_coverage, and targets")
    methods = protocol["methods"]
    if not isinstance(methods, list) or not methods or any(
        not isinstance(method, str) or not method or method != method.strip() for method in methods
    ):
        raise ValueError("methods must be a nonempty list of names without surrounding whitespace")
    if len(set(methods)) != len(methods):
        raise ValueError("methods must be unique")

    nominal = protocol["nominal_coverage"]
    if type(nominal) not in (int, float) or not 0 < nominal < 1:
        raise ValueError("nominal_coverage must be between 0 and 1")
    if not isinstance(protocol["targets"], list) or not protocol["targets"]:
        raise ValueError("targets must be a nonempty list")
    targets = {}
    for target in protocol["targets"]:
        if not isinstance(target, dict) or not {*TARGET_FIELDS, *LIMIT_FIELDS} <= target.keys():
            raise ValueError(f"each target requires {', '.join((*TARGET_FIELDS, *LIMIT_FIELDS))}")
        group = fields(target, TARGET_FIELDS)
        if group in targets:
            raise ValueError(f"duplicate target {group}")
        for name in ("min_scored", "min_trials"):
            if type(target[name]) is not int or target[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in LIMIT_FIELDS[2:]:
            maximum = 1 if name in ("min_availability", "min_coverage") else math.inf
            value = target[name]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f"invalid {name} for {group}")
        targets[group] = {name: target[name] for name in LIMIT_FIELDS}
    return methods, nominal, targets


def read_index(data, targets):
    index, groups = {}, defaultdict(list)
    for row in csv_rows(data, INDEX_FIELDS, "index"):
        key = fields(row, KEY_FIELDS)
        group = fields(row, TARGET_FIELDS)
        if key in index or group not in targets:
            raise ValueError(f"duplicate index key or undeclared target for {key}")
        index[key] = fields(row, ("time", "unit"))
        groups[group].append(key)
    for group, limits in targets.items():
        keys = groups[group]
        if len(keys) < limits["min_scored"] or len({key[1] for key in keys}) < limits["min_trials"]:
            raise ValueError(f"index has too few samples or trials for {group}")
        keys.sort()
    return index, groups


def match_index(row, index):
    key = fields(row, KEY_FIELDS)
    if index.get(key) != fields(row, ("time", "unit")):
        raise ValueError(f"key, time or unit does not match the index for {key}")
    return key


def read_predictions(data, index, methods):
    predictions = {method: {} for method in methods}
    for row in csv_rows(data, PREDICTION_FIELDS, "predictions"):
        key = match_index(row, index)
        method = row["method"]
        if method not in predictions or key in predictions[method]:
            raise ValueError(f"unknown method or duplicate prediction for {method!r}, {key}")
        reason = row["unavailable_reason"].strip()
        values = (row["estimate"], row["lower"], row["upper"])
        if reason:
            if any(values):
                raise ValueError(f"unavailable prediction must have empty numeric fields for {method!r}, {key}")
            predictions[method][key] = reason
            continue
        try:
            estimate, lower, upper = map(float, values)
        except ValueError as error:
            raise ValueError(f"prediction needs three numbers or an unavailable reason for {method!r}, {key}") from error
        if not all(map(math.isfinite, (estimate, lower, upper))) or lower > upper:
            raise ValueError(f"invalid estimate or interval for {method!r}, {key}")
        predictions[method][key] = Prediction(estimate, lower, upper)
    for method, rows in predictions.items():
        if len(rows) != len(index):
            raise ValueError(f"{method!r} must provide a prediction or unavailable reason for every index row")
    return predictions


def read_reference(data, index):
    reference = {}
    for row in csv_rows(data, REFERENCE_FIELDS, "reference"):
        key = match_index(row, index)
        truth = float(row["truth"])
        if key in reference or not math.isfinite(truth):
            raise ValueError(f"duplicate or non-finite reference for {key}")
        reference[key] = truth
    if len(reference) != len(index):
        raise ValueError("reference must contain one value for every index row")
    return reference


def metrics(keys, predictions, reference):
    count = len(keys)
    if not count:
        return None
    errors = [predictions[key].estimate - reference[key] for key in keys]
    covered = sum(predictions[key].lower <= reference[key] <= predictions[key].upper for key in keys)
    return {
        "scored": count,
        "trials": len({key[1] for key in keys}),
        "bias": math.fsum(errors) / count,
        "rmse": math.hypot(*(error / math.sqrt(count) for error in errors)),
        "covered": covered,
        "coverage": covered / count,
        "mean_width": math.fsum(predictions[key].upper - predictions[key].lower for key in keys) / count,
    }


def check_limits(scores, availability, limits):
    checks = {"min_availability": availability >= limits["min_availability"]}
    if scores is None:
        checks.update({name: False for name in LIMIT_FIELDS if name not in checks})
    else:
        checks.update(
            min_scored=scores["scored"] >= limits["min_scored"],
            min_trials=scores["trials"] >= limits["min_trials"],
            max_rmse=scores["rmse"] <= limits["max_rmse"],
            min_coverage=scores["coverage"] >= limits["min_coverage"],
            max_mean_width=scores["mean_width"] <= limits["max_mean_width"],
        )
    return [name for name, passed in checks.items() if not passed]


def score_groups(groups, targets, predictions, reference):
    results = []
    for group, limits in targets.items():
        keys = groups[group]
        available = {method: [key for key in keys if isinstance(rows[key], Prediction)]
                     for method, rows in predictions.items()}
        common_keys = sorted(set.intersection(*(set(method_keys) for method_keys in available.values())))
        methods = {}
        for method, rows in predictions.items():
            scores = metrics(available[method], rows, reference)
            availability = len(available[method]) / len(keys)
            failures = check_limits(scores, availability, limits)
            methods[method] = {
                "availability": availability,
                "unavailable_reasons": dict(Counter(rows[key] for key in keys if isinstance(rows[key], str))),
                "scores": scores,
                "common_scores": metrics(common_keys, rows, reference),
                "status": "pass" if not failures else "fail",
                "failed_limits": failures,
            }
        results.append(dict(zip(TARGET_FIELDS, group), limits=limits, scheduled=len(keys),
                            scheduled_trials=len({key[1] for key in keys}), common_scored=len(common_keys),
                            methods=methods))
    return results


def run(args):
    if args.action == "check-index":
        protocol_data = args.protocol.read_bytes()
        index_data = args.index.read_bytes()
        methods, nominal, targets = read_protocol(protocol_data)
        _, groups = read_index(index_data, targets)
        print(json.dumps({
            "methods": methods,
            "nominal_coverage": nominal,
            "sha256": {"protocol": sha256(protocol_data).hexdigest(), "index": sha256(index_data).hexdigest()},
            "targets": [dict(zip(TARGET_FIELDS, group), scheduled=len(groups[group]),
                             scheduled_trials=len({key[1] for key in groups[group]})) for group in targets],
        }, indent=2))
        return

    protocol, index_data, prediction_data = (getattr(args, name).read_bytes()
                                             for name in ("protocol", "index", "predictions"))
    with args.observations.open("rb") as stream:
        observations_sha256 = file_digest(stream, "sha256").hexdigest()
    receipt = make_receipt(protocol, index_data, prediction_data, observations_sha256)
    if args.action == "score" and read_json(args.receipt.read_bytes()) != receipt:
        raise ValueError("frozen files do not match the receipt")

    methods, nominal, targets = read_protocol(protocol)
    index, groups = read_index(index_data, targets)
    predictions = read_predictions(prediction_data, index, methods)
    if args.action == "freeze":
        write_json(args.receipt, receipt)
        return

    expected_hash = getattr(args, "reference_sha256", None)
    if expected_hash is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash):
        raise ValueError("reference SHA-256 must contain 64 hexadecimal characters")
    data = args.reference.read_bytes()
    reference_hash = sha256(data).hexdigest()
    if expected_hash is not None and reference_hash != expected_hash.lower():
        raise ValueError("reference does not match the evaluator's SHA-256")
    reference = read_reference(data, index)
    write_json(args.output, {
        "receipt": receipt,
        "reference_sha256": reference_hash,
        "nominal_coverage": nominal,
        "targets": score_groups(groups, targets, predictions, reference),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check-index", help="Check the planned samples before producing predictions")
    check.add_argument("--protocol", type=Path, required=True)
    check.add_argument("--index", type=Path, required=True)
    for action in ("freeze", "score"):
        command = actions.add_parser(action)
        for name in ("protocol", "observations", "index", "predictions", "receipt"):
            command.add_argument(f"--{name}", type=Path, required=True)
        if action == "score":
            command.add_argument("--reference", type=Path, required=True)
            command.add_argument("--reference-sha256", help="SHA-256 recorded by the evaluator before predictions")
            command.add_argument("--output", type=Path, required=True)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, OverflowError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
