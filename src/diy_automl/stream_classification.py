"""Fit and evaluate a classifier without loading the full feature table."""

from collections import Counter
from contextlib import closing
from hashlib import blake2b
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from .data_conversion import engines
from .data_extract import extract_data
from .reporting import fail, file_sha256, prepare, save, summary, write_json


SCHEMA = 31
PREPARED_FORMATS = ("csv", "parquet", "root")


def _input_options(source, tree, rdataframe, definitions, filters, save_prepared):
    """Validate source-specific options before creating any output."""
    if not source.is_file() or source.suffix.lower() not in (".parquet", ".root"):
        raise ValueError("Choose an existing .parquet or .root file")
    if source.suffix.lower() == ".root":
        if not tree or not tree.strip():
            raise ValueError("Choose a ROOT object with --tree")
    elif tree is not None or rdataframe or definitions or filters or save_prepared == "root":
        raise ValueError("ROOT preparation options require a .root source")
    if not rdataframe and (definitions or filters or save_prepared == "root"):
        raise ValueError("--define, --filter and --save-prepared root require --rdataframe")
    if save_prepared is not None and save_prepared not in PREPARED_FORMATS:
        raise ValueError("Prepared output must be CSV, Parquet or ROOT")


def _prepare_parquet(source, stage, settings, columns, input_hash):
    """Return the Parquet input, optional ROOT snapshot and recorded lineage."""
    tree = settings["tree"]
    if tree is None:
        return source, None, {}
    provenance = {}
    snapshot = None
    if settings["rdataframe"]:
        from .root_prepare import OUTPUT_TREE, prepare_root_data

        prepared = prepare_root_data(source, tree, columns, stage / "rdf",
                                     filters=settings["filters"], definitions=settings["definitions"])
        record = json.loads((prepared / "manifest.json").read_text(encoding="ascii"))
        if record["input_sha256"] != input_hash:
            raise ValueError("The ROOT source no longer matches the original input")
        provenance["rdataframe"] = {key: record[key] for key in (
            "root_version", "root_source", "rows", "implicit_multithreading", "artifacts",
        )}
        snapshot = prepared / "data.root"
        source, tree, input_hash = snapshot, OUTPUT_TREE, record["artifacts"]["data.root"]
    projected = extract_data(source, stage / "projection", columns, tree=tree, output_format="parquet",
                             expected_input_sha256=input_hash)
    record = json.loads((projected / "manifest.json").read_text(encoding="ascii"))
    provenance["projection"] = {key: record[key] for key in ("root_source", "rows", "input_sha256", "artifacts")}
    return projected / "data.parquet", snapshot, provenance


def _category_type(arrow, dtype, *, allow_float):
    if arrow.types.is_dictionary(dtype):
        dtype = dtype.value_type
    return (arrow.types.is_integer(dtype) or arrow.types.is_boolean(dtype)
            or arrow.types.is_string(dtype) or arrow.types.is_large_string(dtype)
            or (allow_float and arrow.types.is_floating(dtype)))


def _check_columns(arrow, schema, features, target, group_column):
    for name in (*features, target, *([group_column] if group_column is not None else [])):
        if len(schema.get_all_field_indices(name)) != 1:
            raise ValueError(f"Missing or ambiguous input column: {name}")
    for name in features:
        dtype = schema.field(name).type
        if not (arrow.types.is_integer(dtype) or arrow.types.is_floating(dtype) or arrow.types.is_boolean(dtype)):
            raise ValueError(f"Feature must be numeric or boolean: {name} ({dtype})")
    if not _category_type(arrow, schema.field(target).type, allow_float=True):
        raise ValueError(f"Expected scalar classification labels in {target}")
    if group_column is not None and not _category_type(arrow, schema.field(group_column).type, allow_float=False):
        raise ValueError("Split groups must be integer, boolean or text IDs")


def _batches(dataset, settings, columns):
    split_seed = settings["seed"]
    group_column = settings["group_column"]
    fraction = settings["holdout_percent"] / 100
    rng = np.random.default_rng(split_seed)
    key = split_seed.to_bytes(4, "little")
    threshold = (settings["holdout_percent"] * 2**64) // 100
    for batch in dataset.iter_batches(columns=columns, batch_size=settings["batch_rows"], use_threads=False):
        for name in columns:
            if batch.column(name).null_count:
                raise ValueError(f"Missing values in {name}; clean the input before training")
        features = np.column_stack([batch.column(name).to_numpy(zero_copy_only=False)
                                    for name in settings["features"]]).astype(np.float64, copy=False)
        if not np.isfinite(features).all():
            raise ValueError("Features contain NaN or infinity; clean the input before training")
        labels = batch.column(settings["target"]).to_pylist()
        if labels and isinstance(labels[0], float):
            if not all(label.is_integer() for label in labels):
                raise ValueError("Floating-point labels must be finite integers for classification")
            labels = [int(label) for label in labels]
        if group_column is None:
            holdout = rng.random(batch.num_rows) < fraction
        else:
            groups = batch.column(group_column).to_pylist()
            holdout = np.fromiter(
                (int.from_bytes(blake2b(str(group).encode("utf-8"), key=key, digest_size=8).digest(), "little")
                 < threshold for group in groups),
                dtype=bool, count=batch.num_rows,
            )
        yield features, labels, holdout


def _fit_and_measure(dataset, settings, columns):
    scaler = StandardScaler()
    counts = Counter()
    holdout_rows = 0
    max_batch_rows = 0
    for features, labels, holdout in _batches(dataset, settings, columns):
        max_batch_rows = max(max_batch_rows, len(labels))
        holdout_rows += int(holdout.sum())
        training = ~holdout
        if training.any():
            scaler.partial_fit(features[training])
            counts.update(label for label, keep in zip(labels, training, strict=True) if keep)
    train_rows = counts.total()
    if not holdout_rows or len(counts) < 2:
        raise ValueError("The split needs holdout rows and at least two classes in training")
    if train_rows + holdout_rows != dataset.metadata.num_rows:
        raise ValueError("Parquet row count differs from the available batches")

    classes = sorted(counts)
    codes = {label: index for index, label in enumerate(classes)}
    class_ids = np.arange(len(classes))
    classifier = SGDClassifier(loss="log_loss", average=True, random_state=settings["seed"])
    for _ in range(settings["epochs"]):
        fitted_rows = 0
        for features, labels, holdout in _batches(dataset, settings, columns):
            training = ~holdout
            if training.any():
                labels = [codes[label] for label, keep in zip(labels, training, strict=True) if keep]
                classifier.partial_fit(scaler.transform(features[training]), labels, classes=class_ids)
                fitted_rows += len(labels)
        if fitted_rows != train_rows:
            raise ValueError("Training row count changed between scans")

    support = np.zeros(len(classes), dtype=np.int64)
    predicted_count = np.zeros_like(support)
    correct = np.zeros_like(support)
    for features, labels, holdout in _batches(dataset, settings, columns):
        if not holdout.any():
            continue
        try:
            truth = np.array([codes[label] for label, keep in zip(labels, holdout, strict=True) if keep])
        except KeyError as error:
            raise ValueError(f"Holdout class {error.args[0]!r} was absent in training") from None
        prediction = classifier.predict(scaler.transform(features[holdout]))
        support += np.bincount(truth, minlength=len(classes))
        predicted_count += np.bincount(prediction, minlength=len(classes))
        correct += np.bincount(truth[truth == prediction], minlength=len(classes))
    if support.sum() != holdout_rows:
        raise ValueError("Holdout row count changed between scans")

    denominator = support + predicted_count
    f1 = np.divide(2 * correct, denominator, out=np.zeros(len(classes)), where=denominator != 0)
    scores = {"accuracy": float(correct.sum() / holdout_rows), "macro_f1": float(f1.mean())}
    rows = {"input": dataset.metadata.num_rows, "training": train_rows, "holdout": holdout_rows,
            "max_batch": max_batch_rows}
    class_table = pd.DataFrame({
        "Class": [str(label) for label in classes], "Training": [counts[label] for label in classes],
        "Holdout": support, "Predicted": predicted_count, "Correct": correct, "F1": f1,
    })
    arrays = {"scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
              "coefficients": classifier.coef_, "intercept": classifier.intercept_,
              "holdout_counts": support, "predicted_counts": predicted_count, "correct_counts": correct}
    return rows, classes, scores, class_table, arrays


def _retain_input(stage, parquet, snapshot, projected, columns, save_prepared):
    if save_prepared is None:
        return ()
    filename = f"prepared.{save_prepared}"
    if save_prepared == "root":
        selected = snapshot
    elif save_prepared == "parquet" and projected:
        selected = parquet
    else:
        result = extract_data(parquet, stage / "retained", columns, output_format=save_prepared)
        selected = result / f"data.{save_prepared}"
    selected.replace(stage / filename)
    return (filename,)


def stream_classify(source, target, features, output, *, tree=None, rdataframe=False, definitions=(), filters=(),
                    group_column=None, batch_rows=8192, holdout_percent=20, seed=42, epochs=3, save_prepared=None):
    """Fit a standardized SGD classifier and save an aggregate holdout report."""
    source = Path(source).resolve()
    definitions, filters = list(definitions), list(filters)
    _input_options(source, tree, rdataframe, definitions, filters, save_prepared)
    features = [features] if isinstance(features, str) else list(features)
    columns = [*features, target]
    if group_column is not None:
        columns.append(group_column)
    if (not features or any(not isinstance(name, str) or not name.strip() for name in columns)
            or len(columns) != len(set(columns))):
        raise ValueError("Choose distinct feature, target and group columns")
    if (not isinstance(batch_rows, int) or isinstance(batch_rows, bool) or batch_rows < 1
            or not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1
            or not isinstance(holdout_percent, int) or isinstance(holdout_percent, bool) or not 1 <= holdout_percent < 100
            or not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32):
        raise ValueError("Choose positive batch rows and epochs, a holdout percentage from 1 to 99, and a 32-bit seed")

    arrow, parquet, _ = engines(("parquet",))
    settings = dict(source=source, target=target, features=features, tree=tree, rdataframe=rdataframe,
                    definitions=definitions, filters=filters, group_column=group_column, batch_rows=batch_rows,
                    holdout_percent=holdout_percent, seed=seed, epochs=epochs, save_prepared=save_prepared)
    started = perf_counter()
    input_hash = file_sha256(source)
    output, manifest = prepare(output, SCHEMA, settings)
    published = []
    try:
        with TemporaryDirectory(prefix=".stream-", dir=output) as temporary:
            stage = Path(temporary)
            path, snapshot, provenance = _prepare_parquet(source, stage, settings, columns, input_hash)
            with closing(parquet.ParquetFile(path, pre_buffer=False, memory_map=False)) as dataset:
                _check_columns(arrow, dataset.schema_arrow, features, target, group_column)
                rows, classes, scores, class_table, arrays = _fit_and_measure(dataset, settings, columns)
            retained = _retain_input(stage, path, snapshot, tree is not None, columns, save_prepared)
            if file_sha256(source) != input_hash:
                raise ValueError("The source changed during preparation or training")
            from .process_memory import peak_resident_bytes

            manifest["dependencies"]["pyarrow"] = version("pyarrow")
            manifest.update(
                input_sha256=input_hash, preprocessing=provenance, rows=rows, classes=classes, metrics=scores,
                split="blake2b_group" if group_column is not None else "seeded_rows", passes=epochs + 2,
                model="SGDClassifier(log_loss, average=True)",
            )
            sheets = {"Summary": summary([
                ("Model", manifest["model"]), ("Training rows", rows["training"]), ("Holdout rows", rows["holdout"]),
                ("Accuracy", scores["accuracy"]), ("Macro F1", scores["macro_f1"]),
                ("Largest batch", rows["max_batch"]),
            ]), "Classes": class_table}
            save(stage, manifest, sheets, arrays, finalize=False, extra_artifacts=retained, literal_columns=("Class",))
            manifest["peak_resident_bytes"] = peak_resident_bytes()
            manifest["elapsed_seconds"] = perf_counter() - started
            for filename in manifest["artifacts"]:
                (stage / filename).replace(output / filename)
                published.append(output / filename)
            manifest["status"] = "completed"
            write_json(stage / "manifest.json", manifest)
            (stage / "manifest.json").replace(output / "manifest.json")
    except Exception as error:
        for path in published:
            path.unlink(missing_ok=True)
        manifest.pop("artifacts", None)
        fail(output, manifest, error)
        raise
    return output
