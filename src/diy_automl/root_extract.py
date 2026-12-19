"""Project flat numeric branches from ROOT into a tabular dataset."""

import csv

import numpy as np

from .data_conversion import engines


TREE_CLASSES = ("TTree", "TNtuple", "TNtupleD")
ROOT_OUTPUT_FORMATS = ("csv", "parquet")
ROOT_STEP_SIZE = "32 MB"


def numeric_branches(tree, columns):
    available = tree.keys(recursive=False)
    dtypes = {}
    schema = []
    for name in columns:
        if available.count(name) != 1:
            raise ValueError(f"ROOT branch is missing or ambiguous: {name}")
        branch = tree[name]
        dtype = getattr(branch.interpretation, "numpy_dtype", None)
        if dtype is None or dtype.kind not in "biuf" or dtype.subdtype is not None:
            raise ValueError(f"ROOT branch must contain one number or boolean per entry: {name} ({branch.typename})")
        dtypes[name] = dtype.newbyteorder("=")
        schema.append({"name": name, "type": branch.typename, "numpy_dtype": dtype.name})
    return dtypes, schema


def numeric_batches(tree, dtypes, entry_stop, quality):
    for batch in tree.iterate(list(dtypes), entry_stop=entry_stop, step_size=ROOT_STEP_SIZE, library="np", how=dict):
        columns = [batch[name].astype(dtype, casting="equiv", copy=False) for name, dtype in dtypes.items()]
        for name, values in zip(dtypes, columns, strict=True):
            if name in quality:
                counts = quality[name]
                counts["nan"] += int(np.count_nonzero(np.isnan(values)))
                counts["positive_infinity"] += int(np.count_nonzero(np.isposinf(values)))
                counts["negative_infinity"] += int(np.count_nonzero(np.isneginf(values)))
        yield columns


def write_root_projection(tree, destination, dtypes, entry_stop, output_format, quality):
    batches = numeric_batches(tree, dtypes, entry_stop, quality)
    rows = 0
    if output_format == "csv":
        with destination.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(dtypes)
            for columns in batches:
                writer.writerows(zip(*(values.tolist() for values in columns), strict=True))
                rows += len(columns[0])
    else:
        pa, parquet, _ = engines(("parquet",))
        schema = pa.schema([(name, pa.from_numpy_dtype(dtype)) for name, dtype in dtypes.items()])
        with parquet.ParquetWriter(destination, schema, compression="zstd") as writer:
            for columns in batches:
                record = pa.RecordBatch.from_arrays([pa.array(values) for values in columns], schema=schema)
                writer.write_batch(record)
                rows += record.num_rows
    if rows != entry_stop:
        raise ValueError("Extracted row count differs from the requested ROOT entries")
    return rows


def extract_root_projection(source, destination, settings):
    try:
        import uproot
    except ModuleNotFoundError as error:
        if error.name != "uproot":
            raise
        raise RuntimeError("Install Uproot with the package's root-io extra (uc-automail[root-io])") from error

    with uproot.open(source) as file:
        try:
            key = file.key(settings["tree"])
        except uproot.KeyInFileError as error:
            available = [name for name, kind in file.classnames().items() if kind in TREE_CLASSES]
            options = ", ".join(available[:10]) or "(none)"
            raise ValueError(f"ROOT tree {settings['tree']!r} was not found. Available trees: {options}") from error
        if key.classname() not in TREE_CLASSES:
            raise ValueError(f"Choose a TTree, TNtuple or TNtupleD, found {key.classname()}")
        tree = key.get()
        dtypes, columns = numeric_branches(tree, settings["columns"])
        stop = tree.num_entries if settings["limit"] is None else min(tree.num_entries, settings["limit"])
        quality = {name: {"nan": 0, "positive_infinity": 0, "negative_infinity": 0}
                   for name, dtype in dtypes.items() if dtype.kind == "f"}
        rows = write_root_projection(tree, destination, dtypes, stop, settings.get("output_format", "csv"), quality)
        metadata = {"tree": tree.object_path, "class": key.classname(), "entries": tree.num_entries,
                    "uproot": uproot.__version__, "nonfinite": quality}
    return rows, columns, metadata
