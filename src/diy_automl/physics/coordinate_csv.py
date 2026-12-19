"""Apply a known rigid transform to three columns of a CSV and record the settings."""

from collections import Counter
import csv as csv_format
from itertools import batched
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..bp_csv import bp_csv_encoding
from ..data_profile import read_header, read_record
from ..reporting import fail, file_sha256, prepare, write_json
from .coordinates import RigidTransform3D


SCHEMA = 29
ARTIFACT = "transformed.csv"


def coordinate_columns(names):
    if isinstance(names, str):
        raise ValueError("Supply the three coordinate column names separately")
    names = tuple(names)
    if len(names) != 3 or any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != 3:
        raise ValueError("Choose three distinct named coordinate columns")
    return names


def coordinate_records(reader, header, positions):
    while True:
        row, line, problem = read_record(reader)
        if problem:
            raise ValueError(f"Cannot read the CSV record starting at line {line}")
        if row is None:
            return
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"CSV record width differs at line {line}")
        try:
            values = [float(row[index]) for index in positions]
        except ValueError as error:
            raise ValueError(f"Coordinate values must be finite numbers at line {line}") from error
        if not all(map(isfinite, values)):
            raise ValueError(f"Coordinate values must be finite numbers at line {line}")
        yield line, row, values


def write_coordinates(source, destination, columns, output_columns, encoding, transform):
    with (source.open(encoding=encoding, newline="") as stream,
          destination.open("x", encoding="utf-8-sig", newline="") as result):
        reader = csv_format.reader(stream, strict=True)
        header, _, problem = read_header(reader)
        if problem or not header or not all(name.strip() for name in header):
            raise ValueError("The CSV needs a header with a name for each column")
        counts = Counter(header)
        invalid = [name for name in columns if counts[name] != 1]
        if invalid:
            raise ValueError(f"Input columns must be present and unambiguous: {', '.join(invalid)}")
        collisions = [name for name in output_columns if counts[name]]
        if collisions:
            raise ValueError(f"Output columns already exist: {', '.join(collisions)}")
        positions = [header.index(name) for name in columns]
        writer = csv_format.writer(result)
        writer.writerow([*header, *output_columns])
        rows_written = 0
        for batch in batched(coordinate_records(reader, header, positions), 4096):
            lines, rows, values = zip(*batch, strict=True)
            with np.errstate(over="ignore", invalid="ignore"):
                converted = transform(values)
            invalid_rows = np.flatnonzero(~np.isfinite(converted).all(axis=1))
            if invalid_rows.size:
                raise ValueError(f"Transformed coordinate is out of range at line {lines[invalid_rows[0]]}")
            writer.writerows((*row, *point) for row, point in zip(rows, converted.tolist(), strict=True))
            rows_written += len(rows)
    if not rows_written:
        raise ValueError("The CSV contains no coordinate records")
    return rows_written


def transform_coordinates_csv(
    csv, output, *, source_frame, target_frame, unit, columns=("x", "y", "z"), output_columns=None,
    quaternion=None, quaternion_order=None, rotation_matrix=None, translation=(0, 0, 0), kind="point",
):
    """Append transformed coordinates and save a manifest in a new output directory."""
    if not all(value.strip() for value in (source_frame, target_frame, unit)):
        raise ValueError("Source frame, target frame and unit must be nonempty")
    if kind not in ("point", "vector"):
        raise ValueError("Coordinate kind must be point or vector")
    if (quaternion is None) == (rotation_matrix is None):
        raise ValueError("Supply either a quaternion or a rotation matrix")
    columns = coordinate_columns(columns)
    output_columns = coordinate_columns(
        output_columns if output_columns is not None else [f"{name}_transformed" for name in columns],
    )
    if quaternion is None:
        if quaternion_order is not None:
            raise ValueError("Quaternion order requires a quaternion")
        matrix = np.asarray(rotation_matrix, dtype=float)
        transform = RigidTransform3D(matrix.reshape(3, 3) if matrix.shape == (9,) else matrix, translation)
    else:
        order = quaternion_order if quaternion_order is not None else "xyzw"
        if order not in ("xyzw", "wxyz"):
            raise ValueError("Quaternion order must be xyzw or wxyz")
        transform = RigidTransform3D.from_quaternion(quaternion, translation, scalar_first=order == "wxyz")
        quaternion_order = order

    source = Path(csv).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Choose a single existing CSV file")
    settings = {
        "csv": str(source), "source_frame": source_frame, "target_frame": target_frame, "unit": unit,
        "kind": kind, "columns": columns, "output_columns": output_columns,
        "quaternion": None if quaternion is None else np.asarray(quaternion, dtype=float),
        "quaternion_order": quaternion_order, "rotation_matrix": transform.rotation,
        "translation": transform.translation,
    }
    output, manifest = prepare(output, SCHEMA, settings)
    destination = output / ARTIFACT
    published = False
    try:
        encoding = bp_csv_encoding(source)
        with TemporaryDirectory(prefix=".coordinates-", dir=output) as temporary:
            scratch = Path(temporary)
            staged = scratch / ARTIFACT
            apply = transform.transform_points if kind == "point" else transform.transform_vectors
            rows = write_coordinates(source, staged, columns, output_columns, encoding, apply)
            if file_sha256(source) != manifest["input_sha256"]:
                raise ValueError("The source CSV changed during coordinate transformation")
            manifest.update(status="completed", rows=rows, input_encoding=encoding, output_encoding="utf-8-sig",
                            artifacts={ARTIFACT: file_sha256(staged)})
            write_json(scratch / "manifest.json", manifest)
            staged.rename(destination)
            published = True
            (scratch / "manifest.json").replace(output / "manifest.json")
    except Exception as error:
        if published:
            destination.unlink(missing_ok=True)
        manifest.pop("artifacts", None)
        fail(output, manifest, error)
        raise
    return output
