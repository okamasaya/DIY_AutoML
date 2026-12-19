"""Export selected columns from CSV, ROOT or a portable storage file."""

from collections import Counter
from contextlib import closing
import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from numbers import Integral
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .data_conversion import (
    CONVERSION_SCHEMA, DUCKDB_CONFIG, FORMATS, converted_path, sql_identifier,
    verify_formats, write_formats,
)
from .data_profile import NUMBER, read_header
from .reporting import fail, file_sha256, prepare, write_json
from .root_extract import ROOT_OUTPUT_FORMATS, extract_root_projection


SCHEMA = 17
OPERATORS = {"eq": "=", "ne": "<>", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
INTEGER_BITS = {"TINYINT": 8, "SMALLINT": 16, "INTEGER": 32, "BIGINT": 64, "HUGEINT": 128}
DECIMAL_TYPE = re.compile(r"DECIMAL\(([0-9]+),([0-9]+)\)")
CSV_ARTIFACT = "data.csv"
OUTPUT_FORMATS = ("csv", *FORMATS)


def read_extraction_recipe(path):
    recipe = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(recipe, dict) or recipe.keys() - {"columns", "format"}:
        raise ValueError("The recipe must be a JSON object with columns and optional format")
    if not isinstance(recipe.get("columns"), list):
        raise ValueError("The recipe columns must be a JSON array")
    return {"columns": recipe["columns"], "output_format": recipe.get("format", "csv")}


def extraction_settings(source, columns, where=(), limit=None, *, output_format="csv", tree=None):
    kind = Path(source).suffix.lower()[1:]
    if kind not in (*OUTPUT_FORMATS, "root"):
        raise ValueError("Source must be a .csv, .parquet, .duckdb or .root file")
    if output_format not in OUTPUT_FORMATS:
        raise ValueError("Output format must be csv, parquet or duckdb")
    if kind == "root":
        if not isinstance(tree, str) or not tree.strip():
            raise ValueError("Select a ROOT object with --tree")
        if output_format not in ROOT_OUTPUT_FORMATS:
            raise ValueError("ROOT extraction writes CSV or Parquet")
    elif tree is not None:
        raise ValueError("Tree selection requires a .root source")
    selected = [columns] if isinstance(columns, str) else list(columns)
    if not selected or any(not isinstance(name, str) or not name.strip() for name in selected):
        raise ValueError("Select at least one named output column")
    if len(selected) != len(set(selected)):
        raise ValueError("Select each output column only once")
    filters = []
    for term in where:
        if not isinstance(term, (tuple, list)) or len(term) != 3:
            raise ValueError("Each filter requires a column, operator and value")
        name, operator, value = term
        if not isinstance(name, str) or not name.strip() or not isinstance(operator, str) or operator not in OPERATORS:
            raise ValueError("Filter operators are eq, ne, lt, le, gt and ge")
        if not isinstance(value, (str, int, float, Decimal)):
            raise ValueError("Filter values must be scalar strings, numbers or booleans")
        filters.append([name, operator, str(value)])
    if kind in ("csv", "root") and filters:
        raise ValueError("Row filters require a Parquet or DuckDB source")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, Integral) or not 0 <= limit < 2**63):
        raise ValueError("limit must be a nonnegative 64-bit integer")
    settings = {"source": str(source), "columns": selected, "where": filters,
                "limit": int(limit) if limit is not None else None}
    if output_format != "csv":
        settings["output_format"] = output_format
    if tree is not None:
        settings["tree"] = tree
    return settings


def exact_numeric(value, dtype, precision, scale):
    token = value.strip()
    try:
        if not NUMBER.fullmatch(token):
            raise InvalidOperation
        number = Decimal(token)
    except InvalidOperation as error:
        raise ValueError(f"Use a finite number for a {dtype} filter") from error
    if number.is_zero():
        return "0"
    _, digits, exponent = number.as_tuple()
    size = len(digits)
    while digits[size - 1] == 0:
        size -= 1
        exponent += 1
    if max(0, size + exponent) > precision - scale or max(0, -exponent) > scale:
        raise ValueError(f"Value {value!r} does not fit {dtype} exactly")
    return format(number, "f")


def bound_filter(dtype, operator, value, parameter):
    if dtype == "VARCHAR":
        if operator not in ("eq", "ne"):
            raise ValueError("Text filters use eq or ne. For numeric ranges, convert the feature to a numeric type first.")
        return parameter, value
    if dtype == "BOOLEAN":
        if operator not in ("eq", "ne") or value.lower() not in ("true", "false"):
            raise ValueError("Boolean filters use eq or ne with true or false")
        return parameter, value.lower() == "true"
    decimal = DECIMAL_TYPE.fullmatch(dtype)
    if decimal:
        precision, scale = map(int, decimal.groups())
        return f"CAST({parameter} AS {dtype})", exact_numeric(value, dtype, precision, scale)
    unsigned = dtype.startswith("U")
    bits = INTEGER_BITS.get(dtype[1:] if unsigned else dtype)
    if bits:
        number = int(Decimal(exact_numeric(value, dtype, 39, 0)))
        bound = 2**(bits if unsigned else bits - 1)
        if not (0 if unsigned else -bound) <= number < bound:
            raise ValueError(f"Value {value!r} does not fit {dtype}")
        return f"CAST({parameter} AS {dtype})", str(number)
    if dtype in ("FLOAT", "DOUBLE"):
        if not NUMBER.fullmatch(value.strip()) or not isfinite(float(value)):
            raise ValueError(f"Use a finite number for a {dtype} filter")
        if dtype == "FLOAT" and abs(float(value)) > float.fromhex("0x1.fffffep127"):
            raise ValueError(f"Value {value!r} does not fit {dtype}")
        return f"CAST({parameter} AS {dtype})", value
    raise ValueError(f"Filters for {dtype} columns are unsupported")


def audit_lineage(source, digest, storage):
    audit = source.parent.parent / "manifest.json"
    if source.parent.name != "converted" or not audit.is_file():
        return None
    raw = audit.read_bytes()
    record = json.loads(raw)
    if record.get("schema_version") != CONVERSION_SCHEMA:
        return None
    conversion = record["conversion"]
    name = converted_path(storage)
    file = conversion["files"].get(storage)
    if (record["status"] != "completed" or conversion["status"] != "completed" or not file
            or file["path"] != name or source.name != Path(name).name
            or file["sha256"] != digest or record["artifacts"].get(name) != digest):
        raise ValueError("Source file does not match its conversion manifest")
    return {
        "audit_manifest_sha256": sha256(raw).hexdigest(), "original_csv_sha256": record["input_sha256"],
        "columns": conversion["columns"], "rows": conversion["rows"],
    }


def projection(relation, inputs, settings, schema):
    selected = settings["columns"]
    needed = set(selected) | {name for name, _, _ in settings["where"]}
    if absent := sorted(needed - schema.keys()):
        raise ValueError(f"Columns not found in source: {', '.join(absent)}")
    fields = ", ".join(map(sql_identifier, selected))
    conditions, parameters = [], dict(inputs)
    for index, (name, operator, value) in enumerate(settings["where"]):
        key = f"filter_{index}"
        operand, parameters[key] = bound_filter(schema[name], operator, value, f"${key}")
        conditions.append(f"{sql_identifier(name)} {OPERATORS[operator]} {operand}")
    query = f"SELECT {fields} FROM {relation}"
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    if settings["limit"] is not None:
        query += " LIMIT $row_limit"
        parameters["row_limit"] = settings["limit"]
    return query, parameters


def export_storage_projection(source, destination, scratch, settings, lineage):
    try:
        import duckdb
    except ImportError as error:
        raise RuntimeError('Install the optional storage dependencies with python -m pip install "uc-automail[storage]"') from error

    is_parquet = source.suffix.lower() == ".parquet"
    output_format = settings.get("output_format", "csv")
    writes_database = output_format == "duckdb"
    database_path = ":memory:"
    if writes_database:
        database_path = str(destination)
    elif not is_parquet:
        database_path = str(source)
    config = {
        **DUCKDB_CONFIG, "temp_directory": (scratch / "spill").as_posix(), "preserve_insertion_order": "true",
        "autoload_known_extensions": "false", "autoinstall_known_extensions": "false",
    }
    with closing(duckdb.connect(database_path, read_only=not (is_parquet or writes_database), config=config)) as db:
        paths = [destination.as_posix()]
        if is_parquet:
            paths.append(source.as_posix())
        elif writes_database:
            paths.extend((source.as_posix(), f"{source.as_posix()}.wal"))
        db.execute("SET allowed_paths = ?", [paths])
        db.execute("SET enable_external_access = false")

        if is_parquet:
            relation, inputs = "read_parquet($source, hive_partitioning=false)", {"source": source.as_posix()}
        else:
            if writes_database:
                database = "extraction_source"
                source_literal = "'" + source.as_posix().replace("'", "''") + "'"
                db.execute(f"ATTACH {source_literal} AS extraction_source (READ_ONLY)")
            else:
                database = db.execute("SELECT current_database()").fetchone()[0]
            table = db.execute("""
                SELECT table_type FROM information_schema.tables
                WHERE table_catalog = ? AND table_schema = 'main' AND table_name = 'data'
            """, [database]).fetchone()
            if table != ("BASE TABLE",):
                raise ValueError("DuckDB source must contain the base table main.data")
            relation, inputs = f"{sql_identifier(database)}.main.data", {}
        description = db.execute(f"DESCRIBE SELECT * FROM {relation}", inputs).fetchall()
        schema = {row[0]: row[1] for row in description}
        columns = [{"name": name, "type": dtype} for name, dtype in schema.items()]
        if lineage and columns != lineage["columns"]:
            raise ValueError("SQL column names or types differ from the audited conversion")
        query, parameters = projection(relation, inputs, settings, schema)
        if writes_database:
            rows = db.execute(f"CREATE TABLE main.data AS {query}", parameters).fetchone()[0]
        else:
            options = "FORMAT PARQUET, COMPRESSION ZSTD" if output_format == "parquet" else "FORMAT CSV, HEADER true"
            parameters["file_out"] = destination.as_posix()
            rows = db.execute(f"COPY ({query}) TO $file_out ({options})", parameters).fetchone()[0]
            if output_format == "parquet":
                stored = db.execute("DESCRIBE SELECT * FROM read_parquet(?, hive_partitioning=false)",
                                    [destination.as_posix()]).fetchall()
                expected = [(name, schema[name]) for name in settings["columns"]]
                if [row[:2] for row in stored] != expected:
                    raise ValueError("Parquet would change the projected column names or types; choose DuckDB output")
    return rows, columns, duckdb.__version__


def export_csv_columns(source, destination, settings):
    """Project a CSV record at a time, preserving cell text and record order."""
    with (source.open(encoding="utf-8-sig", newline="") as stream,
          destination.open("x", encoding="utf-8", newline="") as output):
        reader = csv.reader(stream, strict=True)
        header, _, error = read_header(reader)
        if error or not header:
            raise ValueError("Cannot read the CSV header")
        counts = Counter(header)
        selected = settings["columns"]
        invalid = [name for name in selected if counts[name] != 1]
        if invalid:
            raise ValueError(f"CSV columns must be present and unambiguous: {', '.join(invalid)}")
        positions = [header.index(name) for name in selected]
        writer = csv.writer(output)
        writer.writerow(selected)
        rows, limit = 0, settings["limit"]
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"CSV record width differs near line {reader.line_num}")
            if limit is None or rows < limit:
                writer.writerow([row[position] for position in positions])
                rows += 1
    return rows, [{"name": name, "type": "VARCHAR"} for name in header]


def extract_data(source, output, columns, where=(), limit=None, *, expected_input_sha256=None,
                 output_format="csv", tree=None):
    """Select columns, optionally filtering storage inputs or choosing a tree from ROOT."""
    source = Path(source).resolve()
    settings = extraction_settings(source, columns, where, limit, output_format=output_format, tree=tree)
    if not source.is_file():
        raise ValueError("Choose a single existing source file")
    digest = file_sha256(source)
    if expected_input_sha256 is not None and digest != expected_input_sha256:
        raise ValueError("The source no longer matches the audited file")
    kind = source.suffix.lower()[1:]
    lineage = audit_lineage(source, digest, kind) if kind in FORMATS else None
    output, manifest = prepare(output, SCHEMA, settings)
    manifest.update(input_sha256=digest, source_audit=lineage)
    try:
        with TemporaryDirectory(prefix=".extract-", dir=output) as temporary:
            scratch = Path(temporary)
            destination = scratch / f"data.{output_format}"
            if kind == "csv":
                csv_path = scratch / CSV_ARTIFACT
                rows, columns = export_csv_columns(source, csv_path, settings)
                duckdb_version = None
                if output_format != "csv":
                    files = {output_format: destination}
                    fields = [{"name": name, "type": "VARCHAR"} for name in settings["columns"]]
                    profile = {"input_sha256": file_sha256(csv_path), "settings": {"conversion_types": "preserve"},
                               "scan": {"valid_rows": rows}}
                    write_formats(csv_path, scratch, files, fields, profile)
                    verify_formats(files, fields, profile)
                    if output_format == "duckdb":
                        duckdb_version = version("duckdb")
            elif kind == "root":
                rows, columns, metadata = extract_root_projection(source, destination, settings)
                manifest["root_source"] = metadata
                duckdb_version = None
            else:
                rows, columns, duckdb_version = export_storage_projection(source, destination, scratch, settings, lineage)
            if file_sha256(source) != digest:
                raise ValueError("The source file changed during extraction")
            artifact = {destination.name: file_sha256(destination)}
            destination.rename(output / destination.name)
        manifest.update(status="completed", rows=rows, source_columns=columns,
                        artifacts=artifact, duckdb_version=duckdb_version)
        write_json(output / "manifest.json", manifest)
        return output
    except Exception as error:
        fail(output, manifest, error)
        raise
