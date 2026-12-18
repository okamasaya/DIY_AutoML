"""Load, report, and validate the public one-series forecast workflow."""

import csv as csv_module
from pathlib import Path

import numpy as np
import pandas as pd

from .data_profile import MISSING
from .reporting import fail, file_sha256, prepare, save, summary
from .series_forecast import CONFIDENCE, FINITE_SAMPLE_INTERVAL, LEGACY_INTERVAL, forecast_series


SCHEMA = 23
FORECAST_FIELDS = ("forecast", "lower", "upper")
BLOCK_COLUMNS = ("Model", "Block sessions", "MAE difference", "Lower 95%", "Upper 95%")
TUNING_COLUMNS = ("Model", "Process ratio", "Selection RMSE")
SEARCH_COLUMNS = ("Model", "Trial", "Lags", "Selection RMSE", "Move", "Temperature", "Accepted", "Best trial")
MODEL_TRIAL_COLUMNS = ("Model", "Settings", "Status", "Selection RMSE", "Selected settings", "Reason")
INTERVAL_WARNING = (
    "Signed residual calibration can shift a prediction interval away from its point forecast. "
    "Review the direction of calibration errors and the input series."
)
FINITE_SAMPLE_DESCRIPTION = (
    "Empirical 95% signed residual order statistics with finite-sample correction. "
    "Below 39 calibration rows, the observed minimum and maximum are used; "
    "nominal coverage cannot be assured. Time dependence may also affect coverage."
)


def add_interval_warnings(sheets):
    """Record point forecasts outside the reported bounds without changing predictions."""
    warnings = []
    for table in ("Forecasts", "Next_Forecast"):
        if table not in sheets:
            continue
        frame = sheets[table]
        outside = (frame["Forecast"] < frame["Lower"]) | (frame["Forecast"] > frame["Upper"])
        for model, count in frame.loc[outside].groupby("Model", sort=False).size().items():
            warnings.append({"code": "point_outside_interval", "count": int(count),
                             "scope": table, "model": model, "next_check": INTERVAL_WARNING})
    if warnings:
        rows = [(f"Interval warning ({warning['scope']}, {warning['model']})",
                 f"{warning['count']} point forecast(s) outside their intervals. {warning['next_check']}")
                for warning in warnings]
        sheets["Summary"] = pd.concat([sheets["Summary"], summary(rows)], ignore_index=True)
    return warnings


def model_trial_table(rows, *, by_window=False):
    columns = ("Window", *MODEL_TRIAL_COLUMNS) if by_window else MODEL_TRIAL_COLUMNS
    frame = pd.DataFrame(rows, columns=columns)
    return frame.where(frame.notna(), np.nan)


def read_series_columns(path, time_column, value_column, *, encoding="utf-8-sig"):
    if not time_column or not value_column or time_column == value_column:
        raise ValueError(f"Choose distinct time and value columns; got {time_column!r} and {value_column!r}")
    with path.open(encoding=encoding, newline="") as stream:
        reader = csv_module.reader(stream, strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)) or not {time_column, value_column}.issubset(header):
            raise ValueError(f"Choose existing columns from a CSV with unique headers; check {time_column!r} and {value_column!r}")
        time_index, value_index = header.index(time_column), header.index(value_column)
        times, values = [], []
        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"Unexpected column count in CSV record {row_number}")
            times.append(row[time_index].strip())
            values.append(row[value_index])
    labels = np.asarray(times, dtype=str)
    try:
        check_time_labels(labels)
    except ValueError as error:
        raise ValueError(f"Time column {time_column!r}: {error}") from error
    return labels, values


def read_series_csv(path, time_column, value_column, *, encoding="utf-8-sig", allow_missing=False):
    labels, values = read_series_columns(path, time_column, value_column, encoding=encoding)
    missing = np.array([value.strip() in MISSING for value in values], dtype=bool)
    if missing.any() and not allow_missing:
        row = np.flatnonzero(missing)[0] + 1
        raise ValueError(f"Value column {value_column!r} contains a missing value in data row {row}; "
                         "prepare a complete series or use impute-series to inspect supported gaps")
    numeric = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    invalid = ~np.isfinite(numeric) & ~missing
    if invalid.any():
        row = np.flatnonzero(invalid)[0] + 1
        raise ValueError(f"Value column {value_column!r} requires finite numeric values; check data row {row}")
    numeric[missing] = np.nan
    return labels, numeric


def check_time_labels(labels):
    if not len(labels):
        raise ValueError("Time labels must be present")
    missing = np.flatnonzero(labels == "")
    if missing.size:
        raise ValueError(f"Time labels must be present; missing data row {missing[0] + 1}")
    time = pd.to_numeric(labels, errors="coerce")
    if np.isnan(time).all():
        parsed = pd.to_datetime(labels, format="ISO8601", utc=True, errors="coerce")
        if parsed.isna().any():
            row = np.flatnonzero(parsed.isna())[0] + 1
            raise ValueError(f"Expected an ISO 8601 time label in data row {row}")
        time = parsed.asi8
    invalid = np.flatnonzero(~np.isfinite(time))
    if invalid.size:
        raise ValueError(f"Time labels must be finite numeric values or ISO 8601 dates; check data row {invalid[0] + 1}")
    unordered = np.flatnonzero(time[1:] <= time[:-1])
    if unordered.size:
        row = unordered[0] + 1
        raise ValueError("Time labels must be strictly increasing numeric values or ISO 8601 dates; "
                         f"duplicate or out-of-order times in data rows {row} and {row + 1}")


def result_artifacts(time, observation, result, settings, *, diagnostics=True):
    test_start = result["test_start"]
    holdout_size = len(observation) - test_start
    methods = result["models"]
    interval_description = (FINITE_SAMPLE_DESCRIPTION if result["interval_method"] == FINITE_SAMPLE_INTERVAL
                            else f"Empirical {CONFIDENCE:.0%} signed residual quantiles from the pre-holdout calibration segment")
    rows, next_rows = [], []
    arrays = {"time": time, "observation": observation}
    for method in methods:
        prediction = result["forecasts"][method]
        arrays.update({f"{method}_{key}": prediction[key] for key in FORECAST_FIELDS})
        rows.append(pd.DataFrame({"Model": method, "Origin": time[test_start-1:-1],
                                  "Time": time[test_start:], "Observed": observation[test_start:],
                                  **{key.title(): prediction[key][test_start:-1] for key in FORECAST_FIELDS}}))
        next_rows.append({"Model": method, "Selected": method == result["selected"], "Origin": time[-1],
                          **{key.title(): prediction[key][-1] for key in FORECAST_FIELDS}})
    sheets = {
        "Summary": summary([
            ("Selected model", result["selected"]),
            ("Selection rule", "Lowest selection RMSE, subject to the minimum gain over last observation"),
            ("Minimum relative RMSE gain", str(settings["min_rmse_gain"])),
            ("Fitting rows", str(result["fit_end"])),
            ("Selection rows", str(result["selection_end"] - result["fit_end"])),
            ("Calibration rows", str(test_start - result["selection_end"])),
            ("Holdout rows", str(holdout_size)),
            ("Forecast step", "Next observed row; model parameters fixed before the holdout"),
            ("Prediction intervals", interval_description),
            ("MAE differences", "Model minus last observation; paired block bootstrap sensitivity (4,000 draws, seed 43)"),
        ]),
        "Scores": pd.DataFrame(result["scores"]),
        "Noise_Tuning": pd.DataFrame(result["tuning"], columns=TUNING_COLUMNS),
        "Block_Sensitivity": pd.DataFrame(result["comparisons"], columns=BLOCK_COLUMNS),
        "Forecasts": pd.concat(rows, ignore_index=True),
        "Next_Forecast": pd.DataFrame(next_rows),
    }
    if diagnostics:
        sheets["Fit_Scores"] = pd.DataFrame(result["fit_scores"])
        if result["search_trials"]:
            sheets["Search_Trials"] = pd.DataFrame(result["search_trials"], columns=SEARCH_COLUMNS)
    if result.get("model_trials"):
        sheets["Model_Trials"] = model_trial_table(result["model_trials"])
    # Dates and numeric identifiers remain display strings in Excel.
    for name in ("Forecasts", "Next_Forecast"):
        for col in ("Origin", "Time"):
            if col in sheets[name]:
                sheets[name][col] = sheets[name][col].astype(str)
    return sheets, arrays


def forecast_series_csv(csv, output, *, time_column, value_column, holdout_rows=None, models=None,
                        season_length=None, ar_order=None, transform="identity", min_rmse_gain=.05,
                        lag_max=None, lag_budget=16, lag_seed=42):
    """Write a prequential comparison and next-step forecast from one ordered CSV series."""
    path = Path(csv)
    digest = file_sha256(path)
    time, observation = read_series_csv(path, time_column, value_column)
    result = forecast_series(observation, holdout_rows=holdout_rows, models=models, season_length=season_length,
                             ar_order=ar_order, transform=transform, min_rmse_gain=min_rmse_gain,
                             lag_max=lag_max, lag_budget=lag_budget, lag_seed=lag_seed)
    settings = {"csv": str(path), "time_column": time_column, "value_column": value_column,
                "holdout_rows": len(observation) - result["test_start"],
                "models": list(result.get("requested_models", result["models"])),
                "season_length": season_length, "ar_order": ar_order, "transform": transform,
                "min_rmse_gain": float(min_rmse_gain), "lag_max": lag_max,
                "lag_budget": lag_budget, "lag_seed": lag_seed}
    directory, manifest = prepare(output, SCHEMA, settings)
    try:
        if digest != manifest["input_sha256"]:
            raise ValueError("The source CSV changed while being read or evaluated")
        manifest.update(selected_model=result["selected"], selection_gain=result["selection_gain"],
                        model_settings=result["settings"], confidence=CONFIDENCE, diagnostics=True,
                        interval_method=result["interval_method"])
        sheets, arrays = result_artifacts(time, observation, result, settings)
        manifest["interval_warnings"] = add_interval_warnings(sheets)
        return save(directory, manifest, sheets, arrays)
    except Exception as error:
        fail(directory, manifest, error)
        raise


def validate_forecast_result(directory, manifest, tables):
    """Recompute the comparison from the saved observations and settings."""
    from .ul_subsample_validation import same_table

    settings = manifest["settings"]
    options = {name: settings[name] for name in (
        "holdout_rows", "models", "season_length", "ar_order", "transform", "min_rmse_gain",
        "lag_max", "lag_budget", "lag_seed",
    ) if name in settings}
    options["interval_method"] = manifest.get("interval_method", LEGACY_INTERVAL)
    if "interval_method" not in manifest and options.get("models") is None:
        options["models"] = ("kalman", "ar", "seasonal") if options.get("season_length") is not None else ("kalman", "ar")
    with np.load(directory / "arrays.npz", allow_pickle=False) as saved:
        time, observation = saved["time"], saved["observation"]
        if time.shape != observation.shape or time.dtype.kind != "U":
            raise ValueError("Invalid time labels")
        check_time_labels(time)
        result = forecast_series(observation, **options)
        expected_tables, expected_arrays = result_artifacts(
            time, observation, result, settings, diagnostics=manifest.get("diagnostics", False))
        if "interval_warnings" in manifest and manifest["interval_warnings"] != add_interval_warnings(expected_tables):
            raise ValueError("Saved interval warnings differ")
        if (set(saved.files) != set(expected_arrays) or set(tables) != set(expected_tables)
                or manifest["selected_model"] != result["selected"]
                or manifest["model_settings"] != result["settings"]
                or not np.isclose(manifest["selection_gain"], result["selection_gain"], rtol=1e-12, atol=1e-12)
                or manifest["confidence"] != CONFIDENCE):
            raise ValueError("Saved series forecast configuration differs")
        for name in expected_arrays.keys() - {"time", "observation"}:
            actual, expected = saved[name], expected_arrays[name]
            if actual.shape != expected.shape or not np.allclose(actual, expected, equal_nan=True,
                                                                 rtol=1e-12, atol=1e-12):
                raise ValueError(f"Series forecast array differs: {name}")
    for name, frame in expected_tables.items():
        same_table(tables[name], frame, f"Series forecast table differs: {name}")
