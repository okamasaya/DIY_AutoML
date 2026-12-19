"""CSV output and saved-result validation for the series backtest."""

from pathlib import Path

import numpy as np
import pandas as pd

from .reporting import fail, file_sha256, prepare, save, summary
from .series_backtest import backtest_horizons, backtest_series
from .series_forecast import CONFIDENCE, FINITE_SAMPLE_INTERVAL, LEGACY_INTERVAL
from .series_forecast_workflow import (BLOCK_COLUMNS, FINITE_SAMPLE_DESCRIPTION, FORECAST_FIELDS, SEARCH_COLUMNS, TUNING_COLUMNS, add_interval_warnings,
                                       check_time_labels, model_trial_table, read_series_csv)
from .series_horizons_workflow import (
    ADAPTIVE_INTERVAL_DESCRIPTION, SELECTION_BAND_DESCRIPTION, interval_evidence_rows,
)


SCHEMA = 24
HORIZON_SCHEMA = 26


def result_artifacts(time, observed, result, *, diagnostics=True):
    first = result["first_test"]
    windows = []
    scores = []
    comparisons = []
    fit_scores = []
    search_trials = []
    index = []
    for number, fold in enumerate(result["folds"], start=1):
        start, stop = fold["start"], fold["stop"]
        windows.append({"Window": number, "First test": time[start], "Last test": time[stop-1],
                        "Selected model": fold["selected"], "Relative selection gain": fold["selection_gain"],
                        "Fitting rows": fold["fit_end"], "Selection rows": fold["selection_end"]-fold["fit_end"],
                        "Calibration rows": start-fold["selection_end"], "Test rows": stop-start})
        scores.extend({"Window": number, **row} for row in fold["scores"])
        comparisons.extend({"Window": number, **row} for row in fold["comparisons"])
        fit_scores.extend({"Window": number, **row} for row in fold["fit_scores"])
        search_trials.extend({"Window": number, **row} for row in fold["search_trials"])
        index.extend([number] * (stop-start))
    arrays = {"time": time, "observation": observed}
    forecasts = []
    for model, trace in result["forecasts"].items():
        arrays.update({f"{model}_{field}": trace[field] for field in FORECAST_FIELDS})
        forecasts.append(pd.DataFrame({"Window": index, "Model": model, "Origin": time[first-1:-1],
                                       "Time": time[first:], "Observed": observed[first:],
                                       **{field.title(): trace[field] for field in FORECAST_FIELDS}}))
    sheets = {
        "Summary": summary([
            ("Protocol", "One-step rolling forecasts; disjoint holdouts; earlier rows only for each window"),
            ("Selection", "Each window selects and calibrates before its holdout starts"),
            ("Auto", "Model selected before each window"),
            ("Aggregate", "All held-out rows pooled; every row is scored once per method"),
        ]),
        "Windows": pd.DataFrame(windows),
        "Window_Scores": pd.DataFrame(scores),
        "Block_Sensitivity": pd.DataFrame(comparisons, columns=("Window", *BLOCK_COLUMNS)),
        "Aggregate": pd.DataFrame(result["aggregate"]),
        "Forecasts": pd.concat(forecasts, ignore_index=True),
    }
    if diagnostics:
        sheets["Fit_Scores"] = pd.DataFrame(fit_scores)
        if search_trials:
            sheets["Search_Trials"] = pd.DataFrame(search_trials, columns=("Window", *SEARCH_COLUMNS))
    if result["interval_method"] == FINITE_SAMPLE_INTERVAL:
        sheets["Summary"] = pd.concat([sheets["Summary"], summary([("Prediction intervals", FINITE_SAMPLE_DESCRIPTION)])],
                                     ignore_index=True)
    model_trials = [{"Window": number, **row} for number, fold in enumerate(result["folds"], start=1)
                    for row in fold.get("model_trials", ())]
    if model_trials:
        sheets["Model_Trials"] = model_trial_table(model_trials, by_window=True)
    return sheets, arrays


def backtest_series_csv(csv, output, *, time_column, value_column, window_rows, windows=3, models=None,
                        season_length=None, ar_order=None, transform="identity", min_rmse_gain=.05,
                        lag_max=None, lag_budget=16, lag_seed=42):
    """Save repeated out-of-window model selection and evaluation as Excel and NPZ."""
    path = Path(csv)
    digest = file_sha256(path)
    time, observed = read_series_csv(path, time_column, value_column)
    if models is not None and not isinstance(models, str):
        models = tuple(models)
    options = {"windows": windows, "window_rows": window_rows, "models": models, "season_length": season_length,
               "ar_order": ar_order, "transform": transform, "min_rmse_gain": float(min_rmse_gain),
               "lag_max": lag_max, "lag_budget": lag_budget, "lag_seed": lag_seed}
    result = backtest_series(observed, **options)
    settings = {"csv": str(path), "time_column": time_column, "value_column": value_column, "backtest": options}
    directory, manifest = prepare(output, SCHEMA, settings)
    try:
        if manifest["input_sha256"] != digest:
            raise ValueError("The source CSV changed while being read or evaluated")
        manifest["window_models"] = [fold["model_settings"] for fold in result["folds"]]
        manifest["diagnostics"] = True
        manifest["interval_method"] = result["interval_method"]
        sheets, arrays = result_artifacts(time, observed, result)
        manifest["interval_warnings"] = add_interval_warnings(sheets)
        return save(directory, manifest, sheets, arrays)
    except Exception as error:
        fail(directory, manifest, error)
        raise


def validate_backtest_result(directory, manifest, tables):
    with np.load(directory / "arrays.npz", allow_pickle=False) as saved:
        time, observed = saved["time"], saved["observation"]
        if time.shape != observed.shape or time.dtype.kind != "U":
            raise ValueError("Invalid backtest time labels")
        check_time_labels(time)
        options = dict(manifest["settings"]["backtest"])
        options["interval_method"] = manifest.get("interval_method", LEGACY_INTERVAL)
        if "interval_method" not in manifest and options.get("models") is None:
            options["models"] = ("kalman", "ar", "seasonal") if options.get("season_length") is not None else ("kalman", "ar")
        result = backtest_series(observed, **options)
        expected_tables, expected_arrays = result_artifacts(
            time, observed, result, diagnostics=manifest.get("diagnostics", False))
        if "interval_warnings" in manifest and manifest["interval_warnings"] != add_interval_warnings(expected_tables):
            raise ValueError("Saved interval warnings differ")
        if manifest["window_models"] != [fold["model_settings"] for fold in result["folds"]]:
            raise ValueError("Saved backtest configuration differs")
        check_backtest_artifacts(saved, tables, expected_arrays, expected_tables)


def check_backtest_artifacts(saved, tables, expected_arrays, expected_tables):
    from .ul_subsample_validation import same_table

    if set(saved.files) != set(expected_arrays) or set(tables) != set(expected_tables):
        raise ValueError("Unexpected backtest tables or arrays")
    for name in expected_arrays.keys() - {"time", "observation"}:
        actual, expected = saved[name], expected_arrays[name]
        if actual.shape != expected.shape or not np.allclose(actual, expected, equal_nan=True, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Backtest array differs: {name}")
    for name, frame in expected_tables.items():
        same_table(tables[name], frame, f"Backtest table differs: {name}")


def horizon_backtest_artifacts(time, observed, result, *, diagnostics=True):
    windows, selection, scores, tuning, search = [], [], [], [], []
    band, evidence = [], []
    steps = np.asarray(result["horizons"])
    for number, fold in enumerate(result["folds"], start=1):
        start, stop = fold["start"], fold["stop"]
        windows.append({"Window": number, "First test": time[start], "Last test": time[stop - 1],
                        "Test rows": stop - start, "Test origins": len(fold["test_origins"]),
                        "Fitting rows": fold["fit_end"], "Selection origins": len(fold["selection_origins"]),
                        "Calibration origins": len(fold["calibration_origins"])})
        selection.extend({"Window": number, "Step": step, "Selected model": model,
                          "Relative selection gain": fold["selection_gain"][step]}
                         for step, model in fold["selected"].items())
        scores.extend({"Window": number, **row} for row in fold["scores"])
        tuning.extend({"Window": number, **row} for row in fold["tuning"])
        search.extend({"Window": number, **row} for row in fold["search_trials"])
        band.extend({"Window": number, **row} for row in fold.get("selection_band", ()))
        if "interval_evidence" in fold:
            frame = interval_evidence_rows(time, fold["test_origins"], steps, fold["interval_evidence"])
            frame.insert(0, "Window", number)
            evidence.append(frame)

    origins = result["test_origins"]
    targets = (origins[:, None] + steps).ravel()
    window_numbers = np.repeat([row["Window"] for row in windows], [row["Test origins"] for row in windows])
    location = {"Window": np.repeat(window_numbers, len(steps)), "Step": np.tile(steps, len(origins)),
                "Origin": time[np.repeat(origins, len(steps))], "Time": time[targets], "Observed": observed[targets]}
    arrays = {"time": time, "observation": observed, "test_origins": origins}
    forecasts = []
    for model, trace in result["forecasts"].items():
        arrays.update({f"{model}_{field}": trace[field] for field in FORECAST_FIELDS})
        forecasts.append(pd.DataFrame({"Model": model, **location,
                                       **{field.title(): trace[field].ravel() for field in FORECAST_FIELDS}}))
    sheets = {
        "Summary": summary([
            ("Protocol", "Expanding history and disjoint holdouts; common origins across steps in each holdout"),
            ("Selection", SELECTION_BAND_DESCRIPTION if band else
             "Fit, tune, choose each step's model and calibrate before each holdout starts"),
            ("Auto", "Uses the model chosen for that step and holdout"),
            ("Aggregate", "Pool predictions across holdouts separately for each step and calculate errors from pooled rows"),
            ("Prediction intervals", ADAPTIVE_INTERVAL_DESCRIPTION if evidence else
             FINITE_SAMPLE_DESCRIPTION if result.get("one_step_interval_method") == FINITE_SAMPLE_INTERVAL else
             f"Empirical {CONFIDENCE:.0%} pointwise intervals; calibration repeated by window and step"),
        ]),
        "Windows": pd.DataFrame(windows),
        "Selection": pd.DataFrame(selection),
        "Window_Scores": pd.DataFrame(scores),
        "Aggregate": pd.DataFrame(result["aggregate"]),
        "Forecasts": pd.concat(forecasts, ignore_index=True),
        "Noise_Tuning": pd.DataFrame(tuning, columns=("Window", *TUNING_COLUMNS)),
    }
    if search:
        sheets["Search_Trials"] = pd.DataFrame(search, columns=("Window", *SEARCH_COLUMNS))
    model_trials = [{"Window": number, **row} for number, fold in enumerate(result["folds"], start=1)
                    for row in fold.get("model_trials", ())]
    if model_trials:
        sheets["Model_Trials"] = model_trial_table(model_trials, by_window=True)
    if band:
        sheets["Selection_Band"] = pd.DataFrame(band)
    if evidence:
        sheets["Interval_Evidence"] = pd.concat(evidence, ignore_index=True)
    if diagnostics:
        sheets["Window_Diagnostics"] = pd.DataFrame([
            {"Window": number, **row} for number, fold in enumerate(result["folds"], start=1)
            for row in fold["diagnostics"]
        ])
    return sheets, arrays


def horizon_backtest_metadata(result):
    return {"horizons": result["horizons"], "confidence": CONFIDENCE,
            "window_models": [fold["settings"] for fold in result["folds"]],
            "selected_by_window": [{str(step): model for step, model in fold["selected"].items()}
                                   for fold in result["folds"]]}


def backtest_horizons_csv(csv, output, *, time_column, value_column, window_rows, horizons=(1, 3, 5), windows=3,
                          models=None, season_length=None, ar_order=None, transform="identity", min_rmse_gain=.05,
                          lag_max=None, lag_budget=16, lag_seed=42, interval_method="empirical",
                          selection_tolerance=None):
    """Save the multistep backtest with per-window and pooled scores."""
    path = Path(csv)
    digest = file_sha256(path)
    time, observed = read_series_csv(path, time_column, value_column)
    if models is not None and not isinstance(models, str):
        models = tuple(models)
    options = {"horizons": tuple(horizons), "windows": windows, "window_rows": window_rows, "models": models,
               "season_length": season_length, "ar_order": ar_order, "transform": transform,
               "min_rmse_gain": float(min_rmse_gain), "lag_max": lag_max, "lag_budget": lag_budget, "lag_seed": lag_seed}
    if interval_method != "empirical":
        options["interval_method"] = interval_method
    elif options["horizons"] == (1,):
        options["one_step_interval_method"] = FINITE_SAMPLE_INTERVAL
    if selection_tolerance is not None:
        options["selection_tolerance"] = float(selection_tolerance)
    result = backtest_horizons(observed, **options)
    settings = {"csv": str(path), "time_column": time_column, "value_column": value_column, "backtest": options}
    directory, manifest = prepare(output, HORIZON_SCHEMA, settings)
    try:
        if manifest["input_sha256"] != digest:
            raise ValueError("The source CSV changed while being read or evaluated")
        manifest.update(horizon_backtest_metadata(result), diagnostics=True)
        sheets, arrays = horizon_backtest_artifacts(time, observed, result)
        return save(directory, manifest, sheets, arrays)
    except Exception as error:
        fail(directory, manifest, error)
        raise


def validate_horizon_backtest_result(directory, manifest, tables):
    with np.load(directory / "arrays.npz", allow_pickle=False) as saved:
        time, observed = saved["time"], saved["observation"]
        if time.shape != observed.shape or time.dtype.kind != "U":
            raise ValueError("Invalid backtest time labels")
        check_time_labels(time)
        options = dict(manifest["settings"]["backtest"])
        options.setdefault("one_step_interval_method", LEGACY_INTERVAL)
        result = backtest_horizons(observed, **options)
        if any(manifest[key] != expected for key, expected in horizon_backtest_metadata(result).items()):
            raise ValueError("Saved horizon backtest configuration differs")
        expected_tables, expected_arrays = horizon_backtest_artifacts(
            time, observed, result, diagnostics=manifest.get("diagnostics", False))
        check_backtest_artifacts(saved, tables, expected_arrays, expected_tables)
