"""Save and verify fixed-origin forecasts for multiple steps from one series."""

from pathlib import Path

import numpy as np
import pandas as pd

from .reporting import fail, file_sha256, prepare, save, summary
from .series_forecast import CONFIDENCE, FINITE_SAMPLE_INTERVAL, LEGACY_INTERVAL
from .series_forecast_workflow import (FINITE_SAMPLE_DESCRIPTION, FORECAST_FIELDS, SEARCH_COLUMNS, TUNING_COLUMNS,
                                       check_time_labels, model_trial_table, read_series_csv)
from .series_horizons import forecast_horizons
from .series_imputation import impute_as_available


SCHEMA = 25
ORIGIN_FIELDS = ("selection_origins", "calibration_origins", "test_origins")
ADAPTIVE_INTERVAL_DESCRIPTION = "Pointwise empirical intervals updated from completed disjoint forecast paths"
SELECTION_BAND_DESCRIPTION = (
    "Keep undecided candidates; prefer last observation if its RMSE is supported within tolerance"
)


def interval_evidence_rows(time, origins, steps, evidence, *, include_next=False):
    if include_next:
        origins = np.r_[origins, len(time) - 1]
    end = len(origins)
    labels = time[np.repeat(origins, len(steps))]
    counts = np.repeat(evidence["completed_paths"][:end], len(steps))
    return pd.concat([
        pd.DataFrame({"Model": model, "Step": np.tile(steps, end), "Origin": labels,
                      "Completed paths": counts, "Recent floor widened": widened[:end].ravel()})
        for model, widened in evidence["recent_floor_used"].items()
    ], ignore_index=True)


def result_artifacts(time, observed, result, settings, *, prepared=None, imputation=None):
    steps = np.asarray(result["horizons"])
    origins = result["test_origins"]
    targets = (origins[:, None] + steps).ravel()
    arrays = {"time": time, "observation": observed, **{key: result[key] for key in ORIGIN_FIELDS}}
    if imputation is not None:
        arrays["prepared"] = prepared
    rows, next_rows = [], []
    for method, trace in result["forecasts"].items():
        arrays.update({f"{method}_{key}": trace[key] for key in FORECAST_FIELDS})
        rows.append(pd.DataFrame({
            "Model": method, "Step": np.tile(steps, len(origins)), "Origin": time[np.repeat(origins, len(steps))],
            "Time": time[targets], "Observed": observed[targets],
            **{key.title(): trace[key][:-1].ravel() for key in FORECAST_FIELDS},
        }))
        next_rows.append(pd.DataFrame({
            "Model": method, "Step": steps, "Selected": [method == result["selected"][h] for h in steps],
            "Origin": time[-1], **{key.title(): trace[key][-1] for key in FORECAST_FIELDS},
        }))
    items = [
        ("Protocol", "One origin per path; common origins across the requested forecast steps"),
        ("Settings", "Candidate parameters tuned for one-step forecasting before calibration and holdout"),
        ("Selection", SELECTION_BAND_DESCRIPTION if "selection_band" in result else
         "Model chosen per step by selection RMSE, subject to gain over last observation"),
        ("Minimum relative RMSE gain", str(settings["min_rmse_gain"])),
        ("Selection origins", str(len(result["selection_origins"]))),
        ("Calibration origins", str(len(result["calibration_origins"]))),
        ("Holdout origins", str(len(origins))),
        ("Prediction intervals", ADAPTIVE_INTERVAL_DESCRIPTION if "interval_evidence" in result else
         FINITE_SAMPLE_DESCRIPTION if result.get("one_step_interval_method") == FINITE_SAMPLE_INTERVAL else
         f"Pointwise empirical {CONFIDENCE:.0%} residual quantiles, calibrated separately by step"),
    ]
    if imputation is not None:
        items.extend([("Imputation method", imputation["method"]), ("Imputed slots", int(np.isnan(observed).sum())),
                      ("Imputation timing", "When the first measured value after a gap arrives"),
                      ("Forecast evaluation", "Only paths with measured origins and measured targets")])
    sheets = {
        "Summary": summary(items),
        "Selection": pd.DataFrame([{"Step": h, "Selected model": model, "Relative selection gain": result["selection_gain"][h]}
                                   for h, model in result["selected"].items()]),
        "Scores": pd.DataFrame(result["scores"]),
        "Forecasts": pd.concat(rows, ignore_index=True),
        "Next_Forecast": pd.concat(next_rows, ignore_index=True),
        "Noise_Tuning": pd.DataFrame(result["tuning"], columns=TUNING_COLUMNS),
    }
    if result["search_trials"]:
        sheets["Search_Trials"] = pd.DataFrame(result["search_trials"], columns=SEARCH_COLUMNS)
    if result.get("model_trials"):
        sheets["Model_Trials"] = model_trial_table(result["model_trials"])
    if "selection_band" in result:
        sheets["Selection_Band"] = pd.DataFrame(result["selection_band"])
    if "interval_evidence" in result:
        sheets["Interval_Evidence"] = interval_evidence_rows(
            time, origins, steps, result["interval_evidence"], include_next=True)
    if imputation is not None:
        missing = np.isnan(observed)
        sheets["Imputed_Observations"] = pd.DataFrame({"Time": time[missing], "Prepared": prepared[missing]})
    return sheets, arrays


def load_imputation_run(directory):
    from .series_imputation_workflow import SCHEMA as IMPUTATION_SCHEMA
    from .validation import validate

    root = Path(directory)
    manifest_path, arrays_path = root / "manifest.json", root / "arrays.npz"
    manifest_digest = file_sha256(manifest_path)
    manifest = validate(root, schema=IMPUTATION_SCHEMA)
    with np.load(arrays_path, allow_pickle=False) as saved:
        time, observed = saved["time"], saved["observation"]
    if file_sha256(manifest_path) != manifest_digest or file_sha256(arrays_path) != manifest["artifacts"]["arrays.npz"]:
        raise ValueError("The imputation run changed during validation")
    source = manifest["settings"]
    recipe = {key: source[key] for key in ("method", "max_gap", "season_length")}
    settings = {"time_column": source["time_column"], "value_column": source["value_column"],
                "imputation_run": str(root), "imputation_manifest_sha256": manifest_digest, "imputation": recipe}
    return time, observed, settings


def forecast_from_observations(time, observed, options, imputation):
    if imputation is None:
        return forecast_horizons(observed, **options), None
    prepared = impute_as_available(observed, **imputation)
    unresolved = ~np.isfinite(prepared)
    if unresolved.any():
        examples = ", ".join(time[unresolved][:5])
        raise ValueError(f"The imputation run has {int(unresolved.sum())} unresolved observation slots. "
                         f"The first affected times are {examples}.")
    return forecast_horizons(prepared, measured=np.isfinite(observed), **options), prepared


def forecast_horizons_csv(csv, output, *, time_column=None, value_column=None, horizons=(1, 3, 5),
                          holdout_rows=None, models=None, season_length=None, ar_order=None,
                          transform="identity", min_rmse_gain=.05, lag_max=None, lag_budget=16, lag_seed=42,
                          interval_method="empirical", selection_tolerance=None, imputation_run=None):
    """Write forecast paths, step-specific metrics and intervals to Excel and NPZ."""
    if imputation_run is not None:
        if csv is not None or time_column is not None or value_column is not None:
            raise ValueError("Choose either a CSV and its columns or an imputation run")
        time, observed, settings = load_imputation_run(imputation_run)
    else:
        if csv is None:
            raise ValueError("Provide an input CSV or an imputation run")
        path = Path(csv)
        digest = file_sha256(path)
        time, observed = read_series_csv(path, time_column, value_column)
        settings = {"csv": str(path), "time_column": time_column, "value_column": value_column}
    if models is not None and not isinstance(models, str):
        models = list(models)
    options = {"horizons": list(horizons), "holdout_rows": holdout_rows, "models": models,
               "season_length": season_length, "ar_order": ar_order, "transform": transform,
               "min_rmse_gain": float(min_rmse_gain), "lag_max": lag_max, "lag_budget": lag_budget, "lag_seed": lag_seed}
    if interval_method != "empirical":
        options["interval_method"] = interval_method
    elif options["horizons"] == [1]:
        options["one_step_interval_method"] = FINITE_SAMPLE_INTERVAL
    if selection_tolerance is not None:
        options["selection_tolerance"] = float(selection_tolerance)
    settings["forecast"] = options
    imputation = settings.get("imputation")
    result, prepared = forecast_from_observations(time, observed, options, imputation)
    directory, manifest = prepare(output, SCHEMA, settings)
    try:
        if imputation_run is None and manifest["input_sha256"] != digest:
            raise ValueError("The source CSV changed while being read or evaluated")
        manifest.update(horizons=result["horizons"], selected_by_step={str(h): m for h, m in result["selected"].items()},
                        model_settings=result["settings"], confidence=CONFIDENCE)
        sheets, arrays = result_artifacts(time, observed, result, options, prepared=prepared, imputation=imputation)
        return save(directory, manifest, sheets, arrays)
    except Exception as error:
        fail(directory, manifest, error)
        raise


def validate_horizon_result(directory, manifest, tables):
    from .ul_subsample_validation import same_table

    settings = manifest["settings"]
    options, imputation = dict(settings["forecast"]), settings.get("imputation")
    options.setdefault("one_step_interval_method", LEGACY_INTERVAL)
    with np.load(directory / "arrays.npz", allow_pickle=False) as saved:
        time, observed = saved["time"], saved["observation"]
        if time.shape != observed.shape or time.dtype.kind != "U":
            raise ValueError("Invalid forecast time labels")
        check_time_labels(time)
        result, prepared = forecast_from_observations(time, observed, options, imputation)
        expected_tables, expected_arrays = result_artifacts(time, observed, result, options, prepared=prepared, imputation=imputation)
        if (set(saved.files) != set(expected_arrays) or set(tables) != set(expected_tables)
                or manifest["horizons"] != result["horizons"]
                or manifest["selected_by_step"] != {str(h): m for h, m in result["selected"].items()}
                or manifest["model_settings"] != result["settings"] or manifest["confidence"] != CONFIDENCE):
            raise ValueError("Saved horizon forecast configuration differs")
        for name in expected_arrays.keys() - {"time", "observation"}:
            actual, expected = saved[name], expected_arrays[name]
            if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Horizon forecast array differs: {name}")
    for name, frame in expected_tables.items():
        same_table(tables[name], frame, f"Horizon forecast table differs: {name}")
