"""Report DS imputation, the original observations, and optional replay evidence."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .dl_contract import integer
from .reporting import fail, file_sha256, prepare, save, summary
from .series_calendar import expected_grid
from .series_forecast_workflow import check_time_labels, read_series_csv
from .series_imputation import compare_series_imputation, impute_as_available, impute_series, missing_runs


SCHEMA = 27
PREPARED_CSV = "prepared_series.csv"
TRACE_FIELDS = ("method", "origin", "target", "gap_start", "actual", "forecast", "reconstructed", "reconstruction_abs_error")
GAP_FIELDS = ("First missing", "Last missing", "Missing slots", "Inserted slots", "Imputed slots", "Disposition")


def gap_table(time, observed, inserted, filled, max_gap):
    rows = []
    for start, stop in missing_runs(np.isnan(observed)):
        length = stop - start
        repaired = int(filled[start:stop].sum())
        if repaired == length:
            disposition = "imputed"
        elif start == 0 and stop == len(time):
            disposition = "all values missing"
        elif start == 0:
            disposition = "leading gap"
        elif stop == len(time):
            disposition = "trailing gap"
        elif length > max_gap:
            disposition = "exceeds maximum gap"
        else:
            disposition = "method could not estimate"
        rows.append((time[start], time[stop - 1], length, int(inserted[start:stop].sum()), repaired, disposition))
    return pd.DataFrame(rows, columns=GAP_FIELDS)


def result_artifacts(time, observed, inserted, settings):
    method, max_gap, season = (settings[name] for name in ("method", "max_gap", "season_length"))
    as_available = settings.get("as_available", False)
    fill = impute_as_available if as_available else impute_series
    prepared = fill(observed, method=method, max_gap=max_gap, season_length=season)
    filled = np.isnan(observed) & np.isfinite(prepared)
    unresolved = np.isnan(prepared)
    evaluation_rows = settings["evaluation_rows"]
    calendar = settings.get("calendar")
    frequency = settings["frequency"] or ("Exchange sessions" if calendar else "Explicit observation slots")
    overview = [
        ("Method", method), ("Frequency", frequency),
        ("Maximum interior gap", max_gap), ("Regression seasonal period", np.nan if season is None else season),
        ("Observed rows", int(np.isfinite(observed).sum())), ("Inserted slots", int(inserted.sum())),
        ("Imputed rows", int(filled.sum())), ("Unresolved rows", int(unresolved.sum())),
    ]
    if calendar:
        overview.append(("Trading calendar", calendar))
    if as_available:
        overview.append(("Repair timing", "When the first measured value after a gap arrives"))
    observations = pd.DataFrame({
        "Time": time, "Observed": observed, "Prepared": prepared, "Inserted slot": inserted,
        "Status": np.where(filled, "imputed", np.where(unresolved, "missing", "observed")),
    })
    sheets = {"Observations": observations}
    if settings.get("gap_diagnostics"):
        gaps = gap_table(time, observed, inserted, filled, max_gap)
        overview.extend([("Gap runs", len(gaps)), ("Longest gap", int(gaps["Missing slots"].max()) if len(gaps) else 0)])
        sheets["Gaps"] = gaps
    if evaluation_rows:
        horizon = settings.get("horizon", 1)
        comparison = compare_series_imputation(observed, evaluation_rows=evaluation_rows, gap_length=settings["gap_length"],
                                               max_gap=max_gap, season_length=season, horizon=horizon,
                                               as_available=as_available)
        overview.extend([("Requested evaluation rows", evaluation_rows), ("Masked gap length", settings["gap_length"]),
                         ("Forecast model", "One-step local-level filter (both variances set to 1)" if horizon == 1 else
                          "Local-level filter (both variances set to 1)"),
                         ("Evaluation protocol", "Mask an interior gap immediately before each eligible origin")])
        if horizon != 1:
            overview.append(("Forecast horizon", horizon))
        score_types = {name: float for name in ("reconstruction_mae", "forecast_mae", "forecast_rmse")}
        sheets["Scores"] = pd.DataFrame(comparison["scores"]).astype(score_types)
        traces = pd.DataFrame(comparison["traces"], columns=TRACE_FIELDS)
        for name in ("origin", "target", "gap_start"):
            traces[name] = time[traces[name].to_numpy(dtype=int)]
        sheets["Backtest"] = traces
    arrays = {"time": time, "observation": observed, "inserted": inserted, "prepared": prepared}
    return {"Summary": summary(overview), **sheets}, arrays


def impute_series_csv(csv, output, *, time_column, value_column, method="linear", max_gap=2,
                      frequency=None, season_length=None, evaluation_rows=0, gap_length=1, horizon=1, as_available=False,
                      calendar=None):
    """Produce a prepared series and traceable optional imputation comparisons."""
    source = Path(csv)
    digest = file_sha256(source)
    time, observed = read_series_csv(source, time_column, value_column, allow_missing=True)
    time, observed, inserted = expected_grid(time, observed, frequency, calendar=calendar)
    evaluation_rows = integer(evaluation_rows, "evaluation_rows", minimum=0)
    horizon = integer(horizon, "horizon", minimum=1)
    settings = {"csv": str(source), "time_column": time_column, "value_column": value_column, "frequency": frequency,
                "method": method, "max_gap": max_gap, "season_length": season_length, "evaluation_rows": evaluation_rows,
                "gap_length": gap_length, "horizon": horizon, "as_available": bool(as_available), "gap_diagnostics": True}
    if calendar is not None:
        settings["calendar"] = calendar
    sheets, arrays = result_artifacts(time, observed, inserted, settings)
    directory, manifest = prepare(output, SCHEMA, settings)
    try:
        if manifest["input_sha256"] != digest:
            raise ValueError("The source CSV changed while being read or evaluated")
        if calendar is not None:
            manifest["dependencies"]["exchange-calendars"] = version("exchange-calendars")
        pd.DataFrame({time_column: time, value_column: arrays["prepared"]}).to_csv(directory / PREPARED_CSV, index=False)
        return save(directory, manifest, sheets, arrays, extra_artifacts=(PREPARED_CSV,))
    except Exception as error:
        fail(directory, manifest, error)
        raise


def validate_imputation_result(directory, manifest, tables):
    from .ul_subsample_validation import same_table

    settings = manifest["settings"]
    with np.load(directory / "arrays.npz", allow_pickle=False) as saved:
        time, observed, inserted = (saved[name] for name in ("time", "observation", "inserted"))
        if (time.dtype.kind != "U" or time.shape != observed.shape or time.shape != inserted.shape
                or inserted.dtype.kind != "b" or np.isfinite(observed[inserted]).any()):
            raise ValueError("Invalid saved observation slots")
        check_time_labels(time)
        if settings.get("calendar") is not None:
            grid, _, missing = expected_grid(time[~inserted], observed[~inserted], None, calendar=settings["calendar"])
            if not np.array_equal(time, grid) or not np.array_equal(inserted, missing):
                raise ValueError("Saved observation slots differ from the declared trading calendar")
        expected_tables, arrays = result_artifacts(time, observed, inserted, settings)
        if set(saved.files) != set(arrays) or not np.array_equal(saved["prepared"], arrays["prepared"], equal_nan=True):
            raise ValueError("Saved imputation differs from recomputation")
    if set(tables) != set(expected_tables):
        raise ValueError("Unexpected imputation report sheets")
    for name, expected in expected_tables.items():
        same_table(tables[name], expected, f"Saved imputation table differs: {name}")
    exported_time, exported_values = read_series_csv(directory / PREPARED_CSV, settings["time_column"],
                                                     settings["value_column"], allow_missing=True)
    if not np.array_equal(exported_time, time) or not np.allclose(exported_values, arrays["prepared"], equal_nan=True,
                                                                rtol=1e-12, atol=1e-12):
        raise ValueError("Prepared CSV differs from recomputation")
