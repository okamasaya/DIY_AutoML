"""Read a scheduled state series and save reproducible Markov forecasts."""

from importlib.metadata import version
from pathlib import Path
import re

import numpy as np
import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from .reporting import fail, file_sha256, prepare, save, summary
from .series_calendar import MAX_EXCEL_ROWS, expected_grid
from .series_forecast_workflow import check_time_labels, read_series_columns
from .series_markov import DEFAULT_HORIZONS, forecast_markov


SCHEMA = 28
STATE_COLUMNS = ("State", "From state", "To state", "Origin state", "Actual state")
TEXT_COLUMNS = (*STATE_COLUMNS, "Time", "Origin", "Target")


def scheduled_states(time, states, frequency, calendar):
    if frequency is not None or calendar is not None:
        return expected_grid(time, states, frequency, calendar=calendar, missing="")
    if not all(re.fullmatch(r"[+-]?[0-9]+", label) for label in time):
        raise ValueError("Use --frequency or --calendar for ISO timestamps, or use integer observation slots")
    steps = [int(label) for label in time]
    length = steps[-1] - steps[0] + 1
    if length > MAX_EXCEL_ROWS:
        raise ValueError("The expected observation grid would exceed the Excel row limit")
    locations = np.asarray([step - steps[0] for step in steps], dtype=int)
    labels = [str(step) for step in range(steps[0], steps[-1] + 1)]
    for location, label in zip(locations, time, strict=True):
        labels[location] = label
    grid = np.full(length, "", dtype=object)
    grid[locations] = states
    inserted = np.ones(length, dtype=bool)
    inserted[locations] = False
    return np.asarray(labels, dtype=str), grid, inserted


def transition_table(fit_name, fit, states):
    names = states[fit["known"]]
    counts = fit["counts"]
    return pd.DataFrame({
        "Fit": fit_name, "From state": np.repeat(names, len(names)), "To state": np.tile(names, len(names)),
        "Count": counts.ravel(), "Probability": fit["probabilities"].ravel(),
        "Outgoing count": np.repeat(counts.sum(axis=1), len(names)),
        "Persistence fallback": np.repeat(counts.sum(axis=1) == 0, len(names)),
    })


def evaluation_tables(time, result):
    scores, backtests = [], []
    for step, rows in zip(result["horizons"], result["backtests"], strict=True):
        origins, targets = rows["origins"], rows["targets"]
        markov, persistence = rows["markov_brier"], rows["persistence_brier"]
        scores.append({
            "Horizon": step, "Candidates": rows["candidates"], "Missing endpoint": rows["missing_endpoints"],
            "Unseen origin": rows["unseen_origins"], "Evaluated": len(targets),
            "Unseen target among evaluated": int(rows["unseen_targets"].sum()),
            "Markov Brier": markov.mean() if len(targets) else np.nan,
            "Persistence Brier": persistence.mean() if len(targets) else np.nan,
        })
        labels, codes = result["states"], result["codes"]
        backtests.append(pd.DataFrame({
            "Horizon": step, "Origin": time[origins], "Target": time[targets],
            "Origin state": labels[codes[origins]], "Actual state": labels[codes[targets]],
            "Unseen target": rows["unseen_targets"], "Markov probability of actual": rows["markov_probability"],
            "Persistence probability of actual": rows["persistence_probability"],
            "Markov Brier": markov, "Persistence Brier": persistence,
        }))
    return pd.DataFrame(scores), pd.concat(backtests, ignore_index=True)


def result_artifacts(time, states, inserted, settings):
    result = forecast_markov(states, horizons=settings["horizons"], holdout_rows=settings["holdout_rows"])
    labels, codes = result["states"], result["codes"]
    for label in labels:
        if len(label) > 32_767 or ILLEGAL_CHARACTERS_RE.search(label) or any(c in label for c in "\ufffe\uffff"):
            raise ValueError("State labels must use characters and lengths supported by Excel")
    holdout_start, origin = result["holdout_start"], result["origin"]
    training, fitted = result["training"], result["fitted"]
    if (len(time) > MAX_EXCEL_ROWS or result["forecast"].size > MAX_EXCEL_ROWS
            or sum(len(rows["targets"]) for rows in result["backtests"]) > MAX_EXCEL_ROWS):
        raise ValueError("The report would exceed the Excel row limit; reduce the series or the number of horizons")
    scores, backtest = evaluation_tables(time, result)
    observed = codes >= 0
    observations = np.full(len(time), np.nan, dtype=object)
    observations[observed] = labels[codes[observed]]
    forecast = pd.DataFrame({
        "Origin": time[origin], "Origin state": labels[codes[origin]],
        "Horizon": np.repeat(result["horizons"], len(labels)),
        "State": np.tile(labels, len(result["horizons"])), "Probability": result["forecast"].ravel(),
    })
    sheets = {
        "Summary": summary([
            ("Model", "First-order Markov chain"),
            ("Schedule", settings["calendar"] or settings["frequency"] or "Integer observation slots"),
            ("Training slots", holdout_start), ("Holdout slots", len(time) - holdout_start),
            ("Missing states", int((~observed).sum())), ("Inserted slots", int(inserted.sum())),
            ("Training transitions", int(training["counts"].sum())),
            ("All observed transitions", int(fitted["counts"].sum())),
            ("Trailing slots after forecast origin", len(time) - origin - 1),
            ("Score", "Multiclass Brier score (0 to 2; lower is better)"),
        ]),
        "Transitions": pd.concat([transition_table("Training", training, labels),
                                  transition_table("All observations", fitted, labels)], ignore_index=True),
        "Scores": scores, "Backtest": backtest, "Next_Forecast": forecast,
        "Observations": pd.DataFrame({"Time": time, "State": observations, "Inserted slot": inserted,
                                      "Split": np.where(np.arange(len(time)) < holdout_start, "Training", "Holdout")}),
    }
    arrays = {"time": time, "states": labels, "codes": codes, "inserted": inserted, "forecast": result["forecast"],
              "training_counts": training["counts"], "all_counts": fitted["counts"], "training_states": training["known"]}
    return sheets, arrays


def forecast_markov_csv(csv, output, *, time_column, state_column, horizons=DEFAULT_HORIZONS,
                        holdout_rows=None, frequency=None, calendar=None):
    """Summarize observed transitions, holdout scores, and future state probabilities."""
    source = Path(csv)
    digest = file_sha256(source)
    time, states = read_series_columns(source, time_column, state_column)
    time, states, inserted = scheduled_states(time, np.asarray(states, dtype=object), frequency, calendar)
    settings = {"csv": str(source), "time_column": time_column, "state_column": state_column,
                "horizons": tuple(horizons), "holdout_rows": holdout_rows, "frequency": frequency, "calendar": calendar}
    sheets, arrays = result_artifacts(time, states, inserted, settings)
    directory, manifest = prepare(output, SCHEMA, settings)
    try:
        if manifest["input_sha256"] != digest:
            raise ValueError("The source CSV changed while being read or evaluated")
        if calendar is not None:
            manifest["dependencies"]["exchange-calendars"] = version("exchange-calendars")
        return save(directory, manifest, sheets, arrays, literal_columns=STATE_COLUMNS)
    except Exception as error:
        fail(directory, manifest, error)
        raise


def validate_markov_result(directory, manifest, tables):
    from .ul_subsample_validation import same_table

    settings = manifest["settings"]
    with np.load(directory / "arrays.npz", allow_pickle=False) as saved:
        time, labels, codes, inserted = (saved[name] for name in ("time", "states", "codes", "inserted"))
        if (time.ndim != 1 or len(time) < 3 or time.dtype.kind != "U" or labels.ndim != 1 or labels.dtype.kind != "U"
                or time.shape != codes.shape or codes.dtype.kind != "i" or (codes < -1).any()
                or (codes >= len(labels)).any() or time.shape != inserted.shape or inserted.dtype.kind != "b"
                or (codes[inserted] != -1).any() or inserted[[0, -1]].any()):
            raise ValueError("Invalid saved Markov observation slots")
        check_time_labels(time)
        states = np.append(labels.astype(object), "")[codes]
        grid, _, missing = scheduled_states(time[~inserted], states[~inserted], settings["frequency"], settings["calendar"])
        if not np.array_equal(time, grid) or not np.array_equal(inserted, missing):
            raise ValueError("Saved observation slots differ from the declared schedule")
        expected, arrays = result_artifacts(time, states, inserted, settings)
        if (set(saved.files) != set(arrays) or any(not np.array_equal(saved[name], values)
                for name, values in arrays.items() if name != "forecast")
                or saved["forecast"].shape != arrays["forecast"].shape
                or not np.allclose(saved["forecast"], arrays["forecast"], rtol=1e-12, atol=1e-12)):
            raise ValueError("Saved Markov arrays differ from recomputation")
    if set(tables) != set(expected):
        raise ValueError("Unexpected Markov report sheets")
    for name, frame in expected.items():
        same_table(tables[name], frame, f"Saved Markov table differs: {name}")
