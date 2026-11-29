"""Export compact comparisons from the saved forecast and Deep Discoverer runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diy_automl.reporting import file_sha256
from diy_automl.validation import validate


def forecast_rows(directory):
    manifest = validate(directory, 26)
    report = directory / "report.xlsx"
    tables = pd.read_excel(report, sheet_name=["Forecasts", "Window_Diagnostics"], dtype={"Origin": str, "Time": str})
    forecasts = tables["Forecasts"].drop(columns="Model")
    methods = tables["Forecasts"]["Model"]
    keys = ["Window", "Step", "Origin", "Time", "Observed"]
    baseline = forecasts.loc[methods.eq("last"), keys + ["Forecast"]].rename(columns={"Forecast": "last_forecast"})
    summary = tables["Window_Diagnostics"]
    rows = forecasts.loc[methods.eq("auto")].merge(baseline, on=keys, validate="one_to_one")
    if len(rows) != len(baseline):
        raise ValueError(f"Different forecast origins in {directory.name}")
    rows = rows.merge(summary[["Window", "Step", "Selected model", "Calibration origins"]],
                      on=["Window", "Step"], how="left", validate="many_to_one")
    if rows["Selected model"].isna().any():
        raise ValueError(f"Missing model choice in {directory.name}")
    rows["interval_status"] = np.select(
        [rows["Observed"] < rows["Lower"], rows["Observed"] > rows["Upper"]],
        ["below", "above"], default="within",
    )
    rows = rows.rename(columns={"Window": "window", "Step": "step", "Origin": "origin", "Time": "target",
                                "Observed": "observed", "Forecast": "selected_forecast", "Lower": "lower", "Upper": "upper",
                                "Selected model": "selected_model", "Calibration origins": "calibration_origins"})
    columns = ["window", "step", "origin", "target", "selected_model", "calibration_origins", "observed",
               "selected_forecast", "last_forecast", "lower", "upper", "interval_status"]
    source = {"input_sha256": manifest["input_sha256"], "artifacts": manifest["artifacts"],
              "package_version": manifest["version"], "backtest": manifest["settings"]["backtest"]}
    return rows[columns], source


def delay_rows(directory):
    trace = directory / "trace.csv"
    result = directory / "results.json"
    observations = pd.read_csv(trace, float_precision="round_trip")
    scored = observations["delay"] & observations["scored_second"].ge(0)
    columns = ["timestamp_utc", "segment", "scored_second", "reference_east", "reference_north", "reference_depth"]
    for method in ("keep_timestamps", "use_stale"):
        columns.append(f"{method}_packet_age_s")
        columns.extend(f"{method}_{axis}{suffix}" for axis in ("east", "north", "depth") for suffix in ("", "_sd"))
    summary = json.loads(result.read_text(encoding="utf-8"))
    return observations.loc[scored, columns], {"trace_sha256": file_sha256(trace), "results_sha256": file_sha256(result),
                                              "package_version": summary["version"], "input": summary["source"],
                                              "packet_delay_seconds": summary["packet_delay_seconds"]}


def export(series_reports, deep_replay, output):
    records = {f"{name}.csv": forecast_rows(series_reports / name) for name in ("air-passengers", "stable", "level-shift")}
    records["deep-discoverer-delay.csv"] = delay_rows(deep_replay)
    output.mkdir(parents=True, exist_ok=False)
    provenance = {}
    for name, (rows, source) in records.items():
        path = output / name
        rows.to_csv(path, index=False, lineterminator="\n")
        provenance[name] = {"rows": len(rows), "csv_sha256": file_sha256(path), "source": source}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series-reports", type=Path, required=True)
    parser.add_argument("--deep-replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.series_reports, args.deep_replay, args.output)
