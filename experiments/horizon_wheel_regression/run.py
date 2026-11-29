"""Compare installed UC_AutoMaiL wheels on four archived time-series backtests."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = {
    "air-passengers": "runs/series-horizons-backtest/air-passengers",
    "kioxia": "runs/series-horizons-backtest/kioxia",
    "stable": "runs/failure-cases-inputs/series/stable",
    "level-shift": "runs/failure-cases-inputs/series/level-shift",
}
OPTIONS = {
    "default": {},
    "adaptive": {"interval_method": "adaptive"},
    "tolerance": {"selection_tolerance": .02},
    "both": {"interval_method": "adaptive", "selection_tolerance": .02},
}
ENVIRONMENT = """
import importlib.metadata as metadata
import inspect
import json
import sys
from pathlib import Path
import uc_automail as uc_al

assert Path(uc_al.__file__).is_relative_to(sys.prefix), uc_al.__file__
assert metadata.version('uc-automail') == uc_al.__version__
print(json.dumps({
    'version': uc_al.__version__,
    'python': sys.version.split()[0],
    'dependencies': {name: metadata.version(name) for name in (
        'numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl', 'openpyxl', 'matplotlib',
    )},
    'policy_options': [name for name in ('interval_method', 'selection_tolerance')
                       if name in inspect.signature(uc_al.backtest_horizons_csv).parameters],
}))
"""
BACKTEST = """
import json
import sys
from uc_automail import backtest_horizons_csv
from diy_automl.validation import validate

path, settings = sys.argv[1:]
backtest_horizons_csv(output=path, **json.loads(settings))
validate(path, 26)
"""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def installed(python, code, *args):
    return subprocess.check_output([str(python), "-I", "-X", "utf8", "-c", code, *args], cwd=ROOT, text=True)


def manifest(folder):
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def compare_arrays(expected, actual):
    maximum = 0.
    total = 0
    with np.load(expected / "arrays.npz", allow_pickle=False) as before, np.load(
        actual / "arrays.npz", allow_pickle=False,
    ) as after:
        if set(before.files) != set(after.files):
            raise ValueError(f"Different arrays in {expected} and {actual}")
        for name in before.files:
            first, second = before[name], after[name]
            if first.dtype.kind in "f":
                np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-12, err_msg=name)
                maximum = max(maximum, float(np.max(np.abs(first - second), initial=0)))
                total += first.size
            else:
                np.testing.assert_array_equal(first, second, err_msg=name)
        count = len(before.files)
    if manifest(expected)["selected_by_window"] != manifest(actual)["selected_by_window"]:
        raise ValueError(f"Selected models differ in {expected} and {actual}")
    return {"arrays_checked": count, "float_values_checked": total, "max_absolute_difference": maximum}


def results(folder):
    workbook = folder / "report.xlsx"
    scores = pd.read_excel(workbook, sheet_name="Aggregate")
    report = manifest(folder)
    data = {
        "selected_by_window": report["selected_by_window"],
        "auto": [
            {"step": int(row["Step"]), "rmse": float(row["RMSE"]),
             "covered": int(row["Covered"]), "rows": int(row["Rows"]),
             "mean_width": float(row["Mean interval width"])}
            for row in scores.loc[scores["Model"].eq("auto")].to_dict("records")
        ],
    }
    if "Selection_Band" in report["sheets"]:
        band = pd.read_excel(workbook, sheet_name="Selection_Band")
        data["selection_status_counts"] = band["Status"].value_counts().to_dict()
    if "Interval_Evidence" in report["sheets"]:
        interval = pd.read_excel(workbook, sheet_name="Interval_Evidence")
        data["completed_paths_range"] = [int(interval["Completed paths"].min()),
                                         int(interval["Completed paths"].max())]
    return data


def replay(python, output, configuration, options):
    settings = {key: value for key, value in configuration.items() if key != "backtest"}
    settings["csv"] = str(ROOT / Path(settings["csv"].replace("\\", "/")))
    installed(python, BACKTEST, str(output), json.dumps(settings | configuration["backtest"] | options))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous-python", "current-python", "previous-wheel", "current-wheel", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()
    environments = {}
    for name, python, wheel in (("previous", args.previous_python, args.previous_wheel),
                                ("current", args.current_python, args.current_wheel)):
        environments[name] = json.loads(installed(python, ENVIRONMENT)) | {
            "wheel_filename": wheel.name, "wheel_sha256": digest(wheel),
        }
    old, new = environments["previous"], environments["current"]
    if old["python"] != new["python"] or old["dependencies"] != new["dependencies"]:
        raise ValueError("Use identical Python and runtime dependencies for both wheels")
    if old["policy_options"] or set(new["policy_options"]) != {"interval_method", "selection_tolerance"}:
        raise ValueError("Expected the wheels from before and after the optional policies were added")

    args.output.mkdir(parents=True)
    comparisons = {}
    for case, relative in ARCHIVES.items():
        archive = ROOT / relative
        archived = manifest(archive)
        source = ROOT / Path(archived["settings"]["csv"].replace("\\", "/"))
        if digest(source) != archived["input_sha256"] or digest(archive / "arrays.npz") != archived["artifacts"]["arrays.npz"]:
            raise ValueError(f"Archived input or arrays differ for {case}")

        case_dir = args.output / case
        previous = case_dir / "previous"
        replay(args.previous_python, previous, archived["settings"], {})
        configurations = {}
        for name, options in OPTIONS.items():
            output = case_dir / name
            replay(args.current_python, output, archived["settings"], options)
            configurations[name] = results(output)
        comparisons[case] = {
            "archived_report": relative,
            "source_sha256": archived["input_sha256"],
            "archived_arrays_sha256": archived["artifacts"]["arrays.npz"],
            "settings": archived["settings"]["backtest"],
            "archive_vs_previous": compare_arrays(archive, previous),
            "previous_vs_current_default": compare_arrays(previous, case_dir / "default"),
            "current": configurations,
        }
        print(f"{case}: retained the archive's default forecasts and evaluated both options.", flush=True)

    report = {"environments": environments, "options": OPTIONS, "cases": comparisons}
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
