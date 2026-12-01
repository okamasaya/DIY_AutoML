"""Compare the default, expanded and smaller forecast searches on common holdouts."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from diy_automl.series_candidates import ADDITIONAL_METHODS
from scripts.check_kalman_selection import air_passengers, nyc_taxi
from uc_automail import backtest_horizons


def compare(values, *, season, window, transform, profiles):
    rows = {}
    for name, models in profiles.items():
        started = perf_counter()
        result = backtest_horizons(values, season_length=season, window_rows=window, windows=2,
                                   horizons=(1, 3, 5), transform=transform, models=models)
        elapsed = perf_counter() - started
        trials = [trial for fold in result["folds"] for trial in fold.get("model_trials", ())]
        rows[name] = {
            "models": models, "seconds": round(elapsed, 4),
            "selected": [fold["selected"] for fold in result["folds"]],
            "scores": result["aggregate"],
            "trials": {status: sum(row["Status"] == status for row in trials)
                       for status in ("ok", "failed", "unavailable")},
        }
    return {"observations": len(values), "season_length": season, "window_rows": window,
            "transform": transform, "profiles": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--air-passengers", required=True, type=Path, help="R datasets AirPassengers.R source")
    parser.add_argument("--nyc-taxi", required=True, type=Path, help="NAB nyc_taxi.csv source")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    air_raw, taxi_raw = args.air_passengers.read_bytes(), args.nyc_taxi.read_bytes()
    _, air = air_passengers(air_raw)
    _, taxi = nyc_taxi(taxi_raw)
    # Use fourteen consecutive days from the first timestamp for this CPU-budget check.
    taxi = taxi[:14 * 48]
    rng = np.random.default_rng(4201)
    demand = (rng.random(240) < .14) * rng.integers(4, 16, size=240)
    broad_demand = ("kalman", "ar", "trend", "ses", *(key for key in ADDITIONAL_METHODS if key != "sarima"))
    seasonal = {"default": None, "expanded": "expanded", "shortlist": ("seasonal", "ets", "lag_gbr")}
    result = {
        "versions": {"python": platform.python_version(), "platform": platform.system(),
                     **{key: version(key) for key in ("numpy", "scipy", "scikit-learn", "statsmodels")}},
        "horizons": [1, 3, 5], "windows": 2,
        "data": {
            "air_passengers": {"sha256": hashlib.sha256(air_raw).hexdigest(),
                               **compare(air, season=12, window=20, transform="log", profiles=seasonal)},
            "nyc_taxi": {"sha256": hashlib.sha256(taxi_raw).hexdigest(),
                         **compare(taxi, season=48, window=96, transform="identity", profiles=seasonal)},
            "intermittent": compare(demand, season=None, window=30, transform="identity", profiles={
                "default": None, "expanded": broad_demand, "shortlist": ("moving_average", "croston"),
            }),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
