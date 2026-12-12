---
title: "The same interval update helped AirPassengers and hurt household energy"
published: false
description: "A DIY_AutoML backtest that kept the same point forecasts and compared interval width, coverage, and the cost of misses."
tags: python, timeseries, datascience, automl
series: "DIY AutoML Development Notes"
ai_disclosure_level: some_ai
---

Updating prediction intervals put 80 more AirPassengers observations inside their bands. On a household energy series, the same update widened the bands by about 21% and covered 19 fewer observations. Both comparisons used the same point forecasts before and after the update.

I tried this interval update in DIY_AutoML across eight cases. AirPassengers recorded the largest improvement in interval score, and the UCI Appliances Energy Prediction series recorded the largest deterioration. [Eight-case benchmark and settings](https://github.com/okamasaya/DIY_AutoML/blob/50de94873875a99408dfd6d9b7fa489e7519a339/experiments/horizon_wheel_regression/README.md#記事用の比較)

## What the interval score measures

Coverage is the fraction of observations within the prediction interval. The 95% interval score charges the interval's width plus 40 times the distance from an observation outside the interval to the nearest endpoint. Lower is better. I averaged the score over all held-out predictions in each case and compared the percentage change from that case's baseline. [Interval score definition](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

The baseline uses quantiles of signed calibration errors by forecast horizon. The adaptive version puts a band around the point forecast using absolute errors from completed forecast paths. It starts with a higher quantile when few paths are available and can widen the band when recent errors grow. Each update uses observations available at that forecast origin. [Forecasting and interval documentation](https://github.com/okamasaya/DIY_AutoML/blob/50de94873875a99408dfd6d9b7fa489e7519a339/docs/SERIES_FORECAST.md)

![Interval scores and coverage for airline passengers and household energy. The left panel sets each baseline score to 100. The right panel shows baseline coverage with open markers and updated coverage with filled markers.](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/50de94873875a99408dfd6d9b7fa489e7519a339/experiments/horizon_wheel_regression/contrast.png)

| Dataset | Mean interval score | Empirical coverage | Mean interval width |
| --- | ---: | ---: | ---: |
| AirPassengers (thousands of passengers) | 496.72 → 126.81 (**74.5% lower**) | 44/156 → 124/156 | 34.92 → 74.67 |
| Appliances Energy (Wh) | 477.51 → 625.08 (**30.9% higher**) | 8,487/8,865 → 8,468/8,865 | 309.51 → 373.84 |

## AirPassengers covered more of the large misses

The backtest evaluated forecasts at 1, 3, 6, and 12 months across three chronological 24-month holdouts from 1955 through 1960. It built intervals on the log scale and converted them back to passenger counts for evaluation. The update reduced misses above the band from 60 to 5 and misses below it from 52 to 27. The mean interval width more than doubled, and the mean penalty for distance outside the band dropped from 461.80 to 52.14 thousand passengers. Point-forecast RMSE was 18.38 thousand in both versions. The updated bands covered 79.49% of observations. [AirPassengers dataset](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

## The energy bands missed more on the upper side

The energy backtest used only previous readings of the `Appliances` column. It forecast 10 minutes, 1 hour, and 4 hours ahead in three one-week holdouts. Every horizon and holdout selected autoregression, with an overall point-forecast RMSE of 78.83 Wh in both settings. [UCI Appliances Energy Prediction, Candanedo (2017)](https://doi.org/10.24432/C5VC8G)

The update reduced the count below the band from 148 to 35. The count above it grew from 230 to 362, and the mean penalty for distance outside the band rose from 168.00 to 251.24 Wh. Coverage moved from 95.74% to 95.52%. The two tails and the miss distances explain a score increase that is easy to miss when looking only at coverage.

## Reproduce the two comparisons

Install the candidate wheel and run the script from the project checkout. Save `AirPassengers.R` in that directory and extract `energydata_complete.csv` from the UCI archive into the same directory. Use a fresh output path when repeating the experiment. [0.4.1a2 wheel and trial instructions](https://github.com/okamasaya/DIY_AutoML/blob/50de94873875a99408dfd6d9b7fa489e7519a339/PyPI/candidates/0.4.1a2/RELEASE_NOTES.md) · [R source data](https://svn.r-project.org/R/trunk/src/library/datasets/data/AirPassengers.R) · [UCI data archive](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip)

```python
import json
from pathlib import Path

import numpy as np
import pandas as pd
import uc_automail as uc_al

from scripts.check_kalman_selection import air_passengers


def interval_summary(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    with np.load(output / "arrays.npz", allow_pickle=False) as data:
        targets = data["test_origins"][:, None] + manifest["horizons"]
        actual = data["observation"][targets]
        lower, upper = data["auto_lower"], data["auto_upper"]
        width = upper - lower
        outside = np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0)
        return (
            float(np.mean(width + 40 * outside)),
            int(np.count_nonzero(outside == 0)),
            actual.size,
            float(width.mean()),
        )


workspace = Path("runs/adaptive-interval-article")
workspace.mkdir(parents=True)
air_csv = workspace / "air-passengers.csv"
months, passengers = air_passengers(Path("AirPassengers.R").read_bytes())
pd.DataFrame({"Month": months, "Passengers": passengers}).to_csv(air_csv, index=False)

cases = {
    "air-passengers": (
        air_csv,
        dict(time_column="Month", value_column="Passengers", horizons=(1, 3, 6, 12),
             window_rows=24, season_length=12, transform="log", lag_max=12,
             models=("ses", "seasonal", "seasonal_drift", "kalman",
                     "trend", "ar", "ar_anneal", "ar_random")),
    ),
    "appliances-energy": (
        "energydata_complete.csv",
        dict(time_column="date", value_column="Appliances", horizons=(1, 6, 24),
             window_rows=7 * 144, season_length=144, models=("seasonal", "ar", "kalman")),
    ),
}
for name, (csv, settings) in cases.items():
    for method in ("empirical", "adaptive"):
        output = uc_al.backtest_horizons_csv(
            csv, workspace / f"{name}-{method}",
            windows=3, interval_method=method, **settings,
        )
        score, covered, total, width = interval_summary(output)
        print(f"{name} {method}: score={score:.2f}, covered={covered}/{total}, width={width:.2f}")
```

The workbook's `Aggregate` sheet reports RMSE, coverage, and width by horizon. `Window_Diagnostics` records the direction of misses, and the adaptive setting adds `Interval_Evidence` with the number of completed paths used at each origin.

The next experiment will measure how much the candidate set can shrink while preserving holdout accuracy. I will start with last-value and seasonal naive forecasts, then measure the accuracy and runtime changes when adding autoregression or Kalman models. Interval updates will be evaluated with the point forecasts held fixed. [Experiment records and follow-up plan](https://github.com/okamasaya/DIY_AutoML/blob/50de94873875a99408dfd6d9b7fa489e7519a339/experiments/horizon_wheel_regression/ARTICLE_DRAFT.md#次に検証すること)

## Takeaways

The interval update reduced large misses for AirPassengers and increased upper-side misses in the household-energy example. Keep the point forecasts fixed when comparing interval rules, and save coverage, width, the direction of misses, and the amount of evidence at each forecast origin.

This English draft was prepared with AI assistance. Its reported values were checked against the saved experiments.
