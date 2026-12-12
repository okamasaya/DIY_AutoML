---
title: "A better forecast can still have a poorly calibrated interval"
published: false
description: "What three chronological holdouts and three trajectory examples taught us about point error, coverage, and reference data."
tags: python, timeseries, datascience, robotics
series: "DIY AutoML Development Notes"
ai_disclosure_level: some_ai
---

For three-month-ahead AirPassengers forecasts, DIY_AutoML's selected model brought holdout RMSE down from **80.17 to 16.88 thousand passengers** relative to using the last observation. Its nominal 95% prediction interval covered **9 of 39 observations**. The point forecasts improved, and the intervals still missed most observations in these holdouts.

This is a development note on evaluating decisions in DIY_AutoML. The trajectory experiments and the forecasting example each expose a different question to ask when reading a promising score.

## Check which side missed

The backtest used the last 72 months of AirPassengers as three 24-month holdouts. Before each holdout, the workflow split the available history into fitting, model selection, and interval calibration. It evaluated forecasts at 1, 3, 6, and 12 months ahead using the same 13 origins per holdout. All three periods selected a growth-adjusted seasonal naive forecast at three months. It starts with the corresponding month from the previous year and applies a growth factor estimated on the fitting data. [AirPassengers dataset](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html) · [Rolling-origin evaluation](https://otexts.com/fpp3/toolbox.html#sec-tscv)

| Holdout | Below the interval | Within the interval | Above the interval |
| --- | ---: | ---: | ---: |
| 1955–1956 | 0 | 0 | 13 |
| 1957–1958 | 12 | 1 | 0 |
| 1959–1960 | 1 | 8 | 4 |

![Three-month AirPassengers forecasts. The top panel compares RMSE. The bottom panel counts observations below, within, and above the interval in each holdout.](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/ff786d34f5b6e16a407db0e544232b5652189dab/images/diy-automl/airpassengers-interval-diagnostics.png)

The direction flipped between the first two holdouts. The first interval calibration used just seven origins at this horizon. We held the point forecasts fixed and tried an interval based on the 95th percentile of absolute log residuals from calibration. It covered 34 of 39 observations, and the mean width grew from 36.12 to 72.62 thousand passengers. That is a sensitivity check on the same holdouts. A comparison on a fresh period would test whether the trade-off carries over.

## Check the reference and the conditions

**Deep Discoverer.** An ascent replay imposed a five-second observation delay. Using the delayed readings at arrival reduced 3D position RMSE from 8.41 to 4.10 m across 100 delayed test times. Depth RMSE rose from 0.78 to 2.17 m, and coverage of the nominal 95% position ellipsoid fell from 73% to 10%. The reference was an interpolated public track. [NOAA dive data](https://www.ncei.noaa.gov/waf/okeanos-rov-cruises/ex2502/)

**Hayabusa.** In a 36-minute descent rehearsal, the SPK-derived estimate stayed within about 0.10 m of its coast reference. The median separation between the SPK and LIDAR CDR reconstructions was 5.14 m. The propellant-equivalent estimate also changed with the reconstruction, from 0.060 to 0.137 g. The products share some underlying observations, so the difference measures sensitivity to the reference product. Actual consumption would require corresponding maneuver records. [Experiment and reproduction notes](https://github.com/okamasaya/DIY_AutoML/blob/42cbc09b8dc81e0daf2c63c5c949eb2c1a97f648/experiments/hayabusa_itokawa/README.md)

![Hayabusa descent over 36 minutes. The right panel shows the distance of each reconstructed trajectory from a coast reference derived from the NASA SPK.](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/036023a262d393ed608c217284328a440943eae9/images/diy-automl/hayabusa-reconstruction-comparison.png)

**KITTI sequence 02.** Checking the calibration ranges of speed and yaw rate separately allowed a correction on 24 of 24 increments. Checking for nearby combinations of both allowed it on 3 of 24. Horizontal RMSE over roughly two-second windows was 80.7 cm with the separate ranges, 24.7 cm with the joint check, and 21.5 cm without correction. The joint check reduced the increase in error on this segment. [KITTI Odometry benchmark](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

## Run the diagnostics on the development version

Use UC_AutoMaiL from the project checkout. Put the 144 monthly observations in `air-passengers.csv` with the columns `Month,Passengers` and months in increasing order starting at `1949-01`. The example uses the candidate settings from the paper. [R dataset source](https://svn.r-project.org/R/trunk/src/library/datasets/data/AirPassengers.R) · [DIY_AutoML repository](https://github.com/okamasaya/DIY_AutoML)

```python
import uc_automail as uc_al

output = uc_al.backtest_horizons_csv(
    "air-passengers.csv", "runs/air-passengers",
    time_column="Month", value_column="Passengers",
    horizons=(1, 3, 6, 12), window_rows=24, windows=3,
    season_length=12, transform="log", lag_max=12,
    models=("ses", "seasonal", "seasonal_drift", "kalman",
            "trend", "ar", "ar_anneal", "ar_random"),
)
print(output / "report.xlsx")
```

`Window_Diagnostics` shows the selected model's holdout RMSE difference from the last-observation baseline, signed forecast error, and counts below and above the interval. `Aggregate` shows pooled errors, coverage, and average width per horizon. When human decisions affect a series, the availability time of an input belongs in the experiment record alongside the time it describes.

The next case is one historical ISS reboost. We will check whether the planned orbit and a tracking-based reconstruction can be aligned for the same event. Where the records support an equivalent velocity change and identify the spacecraft mass and effective specific impulse, the evaluation can report a propellant-equivalent estimate. [NASA's description of the ISS orbit products](https://www.nasa.gov/general/spaceflight-nasa-gov-has-been-retired/) · [Full paper and reproduction notes](https://github.com/okamasaya/DIY_AutoML/tree/main/docs/papers/DIY_AutoML_Evaluation_Synthesis_20261129)

## Takeaways

Read point error, coverage, and interval width by horizon, with separate counts for upper and lower misses. For a trajectory, also record when each observation became available and how the reference track was produced.

This English draft was prepared with AI assistance from the project's experiment records.
