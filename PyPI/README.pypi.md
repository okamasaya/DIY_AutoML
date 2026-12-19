# UC_AutoMaiL

UC_AutoMaiL is a Python package for comparing machine learning models and evaluating the uncertainty of their scores. Its CLI edition (formerly DS) includes command-line tools and a Python API. It saves data checks, evaluation splits, model selection, predictions, held-out scores, and their uncertainty in files you can inspect after a run.

## Try the beta

Use Python 3.12 or later and activate a fresh virtual environment. Install the beta and its dependencies from PyPI. [Release notes and distribution files](https://github.com/okamasaya/DIY_AutoML/blob/main/PyPI/README.md)

```sh
python -m pip install "uc-automail==0.4.1b4"
python -m pip check
uc-automail --version
uc-automail --help
```

Import the public Python API as `uc_automail`.

```python
import uc_automail as uc_al

print(uc_al.__version__)
```

To try classification, download the [Iris sample CSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/iris.csv) and save it as `iris.csv`.

```sh
uc-automail audit-data --csv iris.csv --target target --output runs/iris-audit
uc-automail select --csv iris.csv --target target --progress both --output runs/iris-select
uc-automail report --run runs/iris-select --charts detail --output runs/iris-report
```

Open `runs/iris-report/report_with_figures.xlsx` for the comparison, held-out scores, and charts of cross-validation scores and progress. The `Progress` sheet and `progress.jsonl` retain events from model selection. `arrays.npz` stores the splits and predictions, and `manifest.json` records the settings and file hashes. Choose new output paths when repeating commands.

The beta reports duplicate records, equal numerical predictor rows, conflicting labels, and repeated identifiers when the group column is specified. Review these warnings in the CLI, the Excel Summary, and the manifest. Use `--group-column` or `--time-column` when the evaluation unit requires grouped or chronological splits. The reported classification intervals are conditional on the fitting and evaluation procedure. Review feature availability at the prediction time and the consistency of training and deployment data.

For supervised classification, `select` accepts per-model tree depth limits such as `--decision-tree-max-depth 3` and CPU controls such as `--cpu-threads 2 --forest-jobs 2`. To prepare a smaller dataset, `extract-data --source iris.csv --recipe columns.json --output runs/iris-extract` reads an ordered `columns` array and an optional `format` from JSON. CSV is the default. Install `uc-automail[storage]` for Parquet and DuckDB input or output.

The base install includes tabular evaluation, Excel reports, state estimation, and graph node classification. The `storage` extra adds Parquet and DuckDB support. Use the `dl` extra for TensorFlow, `dl-torch` for PyTorch, or `dl-both` to compare them with `uc-automail compare-dl-backends`. The pinned TensorFlow 2.20.0 dependencies (`dl` and `dl-both`) support Python 3.12 and 3.13 for this package. On Python 3.14, use `dl-torch` for PyTorch. The Japanese Windows preview uses Tcl/Tk and a desktop display.

## Backtest a time series

Compare several forecast steps over chronological holdouts. This example uses a synthetic series with a four-observation cycle.

```python
import numpy as np
import pandas as pd
import uc_automail as uc_al

values = np.tile([10., 20., 30., 40.], 40)
pd.DataFrame({"step": np.arange(len(values)), "value": values}).to_csv("series.csv", index=False)
output = uc_al.backtest_horizons_csv(
    "series.csv", "runs/series-demo",
    time_column="step", value_column="value",
    horizons=(1, 3, 5), window_rows=24, windows=3,
    models=("seasonal", "kalman"), season_length=4,
    interval_method="adaptive", selection_tolerance=0.02,
)
print(output / "report.xlsx")
```

`Aggregate` reports RMSE, empirical coverage, and mean interval width by forecast step. With `interval_method="adaptive"`, `Interval_Evidence` records the completed forecast paths used for calibration. `selection_tolerance=0.02` adds the `Selection_Band` sheet with a 2% relative RMSE tolerance, the retained candidates, and the selected model. Coverage changed in both directions in the release benchmarks. [Time-series reference and evaluation results](https://github.com/okamasaya/DIY_AutoML/blob/main/docs/SERIES_FORECAST.md)

The one-step `forecast-series` and `backtest-series` commands use finite-sample-adjusted signed-residual order statistics. The correction can widen intervals to improve coverage while retaining the point forecasts of each model. Fewer than 39 calibration rows use the observed residual minimum and maximum; nominal 95% coverage cannot be assured. Time dependence and distribution changes may affect coverage. These commands warn when a point forecast lies outside its reported interval. Signed-residual calibration can shift the interval because of systematic forecast errors; review calibration and input changes when this warning is present.

The `seasonal_drift` candidate uses a value from the previous cycle. It may adapt slowly to sudden changes in level or units. Specify candidate models with `--models` and compare the results. Install `uc-automail[forecast]` for the additional statsmodels-based candidates. When `compare-dl-backends` or a forecasting candidate requires a missing extra, the CLI displays installation guidance and exits with code 2.

Use `impute-series` to fill short gaps between observations with linear, shape-preserving cubic, or regression interpolation. The output includes the prepared CSV and an Excel report that records observed, filled, and unresolved values. To estimate future probabilities for observed categorical states, use `forecast-markov`. It counts transitions between consecutive observed states and compares forecasts with a persistence baseline on a chronological holdout. Install `uc-automail[trading-calendar]` to use the Tokyo Stock Exchange schedule with `--calendar XTKS`. [Gap handling and Markov forecasts](https://github.com/okamasaya/DIY_AutoML/blob/main/docs/SERIES_FORECAST.md)

## State estimation and coordinates

For streaming observations, construct an EKF once and pass one observation vector at a time. This example uses a one-dimensional state and a known increment at each step.

```python
import uc_automail as uc_al

settings = dict(
    initial_mean=[0.0], initial_covariance=[[1.0]],
    transition=lambda state, step, control: state + control,
    transition_jacobian=lambda state, step, control: [[1.0]],
    measurement=lambda state, step: state,
    measurement_jacobian=lambda state, step: [[1.0]],
    process_covariance=[[0.01]], observation_covariance=[[0.1]],
)
observations = [[1.1], [2.0], [float("nan")], [3.9]]
tracker = uc_al.ExtendedKalmanFilter(**settings)
for observation in observations:
    estimate = tracker.step(observation, control=1.0)
    print(estimate["filtered"])

batch = uc_al.extended_kalman_filter(observations, controls=[1.0] * len(observations), **settings)
diagnostics = uc_al.filter_diagnostics(batch, observations, max_lag=2)
print(diagnostics["autocorrelation_pairs"], diagnostics["ljung_box_status"])
```

Use `UnscentedKalmanFilter.step()` for a streaming UKF, or `unscented_kalman_filter()` for a batch. Both support control inputs and the `alpha`, `beta`, and `kappa` sigma-point parameters. The streaming EKF also lets you inspect the current mean and covariance, reset the filter, and override the process and observation covariance for an individual step.

`filter_diagnostics` accepts either EKF or UKF batch output. It reports normalized innovations, NIS, autocorrelations, and a per-channel Ljung–Box status. It can group observation pairs by elapsed time and run a permutation test that preserves the observation schedule and missing values. When the true state is available, `uc_al.evaluate_filter_consistency(truth, result)` returns pull summaries and NEES. Reported covariance reflects the transition and measurement models and the supplied noise covariances. [State-estimation guide](https://github.com/okamasaya/DIY_AutoML/blob/main/docs/UNCERTAINTY_DESIGN.md)

`uc_automail.physics` provides geodetic, ECEF, and ENU coordinate transforms and a weighted least-squares pseudorange solver.

```python
from uc_automail import physics

reference = [36.1, 140.08, 45.0]  # latitude and longitude in degrees, ellipsoidal height in meters
ecef_m = physics.geodetic_to_ecef(reference, ellipsoid=physics.GRS80)
print(physics.ecef_to_geodetic(ecef_m, ellipsoid=physics.GRS80))
```

`fit_linear_constraints` supports exact and uncertain linear equalities. It rescales constraint rows internally and returns the residuals and their standard deviations in the supplied units. Constraints with numerically rank-deficient residual covariance raise an explicit input error.

## Known beta limitations

- The tabular classification commands require complete numeric predictors. Use the data audit to identify input issues before fitting.
- Chronological classification reports holdout point scores; its temporal uncertainty intervals are pending.
- Precision bootstrap intervals may have lower than nominal coverage when some classes receive few predictions. Review per-class test and predicted support alongside the intervals.
- `audit-data` and `select` do not automatically detect data leakage, such as features derived from the target or unavailable at prediction time. Review the data's origin and prediction time. Duplicate and group warnings support that review.
- Forecasts use an ordered series of finite observations. The imputation workflow handles specified short gaps and records unresolved observations.

The [published synthetic validation samples](https://github.com/okamasaya/DIY_AutoML/tree/main/data/samples/uc_al) include inputs, reference values, submitted predictions and scoring procedures.

Install the `uc-automail` distribution for both current and older DIY AutoML examples. It provides the `uc_automail` import and `uc-automail` command, along with the `diy_automl` import and `diy-automl` command used in older examples. The UC_AutoMaiL Python package is available under the MIT License. [License and scope](https://github.com/okamasaya/DIY_AutoML/blob/main/LICENSE)

[English documentation](https://github.com/okamasaya/DIY_AutoML/blob/main/README.en.md) · [Iris walkthrough](https://dev.to/masaya_oka/audit-an-iris-csv-before-ranking-five-classifiers-457) · [Forecasting examples](https://dev.to/masaya_oka/when-should-you-keep-a-kalman-filter-three-forecasting-checks-a64) · [Report an issue](https://github.com/okamasaya/DIY_AutoML/issues)
