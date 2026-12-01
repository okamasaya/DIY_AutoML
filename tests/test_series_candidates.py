"""Regression tests for the extended forecast candidates and report integration."""

import numpy as np
import pandas as pd
import pytest

import uc_automail as uc_al
from diy_automl.series_backtest_workflow import HORIZON_SCHEMA, SCHEMA as BACKTEST_SCHEMA
from diy_automl.series_candidates import state_space_paths
from diy_automl.series_forecast_workflow import SCHEMA as FORECAST_SCHEMA
from diy_automl.series_horizons_workflow import SCHEMA as HORIZONS_SCHEMA
from diy_automl.sl_compute import limit_sl_threads
from diy_automl.validation import validate


def seasonal_series():
    rng = np.random.default_rng(400)
    time = np.arange(160)
    season = np.array([2, 0, -4, 3, 4, 5, -4, -1])
    return 40 + .2 * time + season[time % len(season)] + rng.normal(size=len(time))


def test_expanded_paths_share_origins_and_use_only_observations_available_at_the_origin():
    pytest.importorskip("statsmodels")
    observed = seasonal_series()
    options = {"holdout_rows": 24, "season_length": 8, "models": "expanded"}
    result = uc_al.forecast_horizons(observed, horizons=(1, 3, 5), **options)
    changed = observed.copy()
    origin_number = 5
    changed[result["test_origins"][origin_number] + 1:] += 100.
    replay = uc_al.forecast_horizons(changed, horizons=(1, 3, 5), **options)
    single = uc_al.forecast_series(observed, **options)
    methods = {"moving_average", "ma", "arma", "arima", "sarima", "ets", "theta", "lag_gbr"}
    assert methods.issubset(result["models"])
    assert result["selected"] == replay["selected"] and result["model_trials"] == replay["model_trials"]
    assert len(result["test_origins"]) == 20
    for method in methods:
        forecasts = result["forecasts"][method]["forecast"]
        assert np.isfinite(forecasts).all()
        np.testing.assert_allclose(forecasts[:-1, 0], single["forecasts"][method]["forecast"][result["test_origins"] + 1])
        np.testing.assert_allclose(forecasts[:origin_number + 1], replay["forecasts"][method]["forecast"][:origin_number + 1])


@pytest.mark.parametrize("method", ["sarima", "ets"])
def test_fixed_state_paths_match_statsmodels_forecasts(method):
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    observed = seasonal_series()
    fit_end = 68
    origins, steps = np.array([67, 95, 159]), np.array([1, 2, 5, 9])
    prefix = observed[:fit_end]
    offset, scale = prefix.mean(), prefix.std()
    standardized = (observed - offset) / scale
    with limit_sl_threads({"cpu_threads": 1}):
        if method == "sarima":
            model = SARIMAX(standardized[:fit_end], order=(0, 0, 1), seasonal_order=(0, 1, 1, 8))
        else:
            model = ExponentialSmoothing(standardized[:fit_end], trend=True, damped_trend=True, seasonal=8)
        fitted = model.fit(disp=False, maxiter=120, cov_type="none")
        reference = np.array([
            model.clone(standardized[:origin + 1]).filter(fitted.params).forecast(int(steps[-1]))[steps - 1]
            for origin in origins
        ])
    actual = state_space_paths(fitted, offset, scale, observed, origins, steps)
    np.testing.assert_allclose(actual, reference * scale + offset, rtol=1e-12, atol=1e-12)


def test_croston_updates_only_on_positive_demand():
    observed = np.tile([0., 0., 0., 8.], 20)
    result = uc_al.forecast_horizons(observed, models="croston", holdout_rows=20)
    alpha = result["settings"]["croston"]["alpha"]
    np.testing.assert_allclose(result["forecasts"]["croston"]["forecast"], (1 - alpha / 2) * 8 / 4)
    with pytest.raises(ValueError, match="nonnegative observations"):
        uc_al.forecast_series(observed - 1, models="croston", holdout_rows=20)


@pytest.mark.parametrize("workflow,schema", [(uc_al.forecast_series_csv, FORECAST_SCHEMA),
                                              (uc_al.forecast_horizons_csv, HORIZONS_SCHEMA)])
def test_forecast_reports_preserve_unavailable_model_requests(tmp_path, workflow, schema):
    observed = seasonal_series()
    source = tmp_path / "series.csv"
    pd.DataFrame({"time": np.arange(len(observed)), "value": observed}).to_csv(source, index=False)
    output = workflow(source, tmp_path / "forecast", time_column="time", value_column="value",
                      holdout_rows=24, models=("sarima", "moving_average"))
    trials = pd.read_excel(output / "report.xlsx", sheet_name="Model_Trials")
    assert trials.loc[trials.Model == "sarima", "Status"].tolist() == ["unavailable"]
    assert trials.loc[trials.Model == "moving_average", "Selected settings"].sum() == 1
    validate(output, schema)


@pytest.mark.parametrize("workflow,schema", [(uc_al.backtest_series_csv, BACKTEST_SCHEMA),
                                              (uc_al.backtest_horizons_csv, HORIZON_SCHEMA)])
def test_backtest_reports_partial_candidate_without_pooled_score(tmp_path, workflow, schema):
    source = tmp_path / "series.csv"
    pd.DataFrame({"time": np.arange(80), "value": seasonal_series()[:80]}).to_csv(source, index=False)
    output = workflow(source, tmp_path / "backtest", time_column="time", value_column="value",
                      window_rows=20, windows=2, models=("lag_gbr", "moving_average"))
    workbook = pd.read_excel(output / "report.xlsx", sheet_name=None)
    assert "lag_gbr" not in workbook["Aggregate"].Model.values
    rows = workbook["Forecasts"].query("Model == 'lag_gbr'")
    assert rows.query("Window == 1").Forecast.isna().all()
    assert rows.query("Window == 2").Forecast.notna().all()
    assert workbook["Model_Trials"].query("Model == 'lag_gbr' and Window == 1").Status.tolist() == ["unavailable"]
    validate(output, schema)
