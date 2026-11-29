import numpy as np
import pandas as pd

import uc_automail as uc_al
from diy_automl.series_forecast import exponential_smoothing
from diy_automl.validation import validate


def test_simple_exponential_smoothing_predicts_before_each_update():
    forecast = exponential_smoothing(np.array([10., 14., 18.]), .5)
    np.testing.assert_array_equal(forecast, [np.nan, 10., 12., 15.])


def test_seasonal_drift_can_explain_and_predict_a_growing_season():
    time = np.arange(96)
    values = np.tile([10., 20., 30., 40.], 24) * np.exp(.03 * time)
    result = uc_al.forecast_series(values, models=("seasonal", "seasonal_drift"), season_length=4,
                                   transform="log")
    assert result["selected"] == "seasonal_drift"
    assert {row["Rows"] for row in result["fit_scores"]} == {result["fit_end"] - 4}
    assert result["fit_scores"][-1]["RMSE"] < 1e-10
    assert result["scores"][-1]["RMSE"] < 1e-10


def test_lag_search_has_matched_budget_and_uses_no_holdout_values():
    rng = np.random.default_rng(12)
    values = 10. + rng.normal(0., 1., 120)
    options = {"models": ("ar_anneal", "ar_random"), "lag_max": 6, "lag_budget": 10, "lag_seed": 50}
    original = uc_al.forecast_series(values, **options)
    changed = values.copy()
    changed[original["test_start"]:] += 10.
    replay = uc_al.forecast_series(changed, **options)
    assert original["search_trials"] == replay["search_trials"]
    assert original["settings"] == replay["settings"]
    first_subsets = []
    for model in options["models"]:
        trials = [row for row in original["search_trials"] if row["Model"] == model]
        assert len(trials) == len({row["Lags"] for row in trials}) == 10
        assert sum(row["Best trial"] for row in trials) == 1
        first_subsets.append(trials[0]["Lags"])
    assert first_subsets[0] == first_subsets[1]


def test_tuning_report_round_trips_with_single_lag(tmp_path):
    path = tmp_path / "values.csv"
    pd.DataFrame({"Time": np.arange(64), "Value": np.tile([1., 3., 5., 6.], 16)}).to_csv(path, index=False)
    folder = uc_al.forecast_series_csv(path, tmp_path / "forecast", time_column="Time", value_column="Value",
                                      models=("ar_random", "ar_anneal"), lag_max=1)
    result = validate(folder, 23)
    assert result["sheets"]["Search_Trials"] == 2
    assert result["sheets"]["Fit_Scores"] == 3
