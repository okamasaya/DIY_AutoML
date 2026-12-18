import numpy as np
from openpyxl import load_workbook
import pandas as pd
import pytest

import uc_automail as uc_al
from diy_automl.extended_kalman import extended_kalman_filter
from diy_automl.reporting import file_sha256, write_json
from diy_automl.validation import validate


def test_scalar_filter_matches_linear_reference_on_an_irregular_schedule():
    time = np.array([0., 2., 5., 6.])
    observation = [5., np.nan, 8., 4.]
    actual = uc_al.local_level_filter(time, observation, observation_sd=2, process_noise=1)
    reference = extended_kalman_filter(
        np.asarray(observation[1:])[:, None], initial_mean=[5.], initial_covariance=[[4.]],
        transition=lambda x, _: x, transition_jacobian=lambda *_: [[1.]],
        measurement=lambda x, _: x, measurement_jacobian=lambda *_: [[1.]],
        process_covariance=np.diff(time)[:, None, None], observation_covariance=[[4.]],
    )
    for key in ("forecast", "filtered"):
        np.testing.assert_allclose(actual[key][1:], reference[key][:, 0])
    np.testing.assert_allclose(actual["forecast_observation_variance"][1:],
                               reference["predicted_observation_covariance"][:, 0, 0])
    assert actual["filtered"][1] == 5.
    assert actual["filtered_variance"][1] == 6.


def test_holdout_cannot_change_selection_calibration_or_first_forecast():
    rng = np.random.default_rng(12)
    values = np.exp(3 + np.cumsum(rng.normal(0, .1, size=96)))
    settings = {"holdout_rows": 24, "models": ("kalman", "trend", "ar", "seasonal"),
                "season_length": 4, "transform": "log"}
    first = uc_al.forecast_series(values, **settings)
    start = first["test_start"]
    values[start:] *= 1.3
    changed = uc_al.forecast_series(values, **settings)
    assert first["selected"] == changed["selected"]
    assert first["settings"] == changed["settings"]
    assert first["tuning"] == changed["tuning"]
    for model in first["models"]:
        for field in ("forecast", "lower", "upper"):
            a, b = first["forecasts"][model][field], changed["forecasts"][model][field]
            assert np.isnan(a[:start]).all()
            assert a[start] == b[start]
    np.testing.assert_array_equal(changed["forecasts"]["last"]["forecast"][start+1:], values[start:])


def test_periodic_input_selects_seasonal_and_a_flat_input_keeps_baseline():
    periodic = np.tile([10., 20., 30., 40.], 24)
    result = uc_al.forecast_series(periodic, season_length=4)
    assert result["selected"] == "seasonal"
    assert result["scores"][-1]["RMSE"] == 0
    assert result["forecasts"]["seasonal"]["forecast"][-1] == 10
    assert uc_al.forecast_series(np.full(40, 12.5), transform="log")["selected"] == "last"


@pytest.mark.parametrize("size, expected", [(2, (0, 1)), (38, (0, 37)), (39, (0, 38)),
                                           (60, (0, 59)), (79, (1, 77))])
def test_finite_sample_order_statistics(size, expected):
    from diy_automl.series_forecast import FINITE_SAMPLE_INTERVAL, residual_interval

    residual = np.arange(size, dtype=float)[::-1]
    assert residual_interval(residual, FINITE_SAMPLE_INTERVAL) == expected


def test_default_seasonal_drift_is_available_with_enough_fitting_rows():
    rng = np.random.default_rng(121)
    values = np.arange(160) * .4 + np.tile([0., 10., 20., 10.], 40) + rng.normal(0, .2, 160)
    result = uc_al.forecast_series(values, holdout_rows=32, season_length=4)
    assert result["selected"] == "seasonal_drift"
    assert "seasonal_drift" not in uc_al.forecast_series(values[:12], holdout_rows=4, season_length=4)["models"]
    assert "seasonal_drift" not in uc_al.forecast_series(values, models="seasonal", season_length=4)["models"]


def test_csv_report_matches_recomputed_values(tmp_path):
    source = tmp_path / "series.csv"
    values = np.tile([10., 20., 30., 40.], 24)
    pd.DataFrame({"Time": [f"{i:04d}" for i in range(len(values))], "Value": values}).to_csv(source, index=False)
    folder = uc_al.forecast_series_csv(source, tmp_path / "forecast", time_column="Time", value_column="Value",
                                      season_length=4)
    manifest = validate(folder, 23)
    assert manifest["selected_model"] == "seasonal"
    assert manifest["interval_method"] == "finite_sample_order_statistics"
    book = load_workbook(folder / "report.xlsx")
    scores = book["Scores"]
    scores["C2"] = 500.
    book.save(folder / "report.xlsx")
    book.close()
    manifest["artifacts"]["report.xlsx"] = file_sha256(folder / "report.xlsx")
    write_json(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Series forecast table differs"):
        validate(folder, 23)


def test_interval_warning_reports_models_without_adjusting_bounds():
    from diy_automl.series_forecast_workflow import add_interval_warnings
    from diy_automl.reporting import summary

    forecasts = pd.DataFrame({"Model": ["seasonal", "seasonal", "ar"],
                              "Forecast": [1.0, 7.0, 3.0], "Lower": [2.0, 4.0, 2.0], "Upper": [5.0, 6.0, 4.0]})
    next_forecast = pd.DataFrame({"Model": ["seasonal", "ar"],
                                 "Forecast": [1.0, 3.0], "Lower": [2.0, 2.0], "Upper": [5.0, 4.0]})
    sheets = {"Summary": summary([("Selected model", "seasonal")]),
              "Forecasts": forecasts.copy(), "Next_Forecast": next_forecast.copy()}
    warnings = add_interval_warnings(sheets)
    assert [(issue["scope"], issue["model"], issue["count"]) for issue in warnings] == [
        ("Forecasts", "seasonal", 2), ("Next_Forecast", "seasonal", 1),
    ]
    assert "Signed residual calibration" in sheets["Summary"]["Value"].iloc[-1]
    pd.testing.assert_frame_equal(sheets["Forecasts"], forecasts)
    pd.testing.assert_frame_equal(sheets["Next_Forecast"], next_forecast)
