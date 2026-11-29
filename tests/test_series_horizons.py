import numpy as np
import pandas as pd
import pytest

import uc_automail as uc_al
from diy_automl.validation import validate


def test_horizon_one_reproduces_existing_series_forecast():
    rng = np.random.default_rng(20)
    values = np.exp(3. + np.cumsum(rng.normal(0, .05, 120)))
    options = {"models": ("kalman", "trend", "ar", "seasonal", "ses", "seasonal_drift", "ar_anneal", "ar_random"),
               "season_length": 4, "transform": "log", "holdout_rows": 20}
    one = uc_al.forecast_series(values, **options)
    many = uc_al.forecast_horizons(values, horizons=(1,), **options)
    assert many["selected"][1] == one["selected"]
    assert many["settings"] == one["settings"]
    for model in one["models"]:
        for field in ("forecast", "lower", "upper"):
            np.testing.assert_allclose(many["forecasts"][model][field][:, 0],
                                       one["forecasts"][model][field][one["test_start"]:], rtol=1e-12)


def test_future_values_do_not_change_the_first_multistep_path():
    rng = np.random.default_rng(42)
    values = 100 * np.exp(np.cumsum(rng.normal(0, .05, 120)))
    options = {"horizons": (1, 3, 5), "models": ("kalman", "trend", "ar", "ses", "seasonal",
                                                 "seasonal_drift", "ar_anneal", "ar_random"),
               "season_length": 4, "transform": "log", "holdout_rows": 20}
    original = uc_al.forecast_horizons(values, **options)
    changed = values.copy()
    changed[original["test_origins"][0]+1:] *= 2
    later = uc_al.forecast_horizons(changed, **options)
    assert original["settings"] == later["settings"]
    assert original["selected"] == later["selected"]
    assert {row["Rows"] for row in original["scores"]} == {16}
    for model in original["models"]:
        for field in ("forecast", "lower", "upper"):
            np.testing.assert_allclose(original["forecasts"][model][field][0],
                                       later["forecasts"][model][field][0], rtol=1e-12)


def test_recursive_paths_extrapolate_across_several_steps_and_seasons():
    values = 2 * np.exp(.015 * np.arange(160))
    result = uc_al.forecast_horizons(values, horizons=(1, 5, 9), holdout_rows=24, transform="log",
                                    models=("ar", "seasonal_drift"), ar_order=1, season_length=4)
    expected = 2 * np.exp(.015 * (len(values) - 1 + np.array([1, 5, 9])))
    for model in ("ar", "seasonal_drift"):
        np.testing.assert_allclose(result["forecasts"][model]["forecast"][-1], expected, rtol=1e-12)
    with pytest.raises(ValueError, match="holdout section needs"):
        uc_al.forecast_horizons(values, horizons=(9,), holdout_rows=8)


def test_multistep_csv_round_trips_with_original_labels(tmp_path):
    source = tmp_path / "ordered series.csv"
    pd.DataFrame({"Time": [f"{i:04d}" for i in range(96)],
                  "Value": np.tile([10., 30., 5., 20.], 24)}).to_csv(source, index=False)
    output = uc_al.forecast_horizons_csv(source, tmp_path / "horizons", time_column="Time", value_column="Value",
                                         horizons=(1, 3, 5), models=("seasonal", "ar_anneal"), season_length=4)
    manifest = validate(output, 25)
    assert manifest["selected_by_step"] == {"1": "seasonal", "3": "seasonal", "5": "seasonal"}
    forecast = pd.read_excel(output / "report.xlsx", sheet_name="Forecasts", dtype={"Origin": str, "Time": str})
    assert forecast.Origin.str.len().eq(4).all()
    assert forecast.Origin.astype(int).add(forecast.Step).eq(forecast.Time.astype(int)).all()
