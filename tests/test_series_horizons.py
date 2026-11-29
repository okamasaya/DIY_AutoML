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


def test_adaptive_intervals_wait_for_all_targets_in_a_completed_path():
    values = np.full(160, 10.)
    options = {"horizons": (1, 3, 5), "holdout_rows": 20, "models": "last", "interval_method": "adaptive"}
    steady = uc_al.forecast_horizons(values, **options)
    changed = values.copy()
    changed[steady["test_start"]] = 100.
    result = uc_al.forecast_horizons(changed, **options)
    count = result["interval_evidence"]["completed_paths"]
    np.testing.assert_array_equal(count[:6] - count[0], [0, 0, 0, 0, 0, 1])
    trace = result["forecasts"]["last"]
    width = trace["upper"] - trace["lower"]
    np.testing.assert_array_equal(width[:5], 0)
    np.testing.assert_array_equal(width[5], [180., 0., 0.])
    np.testing.assert_array_equal(trace["forecast"], uc_al.forecast_horizons(
        changed, **(options | {"interval_method": "empirical"}))["forecasts"]["last"]["forecast"])


def test_adaptive_interval_recent_floor_can_widen_an_established_interval():
    from diy_automl.series_horizon_policy import adaptive_offsets

    scores = np.zeros((121, 1))
    scores[-1, 0] = 8.
    width, widened = adaptive_offsets(scores, np.array([120, 121]))
    np.testing.assert_array_equal(width[:, 0], [0., 8.])
    np.testing.assert_array_equal(widened[:, 0], [False, True])


def test_selection_band_retains_candidates_when_evidence_is_sparse():
    values = np.tile([10., 20., 30., 40.], 32)
    options = {"horizons": (1, 5, 7), "holdout_rows": 16, "models": "seasonal", "season_length": 4}
    legacy = uc_al.forecast_horizons(values, **options)
    result = uc_al.forecast_horizons(values, **options, selection_tolerance=.02)
    assert legacy["selected"] == {1: "seasonal", 5: "seasonal", 7: "seasonal"}
    assert result["selected"] == legacy["selected"]
    by_step = {row["Step"]: row for row in result["selection_band"] if row["Model"] == "last"}
    assert by_step[1]["Status"] == by_step[5]["Status"] == "outside_tolerance"
    assert by_step[7]["Status"] == "undecided"
    assert by_step[7]["Retained"] and not by_step[1]["Retained"]
    assert np.isnan(by_step[7]["Lower adjusted RMSE gap"])
    with pytest.raises(ValueError, match="selection_tolerance"):
        uc_al.forecast_horizons(values, **options, selection_tolerance=-.01)


def test_selection_band_prefers_the_baseline_when_its_rmse_is_within_tolerance():
    rng = np.random.default_rng(103)
    values = 40. + np.tile([0., 4., 8., 4.], 400) + rng.normal(0, 4., 1600)
    options = {"horizons": (1,), "holdout_rows": 40, "models": "seasonal", "season_length": 4}
    assert uc_al.forecast_horizons(values, **options)["selected"][1] == "seasonal"
    result = uc_al.forecast_horizons(values, **options, selection_tolerance=.6)
    assert result["selection_band"][0]["Status"] == "within_tolerance"
    assert result["selected"][1] == "last"


@pytest.mark.parametrize(("schema", "entry", "rows"), [
    (25, uc_al.forecast_horizons_csv, {"holdout_rows": 24}),
    (26, uc_al.backtest_horizons_csv, {"window_rows": 24, "windows": 2}),
])
def test_optional_policies_round_trip_in_both_report_workflows(tmp_path, schema, entry, rows):
    source = tmp_path / "series.csv"
    values = np.tile([10., 20., 30., 40.], 40)
    pd.DataFrame({"Time": [f"{i:04d}" for i in range(len(values))], "Value": values}).to_csv(source, index=False)
    output = entry(source, tmp_path / "run", time_column="Time", value_column="Value",
                   horizons=(1, 3, 5), models="seasonal", season_length=4,
                   interval_method="adaptive", selection_tolerance=.02, **rows)
    manifest = validate(output, schema)
    assert manifest["sheets"]["Selection_Band"] > 0
    evidence = pd.read_excel(output / "report.xlsx", sheet_name="Interval_Evidence", dtype={"Origin": str})
    assert evidence["Completed paths"].min() > 0
    assert evidence.Origin.str.len().eq(4).all()
