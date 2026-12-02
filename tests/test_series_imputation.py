"""Regression tests for bounded imputation and past-only comparison."""

import numpy as np
import pandas as pd
import pytest

from diy_automl.validation import validate
from uc_automail import compare_series_imputation, forecast_horizons_csv, impute_series, impute_series_csv


@pytest.mark.parametrize("method", ["linear", "pchip", "regression"])
def test_impute_preserves_observations_and_unbounded_gaps(method):
    source = np.array([np.nan, 1, np.nan, 3, np.nan, np.nan, np.nan, 7, np.nan])
    result = impute_series(source, method=method, max_gap=2)
    assert np.isnan(source[2])
    np.testing.assert_allclose(result, [np.nan, 1, 2, 3, np.nan, np.nan, np.nan, 7, np.nan])


def test_regression_can_recover_a_seasonal_gap():
    slots = np.arange(24)
    actual = 3 + slots / 4 + np.sin(np.pi * slots / 2)
    masked = actual.copy()
    masked[9:11] = np.nan
    np.testing.assert_allclose(impute_series(masked, method="regression", season_length=4), actual)


@pytest.mark.parametrize("horizon,as_available", [(1, False), (3, True)])
def test_comparison_uses_the_same_real_targets_without_seeing_the_future(horizon, as_available):
    series = np.linspace(1, 9, 30)
    series[-6] = np.nan
    options = {"evaluation_rows": 10, "gap_length": 2, "horizon": horizon, "as_available": as_available}
    result = compare_series_imputation(series, **options)
    altered = series.copy()
    altered[-1] += 100
    replay = compare_series_imputation(altered, **options)
    assert len({row["origins"] for row in result["scores"]}) == 1
    assert 0 < result["scores"][0]["origins"] < 10
    assert result["scores"][0]["reconstructed"] == 0
    assert result["scores"][1]["reconstructed"] == 2 * result["scores"][1]["origins"]
    for original, changed in zip(result["traces"], replay["traces"], strict=True):
        assert original["forecast"] == changed["forecast"]
        assert original["target"] - original["origin"] == horizon
        assert np.isfinite(series[original["target"]])


def test_imputation_workflow_distinguishes_empty_cells_and_inserted_slots(tmp_path):
    source = tmp_path / "source.csv"
    dates = pd.date_range("2025-01-01", periods=20).strftime("%Y-%m-%d")
    lines = ["Date,Value", *(f"{date},{i if i != 4 else 'NA'}" for i, date in enumerate(dates) if i != 3)]
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    directory = impute_series_csv(source, tmp_path / "run", time_column="Date", value_column="Value",
                                  frequency="D", evaluation_rows=5, horizon=3, as_available=True)
    assert validate(directory)["status"] == "completed"
    prepared = pd.read_csv(directory / "prepared_series.csv")
    assert prepared.Date.tolist() == dates.tolist()
    np.testing.assert_allclose(prepared.Value, np.arange(len(dates)))
    evidence = pd.read_excel(directory / "report.xlsx", sheet_name="Observations")
    assert evidence["Inserted slot"].sum() == 1
    assert evidence["Status"].tolist()[3:5] == ["imputed", "imputed"]


def test_jpx_grid_tracks_missing_sessions_without_inserting_holidays(tmp_path):
    pytest.importorskip("exchange_calendars")
    source = tmp_path / "daily.csv"
    source.write_text("Date,Close\n2026-09-18T15:30:00+09:00,8\n2026-09-25T15:30:00+09:00,12\n", encoding="utf-8")
    run = impute_series_csv(source, tmp_path / "run", time_column="Date", value_column="Close", calendar="XTKS")
    assert validate(run)["settings"]["calendar"] == "XTKS"
    actual = pd.read_csv(run / "prepared_series.csv")
    assert actual.Date.tolist() == ["2026-09-18", "2026-09-24", "2026-09-25"]
    assert actual.Close.tolist() == [8., 10., 12.]
    with source.open("a", encoding="utf-8") as stream:
        stream.write("2026-09-26T15:30:00+09:00,15\n")
    with pytest.raises(ValueError, match="2026-09-26"):
        impute_series_csv(source, tmp_path / "closed", time_column="Date", value_column="Close", calendar="XTKS")


def test_gap_report_explains_unresolved_runs(tmp_path):
    source = tmp_path / "series.csv"
    source.write_text("Step,Value\n0,\n1,10\n2,\n3,14\n4,\n5,\n6,\n7,20\n8,\n", encoding="utf-8")
    run = impute_series_csv(source, tmp_path / "run", time_column="Step", value_column="Value")
    assert validate(run)["status"] == "completed"
    gaps = pd.read_excel(run / "report.xlsx", sheet_name="Gaps", dtype={"First missing": str, "Last missing": str})
    assert gaps["First missing"].tolist() == ["0", "2", "4", "8"]
    assert gaps["Missing slots"].tolist() == [1, 1, 3, 1]
    assert gaps["Disposition"].tolist() == ["leading gap", "imputed", "exceeds maximum gap", "trailing gap"]
    with pytest.raises(ValueError, match=r"5 unresolved observation slots.*0, 4, 5, 6, 8"):
        forecast_horizons_csv(None, tmp_path / "forecast", horizons=(1,), imputation_run=run)


def test_forecast_imports_imputation_run_and_keeps_measured_paths(tmp_path):
    source = tmp_path / "series.csv"
    values = 50 + np.arange(84) / 3 + np.sin(np.arange(84) * np.pi / 6) * 5
    missing = (10, 73)
    values[list(missing)] = np.nan
    pd.DataFrame({"Step": np.arange(len(values)), "Value": values}).to_csv(source, index=False)
    imputation = impute_series_csv(source, tmp_path / "impute", time_column="Step", value_column="Value",
                                  method="pchip")
    forecast = forecast_horizons_csv(None, tmp_path / "forecast", horizons=(1, 3), models=("ses",), holdout_rows=20,
                                    interval_method="adaptive", imputation_run=imputation)
    assert validate(forecast)["status"] == "completed"
    with (np.load(forecast / "arrays.npz", allow_pickle=False) as saved,
          np.load(imputation / "arrays.npz", allow_pickle=False) as standalone):
        assert np.flatnonzero(np.isnan(saved["observation"])).tolist() == list(missing)
        assert np.isfinite(saved["prepared"]).all()
        assert saved["prepared"][10] != standalone["prepared"][10]
        for key in ("selection_origins", "calibration_origins", "test_origins"):
            origins = saved[key]
            assert not np.isin(origins[:, None] + [0, 1, 3], missing).any()
    sheet = pd.read_excel(forecast / "report.xlsx", sheet_name="Imputed_Observations")
    assert sheet["Time"].tolist() == list(missing)
