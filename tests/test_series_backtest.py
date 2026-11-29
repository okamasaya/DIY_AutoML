import numpy as np
import pandas as pd
import pytest

import uc_automail as uc_al
from diy_automl.validation import validate


def test_windows_are_disjoint_and_the_first_window_cannot_see_later_rows():
    values = np.tile([10., 20., 30., 40.], 24)
    options = {"window_rows": 16, "models": ("kalman", "seasonal"), "season_length": 4}
    result = uc_al.backtest_series(values, **options)
    assert [(fold["start"], fold["stop"]) for fold in result["folds"]] == [(48, 64), (64, 80), (80, 96)]
    assert all(fold["selected"] == "seasonal" for fold in result["folds"])
    np.testing.assert_array_equal(result["forecasts"]["auto"]["forecast"], values[48:])
    auto = next(row for row in result["aggregate"] if row["Model"] == "auto")
    assert auto["Rows"] == auto["Covered"] == 48
    assert auto["RMSE"] == 0

    values[64:] *= 1.5
    changed = uc_al.backtest_series(values, **options)
    assert changed["folds"][0] == result["folds"][0]
    for model, prediction in result["forecasts"].items():
        for field in prediction:
            np.testing.assert_array_equal(changed["forecasts"][model][field][:16], prediction[field][:16])


def test_backtest_saved_output_validates_and_preserves_labels(tmp_path):
    source = tmp_path / " series.csv"
    values = np.tile([10., 20., 30., 40.], 24)
    pd.DataFrame({"Time": [f"{i:05d}" for i in range(len(values))], "Value": values}).to_csv(source, index=False)
    result = uc_al.backtest_series_csv(source, tmp_path / "backtest", time_column="Time", value_column="Value",
                                      windows=3, window_rows=16, models="kalman")
    assert validate(result, 24)["status"] == "completed"
    with np.load(result / "arrays.npz", allow_pickle=False) as arrays:
        assert arrays["time"][48] == "00048"
        assert len(arrays["auto_forecast"]) == 48


def test_multistep_windows_pool_only_common_origins_and_keep_earlier_windows_causal():
    values = np.tile([10., 20., 30., 40.], 28)
    options = {"window_rows": 16, "horizons": (5, 1, 3), "models": ("kalman", "seasonal"), "season_length": 4}
    result = uc_al.backtest_horizons(values, **options)
    assert result["horizons"] == [1, 3, 5]
    assert [(fold["start"], fold["stop"]) for fold in result["folds"]] == [(64, 80), (80, 96), (96, 112)]
    targets = result["test_origins"][:, None] + result["horizons"]
    for fold, rows in zip(result["folds"], np.split(targets, 3)):
        assert fold["selected"] == {1: "seasonal", 3: "seasonal", 5: "seasonal"}
        assert rows.min() == fold["start"]
        assert rows.max() == fold["stop"] - 1
    np.testing.assert_array_equal(result["forecasts"]["auto"]["forecast"], values[targets])
    for row in result["aggregate"]:
        if row["Model"] == "auto":
            assert row["Rows"] == row["Covered"] == 36
            assert row["RMSE"] == 0

    values[80:] *= 1.5
    changed = uc_al.backtest_horizons(values, **options)
    assert changed["folds"][0]["selected"] == result["folds"][0]["selected"]
    assert changed["folds"][0]["scores"] == result["folds"][0]["scores"]
    for model, prediction in result["forecasts"].items():
        for field in prediction:
            np.testing.assert_array_equal(changed["forecasts"][model][field][:12], prediction[field][:12])
    before, after = (fold["diagnostics"][2] for fold in changed["folds"][:2])
    assert before["Below lower"] == before["Above upper"] == 0
    assert after["Mean signed error"] > 0
    assert after["Below lower"] == after["Forecast outside interval"] == 0
    assert after["Above upper"] == 4


def test_multistep_backtest_with_one_step_keeps_existing_pooled_scores():
    values = 2 + np.cos(np.arange(96) / 7)
    options = {"window_rows": 12, "models": ("ar", "kalman")}
    one = uc_al.backtest_series(values, **options)
    many = uc_al.backtest_horizons(values, horizons=(1,), **options)
    for model, trace in one["forecasts"].items():
        for field, expected in trace.items():
            np.testing.assert_allclose(many["forecasts"][model][field][:, 0], expected, rtol=1e-12)
    with pytest.raises(ValueError, match=r"Window 1 .*holdout section needs 3 rows"):
        uc_al.backtest_horizons(values, horizons=(3,), window_rows=2)


def test_multistep_backtest_report_round_trips_with_original_labels(tmp_path):
    source = tmp_path / "series.csv"
    pd.DataFrame({"Time": [f"{i:04d}" for i in range(96)],
                  "Value": np.tile([10., 30., 5., 20.], 24)}).to_csv(source, index=False)
    output = uc_al.backtest_horizons_csv(source, tmp_path / "backtest", time_column="Time", value_column="Value",
                                         window_rows=12, horizons=(1, 3, 5), models=("seasonal", "ar_anneal"),
                                         season_length=4)
    assert validate(output, 26)["selected_by_window"] == [{"1": "seasonal", "3": "seasonal", "5": "seasonal"}] * 3
    paths = pd.read_excel(output / "report.xlsx", sheet_name="Forecasts", dtype={"Origin": str, "Time": str})
    assert paths.Origin.str.len().eq(4).all()
    assert paths.Origin.astype(int).add(paths.Step).eq(paths.Time.astype(int)).all()
    assert paths.loc[paths.Model.eq("auto")].groupby(["Window", "Step"]).size().eq(8).all()
    diagnostics = pd.read_excel(output / "report.xlsx", sheet_name="Window_Diagnostics")
    assert len(diagnostics) == 9
    assert diagnostics[["Below lower", "Above upper", "Forecast outside interval"]].eq(0).all().all()
