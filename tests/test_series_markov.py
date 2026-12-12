import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from diy_automl.validation import validate
from uc_automail import forecast_markov, forecast_markov_csv


def test_markov_forecasts_use_powers_and_holdout_uses_training_counts():
    result = forecast_markov(["A", "B", "A", "B", "A", "B", "A", "B"], horizons=(1, 2), holdout_rows=2)
    np.testing.assert_array_equal(result["training"]["counts"], [[0, 3], [2, 0]])
    np.testing.assert_array_equal(result["fitted"]["counts"], [[0, 4], [3, 0]])
    np.testing.assert_array_equal(result["forecast"], [[1, 0], [0, 1]])
    np.testing.assert_array_equal(result["backtests"][0]["markov_brier"], [0, 0])
    np.testing.assert_array_equal(result["backtests"][0]["persistence_brier"], [2, 2])
    np.testing.assert_array_equal(result["backtests"][1]["markov_brier"], [0, 0])


def test_markov_brier_scores_probability_mass_on_the_same_holdout_paths():
    result = forecast_markov(["A", "B", "A", "A", "B", "A"], horizons=(1,), holdout_rows=2)
    changed = forecast_markov(["A", "B", "A", "A", "C", "B"], horizons=(1,), holdout_rows=2)
    np.testing.assert_array_equal(result["training"]["probabilities"], changed["training"]["probabilities"])
    first = result["backtests"][0]
    np.testing.assert_allclose(first["markov_probability"], [0.5, 1.0])
    np.testing.assert_allclose(first["markov_brier"], [0.5, 0.0])
    np.testing.assert_allclose(first["persistence_brier"], [2.0, 2.0])


def test_missing_and_unseen_states_are_reported_without_crossing_gaps():
    result = forecast_markov(["A", "A", None, "B", "C", "D", "D", "A", None],
                             horizons=(1, 2), holdout_rows=4)
    np.testing.assert_array_equal(result["training"]["counts"], [[1, 0, 0], [0, 0, 1], [0, 0, 0]])
    np.testing.assert_array_equal(result["training"]["probabilities"][2], [0, 0, 1])
    first = result["backtests"][0]
    assert first["missing_endpoints"] == 1
    assert first["unseen_origins"] == 2
    assert first["unseen_targets"].tolist() == [True]
    assert first["markov_brier"].tolist() == [2.0]
    assert result["origin"] == 7
    np.testing.assert_allclose(result["forecast"].sum(axis=1), 1)


def test_markov_cli_replays_excel_and_keeps_text_states(tmp_path):
    source = tmp_path / "states.csv"
    source.write_text("Step,State\n001,NA\n002,=2+2\n004,#N/A\n005,#N/A\n006,\n007,NA\n008,=2+2\n",
                      encoding="utf-8")
    output = tmp_path / "markov"
    subprocess.run([sys.executable, "-X", "utf8", "-m", "uc_automail", "forecast-markov", "--csv", str(source),
                    "--time-column", "Step", "--state-column", "State", "--horizons", "1", "3", "30",
                    "--output", str(output)], check=True, capture_output=True, encoding="utf-8")
    assert validate(output)["status"] == "completed"
    with np.load(output / "arrays.npz", allow_pickle=False) as arrays:
        assert arrays["time"].tolist() == ["001", "002", "3", "004", "005", "006", "007", "008"]
        assert arrays["inserted"].tolist() == [False, False, True, False, False, False, False, False]
        assert arrays["training_counts"].sum() == 2
    workbook = load_workbook(output / "report.xlsx")
    try:
        observations = workbook["Observations"]
        assert observations["B3"].value == "=2+2" and observations["B3"].data_type == "s"
        assert observations["B5"].value == "#N/A" and observations["B5"].data_type == "s"
    finally:
        workbook.close()
    scores = pd.read_excel(output / "report.xlsx", sheet_name="Scores")
    assert scores.loc[scores.Horizon == 30, "Evaluated"].item() == 0


@pytest.mark.parametrize("calendar,frequency,missing_date", [("XTKS", None, "2025-01-15"), (None, "D", "2025-01-11")])
def test_markov_calendar_uses_scheduled_adjacency(tmp_path, calendar, frequency, missing_date):
    if calendar:
        pytest.importorskip("exchange_calendars")
    source = tmp_path / "states.csv"
    source.write_text("Date,State\n2025-01-10,正常\n2025-01-14,注意\n2025-01-16,停止\n"
                      "2025-01-17,停止\n2025-01-20,注意\n", encoding="utf-8")
    output = forecast_markov_csv(source, tmp_path / "markov", time_column="Date", state_column="State",
                                 calendar=calendar, frequency=frequency, holdout_rows=2)
    assert validate(output)["status"] == "completed"
    observations = pd.read_excel(output / "report.xlsx", sheet_name="Observations")
    assert missing_date in observations.loc[observations["Inserted slot"], "Time"].tolist()
    transitions = pd.read_excel(output / "report.xlsx", sheet_name="Transitions")
    all_counts = transitions[transitions.Fit == "All observations"].set_index(["From state", "To state"])["Count"]
    assert all_counts.loc[("正常", "注意")] == int(calendar == "XTKS")
    assert all_counts.loc[("注意", "停止")] == 0


def test_markov_requires_a_schedule_and_training_transitions(tmp_path):
    source = tmp_path / "states.csv"
    source.write_text("Date,State\n2025-01-02,A\n2025-01-03,\n2025-01-04,B\n2025-01-05,A\n", encoding="utf-8")
    args = {"time_column": "Date", "state_column": "State"}
    with pytest.raises(ValueError, match="--frequency or --calendar"):
        forecast_markov_csv(source, tmp_path / "markov", **args)
    with pytest.raises(ValueError, match="consecutive observed states"):
        forecast_markov_csv(source, tmp_path / "markov", frequency="D", holdout_rows=1, **args)
