"""Known missing extras should stop the CLI with actionable installation help."""

from importlib.metadata import PackageNotFoundError
import sys

import numpy as np
import pandas as pd
import pytest

from diy_automl import cli, dl_backend_comparison
from diy_automl.series_candidates import fit_candidate


def stop(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["uc-automail", *map(str, argv)])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2
    stderr = capsys.readouterr().err
    assert "Traceback" not in stderr
    return stderr


@pytest.mark.parametrize("model", ["ma", "arma", "arima", "sarima", "ets", "theta", "expanded"])
@pytest.mark.parametrize("command,extra", [("forecast-series", ()), ("forecast-horizons", ()),
                                           ("backtest-series", ("--window-rows", 6)),
                                           ("backtest-horizons", ("--window-rows", 6))])
def test_series_models_name_the_forecast_extra(tmp_path, monkeypatch, capsys, command, extra, model):
    csv = tmp_path / "series.csv"
    pd.DataFrame({"t": range(80), "v": np.sin(np.arange(80)) + 5}).to_csv(csv, index=False)
    monkeypatch.setitem(sys.modules, "statsmodels.tools.sm_exceptions", None)
    error = stop(monkeypatch, capsys, command, "--csv", csv, "--time-column", "t", "--value-column", "v",
                 "--season-length", 4, "--models", model, "--output", tmp_path / "out", *extra)
    assert 'python -m pip install "uc-automail[forecast]"' in error


def test_backend_comparison_names_the_dl_both_extra(tmp_path, monkeypatch, capsys):
    csv = tmp_path / "data.csv"
    pd.DataFrame({"x": range(20), "y": [0, 1] * 10}).to_csv(csv, index=False)

    def unavailable(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(dl_backend_comparison, "version", unavailable)
    error = stop(monkeypatch, capsys, "compare-dl-backends", "--csv", csv, "--target", "y", "--output", tmp_path / "out")
    assert 'python -m pip install "uc-automail[dl-both]"' in error


def test_unexpected_import_error_is_not_handled_as_missing_extra(monkeypatch):
    def broken(**kwargs):
        raise ImportError("unexpected import failure")

    monkeypatch.setattr(cli, "select_csv", broken)
    monkeypatch.setattr(sys, "argv", ["uc-automail", "select", "--csv", "data.csv", "--target", "y"])
    with pytest.raises(ImportError, match="unexpected import failure"):
        cli.main()


def test_unrelated_forecast_import_error_is_not_handled_as_missing_extra(monkeypatch):
    import builtins

    original = builtins.__import__

    def broken(name, *args, **kwargs):
        if name == "statsmodels.tools.sm_exceptions":
            raise ModuleNotFoundError("unexpected missing module", name="unrelated_module")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(ModuleNotFoundError, match="unexpected missing module"):
        fit_candidate("ets", np.arange(40.0), {"damped": False, "season_length": None})
