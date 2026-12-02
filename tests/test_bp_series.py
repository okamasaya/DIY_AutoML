"""Regression coverage for the BP time-series workbooks and tab flow."""

from pathlib import Path

import numpy as np
from openpyxl import load_workbook
import pandas as pd
import pytest

from diy_automl.bp_evaluation import BP_REPORT
from diy_automl.bp_series import SeriesOptions, analyze_series, run_series


def monthly_csv(path, *, encoding="utf-8-sig"):
    months = pd.date_range("2020-01-01", periods=72, freq="MS")
    rows = np.arange(len(months))
    values = 100 + rows + 8 * np.sin(2 * np.pi * rows / 12) + np.random.default_rng(42).normal(size=len(rows))
    pd.DataFrame({"日付": months.strftime("%Y-%m-%d"), "件数": values}).to_csv(path, index=False, encoding=encoding)
    return path, months, values


def axis_text(axis):
    return "".join(run.t for paragraph in axis.title.tx.rich.p for run in paragraph.r)


def test_trend_and_detail_workbooks_share_time_and_labeled_charts(tmp_path):
    source, _, values = monthly_csv(tmp_path / "series.csv")
    trend = analyze_series(source, SeriesOptions("日付", "件数"))
    np.testing.assert_allclose(trend.chart["前年同期"].iloc[12:], values[:-12])
    np.testing.assert_allclose(trend.chart["前期"].iloc[1:], values[:-1])

    options = SeriesOptions("日付", "件数", "人", detailed=True, predict=True, horizon=2,
                            model="moving_average", average_window=6,
                            evaluation_start="2024-07-01", evaluation_end="2024-12-01")
    folder, result = run_series(source, tmp_path / "detail", options, lambda _: None)
    assert result.evaluation == ("2024-07-01", "2024-12-01")
    assert result.forecast["settings"]["moving_average"] == {"window": 6}
    assert result.chart["日時"].iloc[-2:].tolist() == ["2026-01-01", "2026-02-01"]
    assert result.chart["実績"].iloc[-2:].isna().all()
    future = result.chart.iloc[-2:]
    assert (future["予測下限"] <= future["予測"]).all() and (future["予測"] <= future["予測上限"]).all()
    workbook = load_workbook(folder / BP_REPORT)
    assert {"まず読む", "時系列", "採用結果", "方式別結果", "候補設定"} == set(workbook.sheetnames)
    adopted = list(workbook["採用結果"].values)
    assert adopted[0][8:11] == ("区間内の割合", "下限を下回る件数", "上限を上回る件数")
    for score in result.scores:
        assert score["Rows"] == score["Covered"] + score["Below"] + score["Above"] == 5
    chart = workbook["時系列"]._charts[0]
    assert axis_text(chart.x_axis) == "日時"
    assert axis_text(chart.y_axis) == "件数（人）"


def test_gaps_allow_trend_and_block_a_calendar_forecast(tmp_path):
    source, _, _ = monthly_csv(tmp_path / "series.csv")
    frame = pd.read_csv(source).drop(index=35)
    frame.to_csv(source, index=False)
    trend = analyze_series(source, SeriesOptions("日付", "件数"))
    assert trend.notices and trend.chart["前期"].isna().all()
    with pytest.raises(ValueError, match="同じ間隔"):
        analyze_series(source, SeriesOptions("日付", "件数", predict=True))


def test_jpx_daily_forecast_distinguishes_holidays_and_missing_sessions(tmp_path):
    pytest.importorskip("exchange_calendars")
    days = pd.bdate_range("2026-08-03", "2026-12-30").difference(pd.DatetimeIndex([
        "2026-08-11", "2026-09-21", "2026-09-22", "2026-09-23", "2026-10-12", "2026-11-03", "2026-11-23",
    ]))
    frame = pd.DataFrame({"Date": days, "Close": np.arange(len(days)) + 100})
    source = tmp_path / "daily.csv"
    frame.to_csv(source, index=False)
    options = SeriesOptions("Date", "Close", predict=True, horizon=3, trading_days=True)
    result = analyze_series(source, options)
    assert result.chart["日時"].iloc[-3:].tolist() == ["2027-01-04", "2027-01-05", "2027-01-06"]
    assert result.chart["前期"].iloc[1:len(days)].notna().all()

    incomplete = frame[frame["Date"] != "2026-09-24"]
    incomplete.to_csv(source, index=False)
    with pytest.raises(ValueError, match=r"データがない東証の取引日.*2026-09-24"):
        analyze_series(source, options)
    closed_day = pd.DataFrame({"Date": [pd.Timestamp("2026-09-22")], "Close": [95]})
    pd.concat([frame, closed_day]).sort_values("Date").to_csv(source, index=False)
    with pytest.raises(ValueError, match=r"取引のない日にデータがあります.*2026-09-22"):
        analyze_series(source, options)


def test_unavailable_models_remain_visible_in_detail(tmp_path):
    source, _, _ = monthly_csv(tmp_path / "series.csv")
    output, result = run_series(source, tmp_path / "detail",
                                SeriesOptions("日付", "件数", detailed=True, predict=True, model="sarima", season=50),
                                lambda _: None)
    assert result.forecast["selected"] == {1: "last"}
    assert result.unavailable == ["sarima"]
    rows = list(load_workbook(output / BP_REPORT)["候補設定"].values)
    assert rows[1][0:2] == ("SARIMA", "対象外")


def test_qt_tabs_reuse_inputs_and_save_separate_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

    from diy_automl import bp_desktop

    app = QApplication.instance() or QApplication([])
    window = bp_desktop.BpWindow(tmp_path / "runs")
    source, _, _ = monthly_csv(tmp_path / "series.csv", encoding="cp932")
    window.show()

    def wait_for_job():
        if window.job is None:
            return
        loop = QEventLoop()
        window.job.finished.connect(loop.quit)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(30_000)
        loop.exec()
        timer.stop()
        assert window.job is None

    try:
        assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
            "学習比較", "時系列（詳細）", "時系列（Lite）", "入力データ",
        ]
        assert window.tabs.currentIndex() == 0
        window.load_csv(str(source))
        window.tabs.setCurrentIndex(2)
        assert (window.time_column.currentData(), window.value_column.currentData()) == ("日付", "件数")
        window.unit.setText("人")
        window.lite_series.trend.click()
        wait_for_job()
        assert window.lite_series.directory is not None, window.lite_series.error.text()
        assert (window.lite_series.directory / BP_REPORT).is_file()
        window.lite_series.predict.click()
        wait_for_job()
        assert window.lite_series.directory is not None, window.lite_series.error.text()
        lite_report = window.lite_series.directory / BP_REPORT
        assert "採用結果" in load_workbook(lite_report).sheetnames, window.lite_series.error.text()

        window.tabs.setCurrentIndex(1)
        assert (window.value_column.currentData(), window.unit.text()) == ("件数", "人")
        window.detail_series.method.setCurrentIndex(window.detail_series.method.findData("moving_average"))
        window.detail_series.predict.click()
        wait_for_job()
        assert window.detail_series.directory is not None, window.detail_series.error.text()
        details = window.detail_series.directory / BP_REPORT
        assert details != lite_report and "方式別結果" in load_workbook(details).sheetnames

        class SaveDialog:
            AcceptMode = QFileDialog.AcceptMode

            def __init__(self, *args):
                pass

            def setAcceptMode(self, *args):
                pass

            def setDefaultSuffix(self, *args):
                pass

            def selectFile(self, name):
                assert name.startswith("series_") and name.endswith(".xlsx")

            def exec(self):
                return QDialog.DialogCode.Accepted

            def selectedFiles(self):
                return [str(tmp_path / "chosen.xlsx")]

            def deleteLater(self):
                pass

        monkeypatch.setattr(bp_desktop, "QFileDialog", SaveDialog)
        window.detail_series.save.click()
        assert (tmp_path / "chosen.xlsx").read_bytes() == details.read_bytes()

        window.tabs.setCurrentIndex(0)
        iris = Path(__file__).resolve().parents[1] / "data/reference/iris.csv"
        window.load_csv(str(iris))
        assert not window.tabs.isTabEnabled(1) and not window.tabs.isTabEnabled(2)
        window.target.setCurrentIndex(window.target.findData("target"))
        window.depth.setCurrentIndex(window.depth.findData("shallow"))
        window.run_button.click()
        wait_for_job()
        assert window.directory is not None, window.error.text()
        assert (window.directory / BP_REPORT).is_file()
        assert window.lite_series.directory is None and window.detail_series.directory is None
    finally:
        if window.job is not None:
            window.job.wait()
            app.processEvents()
        window.close()
