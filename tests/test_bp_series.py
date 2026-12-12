"""Regression coverage for the BP time-series workbooks and tab flow."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
import pandas as pd
import pytest

from diy_automl.bp_evaluation import BP_REPORT
from diy_automl.bp_series import MissingSchedule, SeriesOptions, analyze_series, prepare_series_imputation, run_series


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


def test_imputation_restarts_forecast_and_keeps_measured_targets(tmp_path):
    source, months, _ = monthly_csv(tmp_path / "missing.csv")
    frame = pd.read_csv(source).drop(index=13)
    frame.loc[[14, 63], "件数"] = np.nan
    frame.to_csv(source, index=False)
    original = source.read_bytes()
    options = SeriesOptions("日付", "件数", predict=True, horizon=3)
    with pytest.raises(MissingSchedule):
        prepare_series_imputation(source, options)
    plan = prepare_series_imputation(source, options, frequency="MS")
    assert plan.labels[plan.inserted].tolist() == [months[13].strftime("%Y-%m-%d")]
    output, result = run_series(source, tmp_path / "result", options, lambda _: None, imputation=plan)
    assert source.read_bytes() == original
    assert result.evaluation[0] > plan.selection[1]
    assert result.chart.loc[[13, 14, 63], "実績"].isna().all()
    assert result.chart.loc[[13, 14, 63], "補完値"].notna().all()
    measured = np.isfinite(plan.observed)
    for key in ("selection_origins", "calibration_origins", "evaluation_origins"):
        origins = result.forecast[key]
        assert measured[origins].all() and measured[origins[:, None] + np.arange(1, 4)].all()
    book = load_workbook(output / BP_REPORT)
    assert book["補完記録"].max_row == 4 and book["補完方式比較"].max_row == 5
    assert [(row[2], row[3], row[4]) for row in list(book["欠損区間"].values)[1:]] == [(2, 1, 2), (1, 0, 1)]
    frame.loc[71, "件数"] += 100
    frame.to_csv(source, index=False)
    updated = prepare_series_imputation(source, options, frequency="MS")
    assert updated.method == plan.method
    np.testing.assert_allclose(updated.filled[[13, 14, 63]], plan.filled[[13, 14, 63]])
    with pytest.raises(ValueError, match="入力 CSV が変更"):
        run_series(source, tmp_path / "stale", options, lambda _: None, imputation=plan)


def test_jpx_imputation_uses_sessions_and_keeps_holidays_closed(tmp_path):
    pytest.importorskip("exchange_calendars")
    days = pd.bdate_range("2026-08-03", "2026-12-30").difference(pd.DatetimeIndex([
        "2026-08-11", "2026-09-21", "2026-09-22", "2026-09-23", "2026-10-12", "2026-11-03", "2026-11-23",
    ]))
    source = tmp_path / "daily.csv"
    frame = pd.DataFrame({"Date": days, "Close": np.arange(len(days)) + 100})
    frame[frame["Date"] != "2026-09-24"].to_csv(source, index=False)
    options = SeriesOptions("Date", "Close", predict=True, horizon=3, trading_days=True)
    plan = prepare_series_imputation(source, options)
    assert plan.labels[plan.inserted].tolist() == ["2026-09-24"]
    assert not any(day in plan.labels for day in ("2026-09-21", "2026-09-22", "2026-09-23"))
    result = analyze_series(source, options, imputation=plan)
    assert result.chart["日時"].iloc[-3:].tolist() == ["2027-01-04", "2027-01-05", "2027-01-06"]


def test_imputation_inspects_all_gaps_and_blocks_forecast_with_unresolved_slots(tmp_path):
    source, months, _ = monthly_csv(tmp_path / "unresolved.csv")
    options = SeriesOptions("日付", "件数", predict=True, horizon=3)
    complete = prepare_series_imputation(source, options)
    assert not complete.can_predict and not list(complete.gap_rows())

    frame = pd.read_csv(source)
    frame.loc[[0, 13, 28, 29, 30, 71], "件数"] = np.nan
    frame.to_csv(source, index=False)
    plan = prepare_series_imputation(source, options)
    assert not plan.can_predict
    assert [row[0] for row in plan.cells()] == [months[13].strftime("%Y-%m-%d")]
    assert [(row[2], row[4], row[5]) for row in plan.gap_rows()] == [
        (1, 0, "先頭の欠損"), (1, 1, "補完済み"), (3, 0, "連続2件を超えています"), (1, 0, "末尾の欠損"),
    ]
    too_far = prepare_series_imputation(source, SeriesOptions("日付", "件数", predict=True, horizon=365))
    assert "予測の長さ" in too_far.message and not too_far.can_predict
    assert list(too_far.gap_rows())[1][5] == "補完方式を選定できませんでした"
    with pytest.raises(ValueError, match="未補完の欠損"):
        analyze_series(source, options, imputation=plan)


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
    from matplotlib.backend_bases import MouseEvent
    from PySide6.QtCore import QEventLoop, QPoint, QSettings, QTimer
    from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

    from diy_automl import bp_desktop

    app = QApplication.instance() or QApplication([])
    preferences = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    window = bp_desktop.BpWindow(tmp_path / "runs", preferences=preferences)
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

    def drag(chart, start, end):
        chart.canvas.draw()
        bounds = chart.axes.bbox
        for event_name, (x, y) in (("button_press_event", start), ("motion_notify_event", end),
                                   ("button_release_event", end)):
            event = MouseEvent(event_name, chart.canvas, bounds.x0 + x * bounds.width,
                               bounds.y0 + y * bounds.height, button=1)
            chart.canvas.callbacks.process(event_name, event)

    def positions(*fields):
        app.processEvents()
        return [field.mapTo(window, QPoint()) for field in fields]

    try:
        assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
            "学習比較", "時系列（詳細）", "時系列（Lite）", "入力データ",
        ]
        assert window.tabs.currentIndex() == 0
        window.load_csv(str(source))
        window.tabs.setCurrentIndex(2)
        assert (window.time_column.currentData(), window.value_column.currentData()) == ("日付", "件数")
        window.unit.setText("人")
        lite = window.lite_series
        fields = (window.time_column, window.value_column, window.calendar, lite.horizon)
        before = positions(*fields)
        lite.trend.click()
        wait_for_job()
        assert lite.directory is not None, lite.error.text()
        assert (lite.directory / BP_REPORT).is_file()
        assert positions(*fields) == before

        trend = lite.chart
        home, zoom, pan = trend.toolbar.actions()
        assert [action.text() for action in (home, zoom, pan)] == ["全体表示", "拡大", "移動"]
        zoom.trigger()
        drag(trend, (.2, .2), (.7, .7))
        assert trend.adjusted_view() is not None
        lite.predict.click()
        assert lite.chart is trend and trend.view_limits() == trend.full_view
        # The Qt result signal is queued until the main event loop runs again.
        drag(trend, (.25, .25), (.65, .65))
        zoomed = trend.view_limits()
        assert zoomed[0][1] - zoomed[0][0] < trend.full_view[0][1] - trend.full_view[0][0]
        assert zoomed[1][1] - zoomed[1][0] < trend.full_view[1][1] - trend.full_view[1][0]
        pan.trigger()
        drag(trend, (.45, .45), (.55, .55))
        adjusted = trend.adjusted_view()
        assert adjusted is not None and adjusted != zoomed
        wait_for_job()
        assert lite.directory is not None, lite.error.text()
        assert lite.chart.view_limits() == adjusted
        assert positions(*fields) == before
        chart, directory = lite.chart, lite.directory
        view_before_switch = chart.view_limits()
        language_actions = {action.data(): action for action in window.language_actions.actions()}
        font_actions = {action.data(): action for action in window.font_actions.actions()}
        language_actions["en"].trigger()
        font_actions["extra-large"].trigger()
        assert window.tabs.tabText(2) == "Time series (Lite)"
        assert window.tabs.currentIndex() == 2
        assert chart is lite.chart and lite.directory == directory and chart.view_limits() == view_before_switch
        assert chart.axes.get_xlabel() == "Date/time"
        assert chart.toolbar.actions()[0].text() == "Reset view"
        assert lite.horizon.suffix() == " period ahead"
        assert window.value_column.currentData() == "件数"
        assert window.font().pointSizeF() > window.base_font.pointSizeF()
        window.show_help()
        window.help_window.search.setText("forecast horizon")
        assert window.help_window.matches
        assert "Forecast" in window.help_window.body.toPlainText()
        window.help_window.close()
        preferences.sync()
        reopened = bp_desktop.BpWindow(tmp_path / "reopened", preferences=preferences)
        assert reopened.run_button.text() == "Run comparison"
        assert reopened.font_size == "extra-large"
        reopened.close()
        language_actions["ja"].trigger()
        font_actions["standard"].trigger()
        lite.chart.toolbar.actions()[0].trigger()
        assert lite.chart.view_limits() == lite.chart.full_view
        assert lite.chart.full_view[0][1] > trend.full_view[0][1]
        lite_report = lite.directory / BP_REPORT
        assert "採用結果" in load_workbook(lite_report).sheetnames, lite.error.text()

        window.tabs.setCurrentIndex(1)
        assert (window.value_column.currentData(), window.unit.text()) == ("件数", "人")
        detail = window.detail_series
        fields = (window.time_column, detail.method, detail.horizon, detail.season, detail.first, detail.last)
        before = positions(*fields)
        detail.method.setCurrentIndex(detail.method.findData("moving_average"))
        detail.predict.click()
        wait_for_job()
        assert detail.directory is not None, detail.error.text()
        assert detail.chart.view_limits() == detail.chart.full_view
        assert positions(*fields) == before
        details = detail.directory / BP_REPORT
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
        assert not window.analysis_button.isEnabled()
        window.target.setCurrentIndex(window.target.findData("target"))
        window.depth.setCurrentIndex(window.depth.findData("shallow"))
        window.run_button.click()
        wait_for_job()
        assert window.directory is not None, window.error.text()
        assert (window.directory / BP_REPORT).is_file()
        assert window.lite_series.directory is None and window.detail_series.directory is None

        class AnalysisDialog(SaveDialog):
            def selectFile(self, name):
                assert name.startswith("UC_AutoMaiL_AI-analysis_") and name.endswith(".zip")

            def selectedFiles(self):
                return [str(tmp_path / "analysis.zip")]

        monkeypatch.setattr(bp_desktop, "QFileDialog", AnalysisDialog)
        assert window.analysis_button.isEnabled()
        window.analysis_button.click()
        with ZipFile(tmp_path / "analysis.zip") as archive:
            assert set(archive.namelist()) == {"evaluation-summary.md", "ai-analysis-ja.txt", "ai-analysis-en.txt"}
            assert "| Held-out rows | 30 |" in archive.read("evaluation-summary.md").decode("utf-8")
        window.depth.setCurrentIndex(window.depth.findData("normal"))
        assert not window.analysis_button.isEnabled()
    finally:
        if window.job is not None:
            window.job.wait()
            app.processEvents()
        window.close()


def test_qt_imputation_button_previews_and_restarts_forecast(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QDialog, QInputDialog, QPushButton, QTableWidget

    from diy_automl.bp_desktop import BpWindow, ImputationDialog

    source, months, _ = monthly_csv(tmp_path / "one-gap.csv")
    frame = pd.read_csv(source).drop(index=22)
    frame.loc[10, "件数"] = np.nan
    frame.to_csv(source, index=False)
    shown = []

    def confirm(dialog):
        table = dialog.findChild(QTableWidget, "gapSummary")
        assert dialog.findChild(QPushButton, "imputeAndForecast").isEnabled()
        shown.extend(table.item(row, 0).text() for row in range(table.rowCount()))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ImputationDialog, "exec", confirm)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: ("月初", True))
    app = QApplication.instance() or QApplication([])
    window = BpWindow(tmp_path / "runs")
    window.load_csv(str(source))
    window.tabs.setCurrentIndex(2)
    window.lite_series.horizon.setValue(2)
    window.show()
    loop = QEventLoop()
    check = QTimer()
    check.setInterval(20)
    check.timeout.connect(lambda: loop.quit() if window.job is None else None)
    try:
        window.lite_series.impute.click()
        assert window.job is not None
        check.start()
        QTimer.singleShot(30_000, loop.quit)
        loop.exec()
        check.stop()
        assert window.job is None
        assert shown == [months[10].strftime("%Y-%m-%d"), months[22].strftime("%Y-%m-%d")]
        assert window.lite_series.directory is not None, window.lite_series.error.text()
        assert "補完記録" in load_workbook(window.lite_series.directory / BP_REPORT).sheetnames
    finally:
        if window.job is not None:
            window.job.wait()
            app.processEvents()
        window.close()


def test_qt_incomplete_imputation_preview_disables_forecast(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QPushButton, QTableWidget

    from diy_automl.bp_series_panel import ImputationDialog

    source, _, _ = monthly_csv(tmp_path / "needs-data.csv")
    frame = pd.read_csv(source)
    frame.loc[[25, 71], "件数"] = np.nan
    frame.to_csv(source, index=False)
    plan = prepare_series_imputation(source, SeriesOptions("日付", "件数", predict=True))
    app = QApplication.instance() or QApplication([])
    dialog = ImputationDialog(None, plan)
    try:
        table = dialog.findChild(QTableWidget, "gapSummary")
        assert table.item(1, 5).text() == "末尾の欠損"
        assert not dialog.findChild(QPushButton, "imputeAndForecast").isEnabled()
    finally:
        dialog.close()


def test_qt_session_popup_is_black_and_white(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication, QLabel

    from diy_automl.bp_help import session_popup

    app = QApplication.instance() or QApplication([])
    dialog = session_popup(None, "確認メッセージ")
    dialog.show()
    try:
        app.processEvents()
        assert dialog.grab().toImage().pixelColor(1, 1).name() == "#000000"
        label = dialog.findChild(QLabel, "sessionText")
        assert label.text() == "確認メッセージ"
        assert label.palette().color(QPalette.ColorRole.WindowText).name() == "#ffffff"
    finally:
        dialog.close()
