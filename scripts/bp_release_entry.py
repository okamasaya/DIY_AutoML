"""Entry point for the standalone BP application and its build smoke test."""

from io import BytesIO
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from zipfile import ZipFile


BP_VERSION = "0.1.4"


def smoke_test(output):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["MPLCONFIGDIR"] = str(output / "matplotlib")
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    import numpy as np
    from openpyxl import load_workbook
    import pandas as pd
    from PySide6.QtCore import QEventLoop, QTimer, qVersion
    from PySide6.QtWidgets import QApplication

    from diy_automl.bp_analysis_export import make_analysis_archive
    from diy_automl.bp_desktop import BpWindow, save_workbook_copy
    from diy_automl.bp_evaluation import BP_REPORT
    from diy_automl.bp_profile import desktop_profile
    from diy_automl.bp_series import MODEL_LABELS

    if os.environ.get("BP_VERIFY_PROFILE") == "1" and not desktop_profile():
        raise RuntimeError("The build configuration is missing from the unpacked app")

    rng = np.random.default_rng(42)
    t = np.arange(84)
    dates = pd.date_range("2020-01-01", periods=len(t), freq="MS")
    values = np.rint(110 + t + 12 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, len(t))).astype(int)
    monthly = output / "monthly.csv"
    pd.DataFrame({"日付": dates.strftime("%Y-%m-%d"), "件数": values}).to_csv(monthly, index=False, encoding="cp932")
    learning = output / "classification.csv"
    labels = np.repeat([0, 1, 2], 30)
    samples = rng.normal(loc=3 * labels[:, None], size=(len(labels), 3))
    frame = pd.DataFrame(samples, columns=["高さ", "幅", "長さ"])
    frame["種類"] = np.array(["花", "葉", "髙"])[labels]
    frame.to_csv(learning, index=False, encoding="cp932")

    app = QApplication([])
    window = BpWindow(output / "runs", release_version=BP_VERSION)
    icon = window.windowIcon()
    for size in (16, 32):
        if icon.pixmap(size, size).width() != size:
            raise RuntimeError(f"The application icon could not be loaded at {size} pixels")
    window.show()
    tabs = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    if tabs != ["学習比較", "時系列（詳細）", "時系列（Lite）", "入力データ"] or window.tabs.currentIndex() != 0:
        raise RuntimeError(f"Unexpected tabs: {tabs}")

    def run(button, page, name, *, after_start=None):
        button.click()
        if window.job is None:
            raise RuntimeError(f"Could not start {name}")
        if after_start is not None:
            after_start()
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        window.job.finished.connect(loop.quit)
        timer.timeout.connect(loop.quit)
        timer.start(120_000)
        loop.exec()
        timer.stop()
        if window.job is not None:
            raise TimeoutError(f"{name} did not finish")
        if page.directory is None:
            raise RuntimeError(f"{name}: {page.error.text()}")
        destination = output / f"{name}.xlsx"
        save_workbook_copy(page.directory / BP_REPORT, destination)
        return load_workbook(destination)

    window.load_csv(str(learning))
    if window.tabs.currentIndex() != window.input_tab or any(window.tabs.isTabEnabled(i) for i in (1, 2)):
        raise RuntimeError("The input tab did not open or offered time series without a time column")
    window.move_tab(1)
    if window.tabs.currentIndex() != 0:
        raise RuntimeError("Tab navigation did not skip disabled tabs")
    window.show_help()
    window.help_window.search.setText("予測区間")
    if not window.help_window.matches or "予測区間" not in window.help_window.body.toPlainText():
        raise RuntimeError("The help search did not find the corresponding instructions")
    window.help_window.close()
    window.target.setCurrentIndex(window.target.findData("種類"))
    window.depth.setCurrentIndex(window.depth.findData("shallow"))
    workbook = run(window.run_button, window, "learning")
    if not workbook["評価グラフ"]._charts:
        raise RuntimeError("Missing learning chart")
    analysis = make_analysis_archive(tuple(window.results.values()), "shallow")
    with ZipFile(BytesIO(analysis)) as archive:
        if set(archive.namelist()) != {"evaluation-summary.md", "ai-analysis-ja.txt", "ai-analysis-en.txt"}:
            raise RuntimeError("Missing AI analysis export files")
        summary = archive.read("evaluation-summary.md").decode("utf-8")
        if "| Held-out rows | 18 |" not in summary or "髙" in summary or str(learning) in summary:
            raise RuntimeError("Unexpected data in the AI analysis export")

    window.load_csv(str(monthly))
    model = window.input_page.model
    if not model.setData(model.index(0, 1), "101"):
        raise RuntimeError("Could not edit an input cell")
    edited = output / "monthly-edited.csv"
    window.save_input_copy(edited)
    if window.source != edited or int(pd.read_csv(edited)["件数"].iat[0]) != 101 or not window.tabs.isTabEnabled(2):
        raise RuntimeError("The edited copy was not saved and activated")
    window.tabs.setCurrentIndex(2)
    window.unit.setText("件")
    lite = window.lite_series
    workbook = run(lite.trend, lite, "trend")
    if not workbook["時系列"]._charts:
        raise RuntimeError("Missing Lite trend chart")
    lite.horizon.setValue(3)
    trend = lite.chart
    ymin, ymax = trend.full_view[1]
    view = ((24.0, 60.0), (ymin + 0.2 * (ymax - ymin), ymin + 0.8 * (ymax - ymin)))

    def adjust_view():
        if lite.chart is not trend or trend.view_limits() != trend.full_view:
            raise RuntimeError("The trend chart was not available when the forecast started")
        trend.axes.set_xlim(view[0])
        trend.axes.set_ylim(view[1])

    workbook = run(lite.predict, lite, "lite", after_start=adjust_view)
    if workbook["採用結果"].max_row != 4 or not workbook["時系列"]._charts:
        raise RuntimeError("Incomplete Lite forecast")
    if lite.chart.view_limits() != view:
        raise RuntimeError("The forecast did not keep the view adjusted during the run")
    language = {action.data(): action for action in window.language_actions.actions()}
    sizes = {action.data(): action for action in window.font_actions.actions()}
    language["en"].trigger()
    sizes["extra-large"].trigger()
    if (window.tabs.tabText(2) != "Time series (Lite)" or lite.chart.axes.get_xlabel() != "Date/time"
            or lite.chart.view_limits() != view or window.font().pointSizeF() <= window.base_font.pointSizeF()):
        raise RuntimeError("Changing the display settings did not preserve the chart or update the UI")
    language["ja"].trigger()
    sizes["standard"].trigger()
    lite.chart.toolbar.actions()[0].trigger()
    if lite.chart.view_limits() != lite.chart.full_view or lite.chart.full_view[0][1] <= trend.full_view[0][1]:
        raise RuntimeError("The full view did not include the new forecast dates")
    summary = dict(workbook["まず読む"].values)
    if summary["予測開始"] != "2027-01-01" or summary["予測終了"] != "2027-03-01":
        raise RuntimeError("The forecast is not based on the most recent observation")

    window.tabs.setCurrentIndex(1)
    window.detail_series.horizon.setValue(3)
    workbook = run(window.detail_series.predict, window.detail_series, "detail")
    methods = {row[1] for row in workbook["方式別結果"].iter_rows(min_row=2, values_only=True)}
    if not {"SARIMA", "ETS（指数平滑）", "ラグ勾配ブースティング"}.issubset(methods):
        raise RuntimeError(f"Missing detailed model results: {sorted(methods)}")
    chart = workbook["時系列"]._charts[0]
    if not chart.x_axis.title or not chart.y_axis.title or "候補設定" not in workbook.sheetnames:
        raise RuntimeError("Missing detailed chart titles or model trials")

    detail = window.detail_series
    detail.method.setCurrentIndex(detail.method.findData("sarima"))
    detail.season.setValue(12)
    started = perf_counter()
    workbook = run(detail.predict, detail, "sarima")
    sarima_seconds = round(perf_counter() - started, 3)
    if not any(row[0] == "SARIMA" and row[1] == "評価済み"
               for row in workbook["候補設定"].iter_rows(min_row=2, values_only=True)):
        raise RuntimeError("The packaged app did not complete SARIMA evaluation")

    trading = output / "285A-sample.csv"
    sessions = pd.bdate_range("2026-10-26", "2026-12-30").difference(pd.DatetimeIndex(["2026-11-03", "2026-11-23"]))
    closes = np.arange(len(sessions)) + 100
    pd.DataFrame({"Date": sessions, "Open": closes - 1, "High": closes + 1,
                  "Low": closes - 1, "Close": closes}).to_csv(trading, index=False)
    window.load_csv(str(trading))
    if not window.calendar.currentData() or window.value_column.currentData() != "Close":
        raise RuntimeError("Did not recognize the Tokyo daily trading CSV")
    window.tabs.setCurrentIndex(2)
    workbook = run(window.lite_series.predict, window.lite_series, "trading-days")
    meta = dict(workbook["まず読む"].values)
    if (meta["日付の扱い"], meta["予測開始"], meta["予測終了"]) != ("東証の取引日（日足）", "2027-01-04", "2027-01-06"):
        raise RuntimeError("The daily forecast did not skip the exchange holiday")
    app.processEvents()
    window.close()
    return {"version": BP_VERSION, "platform": platform.platform(), "machine": platform.machine(), "qt": qVersion(),
            "input_encoding": "cp932",
            "tabs": tabs, "models_scored": len(methods), "models_requested": len(MODEL_LABELS),
            "chart_view_persists": True, "ai_analysis_export": True, "localized_ui": True,
            "sarima_workflow_seconds": sarima_seconds,
            "workbooks": ["learning.xlsx", "trend.xlsx", "lite.xlsx", "detail.xlsx", "sarima.xlsx", "trading-days.xlsx"]}


def main():
    multiprocessing.freeze_support()
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        output = Path(sys.argv[2]).resolve()
        output.mkdir(parents=True, exist_ok=True)
        try:
            result = smoke_test(output)
        except Exception:
            import traceback
            (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            return 1
        (output / "smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0

    from diy_automl.bp_desktop import main as desktop_main

    return desktop_main(release_version=BP_VERSION)


if __name__ == "__main__":
    raise SystemExit(main())
