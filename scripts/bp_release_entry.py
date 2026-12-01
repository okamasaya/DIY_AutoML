"""Entry point for the standalone BP application and its build smoke test."""

import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys


BP_VERSION = "0.1.1"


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

    from diy_automl.bp_desktop import BpWindow, save_workbook_copy
    from diy_automl.bp_evaluation import BP_REPORT
    from diy_automl.bp_series import MODEL_LABELS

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
    window.show()
    tabs = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    if tabs != ["学習比較", "時系列（詳細）", "時系列（Lite）"] or window.tabs.currentIndex() != 0:
        raise RuntimeError(f"Unexpected tabs: {tabs}")

    def run(button, page, name):
        button.click()
        if window.job is None:
            raise RuntimeError(f"Could not start {name}")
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
    window.target.setCurrentIndex(window.target.findData("種類"))
    window.depth.setCurrentIndex(window.depth.findData("shallow"))
    workbook = run(window.run_button, window, "learning")
    if not workbook["評価グラフ"]._charts:
        raise RuntimeError("Missing learning chart")

    window.load_csv(str(monthly))
    window.tabs.setCurrentIndex(2)
    window.unit.setText("件")
    workbook = run(window.lite_series.trend, window.lite_series, "trend")
    if not workbook["時系列"]._charts:
        raise RuntimeError("Missing Lite trend chart")
    window.lite_series.horizon.setValue(3)
    workbook = run(window.lite_series.predict, window.lite_series, "lite")
    if workbook["採用結果"].max_row != 4 or not workbook["時系列"]._charts:
        raise RuntimeError("Incomplete Lite forecast")

    window.tabs.setCurrentIndex(1)
    window.detail_series.horizon.setValue(3)
    workbook = run(window.detail_series.predict, window.detail_series, "detail")
    methods = {row[1] for row in workbook["方式別結果"].iter_rows(min_row=2, values_only=True)}
    if not {"SARIMA", "ETS（指数平滑）", "ラグ勾配ブースティング"}.issubset(methods):
        raise RuntimeError(f"Missing detailed model results: {sorted(methods)}")
    chart = workbook["時系列"]._charts[0]
    if not chart.x_axis.title or not chart.y_axis.title or "候補設定" not in workbook.sheetnames:
        raise RuntimeError("Missing detailed chart titles or model trials")
    app.processEvents()
    window.close()
    return {"version": BP_VERSION, "platform": platform.platform(), "machine": platform.machine(), "qt": qVersion(),
            "input_encoding": "cp932",
            "tabs": tabs, "models_scored": len(methods), "models_requested": len(MODEL_LABELS),
            "workbooks": ["learning.xlsx", "trend.xlsx", "lite.xlsx", "detail.xlsx"]}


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
