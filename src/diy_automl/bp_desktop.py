"""Qt desktop entry point for comparing learning methods from a local CSV."""

import argparse
from datetime import date
from functools import partial
import logging
from pathlib import Path
import re
import sys
import time

from PySide6.QtCore import QIODevice, QKeyCombination, QSaveFile, QSettings, QSignalBlocker, QStandardPaths, QThread, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QActionGroup, QDesktopServices, QFont, QFontDatabase, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLineEdit, QProgressBar,
    QMenuBar, QMessageBox, QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from .bp_analysis_export import make_analysis_archive
from .bp_csv import CSV_ENCODING_ERROR, bp_csv_encoding
from .bp_desktop_workflow import (
    ALL, CLASSIFICATION, CLUSTERING, DEPTH_LABELS, METRICS, MODE_LABELS, REINFORCEMENT,
    compare_csv, model_label,
)
from .bp_evaluation import BP_REPORT
from .bp_help import HelpWindow, session_popup
from .bp_input import InputPanel, read_input, time_columns
from .bp_locale import DesktopLocale, LocalizedLabel
from .bp_preview import preview_columns, result_path
from .bp_profile import desktop_profile
from .bp_reinforcement import COLUMNS, INPUT_HINT
from .bp_series import MissingSchedule, prepare_series_imputation, run_series
from .bp_series_panel import JAPANESE_FONTS, ImputationDialog, SeriesPanel
from .bp_trading_days import is_jpx_daily_export


def csv_source(path):
    source = Path(path).resolve(strict=True)
    if source.suffix.lower() != ".csv" or not source.is_file():
        raise ValueError("CSV ファイルを1つ選んでください。")
    columns, error = preview_columns(source, encoding=bp_csv_encoding(source))
    if error and error["type"] == "UnicodeDecodeError":
        raise ValueError(CSV_ENCODING_ERROR)
    if error or not columns:
        raise ValueError("見出しに名前のある列が必要です。")
    return source, columns


def save_workbook_copy(source, destination):
    save_bytes(source.read_bytes(), destination)


def save_bytes(data, destination):
    output = QSaveFile(str(destination))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    if output.write(data) != len(data):
        message = output.errorString()
        output.cancelWriting()
        raise OSError(message)
    if not output.commit():
        raise OSError(output.errorString())


STYLE = """
QWidget#bpWindow { background: #f3f6fb; }
QLabel { color: #1b2b42; }
QLabel#heading { font-size: 28px; font-weight: bold; }
QLabel#section { font-size: 17px; font-weight: bold; }
QLabel#detail { color: #4d617a; }
QLabel#error { color: #9b2828; }
QLabel#metric { font-size: 22px; font-weight: bold; color: #173967; }
QFrame#dropArea {
    background: #ffffff;
    border: 2px dashed #a9bdd7;
    border-radius: 12px;
}
QFrame#resultPanel { background: #ffffff; border-radius: 12px; }
QComboBox { min-height: 30px; }
QLineEdit, QSpinBox { min-height: 26px; }
QTabBar::tab { padding: 10px 15px; }
QPushButton { padding: 6px 13px; min-height: 23px; }
QPushButton#runButton {
    background: #234d85;
    border: 1px solid #234d85;
    border-radius: 6px;
    color: white;
    font-weight: bold;
}
QPushButton#runButton:hover { background: #193c6b; }
QPushButton#runButton:focus { border: 2px solid #80a5d6; }
QPushButton#runButton:disabled { background: #e0e7f1; border-color: #e0e7f1; color: #596b82; }
"""

SESSION_STYLE = """
QWidget#bpWindow, QDialog#bpHelp {
    background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1, stop: 0 #170809, stop: .6 #4b1018, stop: 1 #921b2d);
}
QFrame#dropArea, QFrame#resultPanel { background: #201319; border-color: #a34e58; }
QWidget#bpWindow QLabel, QDialog#bpHelp QLabel { color: #fff2f2; }
QWidget#bpWindow QLabel#error { color: #ffb3bc; }
QWidget#bpWindow QTabWidget > QStackedWidget, QWidget#bpWindow QScrollArea, QWidget#bpWindow QScrollArea > QWidget > QWidget {
    background: #35151c;
}
QWidget#bpWindow QPushButton#runButton:enabled { background: #942035; border-color: #b24c5d; }
"""


FONT_SIZES = {"standard": ("標準", 1.0), "large": ("大", 1.15), "extra-large": ("特大", 1.3)}


def text_label(words, text="", role=None):
    label = LocalizedLabel(words)
    label.setText(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    if role:
        label.setObjectName(role)
    return label


def japanese_font_family():
    available = set(QFontDatabase.families(QFontDatabase.WritingSystem.Japanese))
    if available:
        return next((name for name in JAPANESE_FONTS if name in available), sorted(available)[0])
    # Some Qt platforms do not expose their system font database, even when font files are installed.
    from matplotlib.font_manager import findfont, get_font_names

    available = set(get_font_names())
    family = next((name for name in JAPANESE_FONTS if name in available), None)
    if family is not None:
        font_id = QFontDatabase.addApplicationFont(findfont(family))
        families = QFontDatabase.applicationFontFamilies(font_id)
        return families[0] if families else None
    return None


class CsvDropArea(QFrame):
    file_dropped = Signal(str)

    def __init__(self, words):
        super().__init__()
        self.setObjectName("dropArea")
        self.setAcceptDrops(True)
        self.caption = text_label(words, "CSV をここにドロップ", "section")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.choose = words.button("CSV ファイルを選ぶ…")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 15, 16, 15)
        layout.addWidget(self.caption)
        layout.addWidget(self.choose, alignment=Qt.AlignmentFlag.AlignHCenter)

    @staticmethod
    def csv_path(event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            path = urls[0].toLocalFile()
            if Path(path).suffix.lower() == ".csv":
                return path
        return None

    def dragEnterEvent(self, event):
        if self.csv_path(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        if path := self.csv_path(event):
            self.file_dropped.emit(path)
            event.acceptProposedAction()
        else:
            event.ignore()


class ComparisonJob(QThread):
    progress = Signal(str)
    evaluated = Signal(object)
    saved = Signal(object, float)
    failed = Signal(str)

    def __init__(self, source, output, mode, target, depth, environment, parent):
        super().__init__(parent)
        self.source = source
        self.output = output
        self.mode = mode
        self.target = target
        self.depth = depth
        self.environment = environment

    def run(self):
        start = time.perf_counter()
        try:
            directory = compare_csv(
                self.source, result_path(self.output), self.mode, self.target, self.depth,
                environment_csv=self.environment, progress=self.progress.emit, on_result=self.evaluated.emit,
            )
        except Exception as error:
            logging.exception("BP comparison failed")
            self.failed.emit(f"比較を完了できませんでした。\n{error}")
        else:
            self.saved.emit(directory, time.perf_counter() - start)


class SeriesJob(QThread):
    progress = Signal(str)
    completed = Signal(object, object)
    failed = Signal(str)

    def __init__(self, source, output, options, parent, *, imputation=None):
        super().__init__(parent)
        self.source, self.output, self.options = source, output, options
        self.imputation = imputation

    def run(self):
        try:
            output, result = run_series(self.source, result_path(self.output), self.options, self.progress.emit,
                                        imputation=self.imputation)
        except (OSError, ValueError, ImportError) as error:
            self.failed.emit(str(error))
        except Exception as error:
            logging.exception("BP time-series analysis failed")
            self.failed.emit(f"時系列の処理を完了できませんでした。\n{error}")
        else:
            self.completed.emit(output, result)


class ImputationJob(QThread):
    def __init__(self, source, options, frequency, parent):
        super().__init__(parent)
        self.source, self.options, self.frequency = source, options, frequency
        self.plan = None
        self.error = ""
        self.needs_frequency = False

    def run(self):
        try:
            self.plan = prepare_series_imputation(self.source, self.options, frequency=self.frequency)
        except MissingSchedule:
            self.needs_frequency = True
        except (OSError, ValueError, ImportError) as error:
            self.error = str(error)
        except Exception as error:
            logging.exception("BP time-series imputation failed")
            self.error = f"欠損値の処理を完了できませんでした。\n{error}"


class BpWindow(QWidget):
    def __init__(self, output, *, release_version=None, preferences=None):
        super().__init__()
        self.output = output
        self.source = None
        self.environment = None
        self.directory = None
        self.saved_report = None
        self.job = None
        self.series_job_panel = None
        self.results = {}
        self.result_manually_selected = False
        self.help_window = None
        self.standard_session = False
        self.preferences = preferences
        language = preferences.value("language", "ja", type=str) if preferences is not None else "ja"
        self.words = DesktopLocale(language, self)
        size = preferences.value("fontSize", "standard", type=str) if preferences is not None else "standard"
        self.font_size = size if size in FONT_SIZES else "standard"
        self.active_columns = ()
        self.detected_times = ()

        self.setObjectName("bpWindow")
        self.setWindowTitle(f"UC_AutoMaiL  |  GUI {release_version}" if release_version else "UC_AutoMaiL  |  GUI")
        self.setWindowIcon(QIcon(QPixmap(str(Path(__file__).with_name("bp_icon.jpg")))))
        self.setMinimumWidth(550)
        self.resize(830, 765)
        self.base_font = QFont(self.font())
        self.base_font.setPointSizeF(self.fontInfo().pointSizeF())
        if family := japanese_font_family():
            self.base_font.setFamily(family)
        self.apply_font_size()

        make_label = partial(text_label, self.words)
        self.drop_area = CsvDropArea(self.words)
        self.drop_area.choose.clicked.connect(self.choose_csv)
        self.drop_area.file_dropped.connect(self.load_csv)
        self.method = QComboBox()
        self.words.add_choices(self.method, MODE_LABELS.items())
        self.depth = QComboBox()
        self.words.add_choices(self.depth, DEPTH_LABELS.items())
        self.depth.setCurrentIndex(self.depth.findData("normal"))
        self.target = QComboBox()
        self.target_label = make_label("正解列")
        self.target_label.setBuddy(self.target)
        self.run_button = self.words.button("比較を実行")
        self.run_button.setObjectName("runButton")
        self.run_button.clicked.connect(self.start_comparison)
        self.hint = make_label(role="detail")
        self.status = make_label(role="detail")
        self.error = make_label(role="error")
        self.error.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.error.hide()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)

        settings = QHBoxLayout()
        method_label = make_label("学習方法")
        method_label.setBuddy(self.method)
        settings.addWidget(method_label)
        settings.addWidget(self.method, stretch=1)
        depth_label = make_label("探索の深さ")
        depth_label.setBuddy(self.depth)
        settings.addWidget(depth_label)
        settings.addWidget(self.depth, stretch=1)

        inputs = QHBoxLayout()
        inputs.addWidget(self.target_label)
        inputs.addWidget(self.target, stretch=1)
        inputs.addWidget(self.run_button)

        self.environment_row = QWidget()
        environment_layout = QHBoxLayout(self.environment_row)
        environment_layout.setContentsMargins(0, 0, 0, 0)
        environment_layout.addWidget(make_label("環境 CSV（任意）"))
        self.environment_name = make_label("未指定", "detail")
        environment_layout.addWidget(self.environment_name, stretch=1)
        self.environment_choose = self.words.button("環境 CSV を選ぶ…")
        self.environment_choose.clicked.connect(self.choose_environment)
        environment_layout.addWidget(self.environment_choose)
        self.environment_clear = self.words.button("解除")
        self.environment_clear.clicked.connect(self.clear_environment)
        environment_layout.addWidget(self.environment_clear)

        self.result_panel = QFrame()
        self.result_panel.setObjectName("resultPanel")
        result_layout = QVBoxLayout(self.result_panel)
        result_layout.setContentsMargins(17, 14, 17, 14)
        result_header = QHBoxLayout()
        result_header.addWidget(make_label("速報", "section"), stretch=1)
        self.result_mode = QComboBox()
        self.result_mode.currentIndexChanged.connect(self.render_result)
        self.result_mode.activated.connect(self.select_result)
        result_header.addWidget(self.result_mode)
        result_layout.addLayout(result_header)
        self.model = make_label(role="section")
        self.conditions = make_label(role="detail")
        result_layout.addWidget(self.model)
        self.runner_up = make_label(role="detail")
        result_layout.addWidget(self.runner_up)
        result_layout.addWidget(self.conditions)

        metrics = QHBoxLayout()
        self.metrics = []
        for _ in range(5):
            card = QWidget()
            metric = QVBoxLayout(card)
            metric.setContentsMargins(0, 0, 0, 0)
            label = make_label(role="detail")
            value = make_label(role="metric")
            metric.addWidget(label)
            metric.addWidget(value)
            self.metrics.append((card, label, value))
            metrics.addWidget(card, stretch=1)
        result_layout.addLayout(metrics)
        self.note = make_label(role="detail")
        result_layout.addWidget(self.note)
        self.save_button = self.words.button("名前を付けて保存…")
        self.save_button.clicked.connect(self.save_report_as)
        self.report_button = self.words.button("評価 Excel を開く")
        self.report_button.clicked.connect(self.open_result)
        self.folder_button = self.words.button("保存先を開く")
        self.folder_button.clicked.connect(lambda: self.open_result(folder=True))
        actions = QHBoxLayout()
        actions.addWidget(self.save_button)
        actions.addWidget(self.report_button)
        actions.addWidget(self.folder_button)
        actions.addStretch()
        result_layout.addLayout(actions)
        self.analysis_button = self.words.button("AI 分析用に保存…")
        self.analysis_button.clicked.connect(self.save_analysis_as)
        result_layout.addWidget(self.analysis_button, alignment=Qt.AlignmentFlag.AlignLeft)

        learning = QWidget()
        learning_layout = QVBoxLayout(learning)
        learning_layout.addLayout(settings)
        learning_layout.addLayout(inputs)
        for widget in (self.environment_row, self.hint, self.status, self.progress, self.error, self.result_panel):
            learning_layout.addWidget(widget)
        learning_layout.addStretch()

        self.time_column = QComboBox()
        self.value_column = QComboBox()
        self.calendar = QComboBox()
        self.words.add_choices(self.calendar, ((False, "自動（暦日・週次など）"), (True, "東証の取引日（日足）")))
        self.unit = QLineEdit()
        self.words.bind(self.unit.setPlaceholderText, "例  件")
        self.shared_series = QWidget()
        self.shared_series.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        shared = QVBoxLayout(self.shared_series)
        shared.setContentsMargins(0, 0, 0, 0)
        columns_row = QHBoxLayout()
        for caption, widget in (("日時列", self.time_column), ("数値列", self.value_column), ("単位（任意）", self.unit)):
            field = make_label(caption)
            field.setBuddy(widget)
            columns_row.addWidget(field)
            columns_row.addWidget(widget, stretch=1)
        shared.addLayout(columns_row)
        calendar_row = QHBoxLayout()
        calendar_label = make_label("日付の扱い")
        calendar_label.setBuddy(self.calendar)
        calendar_row.addWidget(calendar_label)
        calendar_row.addWidget(self.calendar, stretch=1)
        shared.addLayout(calendar_row)
        self.time_column.currentIndexChanged.connect(self.series_inputs_changed)
        self.value_column.currentIndexChanged.connect(self.series_inputs_changed)
        self.unit.textChanged.connect(self.series_inputs_changed)
        self.calendar.currentIndexChanged.connect(self.series_inputs_changed)

        self.detail_series = SeriesPanel(detailed=True, words=self.words)
        self.lite_series = SeriesPanel(detailed=False, words=self.words)
        self.series_panels = (self.detail_series, self.lite_series)
        for panel in self.series_panels:
            panel.run_requested.connect(lambda predict, page=panel: self.start_series(page, predict))
            panel.impute.clicked.connect(lambda checked=False, page=panel: self.start_imputation(page))
            panel.settings_changed.connect(lambda page=panel: self.series_inputs_changed(page=page))
            panel.save.clicked.connect(lambda checked=False, page=panel: self.save_report_as(panel=page))
            panel.open.clicked.connect(lambda checked=False, page=panel: self.open_result(panel=page))

        self.tabs = QTabWidget()
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(learning)
        self.input_page = InputPanel(self.words)
        self.tab_titles = ("学習比較", "時系列（詳細）", "時系列（Lite）", "入力データ")
        for page, title in zip((scroll, *self.series_panels, self.input_page), self.tab_titles, strict=True):
            self.tabs.addTab(page, self.words(title))
        self.input_tab = self.tabs.indexOf(self.input_page)
        self.input_page.save_requested.connect(self.save_input_as)
        self.input_page.date_column.currentIndexChanged.connect(self.input_time_changed)
        self.input_page.model.edited.connect(self.update_input_notice)
        self.tabs.currentChanged.connect(self.update_controls)
        self.source_error = make_label(role="error")
        self.source_error.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(10)
        menu = QMenuBar(self)
        self.add_view_menu(menu)
        help_menu = menu.addMenu("")
        self.words.bind(help_menu.setTitle, "ヘルプ")
        help_action = help_menu.addAction("")
        self.words.bind(help_action.setText, "使い方…")
        help_action.triggered.connect(self.show_help)
        layout.setMenuBar(menu)
        layout.addWidget(self.drop_area)
        layout.addWidget(self.source_error)
        layout.addWidget(self.tabs, stretch=1)
        self.result_panel.hide()
        self.method.currentIndexChanged.connect(self.settings_changed)
        self.depth.currentIndexChanged.connect(self.settings_changed)
        self.target.currentIndexChanged.connect(self.settings_changed)
        modifier = Qt.KeyboardModifier.MetaModifier if sys.platform == "darwin" else Qt.KeyboardModifier.ControlModifier
        self.tab_shortcuts = []
        for direction, modifiers in ((1, modifier), (-1, modifier | Qt.KeyboardModifier.ShiftModifier)):
            shortcut = QShortcut(QKeySequence(QKeyCombination(modifiers, Qt.Key.Key_Tab)), self)
            shortcut.activated.connect(lambda step=direction: self.move_tab(step))
            self.tab_shortcuts.append(shortcut)
        self.words.changed.connect(self.retranslate_options)
        self.retranslate_options()
        self.update_controls()
        self.update_input_notice()

    def add_view_menu(self, menu):
        view = menu.addMenu("")
        self.words.bind(view.setTitle, "表示")
        language = view.addMenu("")
        self.words.bind(language.setTitle, "言語")
        self.language_actions = QActionGroup(language)
        for value, caption in (("ja", "日本語"), ("en", "English")):
            action = language.addAction(caption)
            action.setData(value)
            action.setCheckable(True)
            action.setChecked(value == self.words.language)
            self.language_actions.addAction(action)
        self.language_actions.triggered.connect(self.choose_language)
        sizes = view.addMenu("")
        self.words.bind(sizes.setTitle, "文字サイズ")
        self.font_actions = QActionGroup(sizes)
        for value, (caption, _) in FONT_SIZES.items():
            action = sizes.addAction("")
            self.words.bind(action.setText, caption)
            action.setData(value)
            action.setCheckable(True)
            action.setChecked(value == self.font_size)
            self.font_actions.addAction(action)
        self.font_actions.triggered.connect(self.choose_font_size)

    def choose_language(self, action):
        language = action.data()
        self.words.set_language(language)
        if self.preferences is not None:
            self.preferences.setValue("language", language)

    def choose_font_size(self, action):
        self.font_size = action.data()
        self.apply_font_size()
        if self.preferences is not None:
            self.preferences.setValue("fontSize", self.font_size)

    def apply_font_size(self):
        factor = FONT_SIZES[self.font_size][1]
        font = QFont(self.base_font)
        font.setPointSizeF(self.base_font.pointSizeF() * factor)
        self.setFont(font)
        if self.help_window is not None:
            self.help_window.setFont(font)
        style = STYLE + (SESSION_STYLE if self.standard_session else "")
        self.setStyleSheet(re.sub(r"font-size: (\d+)px",
                                  lambda match: f"font-size: {round(int(match[1]) * factor)}px", style))

    def retranslate_options(self):
        for index, title in enumerate(self.tab_titles):
            self.tabs.setTabText(index, self.words(title))
        placeholders = (
            (self.target, self.words("指定しない")),
            (self.time_column, self.words("列を選択")),
            (self.value_column, self.words("列を選択")),
            (self.input_page.date_column, self.auto_date_caption()),
        )
        for combo, caption in placeholders:
            if combo.count() and combo.itemData(0) is None:
                with QSignalBlocker(combo):
                    combo.setItemText(0, caption)
        with QSignalBlocker(self.result_mode):
            for index in range(self.result_mode.count()):
                self.result_mode.setItemText(index, self.words(MODE_LABELS[self.result_mode.itemData(index)]))
        for panel in self.series_panels:
            panel.horizon.setSuffix(self.horizon_suffix(panel))

    def move_tab(self, step):
        current = self.tabs.currentIndex()
        for offset in range(1, self.tabs.count()):
            index = (current + step * offset) % self.tabs.count()
            if self.tabs.isTabEnabled(index):
                self.tabs.setCurrentIndex(index)
                break

    def show_help(self):
        if self.help_window is None:
            self.help_window = HelpWindow(self)
            self.help_window.setObjectName("bpHelp")
            self.help_window.session_requested.connect(self.open_standard_session)
        self.help_window.show()
        self.help_window.raise_()
        self.help_window.activateWindow()
        self.help_window.search.setFocus()

    def open_standard_session(self):
        message = desktop_profile().get("message")
        if self.standard_session or not message:
            return
        self.standard_session = True
        self.apply_font_size()
        dialog = session_popup(self.help_window or self, message)
        dialog.exec()
        dialog.deleteLater()

    def update_controls(self):
        idle = self.job is None
        mode = self.method.currentData()
        self.drop_area.setEnabled(idle)
        self.method.setEnabled(idle)
        self.depth.setEnabled(idle)
        self.target_label.setVisible(mode != REINFORCEMENT)
        self.target_label.setText("正解列" if mode == CLASSIFICATION else "正解列（任意）")
        self.target.setVisible(mode != REINFORCEMENT)
        self.target.setEnabled(idle and self.source is not None)
        self.environment_row.setVisible(mode == ALL)
        self.environment_choose.setEnabled(idle)
        self.environment_clear.setEnabled(idle and self.environment is not None)
        self.environment_name.setText(self.environment.name if self.environment else "未指定")
        self.environment_name.setToolTip(str(self.environment) if self.environment else "")
        needs_target = mode == CLASSIFICATION and self.target.currentData() is None
        self.run_button.setEnabled(idle and self.source is not None and not needs_target)
        self.progress.setVisible(not idle and self.series_job_panel is None)
        self.save_button.setEnabled(self.directory is not None)
        self.report_button.setEnabled(self.directory is not None)
        self.folder_button.setEnabled(self.directory is not None)
        self.analysis_button.setEnabled(self.directory is not None and bool(self.results))
        self.hint.setText({
            CLASSIFICATION: "正解列を指定すると、残りの数値列で分類モデルを比較します。",
            CLUSTERING: "数値列でクラスタリングを比較します。正解列を選ぶと、その列を特徴量から外します。",
            REINFORCEMENT: INPUT_HINT,
            ALL: "正解列を指定すると教師ありも、環境 CSV を指定すると強化学習も実行します。",
        }[mode])
        self.input_page.save.setEnabled(idle and self.source is not None)
        self.input_page.date_column.setEnabled(idle and self.source is not None)
        self.input_page.table.setEnabled(idle)
        time_column, value_column = self.time_column.currentData(), self.value_column.currentData()
        can_use_time = self.source is not None and time_column is not None
        for index in range(1, 1 + len(self.series_panels)):
            self.tabs.setTabEnabled(index, can_use_time)
        tab = self.tabs.currentIndex()
        in_series = 0 < tab <= len(self.series_panels)
        if in_series:
            panel = self.series_panels[tab - 1]
            if self.shared_series.parentWidget() is not panel:
                panel.layout().insertWidget(0, self.shared_series)
        self.shared_series.setVisible(in_series)
        self.shared_series.setEnabled(idle and can_use_time)
        ready = can_use_time and value_column is not None and time_column != value_column
        for panel in self.series_panels:
            panel.update_controls(idle, ready, self.series_job_panel is panel)

    def series_inputs_changed(self, *, page=None):
        if self.job is None:
            for panel in (page,) if page is not None else self.series_panels:
                panel.horizon.setSuffix(self.horizon_suffix(panel))
                panel.clear_result(keep_chart=page is not None)
                if panel.chart is not None:
                    panel.message("設定が変わりました。グラフは前回の結果です。")
            self.update_controls()

    def horizon_suffix(self, panel):
        trading_days = self.calendar.currentData()
        if self.words.language == "en" and panel.horizon.value() == 1:
            return " trading day ahead" if trading_days else " period ahead"
        return self.words(" 取引日先まで" if trading_days else " 期先まで")

    def auto_date_caption(self):
        if self.detected_times:
            return self.words("自動（{column}）").format(column=self.detected_times[0])
        return self.words("自動（候補なし）")

    def set_series_columns(self, columns, time):
        value_names = {"value", "actual", "値", "実績", "売上", "件数"}
        quoted_close = next((c for c in columns if c != time and c.strip().casefold() in {"close", "終値"}), None)
        value = next((c for c in columns if c != time and c.lower() in value_names),
                     next((c for c in columns if c != time), None))
        if self.calendar.currentData() and quoted_close is not None:
            value = quoted_close
        for field, selected in ((self.time_column, time), (self.value_column, value)):
            with QSignalBlocker(field):
                field.clear()
                if field is self.value_column or time is None:
                    field.addItem(self.words("列を選択"), None)
                for name in columns:
                    field.addItem(name, name)
                field.setCurrentIndex(field.findData(selected))
        self.series_inputs_changed()

    def input_time_changed(self):
        time = self.input_page.date_column.currentData()
        if time is None and self.detected_times:
            time = self.detected_times[0]
        self.set_series_columns(self.active_columns, time)
        self.update_input_notice()

    def update_input_notice(self):
        model = self.input_page.model
        if self.source is None:
            self.input_page.summary.setText("CSV を読み込むと、ここに使用中のデータが表示されます。")
            self.input_page.notice.clear()
            return
        self.input_page.summary.setText(f"{self.source.name}　{len(model.rows):,} 行 × {len(model.columns):,} 列")
        self.drop_area.caption.setText(f"{self.source.name}（編集は未保存）" if model.dirty else self.source.name)
        notes = ["セルと列名はダブルクリックで編集できます。"]
        if model.dirty:
            notes.append("未保存の編集があります。分析に使うには CSV を保存してください。")
        if self.time_column.currentData() is None:
            notes.append("日時列が見つかりません。時系列を使う場合は CSV を確認し、日時列を指定してください。")
        self.input_page.notice.setText("\n".join(notes))

    def clear_result(self):
        self.directory = None
        self.saved_report = None
        self.results.clear()
        self.result_panel.hide()
        self.result_mode.clear()
        self.error.hide()
        self.status.clear()

    @Slot()
    def settings_changed(self):
        if self.job is None:
            self.clear_result()
            self.update_controls()

    @Slot()
    def choose_csv(self):
        start = str(self.source.parent) if self.source else ""
        path, _ = QFileDialog.getOpenFileName(self, self.words("比較する CSV を選ぶ"), start, "CSV (*.csv *.CSV)")
        if path:
            self.load_csv(path)

    @Slot()
    def choose_environment(self):
        start = str(self.source.parent) if self.source else ""
        path, _ = QFileDialog.getOpenFileName(self, self.words("強化学習の環境 CSV を選ぶ"), start, "CSV (*.csv *.CSV)")
        if path:
            self.load_environment(path)

    @Slot()
    def clear_environment(self):
        self.environment = None
        self.clear_result()
        self.update_controls()

    def load_environment(self, path):
        self.clear_environment()
        try:
            source, columns = csv_source(path)
            if not set(COLUMNS).issubset(columns):
                raise ValueError(INPUT_HINT)
        except (OSError, RuntimeError, ValueError) as error:
            self.show_error(str(error))
        else:
            self.environment = source
            self.update_controls()

    @Slot(str)
    def load_csv(self, path):
        if self.job is not None:
            return
        try:
            source = Path(path).resolve(strict=True)
            if source.suffix.lower() != ".csv" or not source.is_file():
                raise ValueError("CSV ファイルを1つ選んでください。")
            columns, rows, _ = read_input(source)
        except (OSError, RuntimeError, ValueError) as error:
            self.source_error.setText(str(error))
            self.source_error.show()
            return
        if self.discard_input_changes():
            self.activate_input(source, columns, rows)

    def discard_input_changes(self):
        if not self.input_page.model.dirty:
            return True
        buttons = QMessageBox.StandardButton
        return QMessageBox.question(self, self.words("未保存の編集"), self.words("入力データの未保存の編集を破棄しますか？"),
                                    buttons.Discard | buttons.Cancel, buttons.Cancel) == buttons.Discard

    def activate_input(self, source, columns, rows, *, manual_time=None, trading_days=None):
        self.source = source
        self.active_columns = tuple(columns)
        self.detected_times = time_columns(columns, rows)
        self.input_page.model.replace(columns, rows)
        self.source_error.hide()
        self.clear_result()
        self.unit.clear()
        if trading_days is None:
            trading_days = is_jpx_daily_export(source, columns)
        with QSignalBlocker(self.calendar):
            self.calendar.setCurrentIndex(self.calendar.findData(trading_days))
        self.drop_area.caption.setText(source.name)
        self.drop_area.caption.setToolTip(str(source))
        with QSignalBlocker(self.target):
            self.target.clear()
            self.target.addItem(self.words("指定しない"), None)
            for column in columns:
                self.target.addItem(column, column)
        field = self.input_page.date_column
        with QSignalBlocker(field):
            field.clear()
            field.addItem(self.auto_date_caption(), None)
            for column in columns:
                field.addItem(column, column)
            field.setCurrentIndex(max(0, field.findData(manual_time)))
        self.input_time_changed()
        self.tabs.setCurrentIndex(self.input_tab)

    def save_input_as(self):
        if self.source is None or self.job is not None:
            return
        suggested = self.source.with_name(f"{self.source.stem}_編集.csv")
        dialog = QFileDialog(self, self.words("入力 CSV に名前を付けて保存"), str(suggested.parent), self.words("CSV ファイル (*.csv)"))
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("csv")
        dialog.selectFile(suggested.name)
        selected = dialog.selectedFiles() if dialog.exec() == QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        if not selected:
            return
        try:
            self.save_input_copy(Path(selected[0]))
        except (OSError, RuntimeError, ValueError) as error:
            self.input_page.notice.setText(str(error))

    def save_input_copy(self, path):
        destination = path.resolve()
        if destination.suffix.lower() != ".csv" or destination == self.source:
            raise ValueError("元のファイルを残すため、別の名前の .csv ファイルを指定してください。")
        model = self.input_page.model
        model.save_copy(destination)
        self.activate_input(destination, model.columns, model.rows, manual_time=self.input_page.date_column.currentData(),
                            trading_days=self.calendar.currentData())
        self.input_page.notice.setText(f"{destination.name} を保存し、各タブの入力に切り替えました。\n"
                                       f"{self.input_page.notice.source}")

    def series_options(self, panel, predict):
        return panel.options(self.time_column.currentData(), self.value_column.currentData(), self.unit.text().strip(),
                             predict, standard_session=self.standard_session, trading_days=self.calendar.currentData())

    def start_imputation(self, panel, *, frequency=None):
        if self.job is not None or not panel.impute.isEnabled():
            return
        panel.error.hide()
        panel.message("欠損を確認し、補完方式を比較しています…")
        self.series_job_panel = panel
        self.job = ImputationJob(self.source, self.series_options(panel, True), frequency, self)
        self.job.finished.connect(self.finish_imputation)
        self.update_controls()
        self.job.start()

    @Slot()
    def finish_imputation(self):
        job, panel = self.job, self.series_job_panel
        self.job_finished()
        panel.status.hide()
        if job.needs_frequency:
            choices = {"1分ごと": "min", "1時間ごと": "h", "毎日": "D", "平日（月〜金）": "B",
                       "7日ごと": "7D", "月初": "MS", "月末": "ME"}
            choices = {self.words(caption): value for caption, value in choices.items()}
            selected, accepted = QInputDialog.getItem(self, self.words("観測間隔"), self.words("元のデータの観測間隔を指定してください。"),
                                                      list(choices), 2, False)
            if accepted:
                self.start_imputation(panel, frequency=choices[selected])
        elif job.error:
            panel.show_error(job.error)
        else:
            plan = job.plan
            dialog = ImputationDialog(self, plan, words=self.words)
            if dialog.exec() == QDialog.DialogCode.Accepted and plan.can_predict:
                self.start_series(panel, True, imputation=plan)
            dialog.deleteLater()

    def start_series(self, panel, predict, *, imputation=None):
        if self.job is not None or not (panel.predict if predict else panel.trend).isEnabled():
            return
        panel.begin_run()
        options = self.series_options(panel, predict)
        self.series_job_panel = panel
        self.job = SeriesJob(self.source, self.output, options, self, imputation=imputation)
        self.job.progress.connect(panel.message)
        self.job.completed.connect(panel.show_result)
        self.job.failed.connect(panel.show_error)
        self.job.finished.connect(self.job_finished)
        self.update_controls()
        self.job.start()

    @Slot()
    def start_comparison(self):
        if not self.run_button.isEnabled():
            return
        self.clear_result()
        mode = self.method.currentData()
        self.result_manually_selected = False
        for key in METRICS if mode == ALL else (mode,):
            self.result_mode.addItem(self.words(MODE_LABELS[key]), key)
        self.result_mode.setVisible(mode == ALL)
        self.result_panel.show()
        self.status.setText("データを点検しています…")
        self.job = ComparisonJob(
            self.source, self.output, mode, self.target.currentData(), self.depth.currentData(), self.environment, self,
        )
        self.job.progress.connect(self.status.setText)
        self.job.evaluated.connect(self.show_result)
        self.job.saved.connect(self.show_report)
        self.job.failed.connect(self.show_error)
        self.job.finished.connect(self.job_finished)
        self.update_controls()
        self.job.start()

    @Slot()
    def job_finished(self):
        self.job.deleteLater()
        self.job = None
        self.series_job_panel = None
        self.update_controls()

    @Slot(str)
    def show_error(self, message):
        self.status.clear()
        self.error.setText(message)
        self.error.show()

    @Slot(object)
    def show_result(self, result):
        self.results[result.mode] = result
        current = self.results.get(self.result_mode.currentData())
        if result.winner and not self.result_manually_selected and (current is None or current.winner is None):
            self.result_mode.setCurrentIndex(self.result_mode.findData(result.mode))
        self.render_result()

    @Slot()
    def select_result(self):
        self.result_manually_selected = True

    @Slot()
    def render_result(self):
        result = self.results.get(self.result_mode.currentData())
        self.conditions.setText(result.conditions if result else "")
        self.conditions.setVisible(bool(result and result.conditions))
        scores = []
        note = ""
        runner_up = ""
        ranking = result.ranking if result else []
        if result is None:
            title = "評価結果を待っています…"
        elif not ranking:
            title = "評価結果がありません"
            note = result.note or "各メソッドの実行状態は評価 Excel で確認できます。"
        else:
            name, trial = ranking[0]
            title = f"最良メソッド  {model_label(name)}"
            scores.append((METRICS[result.mode], f"{trial.score:.3f}"))
            if len(ranking) > 1:
                next_name, next_trial = ranking[1]
                difference = trial.score - next_trial.score
                gap_text = "同点" if difference == 0 else (
                    "差 0.001 未満" if difference < .001 else f"差 {difference:.3f}"
                )
                runner_up = f"次点  {model_label(next_name)}  {next_trial.score:.3f}（{gap_text}）"
            note = result.note
            if holdout := result.holdout:
                scores.extend([
                    ("保留評価", f"{holdout['test_rows']:,} 件"),
                    ("正解", f"{holdout['correct']:,} 件"),
                    ("誤分類", f"{holdout['incorrect']:,} 件"),
                    ("保留 macro F1", f"{holdout['f1']:.3f}"),
                ])
                note = f"保留 macro F1 の95%区間  {holdout['f1_lower']:.3f}～{holdout['f1_upper']:.3f}"
        self.model.setText(title)
        self.runner_up.setText(runner_up)
        self.runner_up.setVisible(bool(runner_up))
        self.note.setText(note)
        self.note.setVisible(bool(note))
        for index, (card, label, value) in enumerate(self.metrics):
            card.setVisible(index < len(scores))
            if index < len(scores):
                caption, score = scores[index]
                label.setText(caption)
                value.setText(score)

    @Slot(object, float)
    def show_report(self, directory, seconds):
        self.directory = directory
        self.status.setText(f"比較が完了しました（{seconds:.1f} 秒）。名前を付けて Excel を保存できます。")
        self.update_controls()

    @Slot()
    def save_analysis_as(self):
        if not self.analysis_button.isEnabled():
            return
        dialog = QFileDialog(self, self.words("AI 分析用に名前を付けて保存"), str(self.source.parent), self.words("ZIP ファイル (*.zip)"))
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("zip")
        dialog.selectFile(f"UC_AutoMaiL_AI-analysis_{date.today():%y%m%d}.zip")
        selected = dialog.selectedFiles() if dialog.exec() == QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        if not selected:
            return
        destination = Path(selected[0])
        if destination.suffix.lower() != ".zip":
            self.show_error("ファイル名の拡張子を .zip にしてください。")
            return
        try:
            payload = make_analysis_archive(tuple(self.results.values()), self.depth.currentData())
            save_bytes(payload, destination)
        except OSError as error:
            self.show_error(f"AI 分析用の ZIP を保存できませんでした。\n{destination}\n{error}")
            return
        self.error.hide()
        self.status.setText(f"AI 分析用の ZIP を保存しました。{destination.name}")

    @Slot()
    def save_report_as(self, *, panel=None):
        result_page = panel if panel is not None else self
        if result_page.directory is None or self.source is None:
            return
        suggested = result_page.saved_report or self.source.with_name(f"{self.source.stem}_{date.today():%y%m%d}.xlsx")
        dialog = QFileDialog(self, self.words("評価 Excel に名前を付けて保存"), str(suggested.parent), self.words("Excel ブック (*.xlsx)"))
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("xlsx")
        dialog.selectFile(suggested.name)
        selected = dialog.selectedFiles() if dialog.exec() == QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        if not selected:
            return
        destination = Path(selected[0])
        if destination.suffix.lower() != ".xlsx":
            result_page.show_error("ファイル名の拡張子を .xlsx にしてください。")
            return
        try:
            save_workbook_copy(result_page.directory / BP_REPORT, destination)
        except OSError as error:
            result_page.show_error(f"Excel を保存できませんでした。\n{destination}\n{error}")
            return
        result_page.saved_report = destination
        result_page.error.hide()
        message = f"Excel を保存しました。{destination.name}"
        if panel is None:
            self.status.setText(message)
        else:
            panel.message(message)

    @Slot()
    def open_result(self, *, folder=False, panel=None):
        result_page = panel if panel is not None else self
        if result_page.directory is None:
            return
        report = result_page.saved_report or (result_page.directory / BP_REPORT)
        path = report.parent if folder else report
        if not path.exists() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            result_page.show_error(f"開けませんでした。\n{path}")

    def closeEvent(self, event):
        if self.job is not None:
            if self.series_job_panel is None:
                self.tabs.setCurrentIndex(0)
                self.status.setText("モデル比較が終わってからウィンドウを閉じてください。")
            else:
                self.tabs.setCurrentIndex(self.series_panels.index(self.series_job_panel) + 1)
                self.series_job_panel.message("処理が終わってからウィンドウを閉じてください。")
            event.ignore()
        elif not self.discard_input_changes():
            event.ignore()
        else:
            super().closeEvent(event)


def main(argv=None, *, release_version=None):
    parser = argparse.ArgumentParser(description="BP 向けの学習比較・時系列分析を開く")
    parser.add_argument("--csv", type=Path, help="起動時に読み込む CSV")
    parser.add_argument("--output-dir", type=Path, help="点検と評価結果の保存先")
    return launch_desktop(release_version=release_version, **vars(parser.parse_args(argv)))


def launch_desktop(csv=None, output_dir=None, *, release_version=None):
    app = QApplication([sys.argv[0]])
    app.setApplicationName("DIY AutoML BP")
    app.setApplicationDisplayName("UC_AutoMaiL GUI")
    output = Path(output_dir) if output_dir is not None else None
    if output is None:
        output = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / "runs"
    window = BpWindow(output.resolve(), release_version=release_version,
                      preferences=QSettings("UC_AutoMaiL", "GUI"))
    if csv:
        window.load_csv(str(csv))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
