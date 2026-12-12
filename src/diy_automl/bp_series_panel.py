"""Qt controls and result display for one BP time-series tab."""

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QFrame, QHBoxLayout, QLineEdit,
    QProgressBar, QScrollArea, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.font_manager import get_font_names
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from .bp_series import CHART_COLORS, CHART_FIELDS, GAP_HEADERS, IMPUTATION_LABELS, MODEL_LABELS, SeriesOptions
from .bp_locale import DesktopLocale, LocalizedLabel


JAPANESE_FONTS = ("Meiryo", "Yu Gothic", "Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP")


def label(words, role="detail"):
    widget = LocalizedLabel(words)
    widget.setObjectName(role)
    widget.setWordWrap(True)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


class SeriesPanel(QWidget):
    run_requested = Signal(bool)
    settings_changed = Signal()

    def __init__(self, detailed, words):
        super().__init__()
        self.words = words
        self.detailed = detailed
        self.directory = None
        self.saved_report = None

        self.horizon = QSpinBox()
        self.horizon.setRange(1, 365)
        self.horizon.setSuffix(words(" 期先まで"))
        primary = QFormLayout()
        self.add_form_row(primary, "何期先まで予測するか", self.horizon)
        controls = QHBoxLayout()
        controls.addLayout(primary, stretch=1)
        self.settings = QWidget()
        self.settings.setLayout(controls)
        self.settings.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        numbers = [self.horizon]
        if detailed:
            self.method = QComboBox()
            words.add_choices(self.method, (("all", "全部"), *MODEL_LABELS.items()))
            self.add_form_row(primary, "比較する方式", self.method)
            self.season = QSpinBox()
            self.season.setRange(0, 9999)
            words.bind(self.season.setSpecialValueText, "自動")
            self.average_window = QSpinBox()
            self.average_window.setRange(2, 9999)
            self.average_window.setValue(3)
            self.add_form_row(primary, "移動平均の窓幅", self.average_window)
            numbers += [self.season, self.average_window]
            evaluation = QFormLayout()
            self.first = QLineEdit()
            words.bind(self.first.setPlaceholderText, "空欄は自動")
            self.last = QLineEdit()
            words.bind(self.last.setPlaceholderText, "空欄は最新の観測")
            for caption, widget in (("過去の評価開始", self.first), ("過去の評価終了", self.last)):
                words.bind(widget.setToolTip, "CSV の日時を入力してください。例 2026-04-01")
                self.add_form_row(evaluation, caption, widget)
                widget.textChanged.connect(self.settings_changed)
            self.add_form_row(evaluation, "季節周期（観測数）", self.season)
            controls.addLayout(evaluation, stretch=1)
            self.method.currentIndexChanged.connect(self.settings_changed)
        for number in numbers:
            number.valueChanged.connect(self.settings_changed)

        buttons = QHBoxLayout()
        self.trend = words.button("推移を見る")
        self.trend.clicked.connect(lambda: self.run_requested.emit(False))
        self.predict = words.button("比較して予測する" if detailed else "予測する")
        self.predict.setObjectName("runButton")
        self.predict.clicked.connect(lambda: self.run_requested.emit(True))
        self.impute = words.button("欠損値処理…")
        buttons.addWidget(self.trend)
        buttons.addWidget(self.predict)
        buttons.addWidget(self.impute)
        buttons.addStretch()

        self.status = label(words)
        self.error = label(words, "error")
        self.error.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary = label(words, "section")
        self.details = label(words)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.chart = None
        self.chart_layout = QVBoxLayout()
        self.save = words.button("名前を付けて保存…")
        self.open = words.button("評価 Excel を開く")
        actions = QHBoxLayout()
        actions.addWidget(self.save)
        actions.addWidget(self.open)
        actions.addStretch()

        results = QWidget()
        result_layout = QVBoxLayout(results)
        result_layout.setContentsMargins(0, 0, 0, 0)
        for widget in (self.status, self.progress, self.error):
            result_layout.addWidget(widget)
        result_layout.addLayout(self.chart_layout, stretch=1)
        result_layout.addWidget(self.summary)
        result_layout.addWidget(self.details)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(results)

        layout = QVBoxLayout(self)
        layout.addWidget(self.settings)
        layout.addLayout(buttons)
        layout.addLayout(actions)
        layout.addWidget(scroll, stretch=1)
        self.clear_result()

    def add_form_row(self, form, caption, field):
        title = label(self.words)
        title.setText(caption)
        title.setBuddy(field)
        form.addRow(title, field)

    def options(self, time_column, value_column, unit, predict, *, standard_session=False, trading_days=False):
        options = {"detailed": self.detailed, "predict": predict, "horizon": self.horizon.value(),
                   "standard_session": standard_session, "trading_days": trading_days}
        if self.detailed:
            options.update(model=self.method.currentData(), season=self.season.value(),
                           average_window=self.average_window.value(), evaluation_start=self.first.text().strip(),
                           evaluation_end=self.last.text().strip())
        return SeriesOptions(time_column, value_column, unit, **options)

    def update_controls(self, idle, ready, active):
        self.settings.setEnabled(idle and ready)
        self.trend.setEnabled(idle and ready)
        self.predict.setEnabled(idle and ready)
        self.impute.setEnabled(idle and ready)
        self.progress.setVisible(active)
        self.save.setEnabled(self.directory is not None)
        self.open.setEnabled(self.directory is not None)

    def clear_result(self, *, keep_chart=False):
        self.directory = self.saved_report = None
        for widget in (self.error, self.summary, self.details, self.status):
            widget.clear()
            widget.hide()
        if not keep_chart:
            self.remove_chart()

    def begin_run(self):
        self.clear_result(keep_chart=True)
        if self.chart is not None:
            self.chart.toolbar.home()

    def remove_chart(self):
        if self.chart is not None:
            self.chart_layout.removeWidget(self.chart)
            self.chart.hide()
            self.chart.deleteLater()
            self.chart = None

    @Slot(str)
    def message(self, text):
        self.status.setText(text)
        self.status.show()

    @Slot(str)
    def show_error(self, text):
        self.status.hide()
        self.error.setText(text)
        self.error.show()

    @Slot(object, object)
    def show_result(self, directory, result):
        self.directory = directory
        self.status.hide()
        notes = list(result.notices)
        if result.forecast:
            step = result.options.horizon
            selected = result.forecast["selected"][step]
            scores = sorted((row for row in result.scores if row["Step"] == step),
                            key=lambda row: row["Selection RMSE"])
            chosen = next(row for row in scores if row["Model"] == selected)
            final = result.chart.iloc[-1]
            unit = f" {result.options.unit}" if result.options.unit else ""
            first = result.chart["日時"].iat[-step]
            step_unit = "取引日" if result.options.trading_days else "期"
            self.summary.setText(f"{final['日時']} の予測値  {final['予測']:,.4g}{unit}")
            notes[:0] = [f"予測期間 {first} ～ {final['日時']}（{step}{step_unit}先まで）",
                         f"最終期の予測区間 {final['予測下限']:,.4g} ～ {final['予測上限']:,.4g}{unit}"
                         f"   /   採用方式 {MODEL_LABELS[selected]}   /   評価条件 {result.interval_policy}",
                         f"過去の評価期間 {result.evaluation[0]} ～ {result.evaluation[1]}"
                         f"   /   MAE {chosen['MAE']:,.4g}{unit}",
                         f"区間内 {chosen['Covered']}/{chosen['Rows']} 件（{chosen['Coverage']:.0%}）"
                         f"   /   下限外 {chosen['Below']} 件   /   上限外 {chosen['Above']} 件"]
            if self.detailed and len(scores) > 1:
                difference = scores[1]["Selection RMSE"] - scores[0]["Selection RMSE"]
                notes.append(f"選定時の上位2方式  {MODEL_LABELS[scores[0]['Model']]}、"
                             f"{MODEL_LABELS[scores[1]['Model']]}（RMSE差 {difference:,.4g}{unit}）")
        else:
            last = result.chart.iloc[-1]
            self.summary.setText(f"最新の実績  {last['日時']}   {last['実績']:,.4g}")
        self.summary.show()
        self.details.setText("\n".join(notes))
        self.details.setVisible(bool(notes))
        view = self.chart.adjusted_view() if self.chart is not None else None
        self.remove_chart()
        self.chart = SeriesChart(result, self.words, view)
        self.chart_layout.addWidget(self.chart)


class ImputationDialog(QDialog):
    def __init__(self, parent, plan, *, words=None):
        super().__init__(parent)
        if words is None:
            words = DesktopLocale(parent=self)
        if parent is not None:
            self.setFont(parent.font())
        self.setWindowTitle(words("欠損値処理の確認"))
        self.resize(730, 410)
        cells = list(plan.cells())
        gaps = list(plan.gap_rows())
        missing = sum(row[2] for row in gaps)
        ready = plan.can_predict
        layout = QVBoxLayout(self)
        overview = label(words, "section")
        overview.setText(f"欠損 {missing} 件・補完候補 {len(cells)} 件")
        layout.addWidget(overview)
        if plan.method is not None:
            method = IMPUTATION_LABELS[plan.method]
            score = next(row for row in plan.scores if row["method"] == plan.method)
            unit = "取引日" if plan.options.trading_days else "期"
            evidence = label(words)
            evidence.setText(f"{method}を選定。{plan.options.horizon}{unit}先の予測RMSE {score['forecast_rmse']:,.4g}"
                             f"（{score['origins']} 起点）  {' ～ '.join(plan.selection)}\n"
                             "補完方式は共通の状態空間モデルで比較しました。")
            layout.addWidget(evidence)
        notes = [plan.message] if plan.message else []
        if missing > len(cells):
            notes.append(f"{missing - len(cells)} 件が未補完です。欠損区間の理由を確認してください。")
        if notes:
            note = label(words)
            note.setText("\n".join(notes))
            layout.addWidget(note)
        if gaps:
            pages = QTabWidget()
            gap_view = self.make_table(words, GAP_HEADERS, gaps[:100])
            gap_view.setObjectName("gapSummary")
            pages.addTab(gap_view, words("欠損区間"))
            if cells:
                rows = [(day, f"{value:,.8g}", length, kind) for day, value, length, kind in cells[:100]]
                values_view = self.make_table(words, ("日時", "補完値", "連続欠損数", "種類"), rows)
                values_view.setObjectName("imputedValues")
                pages.addTab(values_view, words("補完値"))
                if ready:
                    pages.setCurrentWidget(values_view)
            layout.addWidget(pages, stretch=1)
        else:
            layout.addStretch()
        if max(len(gaps), len(cells)) > 100:
            limit = label(words)
            limit.setText("各一覧の先頭100行を表示しています。" + ("全件を評価Excelに記録します。" if ready else ""))
            layout.addWidget(limit)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.addButton(words("補完して予測"), QDialogButtonBox.ButtonRole.AcceptRole)
        apply.setObjectName("imputeAndForecast")
        apply.setEnabled(ready)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(words("キャンセル" if ready else "閉じる"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        apply.setDefault(ready)
        layout.addWidget(buttons)

    @staticmethod
    def make_table(words, headers, rows):
        table = QTableWidget(len(rows), len(headers))
        table.setHorizontalHeaderLabels([words(header) for header in headers])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                table.setItem(row, column, QTableWidgetItem(words(str(value))))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        return table


class SeriesToolbar(NavigationToolbar2QT):
    toolitems = (
        ("全体表示", "グラフ全体を表示", "home", "home"),
        ("拡大", "グラフで範囲をドラッグして拡大", "zoom_to_rect", "zoom"),
        ("移動", "グラフをドラッグして表示位置を移動", "move", "pan"),
    )


class SeriesChart(QWidget):
    def __init__(self, result, words, view=None):
        super().__init__()
        self.words = words
        figure = Figure(figsize=(7, 2.1), layout="constrained", facecolor="#ffffff")
        self.axes = figure.add_subplot()
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setMinimumHeight(185)
        plot_series(self.axes, result)
        self.legend_labels = [text.get_text() for text in self.axes.get_legend().get_texts()]

        self.toolbar = SeriesToolbar(self.canvas, self, coordinates=False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.full_view = self.view_limits()
        self.toolbar.push_current()
        if view is not None:
            xlim, ylim = view
            self.axes.set_xlim(xlim)
            self.axes.set_ylim(ylim)
            self.toolbar.push_current()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)
        words.changed.connect(self.retranslate)
        self.retranslate()

    def retranslate(self):
        for action, (caption, tooltip, _, _) in zip(self.toolbar.actions(), self.toolbar.toolitems, strict=True):
            action.setText(self.words(caption))
            action.setToolTip(self.words(tooltip))
        self.axes.set_xlabel(self.words("日時"))
        for label, source in zip(self.axes.get_legend().get_texts(), self.legend_labels, strict=True):
            label.set_text(self.words(source))
        self.canvas.draw_idle()

    def view_limits(self):
        return self.axes.get_xlim(), self.axes.get_ylim()

    def adjusted_view(self):
        view = self.view_limits()
        return view if view != self.full_view else None


def plot_series(axes, result):
    frame = result.chart
    fonts = set(get_font_names())
    family = next((name for name in JAPANESE_FONTS if name in fonts), "sans-serif")
    rows = np.arange(len(frame))
    for index, field in enumerate(CHART_FIELDS[:5]):
        if field in frame and frame[field].notna().any():
            axes.plot(rows, frame[field], label=field, color=f"#{CHART_COLORS[index]}",
                      marker="o" if field == "予測" or len(rows) == 1 else None, markersize=3,
                      linestyle="--" if field == "予測" else "-",
                      alpha=.7 if field in ("前期", "前年同期") else 1)
    if result.imputation is not None:
        imputed = frame["補完値"].notna().to_numpy()
        axes.scatter(rows[imputed], frame.loc[imputed, "補完値"], marker="D", s=26, facecolors="none",
                     edgecolors=f"#{CHART_COLORS[-1]}", label="補完値", zorder=3)
    if result.forecast:
        axes.axvline(rows[-result.options.horizon] - .5, color="#85909a", linestyle=":", linewidth=1)
        if result.options.horizon == 1:
            axes.vlines(rows[-1], frame["予測下限"].iat[-1], frame["予測上限"].iat[-1],
                        color="#dbab90", linewidth=3, label="予測区間")
        else:
            axes.fill_between(rows, frame["予測下限"], frame["予測上限"], color="#efc4a9", alpha=.55, label="予測区間")
    dates = frame["日時"].tolist()

    def date_label(position, _):
        index = round(position)
        if 0 <= index < len(dates) and np.isclose(position, index, rtol=0, atol=1e-8):
            return str(dates[index])
        return ""

    axes.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=1))
    axes.xaxis.set_major_formatter(FuncFormatter(date_label))
    axes.tick_params(axis="x", labelsize=8, labelrotation=18, labelfontfamily=family)
    for tick in axes.get_xticklabels():
        tick.set_horizontalalignment("right")
    axes.set_xlabel("日時", fontfamily=family)
    axes.set_ylabel(result.options.value_axis, fontfamily=family)
    axes.legend(loc="upper left", ncols=3, prop={"family": family, "size": 8}, frameon=False)
    axes.grid(axis="y", color="#e1eaeb")
