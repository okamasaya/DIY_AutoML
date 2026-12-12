"""Editable input CSV and the data shown by the BP desktop."""

import csv
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QHBoxLayout, QInputDialog, QTableView, QVBoxLayout, QWidget,
)

from .bp_csv import bp_csv_encoding
from .bp_locale import LocalizedLabel
from .data_profile import read_header


TIME_NAMES = {"time", "date", "datetime", "timestamp", "step", "日時", "日付", "時刻", "年月", "時点"}


def check_columns(columns):
    names = [name.strip() for name in columns]
    if not names or not all(names):
        raise ValueError("CSV の1行目には、すべての列に見出しを付けてください。")
    if len(set(names)) != len(names):
        raise ValueError("CSV の見出しが重複しています。列ごとに異なる名前を付けてください。")
    if all(numeric(name) for name in names):
        raise ValueError("CSV の1行目が数値だけです。各列に見出しを付けてください。")


def numeric(value):
    try:
        return isfinite(float(value))
    except ValueError:
        return False


def read_input(source):
    encoding = bp_csv_encoding(source)
    with source.open(encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns, _, error = read_header(reader)
        if error:
            raise ValueError(f"CSV の見出しを読み取れません（{reader.line_num}行目）。")
        check_columns(columns)
        rows, examples, invalid = [], [], 0
        try:
            for row in reader:
                if len(row) == len(columns):
                    rows.append(row)
                else:
                    invalid += 1
                    if len(examples) < 5:
                        examples.append(f"{reader.line_num}行目（{len(row)}列）")
        except csv.Error as error:
            raise ValueError(f"CSV の書式を確認してください（{reader.line_num}行目）。{error}") from error
    if invalid:
        raise ValueError(f"見出しの {len(columns)} 列と合わない行が {invalid} 件あります。\n" + "、".join(examples))
    if not rows:
        raise ValueError("CSV にデータ行がありません。")
    return columns, rows, encoding


def time_columns(columns, rows):
    if len(rows) < 2:
        return []
    candidates = []
    for index, column in enumerate(columns):
        values = [row[index].strip() for row in rows[:20]]
        if any(not value for value in values):
            continue
        if all(numeric(value) for value in values):
            if column.strip().casefold() in TIME_NAMES:
                candidates.append(column)
        elif pd.to_datetime(values, format="ISO8601", errors="coerce", utc=True).notna().all():
            candidates.append(column)
    return candidates


class InputTable(QAbstractTableModel):
    edited = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.replace([], [])

    def replace(self, columns, rows):
        self.beginResetModel()
        self.columns = columns
        self.rows = rows
        self.dirty = False
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return self.rows[index.row()][index.column()]
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return self.columns[section]
        return super().headerData(section, orientation, role)

    def flags(self, index):
        return super().flags(index) | Qt.ItemFlag.ItemIsEditable if index.isValid() else super().flags(index)

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if not index.isValid() or role != Qt.ItemDataRole.EditRole:
            return False
        cell = self.rows[index.row()]
        if cell[index.column()] != value:
            cell[index.column()] = value
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DisplayRole, role])
            self.mark_edited()
        return True

    def mark_edited(self):
        self.dirty = True
        self.edited.emit()

    def rename(self, index, name):
        columns = self.columns.copy()
        columns[index] = name.strip()
        check_columns(columns)
        if columns != self.columns:
            self.columns = columns
            self.headerDataChanged.emit(Qt.Orientation.Horizontal, index, index)
            self.mark_edited()

    def save_copy(self, path):
        check_columns(self.columns)
        pending = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent,
                                    prefix=".bp-", suffix=".tmp", delete=False) as stream:
                pending = Path(stream.name)
                writer = csv.writer(stream)
                writer.writerow(self.columns)
                writer.writerows(self.rows)
            pending.replace(path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)


class InputPanel(QWidget):
    save_requested = Signal()

    def __init__(self, words):
        super().__init__()
        self.words = words
        self.model = InputTable(self)
        self.summary = LocalizedLabel(words)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        self.notice = LocalizedLabel(words)
        self.notice.setObjectName("detail")
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        self.save = words.button("名前を付けて CSV を保存…")
        self.save.clicked.connect(self.save_requested)
        self.date_column = QComboBox()
        self.date_column.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.date_column.setMinimumContentsLength(10)
        actions = QHBoxLayout()
        date_label = LocalizedLabel(words)
        date_label.setText("日時列（時系列用）")
        actions.addWidget(date_label)
        actions.addWidget(self.date_column, stretch=1)
        actions.addWidget(self.save)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        words.bind(self.table.horizontalHeader().setToolTip, "見出しをダブルクリックすると列名を編集できます。")
        self.table.horizontalHeader().sectionDoubleClicked.connect(self.rename_column)
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addLayout(actions)
        layout.addWidget(self.notice)
        layout.addWidget(self.table, stretch=1)

    def rename_column(self, index):
        name, accepted = QInputDialog.getText(self, self.words("列名の編集"), self.words("列名"),
                                             text=self.model.columns[index])
        if accepted:
            try:
                self.model.rename(index, name)
            except ValueError as error:
                self.notice.setText(str(error))
