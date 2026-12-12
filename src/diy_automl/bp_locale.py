"""Display translations for the Qt application and its offline help."""

from functools import lru_cache
import json
from pathlib import Path
import re

from PySide6.QtCore import QObject, QSignalBlocker, Signal
from PySide6.QtWidgets import QLabel, QPushButton


@lru_cache(maxsize=1)
def english_catalog():
    return json.loads(Path(__file__).with_name("bp_locale_en.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def english_patterns():
    return tuple((re.compile(pattern), translation) for pattern, translation in english_catalog()["patterns"])


class DesktopLocale(QObject):
    changed = Signal()

    def __init__(self, language="ja", parent=None):
        super().__init__(parent)
        self.language = language if language in ("ja", "en") else "ja"

    def set_language(self, language):
        if language in ("ja", "en") and language != self.language:
            self.language = language
            self.changed.emit()

    def __call__(self, source):
        if self.language == "ja" or not source:
            return source
        return "\n".join(self.translate_line(line) for line in source.split("\n"))

    def translate_line(self, source):
        message = english_catalog()["messages"].get(source)
        if message is not None:
            return message
        for pattern, translation in english_patterns():
            if match := pattern.fullmatch(source):
                return translation.format(*(self.translate_line(value) for value in match.groups()))
        return source

    def bind(self, setter, source):
        def update():
            setter(self(source))

        self.changed.connect(update)
        update()

    def button(self, source):
        widget = QPushButton()
        self.bind(widget.setText, source)
        return widget

    def add_choices(self, combo, choices):
        choices = tuple(choices)
        for value, source in choices:
            combo.addItem(self(source), value)

        def update():
            with QSignalBlocker(combo):
                for index, (_, source) in enumerate(choices):
                    combo.setItemText(index, self(source))

        self.changed.connect(update)


class LocalizedLabel(QLabel):
    def __init__(self, words):
        super().__init__()
        self.words = words
        self.source = ""
        words.changed.connect(self.retranslate)

    def setText(self, text):
        self.source = text
        self.retranslate()

    def clear(self):
        self.setText("")

    def retranslate(self):
        super().setText(self.words(self.source))
