"""Offline help for the BP desktop application."""

from hashlib import sha256
from unicodedata import normalize

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QTextBrowser, QVBoxLayout

from .bp_locale import LocalizedLabel, english_catalog
from .bp_profile import desktop_profile


TOPICS = (
    ("CSV の読み込みと編集", """
- CSV を画面にドロップするか、ファイルを選びます。1行目には、列ごとに異なる名前が必要です。
- UTF-8 と Shift_JIS 系（Windows の CP932）を読み込めます。
- 「入力データ」で現在のファイル名、行数、列数を確認できます。右に隠れた列は横スクロールで確認してください。
- セルまたは列の見出しをダブルクリックすると編集できます。「名前を付けて CSV を保存…」で保存したファイルを、すべてのタブの入力に使います。
- 時系列のタブを使うには日時列が必要です。自動で見つからない場合は、「入力データ」で日時列を指定してください。
"""),
    ("学習比較", """
- 教師あり、教師なし、強化学習、または「全部」を選びます。分類では正解が入った列を指定してください。
- 探索の深さを選んで「比較を実行」を押します。速報では上位の方式と評価指標を確認できます。
- 「名前を付けて保存…」を押すと、比較の条件や実行結果を Excel に保存できます。
- 「AI 分析用に保存…」で評価の集計と日本語・英語のプロンプトを ZIP に保存できます。展開し、使いたい言語のプロンプトを編集して評価サマリーと一緒に生成 AI へ渡してください。
"""),
    ("時系列の推移と予測", """
- 「時系列（Lite）」は基本の操作、「時系列（詳細）」は方式や評価期間を指定する操作です。
- 日時列と数値列を選びます。日時は重複のない昇順にしてください。予測には一定の観測間隔が必要です。
- 東証の日足には、日付の扱いで「東証の取引日（日足）」を選べます。予測は土日・祝日や年末年始の休場日を飛ばします。取引日のデータが欠けている場合は該当日を表示します。
- 欠損があるときは「欠損値処理…」を開きます。「欠損区間」で連続欠損数や未補完の理由、「補完値」で補完する日時と値を確認できます。すべての欠損が埋まったら「補完して予測」を選びます。
- 「推移を見る」は実績と移動平均などを表示します。未来を予測するには何期先までかを選んで「予測する」を押します。
- 1期はデータ上の1観測間隔です。毎週のデータで4期先を選ぶと、その間隔で4つの予測が出ます。
- グラフの実績と予測の境目、予測開始日と終了日を確認してください。「過去の評価期間」は予測精度を測った過去の区間です。
- グラフの「拡大」で範囲をドラッグし、「移動」で表示位置を動かせます。「全体表示」で最新の結果の全範囲に戻ります。処理中に調整した範囲は、結果が表示された後も引き継がれます。
"""),
    ("予測区間と Excel 出力", """
- 予測区間は、過去の予測誤差を使って見積もった予測値の上下の幅です。
- Excel の「時系列」で予測値・下限・上限を確認できます。「採用結果」には過去の評価で実績が区間に入った割合と、上下別の外れを記録します。
- 「評価 Excel を開く」で現在の結果を表示できます。別の場所に保管する場合は「名前を付けて保存…」を選びます。
"""),
    ("言語と文字サイズ", """
- 「表示」メニューの「言語」で日本語と英語を切り替えます。入力データ、実行結果、グラフの表示範囲を引き継ぎます。
- 「表示」の「文字サイズ」で標準・大・特大を選べます。言語と文字サイズは次回起動にも反映されます。
"""),
)

def search_text(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def is_session_code(text):
    digest = sha256(search_text(text).rstrip(".").encode("utf-8")).hexdigest()
    return digest in desktop_profile().get("codes", ())


def session_popup(parent, message):
    dialog = QDialog(parent, Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
    dialog.setObjectName("sessionPopup")
    dialog.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    dialog.setStyleSheet("""
        QDialog#sessionPopup { background-color: #000000; }
        QLabel#sessionText { color: #ffffff; font-size: 23px; font-weight: bold; }
        QPushButton#sessionOk { color: #ffffff; background-color: #000000; border: 1px solid #ffffff; padding: 4px 18px; }
    """)
    text = QLabel(message)
    text.setObjectName("sessionText")
    text.setTextFormat(Qt.TextFormat.PlainText)
    text.setAlignment(Qt.AlignmentFlag.AlignCenter)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("sessionOk")
    buttons.accepted.connect(dialog.accept)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(32, 26, 32, 22)
    layout.setSpacing(16)
    layout.addWidget(text)
    layout.addWidget(buttons, alignment=Qt.AlignmentFlag.AlignCenter)
    return dialog


class HelpWindow(QDialog):
    session_requested = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.words = parent.words
        self.setFont(parent.font())
        self.resize(760, 460)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.find_topics)
        self.search.returnPressed.connect(self.submit)
        self.topics = QListWidget()
        self.topics.currentRowChanged.connect(self.show_topic)
        self.topics.setMinimumWidth(180)
        self.body = QTextBrowser()
        self.status = LocalizedLabel(self.words)
        pages = QHBoxLayout()
        pages.addWidget(self.topics, stretch=1)
        pages.addWidget(self.body, stretch=4)
        layout = QVBoxLayout(self)
        layout.addWidget(self.search)
        layout.addWidget(self.status)
        layout.addLayout(pages, stretch=1)
        self.words.changed.connect(self.retranslate)
        self.retranslate()

    def retranslate(self):
        self.setWindowTitle(f"UC_AutoMaiL GUI | {self.words('ヘルプ')}")
        self.search.setPlaceholderText(self.words("使い方を検索"))
        self.topic_content = english_catalog()["help"] if self.words.language == "en" else TOPICS
        self.find_topics(self.search.text())

    def find_topics(self, text):
        words = search_text(text).split()
        self.matches = [index for index, (title, body) in enumerate(self.topic_content)
                        if all(word in search_text(f"{title} {body}") for word in words)]
        self.topics.clear()
        self.topics.addItems([self.topic_content[index][0] for index in self.matches])
        self.status.setText(f"検索結果 {len(self.matches)} 件" if words else "目次")
        if self.matches:
            self.topics.setCurrentRow(0)
        else:
            self.body.setPlainText(self.words("別のキーワードで検索してください。"))

    def show_topic(self, row):
        if row >= 0:
            title, body = self.topic_content[self.matches[row]]
            self.body.setMarkdown(f"# {title}\n{body}")
            for word in self.search.text().split():
                if self.body.find(word):
                    break

    def submit(self):
        text = self.search.text()
        if is_session_code(text):
            self.search.clear()
            self.session_requested.emit()
        elif search_text(text) and self.matches:
            self.body.setFocus(Qt.FocusReason.ShortcutFocusReason)
