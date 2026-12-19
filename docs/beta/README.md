# UC_AutoMaiL β版の論文

対象は 0.4.1b4（PyPI 公開前）。共通の問いは「そのスコアと 95% 区間は、どこまで信じてよいか」です。

| 文書 | 英語版 | 読む人 | 内容 |
| --- | --- | --- | --- |
| [Letter](letter/main.pdf) | [English](letter/main.en.pdf) | 全員 | 結果の要約 |
| [Full Paper](full-paper/main.pdf) | [English](full-paper/main.en.pdf) | 使う人 | 入れ方、使い方、使ってはいけない条件、12 の確認項目 |
| [Tech. Note](tech-note/main.pdf) | [English](tech-note/main.en.pdf) | 研究者 | 検証の設計、全数値、誤差の評価、失敗 36 件 |

- `data/` は検証の集計値です。判定試験のシード、生成コード、個々の正解は含みません。`round9-b4-rerun.csv` は、公開済みの第9回のデータを 0.4.1b4 で動かし直した結果です。
- `figures/make_figures.py` で図を作り直せます。英語版の図は `python make_figures.py en` です。
- 組版は各フォルダーで `tectonic main.tex`（英語版は `tectonic main.en.tex`）を実行します。フォントは Tectonic が取得する原ノ味を使います。
- [tech-note-blind-validation.md](tech-note-blind-validation.md) は、第2回の前に書いた手順書（2026-12-05）です。Tech. Note とは別の文書です。
