# UC_AutoMaiL α版最終資料

2026年12月3日、基準ソース `a32c0a6`。分類評価の旧Full Paper、時系列・軌跡推定の論文、運用ガイド、失敗集から、読者に合わせて3本に組み直しました。 [以前の論文・記事](../PUBLICATIONS.md) · [開発の再開記録](../HANDOFF_20261203.md)

| 資料 | 対象と内容 | 編集原稿 | PDF |
| --- | --- | --- | --- |
| Letter | 全体向け。開発の経緯、他のAutoMLとの位置付け、評価設計と実行結果 | [LaTeX](letter/main.tex) · [参考文献](letter/references.bib) | [2段組・5ページ](../../output/pdf/UC_AutoMaiL_Alpha_Letter.pdf) |
| Full Paper | 利用者向け。AutoGluon・H2Oとの照合、誤差評価、BP版・DS版の操作と目的別の分析、フィジカルAIへの展開 | [LaTeX](full-paper/main.tex) · [目次と採録元](full-paper-outline.md) | [学術論文形式の改訂稿](../../output/pdf/UC_AutoMaiL_Alpha_Full_Paper_Draft.pdf) |
| Tech. Note | 開発者・研究者向け。評価手順、数値照合、決定的な失敗と再現条件 | [HTML](tech-note.html) | [5ページ](../../output/pdf/UC_AutoMaiL_Alpha_Tech_Note.pdf) |

Letterの1ページ初稿は、概要資料として保存しています。 [概要のPDF](../../output/pdf/UC_AutoMaiL_Alpha_Abstract.pdf) · [概要のLaTeX](letter/overview.tex)

## Letterの組版

LetterはREVTeX 4.2の `aps,prl,reprint` を使ったA4の2段組です。日本語はXeLaTeXと `xeCJK` で組み、原ノ味明朝、游明朝、Noto Serif CJK JPのいずれかを使います。表の組版に `capt-of` を使います。 [APSのREVTeX資料](https://journals.aps.org/revtex) · [以前のHTML原稿](letter.html)

`docs/alpha/letter/` で `tectonic main.tex` または `latexmk -xelatex main.tex` を実行すると、参考文献付きの `main.pdf` ができます。紹介ページに反映する場合は、組版したPDFを `output/pdf/UC_AutoMaiL_Alpha_Letter.pdf` として保存し、サイト一式を組み直します。

本文の図は、先行の [Bike Sharingの月別評価](../../images/diy-automl/bp-monthly-evaluation.png) と [区間更新の比較](../../images/diy-automl/adaptive-interval-comparison.png) を参照し、編集・組版用に原稿フォルダーの `figures/` に収録しています。

## Full Paperの組版

学術論文形式の原稿はA4の1段組です。`docs/alpha/full-paper/` で `tectonic main.tex` または `latexmk -xelatex main.tex` を実行します。和文の組版はXeLaTeXと `xeCJK` を使い、本文の図は11月19日稿と11月29日の評価論文から読み込みます。

## Tech. NoteとFull Paper概要の組版

Tech. NoteとFull Paperの先行概要はHTMLです。 [Full Paper概要の原稿](full-paper.html) · [概要PDF・5ページ](../../output/pdf/UC_AutoMaiL_Alpha_Full_Paper.pdf)

A4の組版は [print.css](print.css) です。Chromium系ブラウザーで原稿を開き、印刷先をPDF、用紙をA4、倍率を100%、ヘッダーとフッターを無効にして保存できます。一括出力では、Node.jsから `playwright` を読み込める環境で次を実行します。

```sh
node scripts/print_alpha_documents.cjs
```

Playwright同梱のChromiumを使う代わりに、ローカルのChromeやEdgeの実行ファイルを第1引数に指定できます。出力先は `output/pdf/` です。和文の組版には游ゴシック、メイリオ、Noto Sans CJK JPなどの日本語フォントを使います。

紹介ページへの反映は [サイトの組み立て方](../../site/README.md) を参照してください。
