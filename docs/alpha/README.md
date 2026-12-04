# UC_AutoMaiL α版最終資料

2026年12月5日をα版の区切りとし、公開した3本のPDFと編集原稿、検証記録をここからたどれるようにしました。 [公式サイトの論文・技術資料](https://ucautomail-creator.github.io/UC_AutoMaiL/#papers) · [以前の論文・記事](../PUBLICATIONS.md) · [12月3日の開発記録](../HANDOFF_20261203.md)

| 資料 | 対象と内容 | 編集原稿 | PDF |
| --- | --- | --- | --- |
| Letter | 全体向け。開発の経緯、他のAutoMLとの位置付け、評価設計と実行結果 | [LaTeX](letter/main.tex) · [参考文献](letter/references.bib) | [公開版・5ページ](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/letter.pdf) · [リポジトリのPDF](../../output/pdf/UC_AutoMaiL_Alpha_Letter.pdf) |
| Full Paper | 利用者向け。原理と基礎理論、DS版・BP版の操作、AutoGluon・H2Oとの照合、フィジカルAIでの誤差評価 | [LaTeX](full-paper/main.tex) · [目次と採録元](full-paper-outline.md) | [公開版・26ページ](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/full-paper.pdf) · [リポジトリのPDF](../../output/pdf/UC_AutoMaiL_Alpha_Full_Paper_Draft.pdf) |
| Tech. Note | 開発者・研究者向け。失敗が起きた条件、改善策の検証、残った課題と全試行への参照 | [LaTeX](tech-note/main.tex) · [診断図の再生成](tech-note/plot_diagnostics.py) | [公開版・34ページ](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/tech-note.pdf) · [リポジトリのPDF](../../output/pdf/UC_AutoMaiL_Alpha_Tech_Note.pdf) |

Letterの1ページ初稿は、概要資料として保存しています。 [概要のPDF](../../output/pdf/UC_AutoMaiL_Alpha_Abstract.pdf) · [概要のLaTeX](letter/overview.tex)

## 配布版と検証記録

- DS版はPyPIの `uc-automail` `0.4.1a3` を基準にします。配布記録に元にしたソース、生成時の差分、配布物のSHA-256、インストール検証を残しています。 [PyPI](https://pypi.org/project/uc-automail/0.4.1a3/) · [配布記録](../../PyPI/candidates/0.4.1a3/release.json)
- BP版はWindows・macOS向けの `0.1.3` 配布ZIPがα期の参照点です。導入時は配布版と開発版の操作例を確認してください。 [BP 0.1.3](https://github.com/okamasaya/DIY_AutoML/releases/tag/bp-v0.1.3) · [操作ガイド](../BP_DESKTOP.md)
- 公開版を使った合成振り子の試験では、参照解との照合、EKFの逐次・一括処理の比較、力学モデルと観測バイアスの対照を記録しました。 [試験条件と再実行](../../experiments/kalman_sensitivity/CONTROLLED_VALIDATION.md)
- 次はDS版とβ版の検証、BP版の操作改善、利用ガイドの改修の順に進めます。力学モデル・運動学的フィットのブラインド解析と、BP時系列のズーム・表示範囲の保持・操作欄の配置は次の作業に引き継ぎます。 [ロードマップ](../ROADMAP.md#改修と公開の順序) · [AMBAC試用からの課題](../MODEL_VALIDATION_TODO.md#041a3レビューの対応順)

## Letterの組版

LetterはREVTeX 4.2の `aps,prl,reprint` を使ったA4の2段組です。日本語はXeLaTeXと `xeCJK` で組み、原ノ味明朝、游明朝、Noto Serif CJK JPのいずれかを使います。表の組版に `capt-of` を使います。 [APSのREVTeX資料](https://journals.aps.org/revtex) · [以前のHTML原稿](letter.html)

`docs/alpha/letter/` で `tectonic main.tex` または `latexmk -xelatex main.tex` を実行すると、参考文献付きの `main.pdf` ができます。紹介ページに反映する場合は、組版したPDFを `output/pdf/UC_AutoMaiL_Alpha_Letter.pdf` として保存し、サイト一式を組み直します。

本文の図は、先行の [Bike Sharingの月別評価](../../images/diy-automl/bp-monthly-evaluation.png) と [区間更新の比較](../../images/diy-automl/adaptive-interval-comparison.png) を参照し、編集・組版用に原稿フォルダーの `figures/` に収録しています。

## Full Paperの組版

学術論文形式の原稿はA4の1段組です。2026年12月4日改訂稿は、導入、原理と基礎理論、DS版・BP版、検証と結果、考察・結論の5部構成です。検証結果からGitHubの実験記録と公開版Tech. Noteの該当節へ進めます。

`docs/alpha/full-paper/` で `tectonic main.tex` または `latexmk -xelatex main.tex` を実行します。和文の組版はXeLaTeXと `xeCJK` を使い、本文の図は11月19日稿と11月29日の評価論文から読み込みます。

## Tech. Noteの組版

改訂稿はA4の1段組です。リポジトリを取得し、`docs/alpha/tech-note/` で `tectonic main.tex` または `latexmk -xelatex main.tex` を実行します。和文の組版はXeLaTeXと `xeCJK` を使います。原ノ味明朝、游明朝、Noto Serif CJK JPのいずれかを用意してください。公開用のファイルは `output/pdf/UC_AutoMaiL_Alpha_Tech_Note.pdf` です。

本文の新しい診断図は、リポジトリ直下で `python docs/alpha/tech-note/plot_diagnostics.py` を実行すると、保存済みの評価CSVから再生成できます。NumPyとMatplotlibを使います。他の図は、本文が参照する先行論文・実験の図を読み込みます。

## HTML先行概要の組版

先行概要の原稿とPDFは引き続き参照できます。 [Full Paper概要の原稿](full-paper.html) · [Full Paper概要PDF](../../output/pdf/UC_AutoMaiL_Alpha_Full_Paper.pdf) · [Tech. Note概要の原稿](tech-note.html) · [Tech. Note概要PDF](https://github.com/okamasaya/DIY_AutoML/blob/f8441ec2766ddc1543771bdb76576ce200f92451/output/pdf/UC_AutoMaiL_Alpha_Tech_Note.pdf)

A4の組版は [print.css](print.css) です。Chromium系ブラウザーで原稿を開き、印刷先をPDF、用紙をA4、倍率を100%、ヘッダーとフッターを無効にして保存できます。一括出力では、Node.jsから `playwright` を読み込める環境で次を実行します。

```sh
node scripts/print_alpha_documents.cjs
```

ローカルのChromeやEdgeの実行ファイルを第1引数に指定できます。出力先は `output/pdf/` です。Tech. Noteの先行概要は `UC_AutoMaiL_Alpha_Tech_Note_Overview.pdf` に出力します。和文の組版には游ゴシック、メイリオ、Noto Sans CJK JPなどの日本語フォントを使います。

公開PDFの更新先は、公式サイト用リポジトリの `main` です。 [公式サイト用リポジトリ](https://github.com/ucautomail-creator/UC_AutoMaiL/) · [ローカルプレビューと反映手順](../../site/README.md)
