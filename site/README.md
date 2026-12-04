# UC_AutoMaiLの紹介ページ

α版の紹介、DS版・BP版の導入、練習用CSV、3本のPDFを案内する静的ページのソースを収録しています。公開サイトのページ、スタイル、配布資料は公式サイト用リポジトリの `main` で管理します。 [公式サイト](https://ucautomail-creator.github.io/UC_AutoMaiL/) · [公式サイト用リポジトリ](https://github.com/ucautomail-creator/UC_AutoMaiL/)

リポジトリのルートで次を実行すると、ローカル確認用の一式が `dist/uc-automail/` に揃います。ブラウザーで `dist/uc-automail/index.html` を開いて内容を確認できます。

```sh
python scripts/build_alpha_site.py
```

ページ内のCSS・JavaScript・PDFは相対パスから読み込みます。PDFを改訂したときは、組み立てた `dist/uc-automail/papers/` から対象のPDFを公式サイト用リポジトリの `papers/` に反映します。公開側のファイル名は `letter.pdf`、`full-paper.pdf`、`tech-note.pdf` です。掲載欄のページ数と説明も合わせます。

プレビュー用のページ本文は [index.html](index.html)、PDFの組版手順は [α版の編集原稿](../docs/alpha/README.md) にあります。
