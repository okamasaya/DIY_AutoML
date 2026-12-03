# UC_AutoMaiLの紹介ページ

α版の紹介、DS版・BP版の導入、練習用CSV、3本のPDFを案内する静的ページです。公開先にはGitHub Pagesを想定しています。

リポジトリのルートで次を実行すると、公開に使える一式が `dist/uc-automail/` に揃います。ブラウザーで `dist/uc-automail/index.html` を開いて内容を確認できます。

```sh
python scripts/build_alpha_site.py
```

公開時は `dist/uc-automail/` の内容をGitHub Pagesの公開元にします。プロジェクトサイトのサブパスでも、ページ内のCSS・JavaScript・PDFは相対パスから読み込みます。

ページ本文は [index.html](index.html)、資料本文は [α版の編集原稿](../docs/alpha/README.md) にあります。PDFを更新したときは、ページ一式を組み直すと更新版を取り込めます。
