# DIY_AutoMLの文書案内

UC_AutoMaiLを使う手順、計算の根拠を確かめる資料、開発を再開する記録をここからたどれます。

[β版の論文3本・日英版](beta/README.md) · [α版の最終資料3本](alpha/README.md) · [UC_AutoMaiL公式サイト](https://ucautomail-creator.github.io/UC_AutoMaiL/)

## 使い方

**サルでも使えるUC_AutoMaiL(Which Even Monkeys Can Use)** · [CLI版（旧DS版）](tutorials/ds.md) · [GUI版（旧BP版）](tutorials/bp.md)

| やりたいこと | 参照先 |
| --- | --- |
| Windows・Macでアプリを使う | [BPデスクトップの導入・操作・Excel保存](BP_DESKTOP.md) · [練習用データと比較資料](https://github.com/okamasaya/DIY_AutoML/tree/main/data/samples) |
| Pythonで公開版を試す | [IrisとExcelで試す](../PyPI/TRIAL.md) · [Python APIとCLIの例](../PyPI/README.pypi.md) |
| 数値の時系列を予測する、欠損を補う、状態の確率を出す | [DS版の時系列ガイド](SERIES_FORECAST.md) |
| 学習用のデータを点検し、評価結果を読む | [データ点検と分割](DATA_AUDIT.md) · [図付きExcel](EXCEL_REPORT_GUIDE.md) · [評価値の不確かさ](METRIC_UNCERTAINTY_GUIDE.md) |

## 設計・検証

- [ロードマップ](ROADMAP.md)に、DS版とBP版の範囲、既存ライブラリと照合するときの方針、今後の作業をまとめています。
- [不確かさの評価設計](UNCERTAINTY_DESIGN.md)に、評価の前提、状態推定の実験条件と再現手順があります。[実験の失敗集](EXPERIMENT_FAILURES.md)には、精度や区間の評価が期待に届かなかった事例と、そのときの計算条件があります。
- [論文・技術短報・記事の一覧](PUBLICATIONS.md)から、投稿原稿と実験の根拠をたどれます。

## 開発を再開する

最新の区切りは[2026年12月21日のβ版公開・ブラインド検証の引き継ぎ](HANDOFF_20261221.md)です。公開ファイル、検証結果、公式サイトの掲載状況、次版の課題をまとめています。開発の経緯は[ロードマップ](ROADMAP.md)、以前の区切りは[α版最終資料](alpha/README.md)や[12月3日の再開記録](HANDOFF_20261203.md)から参照できます。過去資料は[文書アーカイブ](archive/README.md)にあります。
