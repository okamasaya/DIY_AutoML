# DIY AutoMLのデータ一覧

BP版の練習や既存の検証を再現するときに使う入力データです。

## 時系列予測

- [月次需要CSV・欠損ありCSV・結果比較PDF](bp/)。同じ条件で手元の予測結果を直近値・季節ナイーブ・単純指数平滑と照合できます。

## 分類と強化学習

| サンプル | BP版で試せること |
| --- | --- |
| [Iris CSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/iris.csv) | アヤメの分類。正解列は `target`。 |
| [Wine CSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/wine.csv) | ワインの分類。正解列は `target`。 |
| [Breast Cancer Wisconsin CSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/breast_cancer.csv) | 診断データを題材にした分類。正解列は `target`。 |
| [Seeds CSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/seeds.csv) | 小麦の品種分類。正解列は `target`。 |
| [Raisin CSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/raisin.csv) | レーズンの品種分類。正解列は `target`。 |
| [状態遷移の環境CSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/bp_transition_example.csv) | 状態・行動・次の状態・報酬を使う強化学習の例。 |

[分類サンプルの出典と検証記録](../reference/README.md)に、SeedsとRaisinの取得元・変換・配布条件を載せています。

## ブラインド検証の記録

- [UC_AutoMaiL β版 受け入れテスト（2026-12-17）](uc_al/beta-acceptance-20261217/)：分類4件と時系列4件の合成データ、採点用参照値、実行結果と総評です。[公開用ZIP](uc_al/beta-acceptance-20261217/beta_acceptance_sample.zip)
- [検証資料の作成・提出・公開フロー](uc_al/WORKFLOW.md) · [固定・受領記録のひな形](uc_al/RECORD_TEMPLATE.md)

## 外部データを使った検証

- [株価の取得元と検証手順](../../experiments/stock_forecast/README.md)
- [月次航空旅客数・センサーデータなどの検証と評価用CSV](../../docs/EXPERIMENT_FAILURES.md)
- [AutoGluon・H2Oの公開サンプルの取得元と検証条件](../../docs/PUBLIC_AUTOML_SAMPLES.md)
