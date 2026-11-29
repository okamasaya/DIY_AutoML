# AutoGluonとH2Oの公開サンプルを使う追加検証

既存の比較ではIris・Wine・Seedsで表形式の分類と学習履歴を照合し、AirPassengersと合成系列で複数ステップ先の基準予測を照合した。ボイジャーとNYC Taxiでは手法によって得意な条件が変わることを確認した。次は公式サンプルから、複数系列、確率評価、希少クラスの検証をそれぞれ追加できる。 [表形式の学習履歴](../experiments/automl_progress_comparison/README.md) · [複数ステップ先の基準照合](../experiments/series_horizons_crosscheck/README.md) · [ボイジャー](../experiments/voyager_crosscheck/README.md) · [NYC Taxi](../experiments/seasonal_forecast_crosscheck/README.md)

## 公式チュートリアルのCSV

2026年11月30日に公式ドキュメントを参照し、下記の学習・テスト用6ファイルを取得して中身を確認した。ここでの件数とクラス数は取得したCSVを集計した値。モデル比較は次回の作業。

| 優先 | 公開データ | 確認した範囲 | DIY_AutoMLで追加検証する点 |
| --- | --- | --- | --- |
| 1 | M4 Hourlyの部分集合 | 200系列、学習148,060行、テストCSV157,660行。テストCSVには学習時の履歴と各系列の末尾48時間が入る | 学習を打ち切った時点から48ステップを一括予測する。直近値と周期24の季節ナイーブを置き、同じ9,600点で系列ごとの誤差、区間の被覆・幅、必要な計算時間を比較する。 [AutoGluon Time Series Quick Start](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-quick-start.html) |
| 2 | HIGGS | 学習10,000行、テスト5,000行、28特徴量。目的列は `response`、2クラス | 公式の保留分割を揃え、ROC-AUCとlog loss、予測確率の校正を比較する。学習中のログと最終スコアも保存する。 [H2O AutoMLの公式例](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html#code-examples) |
| 3 | Knot Theoryの部分集合 | 学習10,000行の13クラス、テスト5,000行の11クラス。目的列は `signature`。学習に1例だけのクラスが2つあり、この2つはテストに出てこない | 元の行番号 `Unnamed: 0` を共通で除外する。保留に現れたクラスのmacro F1と各クラスの件数を併記し、希少クラスを含む学習・分割条件も記録する。 [AutoGluon Tabular Quick Start](https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html) |

AutoGluonの公式例はM4 Hourlyの48時間先を扱う。まず3〜5系列で時系列の並び、保留末尾、評価の集約を確認し、条件が揃ったら200系列に広げる。H2Oとの3者比較は、分類タスクで目的列、学習・保留分割、実行予算、採点を揃える。時系列はAutoGluon TimeSeriesと比較し、H2Oを加える場合は起点までに観測された値で作るラグ特徴量の回帰として記録する。 [AutoGluonの予測手順](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-quick-start.html) · [H2O-3 AutoMLの入力と評価](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html)

M4では200系列の公式保留9,600点を使い、季節ナイーブを点予測に固定した予測区間の試験を実施した。確定後の誤差が少ない段階に余裕を足す方式と、直近の誤差が増えた場合に幅を戻す方式を比較した。 [M4の被覆・幅・変化への感度](../experiments/m4_hourly_intervals/README.md)

## 開発論文で使われた公開ベンチマーク

H2O AutoMLの論文リポジトリにはOpenML AutoMLBenchmarkで比較したH2O AutoMLとAutoGluon-Tabularの結果と、H2O側のリーダーボードが公開されている。共通タスクを追加する際は、同じOpenMLタスクIDと分割を選べる。論文当時の結果は実験設計の参照に使い、実装間の数値比較は現在の環境で同じ分割を実行して行う。 [H2O AutoML論文リポジトリ](https://github.com/h2oai/h2o-automl-paper) · [OpenML AutoMLBenchmark](https://openml.github.io/automlbenchmark/)

## 取得したファイル

| CSV | SHA-256 |
| --- | --- |
| [M4 Hourly 学習](https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/train.csv) | `401bdee6efd750527e40542d753844daf12e06dfb514ba7f0d68bb8febcd6357` |
| [M4 Hourly テスト](https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/test.csv) | `9366936f4725b5791cb0b6cfd2318388c730eae7a97d0616d9c6956f2dd372c4` |
| [HIGGS 学習](https://s3.amazonaws.com/h2o-public-test-data/smalldata/higgs/higgs_train_10k.csv) | `7655747209a1ecbf5d5b65f45e8e14b630aa387c2b88f96588d56d95729ccf5f` |
| [HIGGS テスト](https://s3.amazonaws.com/h2o-public-test-data/smalldata/higgs/higgs_test_5k.csv) | `ffef891f583c087aeb071ccd39fca0227b346e763488a12ee5255d8d5228a86f` |
| [Knot Theory 学習](https://raw.githubusercontent.com/mli/ag-docs/main/knot_theory/train.csv) | `efd576776ed4d111adc4f0d40a5c373a58ff7e0680d2ac6c6322628d7e32b7cd` |
| [Knot Theory テスト](https://raw.githubusercontent.com/mli/ag-docs/main/knot_theory/test.csv) | `8086a5df678cc18702316eccce795486236a91ed0327803d7e2cf2c0b4f35e15` |
