# 複数ステップ先の基準予測をAutoGluonで照合する

UC_AutoMaiLの `backtest-horizons` が記録した起点と予測先を使い、AutoGluon TimeSeries 1.6.3で基準モデルの点予測を比較した。Dayインデックスは各観測に1つ割り当て、取引日や月次の欠落を補間せずにステップ数を揃えた。AutoGluonのセットアップには最初の保留が始まる前のデータを使った。各起点の予測には、起点までの観測を1系列として渡した。AirPassengersの `SeasonalNaive` は周期を12観測に設定した。 [AutoGluonの基準モデル](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-model-zoo.html#baseline-models) · [UC_AutoMaiLの入力と分割](../../docs/SERIES_FORECAST.md#複数ステップ先を複数期間で検証する)

| データ | 比較モデル | 予測先 | 照合した値 | 最大絶対差 |
| --- | --- | --- | ---: | ---: |
| キオクシア | 直近値 / `Naive` | 1・3・5取引日先 | 144 | 0円 |
| AirPassengers | 直近値 / `Naive` | 1・3・6・12か月先 | 156 | 0千人 |
| AirPassengers | 季節ナイーブ / `SeasonalNaive` | 1・3・6・12か月先 | 156 | 0千人 |

## 再実行する

上記の分割でUC_AutoMaiLのバックテストを作成した後、専用環境で実行する。入力には、バックテストの `manifest.json` と `arrays.npz` を保存したディレクトリを指定する。

```powershell
python -m venv .venv-autogluon-timeseries
$agTimeSeries = '.\.venv-autogluon-timeseries\Scripts\python.exe'
& $agTimeSeries -m pip install 'autogluon.timeseries==1.6.3' -e .
& $agTimeSeries -m experiments.series_horizons_crosscheck.run --reference runs/series-horizons-backtest/kioxia --output runs/series-horizons-backtest/autogluon-kioxia
& $agTimeSeries -m experiments.series_horizons_crosscheck.run --reference runs/series-horizons-backtest/air-passengers --output runs/series-horizons-backtest/autogluon-air-passengers
```

`predictions.csv` に同じ起点・対象行の点予測と絶対差、`metrics.csv` にMAE・RMSEと最大絶対差、`reference.json` にAutoGluonの版と入力・参照配列のハッシュを保存する。
