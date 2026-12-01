# DS版の時系列モデルを増やし、候補数を比べる

AutoGluon TimeSeriesとFLAMLの公式モデル一覧を照合した。両方にARIMA系、指数平滑系、ラグを特徴量にする回帰モデルがある。AutoGluonにはThetaと間欠需要用のCrostonもある。UC_AutoMaiLでは、既存の直近値、季節ナイーブ、自己回帰、カルマンに、以下の9方式を加えた。 [AutoGluon TimeSeriesのモデル一覧](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-model-zoo.html) · [FLAMLで選べる時系列モデル](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML/)

| 用途 | 追加した候補 |
| --- | --- |
| 簡単な比較基準 | 単純移動平均 |
| 過去の予測誤差、差分、季節差分 | MA、ARMA、ARIMA、SARIMA |
| 水準・トレンド・季節性 | 加法型ETS、Theta |
| ゼロが多い非負の需要 | CrostonのSyntetos–Boylan補正 |
| ラグ値の非線形な関係 | ヒストグラム勾配ブースティング |

対象は単一系列、説明変数なし。ARIMA系は少数の次数から選び、ETSは加法型で減衰と季節性を比較する。複数系列の共同学習、外生変数、学習済みモデルやニューラルネットを使う予測は後続の対象。 [使い方と候補ごとの条件](../../docs/SERIES_FORECAST.md#ds版で候補を追加する)

## 比較条件

各系列を時系列順に分け、末尾の重複しない2窓で1・3・5ステップ先を評価した。同じ窓の全方式と全予測先で起点を揃えた。方式ごとの設定は保留より前の1ステップ先RMSEで決め、採用方式を予測先ごとに選定した。予測区間の校正には全条件で同じ経験分位点を使った。

- **既定**は直近値、カルマン、自己回帰。季節周期を指定した実系列では季節ナイーブも入る。
- **拡張**は `expanded`。合成の間欠需要では `croston` も明示して比較した。
- **絞り込み**は実系列で直近値、季節ナイーブ、ETS、ラグ勾配ブースティング。合成の間欠需要では直近値、単純移動平均、Croston。

AirPassengersは全144か月、周期12、1窓20か月、対数変換を使用した。NYC Taxiは2014年7月1日から14日分の672観測、周期48、1窓96観測。合成の間欠需要は乱数seed 4201の240観測で、正の需要が発生する確率を14%、数量を4〜15とし、1窓30観測とした。 [R datasetsのAirPassengers](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html) · [NABのNYC Taxi](https://github.com/numenta/NAB/tree/master/data#nab-data-corpus)

## 同じ保留窓で採点した結果

RMSEは各条件で事前に選んだ方式を使い、2窓の予測をまとめて算出した。単位はAirPassengersが千人、NYC Taxiが人数、間欠需要が合成上の数量。所要時間にはPython APIでの候補選定、区間校正、予測を含む。Windows、Python 3.13.17、statsmodels 0.14.6で各条件を1回実行した。 [候補別の評価値・採用方式・試行数](results.json)

| 系列 | 候補 | 1先RMSE | 3先RMSE | 5先RMSE | 所要時間 |
| --- | --- | ---: | ---: | ---: | ---: |
| AirPassengers | 既定 | 49.17 | 41.51 | 40.57 | 0.01秒 |
| AirPassengers | 拡張 | 18.91 | 24.74 | 26.18 | 3.91秒 |
| AirPassengers | 絞り込み | 53.41 | 62.14 | 40.57 | 1.80秒 |
| NYC Taxi | 既定 | 1,391.78 | 5,036.85 | 5,267.44 | 0.01秒 |
| NYC Taxi | 拡張 | 1,354.97 | 3,122.55 | 5,340.30 | 46.74秒 |
| NYC Taxi | 絞り込み | 1,534.02 | 3,157.80 | 5,267.44 | 30.86秒 |
| 間欠需要 | 既定 | 3.124 | 2.645 | 2.700 | 0.006秒 |
| 間欠需要 | 拡張 | 3.100 | 2.645 | 2.813 | 1.67秒 |
| 間欠需要 | 絞り込み | 3.243 | 2.764 | 2.808 | 0.003秒 |

AirPassengersではSARIMAが全窓・全予測先で選ばれた。NYC Taxiでは拡張候補で3ステップ先が改善し、5ステップ先は既定候補の誤差が小さかった。今回の間欠需要ではCrostonが絞り込みの全窓で選ばれたが、保留RMSEは既定候補を下回らなかった。このため、既定の候補は維持し、`expanded` と個別指定で探索範囲を変えられるようにした。

## 再実行

既存のAirPassengersとNYC Taxiの入力を渡して実行する。元ファイルのSHA-256と実行環境はJSONに記録される。 [既存検証の入力の取得方法](../seasonal_forecast_crosscheck/README.md)

```sh
python -m pip install -e ".[forecast]"
python -m experiments.series_model_expansion.run --air-passengers AirPassengers.R --nyc-taxi nyc_taxi.csv --output runs/series-model-expansion/results.json
```
