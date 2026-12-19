# 1系列の予測とモデル比較

`forecast-series` は、時間順に並んだ1系列で、**次の観測を1点先に予測**するモデルを比較します。日付や時刻は順序と結果の表示に使います。1ステップはCSVの1行に対応するため、日足では次の取引日、月次では次の観測月です。入力は欠測のない数値を使い、日時列は昇順の数値またはISO 8601にします。欠測のある系列は、DS版の[欠損処理](#ds版で欠損を補完する)で点検できます。

```sh
python -m uc_automail forecast-series --csv series.csv --time-column Date --value-column Close --holdout-rows 20 --transform log --models kalman trend ar --output runs/series-check
```

```python
import uc_automail as uc_al

output = uc_al.forecast_series_csv(
    "series.csv", "runs/series-check", time_column="Date", value_column="Close",
    holdout_rows=20, transform="log", models=("kalman", "trend", "ar"),
)
```

| モデル | 使う情報 |
| --- | --- |
| `last`（直近値） | 一つ前の観測を予測に使う。すべての比較に入る |
| `kalman`（1状態のカルマン） | 状態は水準だけ。水準のランダムウォークと観測ノイズを想定 |
| `trend`（水準・傾きのカルマン） | 水準と変化率を推定し、1ステップ先に進める |
| `ar`（自己回帰） | 過去の観測の線形結合を学習する。`--ar-order` で次数を指定 |
| `seasonal`（季節ナイーブ） | 1周期前の観測を予測に使う。`--season-length` で周期の行数を指定 |
| `ses`（単純指数平滑） | 直近の観測に大きい重みを置き、水準を更新する。平滑係数は選定区間で比較する |
| `seasonal_drift`（成長補正付き季節ナイーブ） | 1周期前の観測に、学習区間で見積もった平均の変化を加える。対数変換なら元の単位で成長率になる |
| `ar_anneal` / `ar_random`（ラグを選ぶ自己回帰） | 焼きなまし法またはランダム探索で、説明変数に使う過去の観測位置を選ぶ |

モデルを省略すると直近値・1状態カルマン・自己回帰を比較します。周期を指定した場合は季節ナイーブも候補に入ります。1ステップ予測では、学習区間が1周期より長い場合に成長補正付き季節ナイーブも候補に加わります。自己回帰の既定の次数は3で、学習行が少ない場合は下げます。`--transform log` は正の値の系列に使えます。誤差の集計とExcelは元の値の単位で出力します。 [水準の状態空間モデル](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.structural.UnobservedComponents.html) · [時系列の評価と基準モデル](https://otexts.com/fpp3/toolbox.html)

`seasonal_drift` は1周期前の実測値を使うため、水準や単位が急に変わる系列では変化への追従が遅れて誤差が大きくなる場合があります。必要に応じて `--models` で比較候補を指定し、選定期間と保留期間の結果を確認してください。

## DS版で欠損を補完する

欠損処理はDS版で実装と評価を行い、用途が確認できた処理をBP版に取り込みます。`impute-series` では日時と数値のCSVを読み、実測に挟まれた短い欠損を指定した方式で補完します。

```sh
python -m uc_automail impute-series --csv series.csv --time-column Date --value-column Value --frequency D --method linear --max-gap 2 --evaluation-rows 30 --output runs/series-imputation
```

- `--method` は `linear`（線形）、`pchip`（形状を保つ三次補間）、`regression`（時点に対する線形トレンドと、指定時の季節成分）から選びます。`--season-length 7` は回帰補完の周期を7観測にします。
- `--max-gap` は補完する最大連続観測数です。既定は2で、系列の先頭・末尾や上限を超える欠損は空欄で残ります。
- `--as-available` はBP版と同じく、欠損の直後で最初の実測が得られた時点のデータを使って補完値を確定します。
- `--frequency` は観測すべき日時が一定の規則で決まる場合に使います。たとえば `D` は毎日、`MS` は月初です。独自の予定表を使う系列は、欠けている観測日を空欄の行として含め、頻度を省略します。
- 東証の日足は `--calendar XTKS` を使います。開発版を `python -m pip install -e ".[trading-calendar]"` で導入すると選べます。日時を日本時間の取引日にそろえ、入力の先頭と末尾の間で欠けた取引日だけを観測枠に追加します。

`prepared_series.csv` は元と同じ列名で時点と補完後の値を保存します。`report.xlsx` の `Observations` には元の実測、追加した観測枠、補完後の値を記録します。`Gaps` には欠損の開始・終了、連続数、補完した件数、先頭・末尾や長さの上限など未補完の理由を保存します。Pythonでは `uc_automail.impute_series()` と `uc_automail.impute_series_csv()` を使えます。

時点別の精度を比較する場合は元CSVを入力し、`--evaluation-rows` を指定します。直近の評価候補で過去の実測を意図的に隠し、各時点までの履歴で補完をやり直します。`--gap-length` は隠す連続観測数で、`--horizon` は予測先の期数です。未補完を含む4方式で同じ起点と状態空間モデルを使い、`Scores` に補完誤差、指定した期の予測誤差、件数を記録します。`Backtest` で評価起点と答え合わせに使った実測値を確認できます。Pythonでは `uc_automail.compare_series_imputation()` を使えます。

### 補完した月次需要を予測する

[欠損ありの月次需要CSV](../data/samples/bp/monthly-demand-missing.csv)で、補完結果から予測と評価を再現できます。

```sh
python -m uc_automail impute-series --csv monthly-demand-missing.csv --time-column Date --value-column Actual --frequency MS --method linear --as-available --output runs/demand-impute
python -m uc_automail forecast-horizons --imputation-run runs/demand-impute --horizons 1 3 --models seasonal ses --season-length 12 --output runs/demand-forecast
```

1. 補完の `Gaps` で2021年6月と2024年2月を確認します。2024年2月は行を追加した欠損です。
2. 予測の `Imputed_Observations` で、予測に使用した補完値を確認します。予測は元の実測から、各欠損の直後に実測が入った時点の情報を使って補完を再計算します。
3. `Scores` と `Forecasts` で誤差と評価件数を確認します。モデル選定・予測区間の校正・最終評価は、起点と予測先の両方に実測がある経路を使います。

## DS版で状態の移り変わりを予測する

`forecast-markov` は、設備の「正常」「注意」「停止」など、CSVに記録された状態の1期ごとの移り変わりから、指定した期数先に各状態にいる確率を推定します。開発版の標準依存で使えます。

たとえば `equipment.csv` を次のように作ります。1月5日は観測する予定の日ですが、CSVに行がありません。

```csv
Date,State
2025-01-01,正常
2025-01-02,注意
2025-01-03,正常
2025-01-04,正常
2025-01-06,注意
2025-01-07,停止
2025-01-08,正常
2025-01-09,注意
2025-01-10,停止
2025-01-11,正常
2025-01-12,注意
```

```sh
python -m uc_automail forecast-markov --csv equipment.csv --time-column Date --state-column State --frequency D --horizons 1 3 --output runs/equipment-markov
```

日時列は昇順で重複のないISO 8601形式にし、`--frequency` で毎日（`D`）や月初（`MS`）などの観測予定を指定します。東証の日足は、取引日用の追加依存を入れて `--calendar XTKS` を選びます。日時の代わりに整数の観測番号を使う場合は、番号が1進むごとに1期として扱います。状態列は100種類までのラベルを扱い、空欄と観測予定上抜けた行は欠測になります。1期の遷移に数えるのは、隣り合う2期に状態が観測された組です。

既定では末尾の20%（切り上げ）を保留し、それ以前で推定した遷移確率を固定して評価します。保留の長さは `--holdout-rows` で指定できます。各期の起点で実測されている状態から、マルコフ連鎖と「現状維持」を予測します。両端に実測があれば途中に欠測があっても、指定期数先として評価します。起点が学習時に現れなかった状態なら両方式の比較から除き、予測先が学習時に現れなかった状態なら、その実測状態に両方式とも確率0を割り当てて採点します。最後に履歴全体で再推定し、最後の実測からの予測を出します。

`report.xlsx` では次のシートを確認できます。

- `Transitions` に学習区間と履歴全体の遷移件数・確率を別々に保存します。ある状態からの遷移が0件の場合は現状維持の確率を1とし、`Persistence fallback` で示します。
- `Scores` と `Backtest` に予測先別の多クラスBrierスコア（0〜2で小さいほど良い）、起点と予測先の実測、実測に割り当てた確率、欠測や未出現状態による件数を記録します。 [Brierスコアの定義](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)
- `Next_Forecast` では全期間で遷移確率を推定し直し、最終実測から指定した各期先の状態確率を保存します。`Observations` には観測予定に沿って並べた系列、行を挿入した箇所、学習と保留の区分が入ります。

ある状態から始まる遷移の観測が0件の場合は、モデル上はその状態に留まると仮定し、`Transitions` の `Persistence fallback` に記録します。

Pythonでは `uc_automail.forecast_markov_csv()` と、観測予定に沿って並べた状態列を受け取る `uc_automail.forecast_markov()` を使えます。Excelと保存配列は `diy_automl.validation.validate(output)` で再計算して照合できます。

## DS版で候補を追加する

このリポジトリの開発版で、ARIMA系・ETS・Thetaを試す場合は、追加依存とともにインストールします。`forecast-series`、`forecast-horizons`、`backtest-series`、`backtest-horizons` のいずれでも同じモデル名を指定できます。

```sh
python -m pip install -e ".[forecast]"
python -m uc_automail backtest-horizons --csv series.csv --time-column Date --value-column Value --season-length 12 --horizons 1 3 5 --window-rows 20 --windows 2 --models expanded --output runs/series-expanded
```

| モデル | 特徴と条件 |
| --- | --- |
| `moving_average` | 直近3・6・12観測の単純移動平均から窓幅を選ぶ。各起点から先は同じ水準を使う。 |
| `ma`、`arma`、`arima` | MAは過去の予測誤差、ARMAは過去の値と予測誤差、ARIMAは差分も使う。各方式で少数の次数を比較する。 |
| `sarima` | 季節ARまたは季節差分・季節MAを含む設定を比較する。`--season-length` と、学習部分に2周期を超える観測が必要。 |
| `ets` | 加法型の誤差とトレンドを持つ指数平滑。減衰の有無を比較し、学習側に2周期以上あれば加法型の季節候補も試す。 |
| `theta` | 単純指数平滑と線形トレンドを組み合わせる。学習側に2周期以上あれば、加法型の季節調整も比較する。 |
| `croston` | ゼロが多い間欠需要向けのSyntetos–Boylan補正。非負の原系列を `identity` で使う。 |
| `lag_gbr` | 過去の値を特徴量とするヒストグラム勾配ブースティング。学習用の特徴量と目的値の組が20以上必要。複数ステップ先は直前までの予測を使い、順に進める。 |

`--models expanded` は既定候補に `trend`、`ses`、上表の汎用候補を加えます。周期指定があると `sarima` も入り、間欠需要用の `croston` はモデル名で個別に指定します。Pythonでは `models="expanded"` または `models=("seasonal", "ets", "lag_gbr")` のように指定します。`moving_average`、`croston`、`lag_gbr` には追加依存が不要です。 [statsmodelsの状態空間モデル](https://www.statsmodels.org/stable/statespace.html) · [Theta](https://www.statsmodels.org/stable/examples/notebooks/generated/theta-model.html) · [候補数と精度・所要時間の比較](../experiments/series_model_expansion/README.md)

追加候補の設定は、同じ学習部分で推定し、選定期間の1ステップ先RMSEで方式ごとに1組選びます。複数ステップ先の評価では、その設定を固定してから予測先ごとに方式を選びます。Excelの `Model_Trials` に設定、選定RMSE、採否、データ不足や収束失敗の理由を記録します。バックテストの `Aggregate` は全窓で評価できた方式を集計します。一部の窓だけで推定できた方式の予測と誤差は `Forecasts` と `Window_Scores` に残ります。

## 選定と誤差評価

最後の20%（切り上げ）を既定の保留区間とします。それ以前を前半・次の約4分の1・残りに分け、順に学習、モデル選定、予測区間の校正に使います。カルマンのノイズ比を6候補から選び、候補中の最小RMSEが直近値から既定で5%以上改善した場合に採用します。採用モデルとその設定は保留区間に入る前に確定します。保留区間では、各観測を確定後に取り込み、その次の行を予測します。

経験的な95%予測区間は、校正区間の符号付き予測残差を並べ、校正行数を `n`、端からの順位を `max(1, floor((n + 1) × 0.025))` として両端を決めます。39行以上で校正残差と新しい残差が交換可能なら、有限標本の順位に基づく95%以上の周辺被覆を目標とします。39行未満では観測された最小・最大残差を使うため、公称被覆を保証できません。時系列の依存や分布の変化も被覆に影響します。保留区間で実値が区間に入った割合と区間幅を記録します。MAE差には保留行を3行・5行ずつ再標本化した区間も付けます。あるブロック長以上の評価には、ブロック長より多い保留行が必要です。

`forecast-series` と `backtest-series` では、点予測が報告された予測区間の外に出る場合、モデルと該当件数を標準エラー、Excelの `Summary`、`manifest.json` の `interval_warnings` に記録します。校正誤差が片側に偏ると、符号付き残差を使った区間は点予測からずれる場合があります。校正区間の誤差の方向、入力系列の変化、部分月や単位の変更などを確認してください。新しい実行は `manifest.json` の `interval_method` に補正方式を記録し、以前の保存結果も元の方式で再検証できます。`forecast-horizons`・`backtest-horizons` もステップ1のみの経験区間を指定すると同じ補正を使います。

- `Fit_Scores` で学習時の当てはまりを全候補が予測できる共通の行から確認する。モデルの設定に使った期間が含まれるため、予測精度の判定には選定区間と保留区間の誤差を使う。
- `Summary` と `Scores` で選定結果、各モデルの保留MAE・RMSE、区間の被覆率を確認する。
- `Forecasts` で予測の起点、対象行、実値、予測値、区間を確認する。
- `Next_Forecast` で最終観測を起点にした未観測の次の1点を確認する。次の行の日時は入力に含まれていないため、起点だけを記録する。
- `Noise_Tuning` と `Block_Sensitivity` にノイズ候補と保留のMAE差の区間が残る。`diy_automl.validation.validate(output, 23)` で保存結果を再計算して照合できる。

## フィルタを直接使う

`uc_al.local_level_filter` は数値時刻に沿って水準だけを推定します。時刻間隔が不均一な入力にも対応し、`process_noise` は時刻1単位あたりの過程分散、`observation_sd` は測定誤差の標準偏差です。観測欠測の `NaN` では予測だけを進めます。各時点の事前予測と予測分散、観測後の推定値と分散、測定ノイズを含む観測予測分散を返します。

```python
trace = uc_al.local_level_filter(
    [0, 1, 3], [5.0, float("nan"), 8.0], observation_sd=2.0, process_noise=1.0,
)
```

時刻間隔・速度・加速度を指定した追跡には既存の `kalman-track` を利用できます。 [状態推定の操作](UNCERTAINTY_DESIGN.md#カルマンフィルタで数値の時系列を点検する)

## 実データでの確認

| 系列と保留区間 | 先行区間で選んだ方法 | 保留RMSE |
| --- | --- | --- |
| キオクシアの終値、2026年8月の20取引日 | 前取引日の終値 | 3,597円。1状態カルマンは3,604円、自己回帰は3,694円、水準・傾きカルマンは4,933円 |
| AirPassengers、1959〜1960年の24か月 | 前月値 | 51.78千人。前年同月は49.99千人だったが、先行区間のRMSEは前月値28.94千人、前年同月38.25千人だった |

どちらも対数変換を指定した。周期が正確に4行の合成系列では、先行区間でも季節ナイーブが選ばれ、保留RMSEは0だった。 [キオクシアのデータと従来方式の検証](../experiments/stock_forecast/README.md) · [AirPassengersのデータ](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

## 複数期間でモデル選定を検証する

`backtest-series` は末尾のデータを指定した行数の保留区間に分け、各区間より前の履歴だけで選定と区間校正をやり直す。先の区間を検証するときには、それまでに確定した値が履歴に加わる。評価する区間は互いに重複せず、各観測は手法ごとに一度だけ集計する。予測の先は1観測のまま。

```sh
python -m uc_automail backtest-series --csv series.csv --time-column Date --value-column Close --window-rows 20 --windows 3 --transform log --models kalman trend ar --output runs/series-backtest
```

Pythonでは `uc_al.backtest_series(values, window_rows=20, windows=3)` または `uc_al.backtest_series_csv(csv, output, time_column="Date", value_column="Close", window_rows=20, windows=3)` を使う。

- `Windows` と `Window_Scores` に採用条件、各期間の採用モデル、保留誤差と被覆率を保存する。
- `Aggregate` の `auto` は各期間の事前選定結果を連結したもの。RMSEは各期間のRMSEの平均ではなく、全保留行から計算する。
- `Forecasts` に起点と対象行を、`Block_Sensitivity` に期間別のMAE差と区間を保存する。レポートは `diy_automl.validation.validate(output, 24)` で再検証できる。

キオクシアでは20取引日ずつ3区間を評価し、すべての区間で前取引日の終値を採用した。60行のRMSEは採用方式が6,039.07円、1状態カルマンが6,038.61円だった。AirPassengersの1958〜1960年も12か月ずつ3区間で前月値を採用した。前年同月の保留RMSEは41.98千人で前月値の50.30千人より小さかった。前年同月の予測区間の被覆は36か月中21か月で、モデルの弱点を期間別の評価から調べられる。 [AirPassengersのデータ](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

## 基準モデルと同一予算でのラグ探索

時系列AutoMLの候補比較にならい、直近値・季節ナイーブに単純指数平滑を加えた。単純指数平滑は水準の平滑化に絞り、平滑係数7候補を同じ選定区間で評価する。過去の当てはまりと時系列順の予測誤差を出力し、採用は選定区間の誤差で決める。 [AutoGluonの時系列モデル](https://auto.gluon.ai/dev/tutorials/timeseries/forecasting-model-zoo.html) · [指数平滑法](https://otexts.com/fpp3/exponential-smoothing.html) · [当てはまりと予測の評価](https://otexts.com/fpp3/residuals.html)

焼きなまし法は、自己回帰に使うラグを選ぶ。候補は1から `--lag-max` までのラグのうち最大4つ。比較用のランダム探索と同じ学習行・選定行・候補集合を使い、`--lag-budget` で各方式が試す組み合わせ数をそろえる。同じ `--lag-seed` で初回の組み合わせも共通にする。順位は選定RMSEで決め、`Search_Trials` に試したラグ、選定RMSE、温度、採否、探索内の最良候補を保存する。

```sh
python -m uc_automail backtest-series --csv monthly.csv --time-column Month --value-column Passengers --window-rows 12 --windows 3 --transform log --models ses seasonal seasonal_drift kalman trend ar ar_anneal ar_random --season-length 12 --lag-max 12 --lag-budget 16 --lag-seed 42 --output runs/monthly-models
```

### 候補追加後の結果

既存の2系列を同じ3保留区間で再評価した。AirPassengersでは先行区間で選ばれたモデルが、順にラグの焼きなまし探索、ラグの焼きなまし探索、成長補正付き季節ナイーブだった。自動選定の保留RMSEは**28.06千人**、前月値は**50.30千人**。自動選定の95%予測区間の被覆は31/36だった。

キオクシアでは3区間とも前取引日の終値を選んだ。8月の保留に先立つ共通学習62行では、ランダム探索の自己回帰がRMSE 1,351円、前取引日の終値が1,433円だった。8月の保留20行では、それぞれ4,210円と3,597円になった。過去への当てはまりと予測精度を分けて評価すると、判断が変わる例になった。

焼きなまし法とランダム探索だけを比較し、各区間16候補で乱数seed 42〜51を試した。各seedのRMSEは3保留区間を合わせて計算した。

| 系列 | 焼きなまし法のRMSE中央値 | ランダム探索のRMSE中央値 | 焼きなまし法のRMSEが小さいseed |
| --- | ---: | ---: | ---: |
| キオクシア（最大8ラグ） | 16,386円 | 16,255円 | 6 / 10 |
| AirPassengers（最大12ラグ） | 34.06千人 | 30.83千人 | 3 / 10 |

同じ保留行をseed間で繰り返し使っているため、この表は探索の乱数に対する感度を示す。外部AutoMLとの照合は、時系列版の環境を用意し、NaiveとSeasonalNaiveを共通起点で確認するところから始める。ETSやARIMAまで比較する場合は、予測先の長さと再学習条件も揃える。 [AutoGluonの時系列評価設定](https://auto.gluon.ai/dev/tutorials/timeseries/forecasting-indepth.html)

## 複数ステップ先を同じ起点から予測する

`forecast-horizons` で1・3・5ステップ先のように、複数の予測先を指定できる。1ステップはCSVの1観測に相当する。各起点で利用できる実測値は起点まで。その先の経路は、自己回帰では予測値を順に使い、カルマンでは起点の推定状態を進め、季節モデルでは起点までに確定した同じ季節の観測を使う。 [時系列のローリング評価](https://otexts.com/fpp3/toolbox.html#time-series-cross-validation)

```sh
python -m uc_automail forecast-horizons --csv series.csv --time-column Date --value-column Close --horizons 1 3 5 --holdout-rows 20 --transform log --models kalman trend ar --output runs/forecast-horizons
```

Pythonでは `uc_al.forecast_horizons(values, horizons=(1, 3, 5), holdout_rows=20)` または対応する `uc_al.forecast_horizons_csv()` を使う。

- 学習・選定・区間校正・保留の順で区切る。設定は1ステップ先の選定区間で決め、採用モデルは指定した各ステップ先の選定RMSEで決める。
- すべてのステップで共通の起点を使う。20行の保留区間で最長5ステップを指定すると、各ステップの保留評価は16起点になる。選定と校正には最長ステップの行数に加えて1行以上が必要。
- `Selection` と `Scores` で各ステップの採用モデルとMAE・RMSE、区間の幅・被覆を見る。`Forecasts` は起点と対象行を、`Next_Forecast` は最終観測を起点とした先の各ステップを記録する。保存結果は `diy_automl.validation.validate(output, 25)` で再検証できる。
- 予測区間は校正区間の符号付き残差から、予測先ごとに経験的な95%区間を推定する。各予測点の区間として読む。重なる経路の誤差には依存があり、起点数が少ない場合は被覆数と幅を一緒に確認する。 [予測区間の考え方](https://otexts.com/fpp3/toolbox.html#prediction-intervals)

### 同じ起点を使った確認

| データ | 予測先 | 共通の保留起点 | 先行区間で選んだモデル | 保留RMSE | 平均区間幅 |
| --- | --- | ---: | --- | ---: | ---: |
| キオクシア | 1取引日先 | 16 | 直近終値 | 3,754円 | 14,861円 |
| キオクシア | 3取引日先 | 16 | 直近終値 | 5,411円 | 28,559円 |
| キオクシア | 5取引日先 | 16 | 直近終値 | 5,697円 | 36,999円 |
| AirPassengers | 1か月先 | 13 | 自己回帰（焼きなまし探索） | 15.96千人 | 35.60千人 |
| AirPassengers | 3か月先 | 13 | 成長補正付き季節ナイーブ | 19.17千人 | 44.13千人 |
| AirPassengers | 6か月先 | 13 | 成長補正付き季節ナイーブ | 19.37千人 | 55.89千人 |
| AirPassengers | 12か月先 | 13 | 成長補正付き季節ナイーブ | 23.86千人 | 61.63千人 |

AirPassengersの経験的な95%区間の保留被覆は1・3・6・12か月先で順に10、8、9、10件だった（各13件）。この校正・評価では区間の当たり方も改善の対象になる。キオクシアの1取引日先の数値は16起点にそろえた結果であり、先の20取引日を使った各ステップ単独の検証とは評価行が異なる。 [AirPassengersのデータ](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

## 複数ステップ先を複数期間で検証する

`backtest-horizons` または `uc_al.backtest_horizons()` と `uc_al.backtest_horizons_csv()` で、保留期間を変えて比較する。保留期間ごとに、それ以前のデータだけで学習と設定の調整、予測先別の選定と区間の校正をやり直す。期間内では同じ起点を全モデル・全予測先で使い、どの予測対象も同じ保留期間に収める。

キオクシアの入力CSVは取得済みのJSONから `experiments.stock_forecast.run.read_prices(path, 3)` で再作成できる。AirPassengersのCSVは `scripts.check_kalman_selection.air_passengers(raw)` の2つの戻り値を `Month,Passengers` 列として保存する。 [株価の取得条件](../experiments/stock_forecast/README.md#再実行する) · [AirPassengersのRデータ](https://svn.r-project.org/R/trunk/src/library/datasets/data/AirPassengers.R)

```sh
python -m uc_automail backtest-horizons --csv runs/stock-kioxia-2026/uc-series-input.csv --time-column Date --value-column Close --horizons 1 3 5 --window-rows 20 --windows 3 --transform log --models ses kalman trend ar ar_anneal ar_random --lag-max 8 --output runs/series-horizons-backtest/kioxia
python -m uc_automail backtest-horizons --csv runs/series-forecast-data/air-passengers.csv --time-column Month --value-column Passengers --horizons 1 3 6 12 --window-rows 24 --windows 3 --transform log --models ses seasonal seasonal_drift kalman trend ar ar_anneal ar_random --season-length 12 --lag-max 12 --output runs/series-horizons-backtest/air-passengers
```

`Windows` に学習・選定・校正・保留の件数、`Selection` と `Window_Scores` に期間別・予測先別の採用方式と誤差を残す。`Aggregate` の `auto` は、その時点で採用された方式の予測を使う。RMSEは予測先別に全保留予測の残差をまとめて計算する。`Forecasts` で起点、対象行、実値、点予測と区間を点検できる。`diy_automl.validation.validate(output, 26)` で再計算して照合する。

### 3期間の集計

キオクシアは2026年6月5日〜8月31日の60取引日を20行ずつに分けた。各期間で16起点、予測先ごとに計48件を評価した。1・3・5取引日先の全期間で直近終値が採用された。

| 予測先 | 自動選定のRMSE | 95%予測区間の被覆 | 期間別の被覆 |
| --- | ---: | ---: | --- |
| 1取引日先 | 6,137円 | 39/48 | 12/16、12/16、15/16 |
| 3取引日先 | 9,203円 | 39/48 | 12/16、11/16、16/16 |
| 5取引日先 | 12,775円 | 34/48 | 6/16、12/16、16/16 |

AirPassengersは1955〜1960年の72か月を24行ずつに分けた。各期間で13起点、予測先ごとに計39件を評価した。1か月先は期間順に成長補正付き季節ナイーブ、同方式、焼きなまし法でラグを選んだ自己回帰を採用した。3か月先は全期間で成長補正付き季節ナイーブだった。

| 予測先 | 自動選定のRMSE（千人） | 直近値のRMSE（千人） | 自動選定の95%予測区間の被覆 |
| --- | ---: | ---: | ---: |
| 1か月先 | 13.32 | 39.93 | 12/39 |
| 3か月先 | 16.88 | 80.17 | 9/39 |
| 6か月先 | 23.74 | 99.74 | 9/39 |
| 12か月先 | 18.04 | 41.37 | 14/39 |

AirPassengersの3か月先では、最初の期間の実測13件がすべて区間の上側に外れた。次の期間では13件中12件が下側に外れた。最初の期間の校正は7起点で、符号付き残差の区間が点予測を含まないケースも多かった。点予測の精度と区間の被覆をそれぞれ確認する必要がある。今後の区間方式の比較では、期間別の被覆と幅に加えて上下どちらに外れたかを記録し、方式を決めた後の別期間でも評価する。

比較のため、点予測と選定モデルを固定し、校正区間の対数残差の絶対値の95%分位点を点予測の上下に加減してから元の単位に戻した。AirPassengersの3か月先は被覆が9/39から34/39に、平均幅が36.12千人から72.62千人になった。キオクシアの5取引日先は被覆が34/48から41/48に、平均幅が34,943円から44,259円になった。この試算は同じ保留データでの感度確認として記録する。標準の区間は上表の符号付き残差方式を使う。

AutoGluon TimeSeries 1.6.3でも同じ起点と予測先で基準モデルを実行した。直近値と季節ナイーブの点予測は、合わせて456件すべてで一致した。 [照合結果と再実行](../experiments/series_horizons_crosscheck/README.md)

### 実測に応じて区間を更新し、同程度の候補を残す

`forecast-horizons` と `backtest-horizons` で次の2つを個別に指定できる。Pythonの `forecast_horizons`、`backtest_horizons` と各CSV版では `interval_method="adaptive"` と `selection_tolerance=0.02` に対応する。

- **`--interval-method adaptive`**。最長予測先の長さで重複しない経路を取り、全予測先の実測が揃った経路の絶対誤差を使う。確定した経路が \(n\) 本のとき、予測先ごとに経験分位点 \(0.95+0.04/\sqrt{n}\) を片幅とする。直近2経路までの95%分位点の方が大きければ、その値まで片幅を広げる。履歴の校正区間で初期化し、保留区間でもその起点までに確定した経路だけを加える。`Interval_Evidence` に起点ごとの経路数と、直近誤差で幅が広がったかを残す。各予測点の経験的な区間で、被覆は `Window_Scores` と `Aggregate` で点検する。 [M4での初期余裕と直近誤差の検証](../experiments/m4_hourly_intervals/README.md)
- **`--selection-tolerance 0.02`**。選定区間で最小RMSEのモデルを参照に、各候補のRMSEがその1.02倍に収まるかを調べる。同じ起点を連続したブロックで組ごと再標本化し、許容分を引いたRMSE差の両端を求める。ブロック長は3と予測先の大きい方で、4ブロック分に満たない場合は判定保留。区間全体が許容内なら `within_tolerance`、許容外なら `outside_tolerance`、境界をまたぐ場合は `undecided`。差を判断できない候補は残し、その間の点予測には選定RMSEと `min_rmse_gain` による暫定結果を使う。直近値が許容内なら直近値を優先する。`Selection_Band` に参照・判定・残す候補・実際の採用を記録する。区間は選定時の参照と候補を固定した点ごとの感度評価で、時系列依存や候補の多重比較がある。採用後の誤差は別の保留区間で評価する。 [連続ブロックで再標本化する方法](https://doi.org/10.1214/aos/1176347265)

上のAirPassengersのコマンドに両オプションを足し、別の出力先で実行した。3か月先の39件で被覆は9件から29件、平均幅は36.12千人から73.32千人になった。採用モデルとRMSEはこのデータでは同じだった。変化を検知する材料が少ない期間では、被覆と幅を併せて確かめる。 [AirPassengersのデータ](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

## 点予測と予測区間の判断を検証する

`Window_Diagnostics` は、各期間・予測先で事前に選ばれたモデルを点検する。予測区間の外れ方と、直近値に対する点予測の改善を同じ行で確認できる。

| 列 | 読み方 |
| --- | --- |
| `Mean signed error` | 実測値−点予測を平均した値。正なら平均して過小予測、負なら過大予測 |
| `Below lower` / `Above upper` | 区間の下限を下回った件数と、上限を上回った件数。分母は `Test origins` |
| `Forecast outside interval` | 点予測自体が区間外にある件数。符号付き残差で校正すると、区間全体が点予測より上または下になる場合がある |
| `Calibration origins` | 区間を作るために使った起点数。複数ステップの誤差には時間的な依存があり、起点数は独立な検証回数と異なる |
| `RMSE minus last` | 保留期間での採用モデルのRMSEから直近値のRMSEを引いた差。負なら、その期間では採用モデルの誤差が小さい |

AirPassengersの3か月先では、採用モデルのRMSEは各期間で直近値より小さかった。1955〜1956年には実測13件すべてが予測区間の上側、1957〜1958年には12件が下側に外れた。1957〜1958年の6か月先では点予測は平均29.62千人の過小予測だったが、区間は13件すべてで実測値より上にあった。点予測の偏りと校正後の区間のずれは別々に調べる。

合成系列では `10, 20, 30, 40` を28周期繰り返した系列を対照とし、もう一方の系列は81行目から値を1.5倍にした。各16行の3期間で1・3・5ステップ先を評価し、直近値、カルマン、周期4の季節ナイーブを比較した。両方で季節ナイーブが選ばれた。対照系列の区間外は全期間0件だった。水準を変えた系列では、変化を含む第2期間の5ステップ先で12件中4件が上側に外れた。次の期間は0件に戻った。この設定では変化後の観測が季節ナイーブの入力に入ると、新しい水準が予測に反映される。

### 学習前に確認する情報

| 観点 | 記録と判断 |
| --- | --- |
| 観測の定義 | 時間単位、観測間隔、欠測・重複、単位や集計方法の変更を記録する。取引日や月といった予測先の意味を決める |
| 規則性と変化 | 季節性、トレンド、急な水準変化、ばらつきの変化を学習側で点検する。対照を置いた合成データで各変化への反応を確かめる |
| 予測時点の情報 | 観測時刻と入手可能時刻を記録する。人の判断や施策が関わる場合、起点で確定済みか、計画・予測として扱う値かを確認する。後日確定した値を使う分析と、当時使えた情報での予測は評価条件を明示する。 [予測時点での説明変数の扱い](https://otexts.com/fpp3/forecasting-regression.html) |
| 判断の妥当性 | 同じ保留期間と起点で基準モデルと比較し、RMSE・MAE、上下別の外れ、被覆率・幅を予測先別に確認する。方式を決めるために見た期間とは別の期間で最終評価する |

上下どちらかに外れが集中したら、入力定義の変更、系列の変化、区間の校正期間との違いを点検する。原因の特定には、変更の記録や利用時点が確認できる追加データが必要になる。
