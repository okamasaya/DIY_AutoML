# 配布wheelで過去の時系列結果を照合する

2026年11月30日に、以前の時系列検証用の `0.4.1a1` と、開発中の区間更新・選定許容差を含むローカル検証版 `0.4.1a1+adaptive.20261130` を比較した。2つのwheelをWindowsの別々のPython 3.13.17環境に導入し、同じバージョンの依存を使った。ローカル版の識別子はビルド用の作業コピーに設定した。 [wheelのハッシュ・依存バージョン・全結果](results.json)

同じwheelで、NYC TaxiとM4 Hourly 200系列の追加検証も行った。 [追加2データの比較と経路数の点検](ADDITIONAL.md)

家電消費電力量と機械温度も加え、区間スコアの変化が最も大きい両端を記事用にまとめた。 [記事の下書きと図](ARTICLE_DRAFT.md)

対象はAirPassengers、キオクシア、合成の安定系列、水準変化系列。保存済みの入力ハッシュ、予測先、保留期間、候補、探索seedを使い、各ケースで旧wheelの既定設定と現wheelの4条件を実行した。現wheelの条件は既定、区間更新のみ、選定許容差0.02のみ、両方。生成した全20帳票は、実行したwheelで再計算して検証した。現wheelは86個のPythonモジュールがビルド用ソースと一致し、wheel内のファイルのハッシュとMITライセンスも照合した。 [過去の実測2系列の条件](../../docs/SERIES_FORECAST.md#複数ステップ先を複数期間で検証する) · [合成の対照と水準変化](../../docs/EXPERIMENT_FAILURES.md#水準を変えると季節モデルが一時的に追いつかなかった)

## 既定設定の再現性

4ケースで、過去の保存結果から旧wheel、旧wheelから現wheelの既定設定へと照合した。各比較で90配列を検証し、浮動小数11,257値の最大絶対差は0だった。採用モデル、時刻ラベルと評価の起点も一致した。

## 区間更新の結果

自動選定モデルについて、現wheelの既定設定 → `interval_method="adaptive"` を比較した。区間の平均幅とRMSEは入力系列の単位。

| データ | 予測先 | 被覆件数 | 平均区間幅 | RMSE |
| --- | ---: | ---: | ---: | ---: |
| AirPassengers（千人） | 1か月 | 12/39 → 25/39 | 30.39 → 39.05 | 13.32 |
| AirPassengers（千人） | 3か月 | 9/39 → 29/39 | 36.12 → 73.32 | 16.88 |
| AirPassengers（千人） | 6か月 | 9/39 → 39/39 | 34.36 → 89.24 | 23.74 |
| AirPassengers（千人） | 12か月 | 14/39 → 31/39 | 38.81 → 97.07 | 18.04 |
| キオクシア（円） | 1取引日 | 39/48 → 38/48 | 17,829 → 16,959 | 6,137 |
| キオクシア（円） | 3取引日 | 39/48 → 44/48 | 28,658 → 38,330 | 9,203 |
| キオクシア（円） | 5取引日 | 34/48 → 39/48 | 34,943 → 39,425 | 12,775 |
| 安定系列 | 1・3・5ステップ | 各36/36 → 各36/36 | 各0 → 各0 | 各0 |
| 水準変化 | 1ステップ | 32/36 → 32/36 | 5.88 → 8.61 | 4.56 |
| 水準変化 | 3ステップ | 34/36 → 34/36 | 5.88 → 19.17 | 4.17 |
| 水準変化 | 5ステップ | 32/36 → 32/36 | 6.67 → 8.61 | 4.56 |

AirPassengersの3か月先では、幅を約2倍にすると追加で20件を覆えた。水準変化系列の3ステップ先では、幅が約3.26倍になっても、第2期間で区間の上側を外れた2件はそのままだった。キオクシアの翌取引日では、幅が約5%縮み、被覆も1件減った。今回の比較では、予測先ごとに区間幅の費用と被覆を照らし合わせて適用を判断する。

## 選定許容差の結果

2%の許容差では、4ケース・39件の期間別／予測先別の採用結果は既定設定と一致した。キオクシアでは、参照候補と比べて9件の候補が `within_tolerance` だった。AirPassengersでは、108件の候補判定のうち77件が `undecided` で、19件が `outside_tolerance`。採用モデルを切り替える効果は、この比較で使ったデータと許容差では観測されなかった。 [候補の判定と区間更新の算出方法](../../docs/SERIES_FORECAST.md#実測に応じて区間を更新し同程度の候補を残す)

## 再実行する

保存済み帳票の場所は `run.py` の `ARCHIVES` にある。各帳票の `manifest.json` が指す入力CSVも用意する。隔離したPython環境に比較する2つのwheelを導入し、リポジトリ直下で実行する。作業時のwheel、導入ログ、20帳票は `runs/horizon-wheel-regression-20261130/` にある。

```powershell
$root = 'runs/horizon-wheel-regression-20261130'
python experiments/horizon_wheel_regression/run.py `
    --previous-python "$root/previous-env/Scripts/python.exe" `
    --current-python "$root/current-env/Scripts/python.exe" `
    --previous-wheel 'runs/series-horizons-backtest/wheel/uc_automail-0.4.1a1-py3-none-any.whl' `
    --current-wheel "$root/dist/uc_automail-0.4.1a1+adaptive.20261130-py3-none-any.whl" `
    --output "$root/replay"
```

## 記事用の比較

検証版の同じwheelに、UCIの家電消費電力量とNABの機械温度を追加した。家電は10分間隔の全19,735行の `Appliances` 列、機械温度は元の22,695行から5分間隔が途切れない最長区間12,546行を使用した。機械温度の元データには時刻が55分戻る箇所が1つあり、その前後を別の連続区間として扱った。既定、区間更新、選定許容差2%、両方で、最後の3週間を1週間ずつ保留にして1・6・24ステップ先を評価した。候補は直近値、周期1日の季節ナイーブ、自己回帰、カルマン。入力のハッシュ、対象期間と期間別の候補スコアは集計JSONに収録した。 [UCIの出典と説明](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction) · [NABのデータ説明](https://github.com/numenta/NAB/blob/master/data/README.md) · [全条件の集計](article-results.json)

既定と区間更新のみについて、幅と区間外への距離で計算した95%区間スコアを全保留点で平均した。大小は各ケース内の相対変化率で比べる。NYC Taxiは30分先および3・12・24時間先の評価点を合わせ、M4は系列ごとに標準化したスコアを使用した。どのケースでも、両条件の採用モデルと点予測は一致した。 [区間スコアの定義](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

| ケース | 区間スコアの変化率（小さいほど良い） | 被覆（既定 → 区間更新） |
| --- | ---: | ---: |
| AirPassengers | **−74.5%** | 28.21% → 79.49% |
| キオクシア | −33.8% | 77.78% → 84.03% |
| M4 Hourly | −0.6% | 91.28% → 79.47% |
| 機械温度 | +4.2% | 95.64% → 96.55% |
| 合成の水準変化 | +10.7% | 90.74% → 90.74% |
| NYC Taxi | +25.5% | 94.71% → 91.53% |
| 家電消費電力量 | **+30.9%** | 95.74% → 95.52% |
| 合成の安定系列 | 0から0のため変化率なし | 100% → 100% |

過去の帳票とNYC Taxi・M4の結果を再利用して集計する。`--previous-runs` の下に前回の `comparison` と追加検証の `additional/current-replay` を用意する。今回の家電・機械温度の入力はデータ取得先から入手し、集計JSONのSHA-256を照合する。 [家電の公式ZIP](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip) · [機械温度の公式CSV](https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv)

```powershell
$root = 'runs/horizon-wheel-regression-20261130'
$data = "$root/article-benchmark/data"
& "$root/current-env/Scripts/python.exe" -E -s -X utf8 experiments/horizon_wheel_regression/article_benchmark.py `
    --energy "$data/appliances-energy.zip" --temperature "$data/machine-temperature.csv" `
    --wheel "$root/dist/uc_automail-0.4.1a1+adaptive.20261130-py3-none-any.whl" `
    --previous-runs $root --output "$root/article-benchmark/replay"
```
