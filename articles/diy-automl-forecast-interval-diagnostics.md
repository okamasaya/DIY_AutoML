---
title: "予測誤差が小さくても、予測区間は外れる｜DIY_AutoML開発ログ"
emoji: "📊"
type: "tech"
topics: ["python", "timeseries", "automl", "kalmanfilter", "datascience"]
published: false
---

AirPassengersの3か月先を予測すると、直近値を使う基準のRMSEは80.17千人、DIY_AutoMLが各期間で選んだモデルは16.88千人でした。ところが、公称95%の予測区間に入った実測値は、39件中9件。点予測は改善していても、「この範囲に収まりそうだ」という判断には別の検証が必要でした。

深海探査機、はやぶさ、車両の位置推定でも、誤差を一つの数字にまとめると判断に関わる差が見えにくくなりました。今回は、これらの検証から何を記録すればよいかを整理し、開発版の `UC_AutoMaiL` で複数期間を点検できるようにした経緯をまとめます。

## どちら側に外れたかを見る

AirPassengersの1955〜1960年を24か月ずつ3期間に分けました。各期間に入る前の履歴でモデルと予測区間を決め、1・3・6・12か月先を評価します。すべての予測先で使える起点にそろえると、1期間あたり13起点です。3か月先では、3期間とも成長補正付き季節ナイーブが選ばれました。前年同月の値に、学習区間で見積もった成長率を加味する方法です。 [AirPassengersの出典](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html) · [時系列のローリング評価](https://otexts.com/fpp3/toolbox.html#sec-tscv)

![AirPassengersの3か月先予測。上では3期間とも選定モデルのRMSEが直近値より小さい。下では1955〜1956年の13件がすべて区間の上側、1957〜1958年の12件が下側に外れた。](/images/diy-automl/airpassengers-interval-diagnostics.png)

1955〜1956年は実測13件すべてが区間の上側へ、1957〜1958年は13件中12件が下側へ外れました。最初の期間で校正に使えたのは7起点です。予測区間を作ったときの残差と、保留で出た残差にどのような違いがあったかを調べる手掛かりになります。

点予測を中心にし、校正期間の絶対対数残差で区間の上下を広げる試算もしました。3か月先の被覆は9/39件から34/39件に増え、元の単位で測った平均幅は36.12千人から72.62千人になりました。同じ保留期間での感度確認なので、校正方式を決めた後は別の期間で確かめる必要があります。

## 軌跡推定でも、観測時刻と参照が判断を変えた

- **Deep Discoverer。** 上昇中の100時点で5秒遅れた観測を到着時の値として使うと、3次元位置RMSEは8.41 mから4.10 mになりました。深度RMSEは0.78 mから2.17 m、公称95%位置楕円体の被覆は73%から10%に変わりました。参照には位置・深度などを補間した公開航跡を使っています。 [NOAAの公開データ](https://www.ncei.noaa.gov/waf/okeanos-rov-cruises/ex2502/)
- **はやぶさ。** 降下36分のSPK由来の推定と弾道基準の最大差は約0.10 m。SPKとLIDAR CDRを照合した位置差は中央値5.14 mでした。推進剤相当量の試算も0.060 gと0.137 gに分かれました。2製品は観測の一部を共有しており、ここで見ているのは再構成の選び方に対する感度です。 [はやぶさの再現手順](https://github.com/okamasaya/DIY_AutoML/blob/42cbc09b8dc81e0daf2c63c5c949eb2c1a97f648/experiments/hayabusa_itokawa/README.md)
- **KITTI 02。** 速度とヨーレートが個別に校正範囲に入るかを調べると24/24増分に補正を適用できました。両方の組み合わせが校正データに近いことを求めると3/24増分でした。約2秒窓の水平RMSEは順に80.7 cmと24.7 cmで、補正なしは21.5 cmでした。今回の区間では、補正を適用する条件と、補正自体の効果の両方を確認する必要がありました。 [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

![はやぶさの36分間の降下。右図は同じ弾道基準からの3次元距離で、公開軌道製品を替えたときの差が見える。](/images/diy-automl/hayabusa-reconstruction-comparison.png)

*右図の弾道基準は、NASA SPKを使って計算したものです。*

## 開発版で同じ点検をする

DIY_AutoMLの開発ソースを導入した環境で実行します。AirPassengersの144か月分を `Month` と `Passengers` の2列のCSVにし、月は `1949-01` から昇順に並べます。下の例は論文の候補と同じ設定です。 [Rの元データ](https://svn.r-project.org/R/trunk/src/library/datasets/data/AirPassengers.R) · [開発リポジトリ](https://github.com/okamasaya/DIY_AutoML)

```python
import uc_automail as uc_al

output = uc_al.backtest_horizons_csv(
    "air-passengers.csv", "runs/air-passengers",
    time_column="Month", value_column="Passengers",
    horizons=(1, 3, 6, 12), window_rows=24, windows=3,
    season_length=12, transform="log", lag_max=12,
    models=("ses", "seasonal", "seasonal_drift", "kalman",
            "trend", "ar", "ar_anneal", "ar_random"),
)
print(output / "report.xlsx")
```

Excelでは `Selection` に採用モデル、`Aggregate` に予測先別の誤差・被覆・幅が出ます。`Window_Diagnostics` では、保留のRMSEが直近値よりどれだけ変わったか、実測値が区間のどちら側に何件外れたかを同じ行で確認できます。人の施策や判断が入るデータを扱うときは、観測時刻と、その情報を予測に使えるようになった時刻を記録したいです。

## 次はISSのリブーストを1件

過去のISSの軌道維持イベントを1件選び、計画と観測由来の再構成を同じ時刻・座標で照合できるかを調べます。補正に相当する速度変化が評価できて、機体質量と比推力も確認できる場合は、推進剤相当量を試算します。 [NASAのISS公開軌道データの説明](https://www.nasa.gov/general/spaceflight-nasa-gov-has-been-retired/) · [Full Paperと再現資料](https://github.com/okamasaya/DIY_AutoML/tree/main/docs/papers/DIY_AutoML_Evaluation_Synthesis_20261129)

## まとめ

予測の方式を選ぶときは、点予測の誤差に加え、予測先ごとの被覆、区間幅と外れた方向を見ます。軌跡の比較では、観測が届いた時刻と、参照軌跡がどのように作られたかもそろえて読みます。これらを結果に残すと、方式の変更で改善した箇所と、観測や参照を見直す箇所をたどれます。

執筆補助に生成AIを使用し、記事の数値は実験記録と照合しました。
