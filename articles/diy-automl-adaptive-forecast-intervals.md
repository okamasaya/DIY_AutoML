---
title: "予測区間の更新が効いたデータ、悪化したデータ｜DIY_AutoML開発ログ"
emoji: "📊"
type: "tech"
topics: ["python", "timeseries", "automl", "datascience"]
published: false
---

予測区間を更新すると、国際線の旅客数では区間に入る実測が156件中44件から124件に増えました。家電消費電力量では平均区間幅が約21%広がり、入る実測は19件減りました。どちらも点予測を固定して比較した結果です。

DIY_AutoMLでは、予測を出した後に実測が確定した経路を使って区間を見直せるようにしました。8ケースのうち、区間スコアの改善が最も大きかったAirPassengersと、悪化が最も大きかった家電消費電力量を見比べます。 [8ケースの評価条件と集計](https://github.com/okamasaya/DIY_AutoML/blob/50de94873875a99408dfd6d9b7fa489e7519a339/experiments/horizon_wheel_regression/README.md#記事用の比較)

## 区間の幅と、外れた距離を一緒に見る

被覆率は、実測が予測区間に入った割合です。95%区間スコアでは、幅に加えて、実測が区間を外れたときに近い方の端までの距離を40倍して足します。小さいほど良いスコアです。ケースごとに全保留点で平均し、既定設定からの変化率で比べました。 [区間スコアの定義](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

既定設定は校正期間の符号付き誤差の分位点を予測先ごとに使います。更新方式は点予測の周りに区間を置き、予定した予測先の実測がすべて揃った経路の絶対誤差を使います。実測が少ない間は高めの分位点を使い、直近の誤差が大きければ幅を広げます。どの起点でも、その時点までに確定した実測が区間の更新に使われます。 [更新則と出力項目](https://github.com/okamasaya/DIY_AutoML/blob/50de94873875a99408dfd6d9b7fa489e7519a339/docs/SERIES_FORECAST.md#実測に応じて区間を更新し同程度の候補を残す)

![AirPassengersと家電消費電力量の区間更新。左は既定設定を100とした更新後の区間スコア。右は実測被覆で、白丸が既定、塗りつぶしが更新後。](/images/diy-automl/adaptive-interval-comparison.png)

| データ | 区間スコア（既定 → 更新） | 実測被覆 | 平均区間幅 |
| --- | ---: | ---: | ---: |
| AirPassengers（千人） | 496.72 → 126.81（**74.5%改善**） | 44/156 → 124/156（28.21% → 79.49%） | 34.92 → 74.67 |
| 家電消費電力量（Wh） | 477.51 → 625.08（**30.9%悪化**） | 8,487/8,865 → 8,468/8,865（95.74% → 95.52%） | 309.51 → 373.84 |

## AirPassengersでは、大きな外れが減った

1955〜1960年を24か月ずつ3期間に分け、同じ起点から1・3・6・12か月先を評価しました。予測区間は対数尺度で計算し、旅客数の単位に戻して評価しています。区間更新で、上限を超えた実測は60件から5件、下限を下回った実測は52件から27件に減りました。平均幅は約2.14倍になりましたが、外れ距離の平均ペナルティは461.80千人から52.14千人に下がりました。

点予測のRMSEは両方とも18.38千人です。更新後の被覆は79.49%で、実測の32件がまだ区間を外れています。 [AirPassengersのデータ](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

## 家電消費電力量では、上限を超える実測が増えた

UCIの家電消費電力量を10分間隔の1系列として使い、最後の3週間を1週間ずつ保留にしました。対象は10分、1時間、4時間先です。全3期間・全予測先で自己回帰を使い、点予測のRMSEは両方とも78.83 Whでした。入力は `Appliances` 列の履歴です。 [UCI Appliances Energy Prediction（Candanedo、2017）](https://doi.org/10.24432/C5VC8G)

下限を下回った実測は148件から35件に減りました。上限を超えた実測は230件から362件に増え、外れ距離の平均ペナルティも168.00 Whから251.24 Whに上がりました。被覆率だけを見ると差は0.22ポイントですが、上側と下側の外れ方、平均幅、外れた距離を並べると区間スコアが悪化した理由を追えます。

## 同じ条件で再実行する

配布候補のwheelを導入し、リポジトリのルートで実行します。`AirPassengers.R` と、UCIのZIPから取り出した `energydata_complete.csv` を作業フォルダーに置きます。下のコードは両データを既定・更新の2設定で実行し、区間スコアを保存済みの配列から集計します。再実行する場合は新しい出力先を指定します。 [0.4.1a2の試用手順](https://github.com/okamasaya/DIY_AutoML/blob/50de94873875a99408dfd6d9b7fa489e7519a339/PyPI/TRIAL.md) · [Rの元データ](https://svn.r-project.org/R/trunk/src/library/datasets/data/AirPassengers.R) · [UCIの公式ZIP](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip)

```python
import json
from pathlib import Path

import numpy as np
import pandas as pd
import uc_automail as uc_al

from scripts.check_kalman_selection import air_passengers


def interval_summary(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    with np.load(output / "arrays.npz", allow_pickle=False) as data:
        targets = data["test_origins"][:, None] + manifest["horizons"]
        actual = data["observation"][targets]
        lower, upper = data["auto_lower"], data["auto_upper"]
        width = upper - lower
        outside = np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0)
        return (
            float(np.mean(width + 40 * outside)),
            int(np.count_nonzero(outside == 0)),
            actual.size,
            float(width.mean()),
        )


workspace = Path("runs/adaptive-interval-article")
workspace.mkdir(parents=True)
air_csv = workspace / "air-passengers.csv"
months, passengers = air_passengers(Path("AirPassengers.R").read_bytes())
pd.DataFrame({"Month": months, "Passengers": passengers}).to_csv(air_csv, index=False)

cases = {
    "air-passengers": (
        air_csv,
        dict(time_column="Month", value_column="Passengers", horizons=(1, 3, 6, 12),
             window_rows=24, season_length=12, transform="log", lag_max=12,
             models=("ses", "seasonal", "seasonal_drift", "kalman",
                     "trend", "ar", "ar_anneal", "ar_random")),
    ),
    "appliances-energy": (
        "energydata_complete.csv",
        dict(time_column="date", value_column="Appliances", horizons=(1, 6, 24),
             window_rows=7 * 144, season_length=144, models=("seasonal", "ar", "kalman")),
    ),
}
for name, (csv, settings) in cases.items():
    for method in ("empirical", "adaptive"):
        output = uc_al.backtest_horizons_csv(
            csv, workspace / f"{name}-{method}",
            windows=3, interval_method=method, **settings,
        )
        score, covered, total, width = interval_summary(output)
        print(f"{name} {method}: score={score:.2f}, covered={covered}/{total}, width={width:.2f}")
```

出力の `Aggregate` で予測先別のRMSE、被覆、平均幅を確認できます。`Window_Diagnostics` は各期間の上下別の外れ件数、更新時の `Interval_Evidence` は各起点で校正に使えた経路数を示します。

次の検証では予測先ごとに直近値と季節ナイーブを基準にし、自己回帰やカルマンを加えた場合の保留RMSEと計算時間を比べます。区間更新の効果は点予測を固定した比較で追います。 [探索空間を絞る次の実験](https://github.com/okamasaya/DIY_AutoML/blob/50de94873875a99408dfd6d9b7fa489e7519a339/experiments/horizon_wheel_regression/ARTICLE_DRAFT.md#次に検証すること)

## まとめ

同じ区間更新でも、AirPassengersでは大きな外れが減り、家電消費電力量では上側の外れが増えました。更新の効果を見るときは点予測を固定して、被覆率・区間幅・上下別の外れ件数を保留期間で比べます。区間を採用した理由まで残すには、起点ごとに何件の過去予測を使えたかも記録します。

執筆補助に生成AIを使用し、掲載値は実験の集計と照合しました。
