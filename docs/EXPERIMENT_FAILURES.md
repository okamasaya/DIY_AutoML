# 実験の失敗集

更新日 2026年11月30日

DIY_AutoMLで試した方法のうち、基準を上回らなかった例、予測区間が実測を外した例、参照データを照合できず結論を保留した例を記録する。初版では、比較条件と根拠を追える9件を載せた。集計と個々の評価行を残し、次に同じ方法を試すときに使う。

## 予測・推定の行を保存した事例

### AirPassengersの予測区間が期間によって片側へ外れた

3か月先の3保留期間で、成長補正付き季節ナイーブを選んだ。RMSEは直近値の80.17千人から16.88千人に下がった。公称95%の区間に入った実測値は9/39件だった。

| 期間 | 区間の下側 | 区間内 | 区間の上側 | 校正に使った起点 |
| --- | ---: | ---: | ---: | ---: |
| 1955〜1956年 | 0 | 0 | 13 | 7 |
| 1957〜1958年 | 12 | 1 | 0 | 13 |
| 1959〜1960年 | 1 | 8 | 4 | 19 |

校正に使った絶対対数残差で区間を作る試算では、被覆が34/39件になり、平均幅も36.12千人から72.62千人になった。別期間で校正方式を比較する際は、被覆と幅、上下どちらに外れたかを併記する。同じ保留期間内の予測は一部の観測を共有する。CSVは1・3・6・12か月先を含む156評価行を保存した。 [評価行のCSV](../experiments/failure_cases/evidence/air-passengers.csv) · [評価条件と感度試算](SERIES_FORECAST.md#複数ステップ先を複数期間で検証する)

### 水準を変えると季節モデルが一時的に追いつかなかった

周期4の合成系列と、81行目から値が1.5倍になる系列を同じ条件で比較した。両方で季節ナイーブが選ばれた。5ステップ先の区間外は、変化を含む第2期間で水準変化ありの12件中4件が上側、対照は0件だった。第3期間は両方とも0件だった。安定時の同じ系列を対照として残すと、どの変化を入れたときに外れたかを追える。CSVは各108評価行。 [水準変化あり](../experiments/failure_cases/evidence/level-shift.csv) · [変化なしの対照](../experiments/failure_cases/evidence/stable.csv) · [合成系列の設定](SERIES_FORECAST.md#点予測と予測区間の判断を検証する)

### Deep Discovererで遅着を現在値として使うと深度と被覆が悪化した

公開航跡の上昇区間で5秒の遅延を加えた。遅れて届く観測を欠測扱いにする条件と、その観測を到着時の値として更新する条件を、遅延を加えた同じ100時点で比べた。後者では3次元位置RMSEが8.41 mから4.10 mに下がり、深度RMSEは0.78 mから2.17 mに上がった。公称95%位置楕円体の被覆は73/100から10/100に下がった。CSVは深度維持と上昇の遅延区間を各100時点収録し、各軸の参照、推定値、標準偏差、観測の経過秒数を両条件で残した。 [遅延区間のCSV](../experiments/failure_cases/evidence/deep-discoverer-delay.csv) · [集計と再生手順](../experiments/deep_discoverer/README.md#遅延区間の結果) · [保存済みの全条件集計](../experiments/deep_discoverer/results.json)

### つくば3の測距EKFで累積平均を上回れず、95%区間も片側へ外れた

深夜1時間のGPS実測で、先行区間から選んだEKFの保留区間のUp RMSEは0.860 m、単独測位解の累積平均は0.539 mだった。EKFの公称95%区間は428/2,880時点で参照値を含み、区間外の2,452時点では参照値がすべて区間の下側にあった。途中で加わるG16を除外した事後診断では符号が逆転し、Up RMSEは0.917 m、被覆は6.6%だった。先頭60秒を含む3,580時点について各推定の誤差、EKFの標準偏差と自由度で割ったNISを保存した。CSVのSHA-256は `f320c730de13dfe79fcaadb122bfd579d839064963b2914e5a8eb3edff578918`。 [時点別の評価CSV](../experiments/failure_cases/evidence/gps-kalman-epochs.csv) · [条件・再生手順・図](../experiments/gnss_height/GPS_KALMAN_TUNING.md)

## 既存のデータや再実行手順から追える事例

| 試したこと | うまくいかなかった条件と結果 | 次に確かめる点・資料 |
| --- | --- | --- |
| M4 Hourlyで実測の少なさに応じて初期区間を広げる | 1校正ブロック／系列の保留で被覆は97.86%から99.68%になったが、平均幅は2.28倍になった。固定方式は全条件で95%区間スコアが最良だった。保留に入って初めて残差を2倍にする感度試算では、直近誤差を反映する方式も被覆88.00%にとどまった | 目標被覆と幅の両方を確認し、変化を検出できる場合の幅の調整と、検出前の判断保留を検証する。 [公式保留と感度試算](../experiments/m4_hourly_intervals/README.md) |
| 水準変化のある合成系列で配布wheelの区間を更新する | 3ステップ先の平均幅は5.88から19.17に増え、被覆は34/36。第2期間の2件がいずれの方式でも上側へ外れた | 平均幅に加え、水準が変わった時点と、区間判断に使える実測が確定する時点を追う。 [既定・区間更新・選定許容差の比較](../experiments/horizon_wheel_regression/README.md) |
| M4 Hourlyで各系列の48時間経路を使って区間を更新する | 確定経路は各系列で3本または5本。被覆は8,763/9,600から7,629/9,600に下がり、平均の標準化区間幅は6.91から4.40に縮んだ | 区間を予測先別に校正し、使える経路の少なさを表示する。系列をまたいで校正する場合は、系列の尺度と区間被覆も点検する。 [実測の被覆と経路数](../experiments/horizon_wheel_regression/ADDITIONAL.md) |
| 家電消費電力量の予測区間を更新する | 平均幅が309.51 Whから373.84 Whに広がり、被覆は95.74%から95.52%になった。上限超過は230件から362件に増え、95%区間スコアは477.51 Whから625.08 Whになった | 被覆・平均幅と、上限・下限を外れた件数と距離を点検する。 [AirPassengersと家電消費電力量の対比](../experiments/horizon_wheel_regression/ARTICLE_DRAFT.md) |
| はやぶさの公開軌道と論文の降下記録を照合 | 論文記載の終了時刻 `2005-11-11 19:35:49 UTC` では、中心距離が論文825 m、公開SPK約1,130 m、LIDAR CDR約1,101 m。対応関係が未解決で、分析を前半36分に限定した | 時刻・座標・製品の対応を確認してから噴射記録と照合する。 [入力製品と再計算手順](../experiments/hayabusa_itokawa/README.md) |
| 厳密な等速拘束で変位を推定 | 等速からのずれを設定した合成4,000例で、公称95%区間の被覆は厳密拘束89.9%、拘束なし95.4%、ずれを許容した拘束95.3% | 適用前に拘束が成り立つ範囲を確かめ、被覆と幅を併記する。 [合成実験の再現コード](papers/DIY_AutoML_Physical_AI_20261129/reproduce_fit.py) · [元論文と結果](papers/DIY_AutoML_Physical_AI_20261129/README.md) |
| KITTI 02に既存のLiDAR補正を適用 | 速度・ヨーレートの各範囲で判定すると24/24増分に補正を適用し、約2秒窓の水平RMSEは80.7 cm。組み合わせで判定すると3/24増分、24.7 cm。補正なしの21.5 cmには届かなかった | 個別の範囲と組み合わせの近さを確認し、位置・方位とも補正なしと比べる。 [手順と評価区間](VEHICLE_EVALUATION.md#車両の位置方位を推定する) · [集計JSON](../experiments/planar_vehicle/motion-support-results.json) |
| 合成の追従で前走車の強い減速を見込む | 測距の偏りと制動力低下がある場面では、強い減速を常に想定すると接触64/64件が0/64件になった。等速時の緊急制動は0/64件から59/64件に増えた。観測開始が遅い条件では、比較した3方式すべてで接触64/64件 | 観測開始時点と制動余裕を記録し、接触と不要な作動の両方を数える。 [試験条件](VEHICLE_EVALUATION.md#推定を使って減速停止を判断する) · [合成走行の集計](../experiments/emergency_braking/feedback-stress-results.json) |
| キオクシアの日足をEMA＋カルマンの傾きで一括予測 | 設定表示は60日だったが、元コードで実際に学習に入ったのは12取引日。8月の20取引日の予測で6日が負値、RMSEは43,268円。7月末の終値を固定する基準は6,196円 | 実際に使われた学習行数と出力の値域を点検する。事例の再開には複数銘柄と未使用期間が必要。 [元の評価と再計算手順](../experiments/stock_forecast/README.md) · [保留ToDo](ROADMAP.md#保留中の株価検証) |
| 焼きなまし法で自己回帰のラグを選ぶ | 同じ16候補の予算・同じ保留区間・10 seedで比べ、AirPassengersのRMSE中央値は焼きなまし34.06千人、ランダム探索30.83千人。焼きなましが小さかったのは3/10 seed | 同じ保留行を繰り返し使った探索感度の結果。予算や系列を替えるときも同じ条件の基準を置く。 [探索条件と結果](SERIES_FORECAST.md#基準モデルと同一予算でのラグ探索) |

## 地球周回軌道を照合したときの保留事項

- **ISSのリブースト前後の高度**。公開報告の1.93 kmは計画値で、加速度計7台から再計算できるのは速度変化。対象日の加速度計の生データを案内先から取得できず、同じ区間の飛行後再構成軌道も確保できていない。高度の観測差、実使用推進剤、EKFの精度評価を保留した。 [ISSの再計算と出典](../experiments/orbital_mission_review/README.md#issの低軌道リブースト)
- **Sentinel-1Aの初期追跡解**。ESAの初期追跡では長半径が計画より4〜8 km短い複数解で当てはまりが近く、地上局間の通過時刻の報告も食い違った。Troll局の距離・角度計測を加えた解を後続の追跡で確認した。残差が近い複数解が残る場合は、追加観測で判定できた時点も記録する。 [投入追跡の記録](../experiments/orbital_mission_review/README.md#sentinel-1aの太陽同期軌道投入)
- **ARTEMISの投入値の資料差**。ESAとAleniaの報告ではGTO遠地点の計画差が −18,366 kmと −18,319 kmで、47 km異なった。出典内で計画値と投入値を対応させ、どちらかの軌道要素を単独の参照値にする判断は保留した。 [両資料の数値と比較手順](../experiments/orbital_mission_review/README.md#artemisの静止軌道復旧)
- **みちびき2号機を傾斜した円軌道で近似**。地上軌跡は8の字になったが、南北の滞在時間が約12時間ずつになり、確定軌道の北13時間07分、南10時間49分を再現できなかった。二体楕円では滞在時間と地上軌跡が近づいたものの、24時間先の3次元位置差は11.66 km残った。図と保留時刻の座標誤差の両方を記録する。 [比較図と評価条件](../experiments/qzss_ground_track/README.md)
- **つばめのTLEから降交点経度を照合**。2019年8月26日の同じ通過を直前・直後のTLEから復元すると経度が0.00368°異なった。JAXAの公表値±0.0025°は目標経度に対する運用結果。今回の比較で使った入力の感度と目標経度の違いがあるため、同じ精度を再現できたかの判断を保留した。 [TLEの入力感度と文献](../experiments/vleo_data_check/LITERATURE_COMPARISON.md#5日回帰の経度をどこまで確かめられるか)

## GPS測位で条件を変えても差が出なかった事例

- **深夜帯でGPSの電離圏係数を置き換えた**。つくば3の公開サンプルは航法暦に電離圏係数がなく、まずRTKLIBの既定値で照合した。同日に記録された別の係数に置き換えた試算でも、全24,217組がKlobucharモデルの鉛直遅延5 nsの夜間分岐に入り、測距補正と位置解が一致した。係数による精度差を評価するデータには、モデルの昼間分岐が含まれる時間帯を使う。 [係数の出典と照合結果](../experiments/gnss_height/GPS_BROADCAST_CROSSCHECK.md#同日の電離圏係数を入れた比較)

## 保存したデータの読み方

- 予測のCSVは、評価した起点と対象、採用モデル、区間校正の起点数、実測、点予測、直近値基準、上下限を記録する。`interval_status` は実測値の位置で `below`、`within`、`above` のいずれか。上下限と等しい値は `within` に含める。AirPassengersの単位は千人。合成系列は設定上の数値で、`origin` と `target` は0始まりの行番号。
- Deep DiscovererのCSVでは、`keep_timestamps` が遅着を欠測として扱う条件、`use_stale` が遅着を現在値として使う条件。東・北・深度と標準偏差はm、`packet_age_s` は秒。参照は同じ時刻の公開航跡から取った。遅延を設定した全200時点を残した。
- 各CSVの行数とSHA-256、元の帳票や航跡の入力ハッシュ、実行設定を記録した。 [出典・ハッシュ](../experiments/failure_cases/evidence/provenance.json) · [CSVの抽出コード](../experiments/failure_cases/export_evidence.py)

## 再生成する

リポジトリの依存を導入した環境で、AirPassengersのコマンドの出力先を `runs/failure-cases-inputs/series/air-passengers` にする。Deep Discovererの航跡の出力先は `runs/failure-cases-inputs/deep-discoverer` にする。合成系列は次のコードで再生成できる。 [AirPassengersの実行条件](SERIES_FORECAST.md#複数ステップ先を複数期間で検証する) · [Deep Discovererの航跡を再実行する](../experiments/deep_discoverer/README.md#再実行)

```python
from pathlib import Path

import numpy as np
import pandas as pd
import uc_automail as uc_al

root = Path("runs/failure-cases-inputs/series")
root.mkdir(parents=True, exist_ok=True)
for name, multiplier in (("stable", 1.0), ("level-shift", 1.5)):
    values = np.tile([10.0, 20.0, 30.0, 40.0], 28)
    values[80:] *= multiplier
    source = root / f"{name}.csv"
    pd.DataFrame({"Time": np.arange(len(values)), "Value": values}).to_csv(source, index=False, mode="x")
    uc_al.backtest_horizons_csv(
        source, root / name, time_column="Time", value_column="Value",
        horizons=(1, 3, 5), windows=3, window_rows=16, season_length=4,
        models=("kalman", "seasonal"),
    )
```

4つのCSVは次のコマンドで別フォルダーに作成できる。元の成果物ハッシュは実行環境や帳票の生成時刻にも依存する。再実行後は列、評価行の識別子、上下別の件数、数値の差を照合する。

```sh
python experiments/failure_cases/export_evidence.py --series-reports runs/failure-cases-inputs/series --deep-replay runs/failure-cases-inputs/deep-discoverer --output runs/failure-cases-replay
```

## 追記する項目

- 何を試し、どの条件と基準で判断したか。
- どの期間・予測先・指標で悪化し、何件を評価したか。比較に使った対照やうまくいった行も残す。
- 入力の出典、設定、結果ファイル、再実行手順。原因が未確認の場合は観測された事実と仮説を記録する。
- 採用を見送った理由、再検証する条件、次に確認したいデータ。
