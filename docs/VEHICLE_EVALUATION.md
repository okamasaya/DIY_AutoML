# 自動運転の検証まとめ

DIY_AutoMLの自動運転検証では、位置と方位を推定する段階から、その推定で減速・停止を決める段階までを扱った。結果の適用範囲は、KITTIの短い公開走行と、条件を固定した一次元の合成走行である。

## 車両の位置・方位を推定する

| 確かめたこと | 結果 |
| --- | --- |
| 短い区間の誤差は長い区間でも同じか | KITTI 05・07では、約0.1秒ごとの水平RMSEは1.36・1.52 cmだった。約3.7秒後の水平誤差は10.77・48.22 cmになった。[誤差の積み上がり](../experiments/planar_vehicle/ACCUMULATION.md) |
| 車体上の基準点と区間長の影響 | 合成の旋回で0.15 m/sの横移動を加えると、基準点補正後の検出率は0.5秒で34.0%、1秒で75.7%、2秒で90.9%だった。横移動を入れない条件の誤検知率は補正後0.8〜1.2%だった。基準点の補正なしでは0.5秒でも85.4%が警報になった。 |
| 校正範囲内で補正を使えるか | 追加のKITTI 02では、速度とヨーレートを別々に見ると24/24増分が範囲内だった。同じ速度と旋回の組み合わせの近傍を調べると、補正を適用できたのは3/24だった。 |

KITTI 02の約2秒窓では、方位と前後変位を補正した水平RMSEが、個別の範囲だけで判定した場合の80.7 cmから、組み合わせの近傍を要求すると24.7 cmになった。補正なしは21.5 cmだった。方位だけを補正した場合も、保留条件を加えるとヨー角RMSEは0.956°から0.096°に下がったが、補正なしでは0.020°だった。この区間では、校正範囲を厳しく見ると誤差の悪化を抑えられ、補正を採用するには位置と方位の両方の評価が必要だった。

02は参照軌跡から速度と旋回の組み合わせを基準にフレーム300–324を選び、補正モデルは従来の04–07から学習した。09・10は以前と同じ区間で再比較した。近傍は速度差2 m/s以内かつヨーレート差10°/秒以内にある校正用増分5件以上とした。5件は連続した観測を含むので、件数は条件の近さを示すものである。横移動の合成試験では、センサーの取り付け位置と区間両端の方位を既知とし、基準点だけを変えた。 [個別の数値と入力のハッシュ](../experiments/planar_vehicle/motion-support-results.json) · [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

## 推定を使って減速・停止を判断する

前走車への追従、早めの減速、緊急制動を1本の合成走行で比較できるようにした。通常の減速と緊急制動の差は[初回の比較](../experiments/emergency_braking/FEEDBACK.md)に収録した。ここでは前走車の減速、測距の偏り、制動力低下を追加した。定速で追従できる場面も含め、接触件数と緊急制動の件数を同時に数えた。

| 合成条件 | 観測した指標 | 通常＋段階的減速 | 前走車の強い減速を常に想定 | 減速の兆候がある場合に想定 |
| --- | --- | ---: | ---: | ---: |
| 前走車が等速 | 緊急制動 | 0/64 | 59/64 | 55/64 |
| 前走車が減速 | 接触 | 64/64 | 0/64 | 1/64 |
| 前走車が減速、測距の正の偏りと制動力低下あり | 接触 | 64/64 | 0/64 | 53/64 |
| さらに観測開始が遅い | 接触 | 64/64 | 64/64 | 64/64 |

後ろの2方式では、測距に2 mの正の偏りを見込み、予測に使う自車の制動上限を基準の65%にした。「減速の兆候」は、EKFで推定した前走車速度の直近0.4秒の低下から判定した。強い減速を常に想定した方式は、この合成試験の一部で接触を防げたが、等速でも緊急制動を増やした。兆候を使う方式では等速での作動が高いまま、制動力低下・測距偏り下で接触も残った。両方の指標を満たす方式はこの比較では得られなかった。

測距偏りと制動力低下がある場面で、停止判断に使う距離の下限が真の距離を覆った割合は、段階的減速の2.6%から、常に強い減速を想定する方式で79.5%に変わった。集計対象は各走行の観測時刻で、時刻同士は相関し、接触時に計測は終了する。処理時間はこのWindows環境で1更新ずつ測定し、条件別の99パーセンタイルは約0.25〜0.56 msだった。公開データの走行と実行時間は別々の実験で、処理時間は測定環境に条件付く。 [合成試験の全結果](../experiments/emergency_braking/feedback-stress-results.json) · [処理時間の記録](../experiments/emergency_braking/feedback-stress-timing.json)

![4条件それぞれの接触件数と緊急制動件数。強い減速を常に想定すると一部の接触が減るが、等速でも緊急制動が増える。](../experiments/emergency_braking/feedback-stress.png)

## DS向けの実行入口

開発版の `uc_automail` から、一次元の閉ループシミュレーションを呼べる。入力には仮想車両の状態と誤差条件を指定し、制御側に渡す仮定を別に指定する。戻り値の `trace` に判定時刻、速度、車間距離の下限、加速度、制御の状態が入り、`profile=True` で各更新の計算時間を保存できる。

```python
import uc_automail as uc_al

scene = uc_al.LongitudinalScenario(
    ego_speed_mps=11.1,
    lead_gap_m=16.0,
    lead_speed_mps=8.3,
    lead_brake_at_s=1.1,
    lead_deceleration_mps2=4.5,
    brake_scale=0.65,
    range_bias_m=2.0,
)
run = uc_al.simulate_longitudinal_feedback(
    scene,
    seed=20261130,
    assumed_brake_scale=0.65,
    range_bias_allowance_m=2.0,
    assumed_lead_deceleration_mps2=4.5,
)
print(run["outcome"], run["emergency_time_s"])
```

モデルは0.1秒ごとに更新し、センサー観測の遅れは0.3秒、指令の実行開始の遅れは0.2秒に固定した。車間距離と前走車速度の下限は周辺分布の正規近似で求めた。接触は各ステップの終点で車間距離を確認して判定し、接触時刻と相対速度をステップ内で補間した。速度の単位はm/s、距離はm、時刻は秒。入力の速度は0〜70 m/s、仮想制動力の倍率は0.1〜1、再生時間は0.1〜120秒を扱う。

BPの標準は、1系列に対する単純・季節基準と1次元カルマン、保留誤差の表示とする。日付順の振り返りと帳票の出力を必要に応じて使える構成とし、車両シミュレーションはDSがPythonで呼ぶ詳細検証用とした。 [DS・BPの構成](AUDIENCE_PLAN.md#時系列とグラフで標準にする範囲)

## 再実行

リポジトリ直下で、前の[データ取得手順](../experiments/planar_vehicle/HELD_OUT_CORRECTION.md#再実行)で04–07・09・10の生点群と軌跡・校正ZIPをそろえてから、追加の02を取得する。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$data = 'runs/planar-vehicle'
python experiments/planar_vehicle/kitti_lidar_data.py --sequence 02 --window 300 324 --output "$data/kitti-chain-02"
python experiments/planar_vehicle/validate_motion_support.py --data-dir $data --output "$data/motion-support-results.json"
python experiments/emergency_braking/validate_feedback.py `
    --output runs/emergency-braking/feedback-stress-results.json --figure runs/emergency-braking/feedback-stress.png `
    --timing-output runs/emergency-braking/feedback-stress-timing.json
```
