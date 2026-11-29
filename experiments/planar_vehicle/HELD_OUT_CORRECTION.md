# 校正範囲を外れたときのLiDAR補正

[4走行の比較](YAW_BIAS.md)では、速度と旋回でヨー角を補正すると効果が走行ごとに変わり、前後変位のずれが残る条件もあった。今回は04・05・06・07を校正に固定し、それまで使っていない09・10で方位補正を保留する条件と、前後変位にも補正を入れる効果を評価した。

## 条件

| 保留走行 | フレーム | 参照軌跡を使った選定条件 |
| --- | --- | --- |
| 09 | 600–624 | 秒速約10 mでほぼ直進する区間 |
| 10 | 760–784 | 秒速約14 mの区間 |

切り出し範囲はLiDAR推定の誤差を計算する前に決めた。各区間で25スキャンから24増分を推定した。校正・評価とも同じ生LiDARのICP設定を使い、公開軌跡はLiDAR原点と計測時刻へ換算して評価に用いた。 [KITTI Raw Data](https://www.cvlibs.net/datasets/kitti/raw_data.php) · [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

LiDARで推定した速度と符号付きヨーレートを入力として、ヨーレートの誤差と前後方向の速度誤差を別々に回帰した。前後変位とヨー角の増分だけを補正し、横変位はそのまま用いた。校正範囲は入力ごとの最小値・最大値で定めた。片方でも範囲外の場合に **境界値で補正する方式** と **その増分の補正を保留する方式** を比較した。この条件で把握できるのは入力ごとの範囲で、速度と旋回の組み合わせが十分に観測されていたかは別途評価が要る。

10・20増分の窓を取り、窓の先頭の位置・方位を揃えて末尾の誤差を求めた。区間の不確かさは、校正4走行内で1走行ずつ外して得た増分残差を使い、走行内のAR(1)と、走行間で持続する前後変位・ヨー角の誤差の共分散を比較した。`uc_al.propagate_covariance` で末尾の位置・方位へ伝播した。20増分窓は各走行5件で、窓同士は増分を共有する。

## 保留走行での結果

| 補正方法 | 09の水平RMSE | 09のヨー角RMSE | 10の水平RMSE | 10のヨー角RMSE |
| --- | ---: | ---: | ---: | ---: |
| 補正なし | 31.41 cm | 0.216° | 12.03 cm | 0.649° |
| 方位のみ・範囲外は境界値で補正 | 21.85 cm | 0.671° | 24.77 cm | 0.624° |
| 方位のみ・範囲外で保留 | 21.85 cm | 0.671° | 9.49 cm | 0.462° |
| 方位と前後変位・範囲外は境界値で補正 | 37.84 cm | 0.671° | 91.33 cm | 0.624° |
| 方位と前後変位・範囲外で保留 | 37.84 cm | 0.671° | 9.62 cm | 0.462° |

数値は約2秒に相当する20増分窓のRMSE。10は24増分中19増分が範囲外だった。保留した結果、方位のみの補正では水平・方位の両方のRMSEが補正なしより下がった。前後変位も補正した場合、1増分の前後変位RMSEは補正なしの3.38 cmから2.34 cmに下がった。約2秒後の水平RMSEは方位のみの9.49 cmに対して9.62 cmだった。

09は24増分すべてが校正範囲内だった。方位補正後は水平誤差が減る一方、方位誤差が増えた。前後変位まで補正すると、1増分の平均前後誤差が−0.95 cmから+1.80 cmになり、水平RMSEも増えた。補正を判断するには、校正範囲とあわせて、利用目的に必要な位置・方位の指標を個別に確認する必要がある。

![保留走行09・10での約2秒後の水平RMSEとヨー角RMSE。10では校正範囲外で補正を保留した方式が有利だった。](held-out-correction.png)

09で方位と前後変位の補正を範囲内に限った方式は、公称95%の位置楕円の被覆がAR(1)だけでは0/5だった。走行間の偏りの共分散を加えると5/5になり、楕円の平均長半径は57.46 cmから164.20 cmへ広がった。この5件は重なりのある窓なので、測定範囲の広がりと併せて解釈する。 [全条件の誤差・被覆・入力ハッシュ](held-out-correction-results.json)

速度とヨーレートの組み合わせを条件とする続きの評価は、[自動運転の検証まとめ](../../docs/VEHICLE_EVALUATION.md)に記録した。

## 再実行

[4走行の再実行手順](YAW_BIAS.md#再実行)にある04–07の生点群と、同じ軌跡・校正ZIPを使う。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$data = 'runs/planar-vehicle'
python experiments/planar_vehicle/kitti_lidar_data.py --sequence 09 --window 600 624 --output "$data/kitti-chain-09"
python experiments/planar_vehicle/kitti_lidar_data.py --sequence 10 --window 760 784 --output "$data/kitti-chain-10"
python experiments/planar_vehicle/compare_held_out_corrections.py `
    --calibration-raw "$data/kitti-chain-04" "$data/kitti-chain-05" "$data/kitti-chain-06" "$data/kitti-chain-07" `
    --held-out-raw "$data/kitti-chain-09" "$data/kitti-chain-10" `
    --kitti-poses "$data/data_odometry_poses.zip" --kitti-calibration "$data/data_odometry_calib.zip" `
    --output "$data/held-out-correction-results.json" --figure "$data/held-out-correction.png"
```
