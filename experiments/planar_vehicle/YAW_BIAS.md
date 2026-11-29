# ヨー角増分の補正を別走行で評価する

[前回の2走行の結果](ACCUMULATION.md)では、方位のずれが後続の変位に伝わり、終点の誤差を大きくした。今回は直進と反対向きの旋回を加え、別走行から求めた方位補正と誤差モデルがどの範囲で通用するかを調べた。

## データと手順

| シーケンス | フレーム | 主な運動 |
| --- | --- | --- |
| 04 | 60–84 | 高速でほぼ直進 |
| 05 | 110–146 | 低速で右旋回 |
| 06 | 280–304 | 低速で左旋回 |
| 07 | 145–181 | 05より速い右旋回 |

追加区間は公開軌跡の速度と旋回方向で選び、誤差の集計前に切り出し範囲を固定した。各区間では生LiDARの連続スキャンから同じICP設定で相対変位とヨー角を求める。参照は前回と同じく、LiDAR原点と各スキャンの中央時刻に合わせた公開軌跡。走行を一つずつ保留し、残る3走行だけで以下を校正した。[KITTI Raw Data](https://www.cvlibs.net/datasets/kitti/raw_data.php) · [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

- **補正なし**はLiDARの増分をそのまま合成する。
- **一定補正**は校正走行で得たヨーレート誤差の平均を使う。
- **速度・旋回に応じた補正**はLiDARの水平移動量から推定した速度と、符号付きヨーレートを説明変数とする。校正データで説明変数を標準化し、固定のL2正則化係数1で線形回帰した。推論時は説明変数を校正データの成分ごとの最小から最大に収め、範囲を外れた増分数を記録した。

補正はヨー角の増分だけに適用した。窓の先頭の位置・方位を原点として、10または20増分後の位置と方位を比較した。走行間の特徴量範囲には差があり、公開軌跡との差にはスキャン内の動き、ICP、参照の誤差も入る。回帰係数から個々の原因は特定できない。

## 不確かさ

校正用の3走行の中でも1走行ずつ外して補正残差を計算した。各走行の平均を除いた残差で1ステップの共分散とAR(1)係数を推定した。さらに、校正走行間の平均ヨー角残差のばらつきを、窓内の全増分に共通する方位の偏りとして加えるモデルも比較した。位置と方位の公称95%範囲は `uc_al.propagate_covariance` で窓末尾へ伝播した。試した窓は増分を共有するので、被覆件数はこの4区間に限った値である。

## 保留した走行での結果

| 保留走行 | 水平RMSE・補正なし | 水平RMSE・一定補正 | 水平RMSE・速度と旋回で補正 | ヨー角RMSE・補正なし → 速度と旋回で補正 | 校正範囲外の増分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 04 | 104.48 cm | 103.62 cm | 103.15 cm | 1.18° → 0.56° | 24/24 |
| 05 | 8.07 cm | 10.40 cm | 11.19 cm | 0.30° → 0.61° | 30/36 |
| 06 | 65.56 cm | 69.42 cm | 65.77 cm | 0.40° → 0.42° | 24/24 |
| 07 | 22.87 cm | 18.91 cm | 17.60 cm | 0.74° → 0.28° | 0/36 |

数値は20増分（約2秒）後の誤差を、各走行内で窓をずらして求めたRMSE。範囲外の件数は、LiDARで得た速度とヨーレートの少なくとも一方が校正データの最小・最大から外れた増分を数えている。04ではヨー角の誤差が改善した一方、前後変位には公開軌跡に対して1増分あたり平均−5.17 cmのずれがあり、水平RMSEは約1 mのままだった。

![20増分後の水平RMSEとヨー角RMSE。速度と旋回による補正の効果は保留した走行によって異なった。](yaw-bias-comparison.png)

補正なしの07では、共通の方位ずれを共分散に加えると、公称95%の方位区間に参照が入った件数が6/17から17/17に増えた。平均半幅は0.63°から1.58°に広がった。04と06では、この追加をしても公称95%の位置楕円の被覆がどちらも0/5だった。位置の誤差には、方位の補正と共分散に加え、移動量の系統的なずれも評価する必要がある。 [全条件の数値と入力ファイルのハッシュ](yaw-bias-results.json)

続く[未使用の2走行の比較](HELD_OUT_CORRECTION.md)では、校正範囲外で補正を保留する条件と、前後変位の補正を確かめた。

## 再実行

[累積誤差試験の再実行手順](ACCUMULATION.md#再実行)にある05・07の点群と、同じ軌跡・校正ZIPを使う。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$data = 'runs/planar-vehicle'
python experiments/planar_vehicle/kitti_lidar_data.py --sequence 04 --window 60 84 --output "$data/kitti-chain-04"
python experiments/planar_vehicle/kitti_lidar_data.py --sequence 06 --window 280 304 --output "$data/kitti-chain-06"
python experiments/planar_vehicle/compare_yaw_bias.py `
    --raw "$data/kitti-chain-04" "$data/kitti-chain-05" "$data/kitti-chain-06" "$data/kitti-chain-07" `
    --kitti-poses "$data/data_odometry_poses.zip" --kitti-calibration "$data/data_odometry_calib.zip" `
    --output "$data/yaw-bias-results.json" --figure "$data/yaw-bias-comparison.png"
```
