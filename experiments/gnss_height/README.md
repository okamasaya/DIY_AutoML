# GPSの測距再構築と上下方向の評価

GPSコード測位の高度差を局所座標のUpで評価する。地球固定座標（ECEF）から東・北・上（ENU）へ回転すると、上下方向の誤差と共分散を同じ基準で表せる。原点は検証用固定点の測地座標とし、Upはその点の基準楕円体に垂直な向き。測位で得る楕円体高から標高が必要な場合は、該当地点・基準のジオイド高を差し引く。 [ESAのECEF–ENU変換](https://gssc.esa.int/navipedia/index.php/Transformations_between_ECEF_and_ENU_coordinates) · [国土地理院の標高基準](https://www.gsi.go.jp/sokuchikijun/hyoko2024rev.html)

## シミュレーターから呼び出す

```python
import numpy as np
from uc_automail import physics
from uc_automail import propagate_covariance

origin = (36.1, 140.08, 45.0)  # 緯度[度]、経度[度]、楕円体高[m]
points_ecef_m = physics.enu_to_ecef([[10.0, -2.0, 0.4]], origin)
points_enu_m = physics.ecef_to_enu(points_ecef_m, origin)
rotation = physics.ecef_to_enu_rotation(origin)
covariance_ecef_m2 = np.diag([0.25, 0.25, 1.0])
covariance_enu_m2 = propagate_covariance(rotation, covariance_ecef_m2)
```

`geodetic_to_ecef`、`ecef_to_geodetic`、`ecef_to_enu`、`enu_to_ecef` は、単一点または最後の次元が3の配列を受け取る。既定の楕円体はWGS 84で、`ellipsoid=physics.GRS80` も選べる。ENU原点は1点。座標フレームと座標の基準時点は呼び出し側で揃える。慣性系から地球固定系への時刻付き変換はこの入口の次段で扱う。 [NGAのWGS 84](https://earth-info.nga.mil/?action=wgs84&dir=wgs84) · [NOAAの基準楕円体諸元](https://www.geodesy.noaa.gov/docs/datums.html) · [国土地理院の測地系](https://www.gsi.go.jp/sokuchikijun/datum-main.html)

`solve_pseudoranges` は、送信時刻の衛星位置を受信時刻のECEFに揃えた配列、コード擬似距離、受信機の初期位置、測距共分散を入力とする。測距へ加わった既知のバイアスは `additive_range_bias_m` で引ける。重み付き最小二乗で位置3成分と受信機時計バイアスを求め、測距残差・HDOP/VDOP・ENU共分散を返す。HDOP/VDOPは等重みの配置指標。Upの標準偏差は入力の誤差モデルを反映した `sqrt(enu_covariance_m2[2, 2])` である。 [ESAのコード観測モデル](https://gssc.esa.int/navipedia/index.php/GNSS_Basic_Observables) · [ESAの単独測位](https://gssc.esa.int/navipedia/index.php/Code_Based_Positioning_(SPS))

## 高度誤差の合成実験

方位を固定した8衛星の仰角を広く分布させた場合と、似た高さに集中させた場合を比較した。各配置512回で、仰角に応じた独立測距ノイズと、全衛星に影響する共通の天頂遅延（平均0.70 m、標準偏差0.18 mを単純な仰角関数で写像）を与えた。同じ観測を各モデルに入力した。遅延補正に使った0.70 mは、実験で与えた既知の平均値。ここでは補正を作る方法と測位への効果のうち、測位への効果を検証した。

| 仰角配置 | VDOP | 等重み・補正なし Up RMSE | 仰角重み・補正なし | 補正＋相関込み |
| --- | ---: | ---: | ---: | ---: |
| 広い（10〜80°） | 1.47 | 3.47 m | 3.08 m | 1.53 m |
| 集中（32〜58°） | 4.00 | 3.70 m | 3.66 m | 3.31 m |

広い配置で、補正後の公称95%区間に真値が入った割合は独立誤差のみで92.6%、共通遅延の相関も入れると96.1%だった。平均半幅は2.76 mから3.05 mに広がった。仰角が集中する配置では補正後もUp RMSEが3.31 mあり、水平RMSEの0.95 mより大きい。仰角が似ると、受信機の上下変位と時計のずれが測距を似た方向に変えるため、両方を推定しにくくなる。 [ESAの測位誤差とDOP](https://gssc.esa.int/navipedia/index.php/Positioning_Error)

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python experiments/gnss_height/run.py --output runs/gnss-height/results.json
```

[保存した集計](results.json) には水平・Upの誤差、絶対誤差の95パーセンタイル、区間の被覆率と幅を収録した。

## 実測データでの比較

[RTKLIB・CLASLIBの実測比較](RTKLIB_COMPARISON.md) に、つくば3の日座標を参照にしたGPSコード測位とCLASの結果を収録した。

[擬似距離EKFの調整](GPS_KALMAN_TUNING.md) では、測距を直接使い、時間を分けて調整と保留評価を行った。単独測位解の累積平均との誤差差と公称95%区間の被覆を記録した。

[GPS放送暦からの測距再構築](GPS_BROADCAST_CROSSCHECK.md)では、UC_AutoMaiL側のコード測位をRTKLIBと4条件・3,580時点で照合した。

内閣府のCLASLIBの公開サンプルから2019年8月27日のRINEX観測、航法暦、L6を取得した。観測はRINEX 3.02でGPSのコード `C1C` と搬送波 `L1C`、L2・L5も含む。観測期間は16:00:20〜17:00:18（GPS時刻）。ヘッダーの観測局名とアンテナ機種は空欄。 [使用したコミットのデータ](https://github.com/QZSS-Strategy-Office/claslib/tree/23cfd363a2db6d8d8144e292c82e9d97ca2d3015/data) · [内閣府のCLASテストライブラリ](https://qzss.go.jp/technical/dod/clas/clas_test-library.html)

| ファイル | SHA-256 |
| --- | --- |
| `0627239Q.obs` | `a54edc2dba3fa5cdcbbfb415766c9f3cb8ed551ce401c8d9440c30bd037fc169` |
| `sept_2019239.nav` | `6234177c9cf4d9357084f52503dffcc0b4eb80a320d2188fb5175ceda4d50312` |
| `2019239Q.l6` | `9617fa4c03e700e6d0671323a3d3a3537dadedf001a2601bfe6d1f72debedc15` |

観測局は「つくば3」で、2019年8月27日のGEONET F5.1日座標を取得した。RINEXヘッダーの概略座標は初期化に使える。cm単位まで比較する段階では、アンテナ基準点と参照座標の座標系・基準時点を揃える。 [国土地理院のGEONET解析データ](https://www.gsi.go.jp/denshi/denshi_data.html) · [内閣府のCLAS座標解説](https://qzss.go.jp/technical/dod/clas/epoch_211118.html)

CLASのサービス仕様の静止時垂直12 cm（95%）は、搬送波・衛星配置などの利用条件を伴う。 [CLASの測位精度と利用条件](https://qzss.go.jp/technical/system/l6.html)
