# Pythonでクォータニオンから座標と共分散を変換する

センサーの位置データを機体や実験室の座標にそろえるとき、測定値と一緒に誤差の向きも変換します。ここではUC_AutoMaiLの `RigidTransform3D` を使い、Z軸まわりの90度回転を例に、位置・速度・共分散を同じ向きに変換します。最後に、校正点が一直線に並ぶと、残差が小さくても回転の一部が決まらない例を確かめます。

## 1. センサー座標から実験室座標への変換を作る

以下は、公開前の `RigidTransform3D` を含むUC_AutoMaiLの開発ソースで検証した例です。開発ソースを試す場合は、Python 3.12以降の仮想環境に `python -m pip install -e .` で導入します。変換はNumPyとSciPyで動きます。 [UC_AutoMaiLのプロジェクト情報](https://github.com/okamasaya/DIY_AutoML)

右手系のZ軸まわりに+90度回転させ、変換後の座標で `(2, 3, 0) m` 平行移動します。クォータニオンの既定の成分順は `(x, y, z, w)` です。入力は内部で単位クォータニオンに正規化されるので、この例では `[0, 0, 1, 1]` と書けます。スカラー成分が先に来るデータでは `scalar_first=True` を指定します。 [SciPyのクォータニオンの成分順](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_quat.html)

```python
import numpy as np
from uc_automail.physics import RigidTransform3D

sensor_to_world = RigidTransform3D.from_quaternion(
    [0, 0, 1, 1],
    translation=[2, 3, 0],
)
position = sensor_to_world.transform_points([1, 0, 0])
velocity = sensor_to_world.transform_vectors([1, 0, 0])

np.testing.assert_allclose(position, [2, 4, 0], atol=1e-12, rtol=0)
np.testing.assert_allclose(velocity, [0, 1, 0], atol=1e-12, rtol=0)
np.testing.assert_allclose(
    sensor_to_world.inverse().transform_points(position),
    [1, 0, 0], atol=1e-12, rtol=0,
)
```

| 入力 | 変換後 |
| --- | --- |
| 位置 `(1, 0, 0) m` | `(2, 4, 0) m` |
| 速度 `(1, 0, 0) m/s` | `(0, 1, 0) m/s` |

位置には回転と原点の移動を適用します。速度には、固定された座標系同士の回転を適用します。コードでは `sensor_to_world` と名前を付け、どちら向きの変換かを手元のログにも残せるようにしています。 [ROOT GenVectorでの点と方向ベクトルの扱い](https://root.cern/doc/master/group__GenVector.html)

## 2. 共分散を同じ座標に移す

回転と平行移動を既知とすると、位置の共分散は次の式で移せます。一定の平行移動は平均を動かし、共分散に効くのは回転です。この例では回転行列 `R` を固定し、その校正精度は別に評価します。

```math
\Sigma_{\mathrm{world}} = R\Sigma_{\mathrm{sensor}}R^\mathsf{T}
```

```python
sensor_covariance = np.array([
    [0.04, 0.006, 0.00],
    [0.006, 0.01, 0.00],
    [0.00, 0.00, 0.09],
])
world_covariance = sensor_to_world.transform_covariance(sensor_covariance)

np.testing.assert_allclose(
    world_covariance,
    [[0.01, -0.006, 0.0], [-0.006, 0.04, 0.0], [0.0, 0.0, 0.09]],
    atol=1e-12, rtol=0,
)
print(np.round(world_covariance, 6))
```

X・Y軸の分散が入れ替わり、今回はXYの共分散が `+0.006` から `−0.006 m²` に変わります。状態推定や運動学的フィットに渡すときは、観測値の軸と共分散の軸をそろえます。

## 3. 校正の残差と、決まるパラメーターの数を確認する

次は別の試験です。複数の点の移動量から、小回転3成分と平行移動3成分を推定します。小回転の近似では位置 `p` の変位を $`\omega\times p+t`$ と書けます。点がすべてX軸上にあると、X軸まわりに回しても点が動きません。この配置で決まる成分の数を、特異値分解（SVD）で確認します。

```python
points = np.array([
    [-2, 0.3, 0.4], [-1, -0.6, 0.2], [0, 0, 2],
    [1, -0.1, 0.3], [2, 0.8, -0.4],
])

for scale in ([1, 1, 1], [1, 1e-4, 1e-4], [1, 0, 0]):
    positions = points * scale
    rotations = np.cross(np.eye(3)[None, :, :], positions[:, None, :])
    translations = np.broadcast_to(np.eye(3), rotations.shape)
    design = np.concatenate((rotations.transpose(0, 2, 1), translations), axis=2)
    singular = np.linalg.svd(design.reshape(-1, 6), compute_uv=False)
    rank = np.count_nonzero(singular > singular[0] * 1e-8)
    condition = singular[0] / singular[-1] if rank == 6 else np.inf
    print(f"rank={rank}/6, condition={condition:.3g}")
```

同じ配置に微小な観測誤差を加え、DebianのROOT 6.40.00とNumPy・SciPyで照合しました。相対閾値を `1e-8` とした結果です。

| 校正点の配置 | 有効ランク | 条件数 | ROOTの残差RMS |
| --- | ---: | ---: | ---: |
| 空間に分布 | 6/6 | 約2.49 | 約 `6.87e-6` |
| ほぼ一直線 | 6/6 | 約16,184 | 約 `6.79e-6` |
| 一直線 | 5/6 | 特異 | 約 `6.92e-6` |

3つの配置で残差RMSは同程度でした。ほぼ一直線では観測誤差に対して推定が敏感になり、完全に一直線では直線まわりの回転が決まりません。条件数は単位やパラメーターの尺度にも依存するので、この表の数値は同じ尺度で作った配置同士の比較として読みます。校正結果には残差に加えて、特異値と有効ランクを残しておきます。 [NumPyのSVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)

同じPyROOT環境では、別のクォータニオンを使い、位置4点と方向ベクトル4本の変換も照合しました。ROOTのクォータニオンから直接組み立てた変換とUC_AutoMaiLの最大絶対差は約 `1.78e-15` でした。PyROOTがある環境では `sensor_to_world.to_root()` で `ROOT.Math.Transform3D` に渡せます。 [CERN ROOTのGenVector](https://root.cern/doc/master/group__GenVector.html)

## まとめ

姿勢データを受け取ったら、まずクォータニオンの成分順と変換元・変換先を確認します。状態推定に渡す前に観測値と共分散の座標をそろえ、校正の段階では残差に加えて有効ランクも確認します。点の配置に起因する推定の難しさを、残差と別に判断できます。 [ROOT・NumPy・SciPyの照合結果](https://github.com/okamasaya/DIY_AutoML/blob/7c3058b4a73fa72af333dbb068e543240fc1499d/experiments/root_crosscheck/debian-20261212.json)
