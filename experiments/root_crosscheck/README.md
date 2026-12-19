# CERN ROOTとの座標変換・線形代数の照合

PyROOTを導入した環境で、UC_AutoMaiLとROOTの座標変換を照合する。線形代数はROOTのMatrixと、NumPy・SciPyのLAPACK経由の結果を同じ入力で比較する。 [ROOT GenVector](https://root.cern/doc/master/group__GenVector.html) · [ROOT Matrix](https://root.cern/doc/master/group__Matrix.html)

| 照合対象 | 比較する内容 |
| --- | --- |
| GenVector | 同じクォータニオンと平行移動で、位置4点と方向ベクトル4本を変換する。UC_AutoMaiLから作成した `ROOT.Math.Transform3D` と、ROOTで直接クォータニオンから作った変換を、UC_AutoMaiLの配列演算と比較する。 |
| SVD | 3次元の点配置から小回転と平行移動の6成分を推定する。点が空間に分布する配置と、ほぼ一直線、完全に一直線の配置で、特異値・推定値・残差を比較する。有効ランクの相対閾値は最大特異値の `1e-8`。 |
| コレスキー分解 | 相関のある3×3の正定値共分散を入力し、上三角因子、連立方程式の解、残差のマハラノビス距離の二乗を確認する。 |

SVDの条件数は例で使った座標・パラメーターの尺度と単位に依存する。ほぼ一直線の配置では、小さな観測誤差で動きやすい成分を確認する。完全に一直線の場合は、直線まわりの回転がこの観測から決まらない。

## 2026年12月12日の照合結果

ネットワーク接続のないDebian 13 x86_64の仮想環境で、ROOT 6.40.00、Python 3.14.10、NumPy 2.5.5、SciPy 1.18.1を使用した。PyPIの `root==0.1a12` のwheelを持ち込み、SHA-256をホストとゲストで照合した。Clingが使うC++標準ライブラリとCの開発用ヘッダーはDebianのパッケージを仮想環境内に展開して用意した。 [PyPIの配布物](https://pypi.org/project/root/0.1a12/#files) · [照合結果JSON](debian-20261212.json)

- **座標変換**。位置・方向ベクトルの各4件で、UC_AutoMaiLから `to_root()` で作った変換は配列演算と完全一致した。ROOTでクォータニオンから組み立てた変換でも、座標成分の最大絶対差は約 `1.78e-15` だった。
- **コレスキー分解**。上三角因子はROOTとSciPyで完全一致し、連立方程式の解の最大絶対差は約 `2.22e-16` だった。

| 点の配置 | 有効ランク／推定する成分数 | 条件数 | ROOTの残差RMS |
| --- | ---: | ---: | ---: |
| 空間に分布 | 6／6 | 2.49 | `6.87e-6` |
| ほぼ一直線 | 6／6 | 16,184 | `6.79e-6` |
| 一直線 | 5／6 | 特異 | `6.92e-6` |

ROOT・NumPy・SciPyは全配置で同じ有効ランクを返した。配置を一直線に近づけても残差は同程度だったため、校正の出力には残差とともに特異値、有効ランク、条件数を残す。

Debianでは、PyROOTとの比較を含む座標変換のテスト13件が通過した。Windowsの標準環境では関連20件が通過し、PyROOT比較の1件はスキップした。公式ROOT 6.40.06のZIPはハッシュを照合できたが、このPCではVisual Studioの開発用ヘッダーが無いためWindows上でのPyROOT照合は未実施。 [ROOTのWindows導入手順](https://root.cern/install/)

## 再実行

UC_AutoMaiLの開発ソースを導入したPython環境に、対応するPyROOTを用意する。リポジトリのルートから実行し、実行ごとに新しい出力ファイルを選ぶ。 [ROOTの公式導入手順](https://root.cern/install/)

```sh
python -m experiments.root_crosscheck.run --output runs/root-crosscheck.json
python -m pytest -q -rs tests/test_physics_coordinates.py
```
