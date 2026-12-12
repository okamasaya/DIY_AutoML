# 公開版のマルコフ連鎖をQuantEcon・PyMCで照合する

2026年12月5日。PyPI版 `uc-automail` `0.4.1a3` の状態予測を対象にした。版、乱数seed、条件、推定した行列、保留経路の件数は [結果JSON](results.json) に保存した。同じ環境で再実行し、結果JSONのSHA-256が一致した。

## 遷移行列と保留評価

欠測のない1状態・3状態・4状態の3系列を使い、同じ観測順序を `forecast_markov` とQuantEconの `estimate_mc` に渡した。学習区間・全期間の計6行列が、状態ラベルと全要素で一致した。最大絶対差は0。1・2・5期先の分布と保留Brierスコアは、遷移数を数え直し、行ベクトルを逐次更新した計算と絶対許容差 `1e-12` で一致した。 [QuantEconの推定API](https://quanteconpy.readthedocs.io/en/latest/markov/estimate.html)

欠測、行の遷移数がゼロの状態、保留で初出の状態は1本の別系列に入れ、予定枠を使う実装条件を件数から照合した。学習区間では両端が観測された隣接4組を使い、遷移元の件数がゼロだった「要確認」の行には現状維持が入った。保留の2期先では、評価候補7件のうち、起点または対象の欠測で3件、学習に出なかった起点で1件を除き、3件を採点した。採点した3件には、中間が欠測している経路1件と、対象の状態が学習に出ず予測確率を0とした経路1件が含まれる。

## 少数観測での遷移確率の幅

ある一つの遷移元から3つの状態へ移る確率を考えた。遷移行にDirichlet事前分布を置くと、件数を加えたDirichlet分布が事後分布になる。各条件でPyMCから6万回直接抽出し、各確率の周辺分布の平均と両側95%信用区間を、SciPyのベータ分布による解析値と照合した。 [PyMCのDirichlet分布](https://www.pymc.io/projects/docs/en/stable/api/distributions/generated/pymc.Dirichlet.html)

| 3状態への遷移件数 | 事前分布の各濃度 | 1番目の状態への確率の95%信用区間 | 0件だった状態への確率の95%信用区間 |
| --- | ---: | ---: | ---: |
| 2・1・0 | 1 | 0.147–0.853 | 0.005–0.522 |
| 20・10・0 | 1 | 0.468–0.789 | 0.001–0.109 |
| 200・100・0 | 1 | 0.609–0.715 | 0.00008–0.01214 |
| 2・1・0 | 0.5 | 0.145–0.921 | 0.00013–0.486 |

件数比が同じでも、観測が3件の行では推定の幅が広く、事前分布を変えた場合の影響も見えた。4条件を通じてPyMCと解析値の最大差は、平均で約0.00063、区間の端で約0.00190。表は条件つきの単一の遷移確率の信用区間であり、複数期先の予測評価や実データへの適用では、対象期間ごとの遷移の安定性と保留成績も確認する。

## 再実行

検証用のPython 3.12仮想環境を有効にして、リポジトリ直下で実行する。Windowsの実行ではPyTensorをPythonモードで使用した。

```powershell
python -m pip install "uc-automail==0.4.1a3" "quantecon==0.13.1" "pymc==6.4.0" "pytensor==3.3.8" "numpy==2.5.5" "scipy==1.18.1"
$env:PYTENSOR_FLAGS = "cxx=,mode=FAST_COMPILE"
python -I experiments/markov_reference_validation/run_validation.py --output runs/markov-reference/replay.json
```

[実験コード](run_validation.py)の `--output` には新しいファイル名を指定する。ライブラリはこの照合を行う環境に導入する。
