---
title: "マルコフ連鎖で遷移が0件だったとき、0%をどう読むか"
emoji: "🎲"
type: "tech"
topics: ["python", "時系列解析", "マルコフ連鎖", "ベイズ統計", "pymc"]
published: false
---

前回は、設備の状態が「注意」のとき、1日後や3日後にどの状態にいるかをマルコフ連鎖で予測しました。遷移表には0%のセルもあります。たとえば「注意」からの遷移を3回しか観測しておらず、そのうち「停止」が0回だったとしたら、停止の確率について何が言えるでしょうか。今回はUC_AutoMaiLの点推定をQuantEconと照合し、少数観測で確率の幅がどう変わるかをPyMCと解析計算で調べました。 [前回の状態予測](https://zenn.dev/okamasaya/articles/diy-automl-markov-state-forecast)

## まず、観測件数から求めた遷移確率を照合する

ある状態から出た遷移が3件あり、行き先の件数が「正常・注意・停止」の順に `(2, 1, 0)` なら、件数を行の合計で割った点推定は `(2/3, 1/3, 0)` です。この例では、停止が起きる可能性を考えるときに、0%とともに分母の3件を読みます。

PyPI版 `0.4.1a3` の `forecast_markov` とQuantEconの `estimate_mc` に、欠測のない同じ合成系列を渡しました。1状態・3状態・4状態の3系列について、学習区間と全期間の計6行列で状態ラベルと確率が一致し、要素ごとの最大絶対差は0でした。1・2・5期先の予測分布と保留期間のBrierスコアも、遷移を数え直して分布を逐次更新する計算と、絶対許容差 `1e-12` で一致しました。 [QuantEconの推定API](https://quanteconpy.readthedocs.io/en/latest/markov/estimate.html)

3状態の例は、Python 3.12の環境に `python -m pip install "uc-automail==0.4.1a3" "quantecon==0.13.1"` で導入して再現できます。コードでは全期間の行列を比べます。

```python
import numpy as np
from quantecon.markov import estimate_mc
from uc_automail import forecast_markov

states = list("ABACBCAACABCAB")
result = forecast_markov(states, horizons=(1, 2, 5), holdout_rows=4)
fitted = result["fitted"]
reference = estimate_mc(np.asarray(states))

np.testing.assert_array_equal(result["states"][fitted["known"]], reference.state_values)
np.testing.assert_array_equal(fitted["probabilities"], reference.P)
print(fitted["probabilities"])
```

欠測を入れた別の系列では、2期先の保留候補7件のうち、起点か予測対象が欠測している3件と、学習に出なかった状態を起点とする1件を除きました。採点したのは3件です。こうした場合は、スコアと一緒に対象から外れた件数と理由を見て、どの予測についての結果かを確認します。

## 同じ件数比でも、3回と300回では幅が違う

ここからは、可能な行き先を3つとし、観測期間中の遷移確率が一定だと仮定します。1行分の確率にDirichlet事前分布を置くと、各成分の事前パラメーターに観測件数を足したDirichlet分布が事後分布になります。たとえば事前パラメーターが `(1, 1, 1)`、観測件数が `(2, 1, 0)` なら、事後分布のパラメーターは `(3, 2, 1)` です。 [PyMCのDirichlet分布](https://www.pymc.io/projects/docs/en/stable/api/distributions/generated/pymc.Dirichlet.html)

下の表は、正常・停止それぞれの**1期先の遷移確率そのもの**について、事後分布の2.5%点と97.5%点を求めたものです。

| 観測件数（正常・注意・停止） | 事前の各成分 | 正常への確率の95%信用区間 | 停止への確率の95%信用区間 |
| --- | ---: | ---: | ---: |
| 2・1・0 | 1 | 14.66–85.34% | 0.51–52.18% |
| 20・10・0 | 1 | 46.81–78.90% | 0.08–10.89% |
| 200・100・0 | 1 | 60.93–71.54% | 0.008–1.21% |
| 2・1・0 | 0.5 | 14.47–92.13% | 0.013–48.62% |

最初の3行は件数比が同じなので、点推定も同じです。停止の観測はどの行でも0件ですが、今回の事前分布では、観測が3件から300件に増えると停止確率の信用区間上端は約52%から約1.2%に下がります。観測が3件の行では、事前パラメーターを変えたときの区間の動きも見えます。この表は、事前分布と件数を指定した場合の試算です。

## PyMCの抽出と解析計算を照合する

1成分だけを取り出すと、事後分布はベータ分布になります。以下ではSciPyで表の区間を計算し、PyMCで同じDirichlet事後分布から各条件6万回直接抽出します。検証にはWindowsのPython 3.12.14、PyMC 6.4.0、SciPy 1.18.1、NumPy 2.5.5を使いました。 [SciPyのベータ分布](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html) · [PyMCの乱数抽出](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.draw.html)

```python
import numpy as np
import pymc as pm
from scipy.stats import beta

cases = [
    ([2, 1, 0], 1.0),
    ([20, 10, 0], 1.0),
    ([200, 100, 0], 1.0),
    ([2, 1, 0], 0.5),
]

for index, (counts, prior) in enumerate(cases):
    alpha = np.asarray(counts) + prior
    total = alpha.sum()
    quantiles = np.array([[0.025], [0.975]])
    bounds = beta.ppf(quantiles, alpha, total - alpha)
    samples = pm.draw(
        pm.Dirichlet.dist(a=alpha),
        draws=60_000,
        random_seed=20261205 + index,
    )
    sampled_bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    print(f"counts={counts}, prior={prior}")
    print(np.round(100 * bounds[:, [0, 2]].T, 3))
    print(f"max quantile difference: {abs(bounds - sampled_bounds).max():.6f}")
```

4条件を通じ、解析計算とPyMCで最も離れた区間端の差は確率で約0.00190、百分率では0.19ポイントでした。公開版ではExcelの `Transitions` に件数と点推定が出ます。この信用区間は上の検証コードで求めています。

## まとめ

遷移表で0%を見たら、まずその遷移元から何件を観測したかを確認します。少数観測では、同じ0%でも事前分布と件数によって1期先の確率の幅が変わります。複数期先に使う場合は、期間によって遷移の傾向が変わっていないかを確認し、あとに取っておいたデータで予測先ごとに採点します。 [QuantEconとPyMCの照合手順](https://github.com/okamasaya/DIY_AutoML/blob/7c3058b4a73fa72af333dbb068e543240fc1499d/experiments/markov_reference_validation/README.md)
