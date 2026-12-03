---
title: "いま「注意」なら、3日後は何の状態か｜DIY_AutoML開発ログ"
emoji: "🔀"
type: "tech"
topics: ["python", "automl", "時系列解析", "マルコフ連鎖", "確率"]
published: false
---

時系列データには、需要や温度のような数値のほかに、設備の「正常・注意・停止」のような状態の記録もあります。いま「注意」だと分かっているなら、翌日や3日後にどの状態にいる可能性があるでしょうか。DIY_AutoMLのDS版に加えた `forecast-markov` で、小さな合成データを使って試しました。

## 1日ごとの状態の移り変わりを数える

1次のマルコフ連鎖では、次の状態の確率を、現在の状態ごとに推定します。たとえば「注意」から始まる遷移が3件あり、そのうち2件が「停止」なら、1日先に停止状態にいる推定確率は2/3です。3日先の確率は、1日分の遷移行列を3回適用して求めます。 [有限マルコフ連鎖の解説](https://python.quantecon.org/finite_markov.html)

合成データを `equipment.csv` として保存します。2025年1月5日は記録がありません。

```csv
Date,State
2025-01-01,正常
2025-01-02,注意
2025-01-03,正常
2025-01-04,正常
2025-01-06,注意
2025-01-07,停止
2025-01-08,正常
2025-01-09,注意
2025-01-10,停止
2025-01-11,正常
2025-01-12,注意
```

2026年12月3日のソースを取得し、Pythonの仮想環境で `python -m pip install -e .` を実行してから試します。`--frequency D` は1日を1期とする指定です。1月4日から6日までは2日間あるため、1日の遷移に数えません。 [実行に使ったソース](https://github.com/okamasaya/DIY_AutoML/tree/a32c0a6be0bf6a862dea51f5fc00b69f05bd30eb) · [入力と出力の仕様](https://github.com/okamasaya/DIY_AutoML/blob/a32c0a6be0bf6a862dea51f5fc00b69f05bd30eb/docs/SERIES_FORECAST.md#ds版で状態の移り変わりを予測する)

```sh
python -m uc_automail forecast-markov --csv equipment.csv --time-column Date --state-column State --frequency D --horizons 1 3 --output runs/equipment-markov
```

## 確率と、確率を支える件数を読む

`report.xlsx` の `Transitions` には、学習区間と全観測それぞれの遷移件数と確率が入ります。最終予測には全観測の9遷移を使い、1月12日の「注意」を起点とします。このうち「注意」から始まる遷移は3件でした。`Next_Forecast` には次のように出ます。

| 起点からの期間 | 正常 | 注意 | 停止 |
| --- | ---: | ---: | ---: |
| 1日先 | 33.33% | 0.00% | 66.67% |
| 3日先 | 27.08% | 56.25% | 16.67% |

表の0%は、この例で観測した件数から計算した値です。同じ行の件数を見ると、どの数字が少ない観測に基づいているかを判断できます。

## 「現状維持」の予測も一緒に採点する

評価では最初の9日間で遷移確率を固定し、末尾3日間の実測を対象にします。比較対象は、起点で観測した状態が続くと予測する方法です。スコアは、実測状態を1、他の状態を0として、予測確率との差を二乗して足した多クラスBrierスコアです。小さい方が良く、結果は `Scores`、各起点の予測と実測は `Backtest` で読めます。 [Brierスコアの定義](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)

| 予測先 | 評価件数 | マルコフ連鎖 | 現状維持 |
| --- | ---: | ---: | ---: |
| 1日先 | 3 | 0.241 | 2.000 |
| 3日先 | 3 | 0.482 | 0.000 |

1日先ではマルコフ連鎖、3日先では現状維持のスコアが小さくなりました。この短い系列では、3日先の実測状態が3件とも起点と同じでした。評価件数と起点を残すことで、手法の順位が変わった背景を確認できます。

今後は、欠測のない共通データで遷移確率をQuantEconの最尤推定と照合し、観測が少ないときの確率の不確かさをPyMCで調べます。今回は合成例で、遷移の集計からExcelの採点までを再現しました。 [QuantEconの推定仕様](https://quanteconpy.readthedocs.io/en/latest/markov/estimate.html) · [PyMCのDirichlet分布](https://www.pymc.io/projects/docs/en/stable/api/distributions/generated/pymc.Dirichlet.html)
