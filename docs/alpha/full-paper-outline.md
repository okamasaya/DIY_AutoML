# UC_AutoMaiL Full Paperの目次と採録元

対象は、手元のデータを分析し、出てきた結果を次の判断に使いたい読者。11月19日稿の評価設計と図表を基に、初めて触れる手法も小さな計算例から読める構成にした。冒頭に和文要旨・英文Abstract・キーワードを置く。 [Full Paperの改訂PDF](../../output/pdf/UC_AutoMaiL_Alpha_Full_Paper_Draft.pdf) · [LaTeX原稿](full-paper/main.tex) · [11月19日稿](../papers/DIY_AutoML_Full_Paper_20261119/README.md)

## 第I部　導入と評価の設計

1. なぜ誤差評価を含むAutoMLを作ったか
2. 入力データの点検と評価条件の決め方
3. 予測誤差と評価値の不確かさ

標準偏差を併記するよう指導された経験から、評価値のばらつき、誤りの内訳、測定の不確かさを残す動機を述べる。予測時点で使える列、保留する単位、固定モデルの評価区間と将来値の予測区間を説明する。 [本文](full-paper/evaluation.tex) · [誤差評価の設計](../UNCERTAINTY_DESIGN.md) · [データ点検](../DATA_AUDIT.md) · [評価値の区間](../METRIC_UNCERTAINTY_GUIDE.md)

## 第II部　原理と基礎理論

| 節 | 紙と鉛筆で追う例 | プロジェクトの資料 |
| --- | --- | --- |
| 4. 状態、観測、誤差 | 2回の位置測定に共通する誤差と共分散 | [誤差評価の設計](../UNCERTAINTY_DESIGN.md) |
| 5. シミュレーテッド・アニーリング | 特徴量の組を変え、温度の違いで採否の確率がどう変わるかを見る | [アニーリングの操作と比較](../ANNEALING_CHECK.md) |
| 6. 線形カルマンフィルタ | 予測位置と1回の観測から、位置と分散を更新する | [フィルタの使用例](../UNCERTAINTY_DESIGN.md) · [感度の検証](../../experiments/kalman_sensitivity/README.md) |
| 7. EKFとUKF | 同じ二乗観測に対する一次近似とシグマ点の違いを見る | [非線形状態推定の検証](../UNCERTAINTY_DESIGN.md) |
| 8. 粒子フィルタ | 四つの状態候補を観測で重み付けし、有効粒子数を求める | [粒子フィルタの検証](../UNCERTAINTY_DESIGN.md) |
| 9. マルコフ連鎖 | 遷移件数を確率に直し、二日先の分布とBrierスコアを求める | [数値予測・欠損補完・状態遷移](../SERIES_FORECAST.md) |
| 10. グラフニューラルネットワーク | 三つのノードの自己ループと隣接関係から一層だけ計算する | [GCNの仕様と操作](../GRAPH_CLASSIFICATION.md) |
| 11. kinematical fit（運動学的フィット） | 位置の標準不確かさを使い、厳密な拘束とずれを許す拘束を比べる | [拘束と誤差伝播の再現資料](../papers/DIY_AutoML_Physical_AI_20261129/README.md) |

例で使う数値、指標の意味、適用条件を説明し、測定・観測・近傍関係に関する仮定をどこで点検するか示す。 [誤差と探索](full-paper/theory-foundations.tex) · [状態推定](full-paper/theory-state.tex) · [状態遷移・グラフ・物理拘束](full-paper/theory-structured.tex)

## 第III部　DS版とBP版の違いと使い方

12. 操作の入口と保存できる情報
13. Irisで分類し、Excelの結果を読む
14. 月次需要を予測し、欠損を補完して再評価する
15. DS版で特徴量・状態・つながりを分析する

操作例の基準はDS版 `0.4.1a3` とBP版 `0.1.3`。Irisと月次需要で共通の作業を追い、各版でどこを操作し、何を出力から読めるか示す。目的別のDS版の例は、第II部の原理と対応する。 [本文](full-paper/usage.tex) · [BP版ガイド](../BP_DESKTOP.md) · [DS版の配布](https://pypi.org/project/uc-automail/0.4.1a3/) · [図付きExcel](../EXCEL_REPORT_GUIDE.md)

## 第IV部　検証と結果

| 節 | 読みどころと採録元 |
| --- | --- |
| 16. AutoGluon・H2O AutoMLとの比較検証 | 共通保留データでIris・Wine・Seedsの予測と誤りを照合し、時系列では予測起点と予測先をそろえる。 [AutoGluon分類](../../experiments/autogluon_sl_crosscheck/README.md) · [H2O分類](../../experiments/h2o_sl_crosscheck/README.md) · [Seeds](../../experiments/automl_progress_comparison/README.md) · [時系列の基準予測](../../experiments/series_horizons_crosscheck/README.md) · [公開時系列の三者比較](../../experiments/seasonal_forecast_crosscheck/README.md) |
| 17. 特徴量選択と状態推定の検証 | 同一探索予算でのアニーリング、線形観測、二乗観測、Bike Sharingの予測と区間を扱う。 [特徴量選択](../ANNEALING_CHECK.md) · [状態推定](../UNCERTAINTY_DESIGN.md) · [探索が対照に届かなかった条件](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/tech-note.pdf#page=8) · [平均NISと被覆のずれ](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/tech-note.pdf#page=24) |
| 18. カテゴリ状態とグラフの検証 | 設備状態の確率予測を現状維持と比べ、Coraで特徴量のみと引用辺を使った場合を比べる。 [設備状態の手順](../SERIES_FORECAST.md) · [Coraの結果](../GRAPH_CLASSIFICATION.md) · [保留で再現しなかったエポック選定](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/tech-note.pdf#page=10) |
| 19. 実データの検証から分かった適用範囲 | 通信解約で重複を、自転車貸出で月とクラスごとの成績を、AirPassengersで点誤差と区間の外れを読む。 [通信解約と自転車貸出](../papers/DIY_AutoML_Full_Paper_20261119/README.md) · [AirPassengersの評価行](../EXPERIMENT_FAILURES.md) · [期間別の区間診断](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/tech-note.pdf#page=11) |
| 20. フィジカルAIの検証 | Voyager 1とDeep Discovererの軌道を比較し、はやぶさでは参照の対応を確認する。運動学的フィットでは拘束の強さと被覆を比べる。 [Voyager 1](../../experiments/voyager_crosscheck/README.md) · [Deep Discoverer](../../experiments/deep_discoverer/README.md) · [はやぶさ](../../experiments/hayabusa_itokawa/README.md) · [フィットの合成試験](../papers/DIY_AutoML_Physical_AI_20261129/README.md) · [遅着観測の失敗事例](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/tech-note.pdf#page=18) · [拘束と被覆の診断](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/tech-note.pdf#page=23) |

## 第V部　考察・結論・今後の展望

21. 予測が外れたときに何を確かめるか
22. フィジカルAIとモーション校正への展望
23. 結論

モデル、データ、予測時点、観測・拘束の仮定を調べる手掛かりをまとめる。モーション校正への展望として、関節角や外部計測を使う場合の不確かさと、校正に使っていない姿勢・軌跡での検証を述べる。 [本文](full-paper/conclusion.tex) · [車両での校正の検証](../VEHICLE_EVALUATION.md) · [Van Wykらによるロボット校正の研究](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ)

## 付録と参考文献

サンプル、再実行コマンド、Excelのシート早見表、旧稿の業務3例を収録する。要旨と参考文献からGitHubの文書一覧と公開版Tech. Noteを参照できる。 [付録](full-paper/reproduction.tex) · [参考文献](full-paper/references.tex) · [GitHubの文書一覧](https://github.com/okamasaya/DIY_AutoML/tree/main/docs) · [Tech. Note](https://ucautomail-creator.github.io/UC_AutoMaiL/papers/tech-note.pdf)
