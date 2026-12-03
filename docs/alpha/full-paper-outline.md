# UC_AutoMaiL Full Paperの目次と採録元

読者は、手元のデータを分析し、出力された結果から次に何を確かめるか決めたい利用者を想定する。旧稿の評価設計と実験を土台に、BP版・DS版の操作例、他のAutoMLとの照合、フィジカルAIでの誤差の使い方を加える。構成は和文の学術論文とし、冒頭に要旨・Abstract・キーワードを置く。 [11月19日のFull PaperとLaTeX原稿](../papers/DIY_AutoML_Full_Paper_20261119/README.md) · [α版の操作説明の草稿](full-paper.html)

## 第I部　開発の動機、比較検証、評価設計

### 1. なぜ誤差評価を含むAutoMLを作ったか

- 「平均を取っているんだから標準偏差も書くべきだ」と学生時代に指導された経験から始める。機械学習の結果を使うとき、評価値のばらつきと誤りの内訳を知るための情報が不十分だったことを開発の動機として述べる。
- 共通の保留データで既存のAutoMLと結果を照合し、成績表を受け取ったあとの問いを調べる意味を述べる。追加観測、ラベル・測定条件の点検、評価分割を見直す理由を記録し、測定の不確かさを解析に使う例として第9章のkinematical fit（運動学的フィット）につなぐ。
- 旧稿の運用フロー図を使い、入力点検、選定、保留評価、結果保存までを示す。BP版とDS版の入口を添える。 [誤差評価の設計](../UNCERTAINTY_DESIGN.md#目的) · [旧稿の運用フロー図](../papers/DIY_AutoML_Full_Paper_20261119/images/workflow.tex)

### 2. AutoGluon・H2O AutoMLとの比較検証

- Iris・Wineは保留行を共通にして選定モデルを比較する。候補や学習側の選定手順、正解件数、macro F1、同じ保留行で求める差の区間を添える。WineではUC_AutoMaiLとAutoGluonでF1が同じになったときの誤分類行を拾う。 [比較記事](../development-notes/02-cross-checks.en.md) · [AutoGluon分類の実験](../../experiments/autogluon_sl_crosscheck/README.md) · [H2O分類の実験](../../experiments/h2o_sl_crosscheck/README.md)
- SeedsではUC_AutoMaiLとAutoGluonの保留予測が42行すべてで一致した例を使う。H2Oを含む各方式の学習ログから、候補、選定、保留評価までをたどる。 [Seedsの比較とログ](../../experiments/automl_progress_comparison/README.md#4-seedsの結果)
- 時系列では、AutoGluon TimeSeriesとの基準モデルの点予測の照合を紹介する。AirPassengers・NYC Taxiの三者比較では、候補、予測先、保留期間とともに系列ごとの性能差を示す。 [基準予測の照合](../../experiments/series_horizons_crosscheck/README.md) · [公開時系列の三者比較](../../experiments/seasonal_forecast_crosscheck/README.md)

### 3. 入力データの点検と評価条件の決め方

1行の意味、列名、欠損・重複、クラス別件数、予測時点に手に入る項目を点検する。行・グループ・日付での分割、候補の選定、単純ルールとの保留比較、保存する記録を説明する。 [データ点検と分割](../DATA_AUDIT.md) · [旧稿の評価設計](../papers/DIY_AutoML_Full_Paper_20261119/sections/methods.tex)

### 4. 予測誤差と評価値の不確かさ

観測値のばらつきを示す標準偏差、評価値の推定のばらつきを示す標準誤差、将来の値に対する予測区間を具体例で説明する。分類では見逃し・誤検知、macro F1、固定モデルの保留評価に対する区間を扱う。時系列ではRMSE・MAE、予測区間の被覆・幅・上下別の外れを扱う。学習条件に伴う変動、計算上の丸め、測定・ラベルの系統的な偏りは、それぞれ何を変えて確認したかに沿って説明する。 [誤差評価の設計](../UNCERTAINTY_DESIGN.md#統計計算系統的な偏りを区別する) · [固定モデルの区間とExcel](../METRIC_UNCERTAINTY_GUIDE.md) · [予測区間の診断](../SERIES_FORECAST.md#点予測と予測区間の判断を検証する)

## 第II部　BP版とDS版の使い方

### 5. Irisで分類し、Excelの結果を読む

共通のIris CSVを使う。BP版は入力確認・学習比較・速報・Excel保存、DS版は点検・候補選定・図付きExcelまでをたどる。読者が最初に見る表と図を示す。 [BP版の操作](../BP_DESKTOP.md#csvを読み込む) · [DS版のIris手順](../qiita/uc-automail-pypi-041a2-iris-excel.md) · [Excelの図](../EXCEL_REPORT_GUIDE.md)

### 6. 月次需要を予測し、欠損を補完して再評価する

共通の月次需要CSVを使い、BP版のLite・詳細と、DS版の複数期先予測・バックテストを説明する。空欄、行の欠落、休場のような観測予定外の日を取り上げる。入力に補完を加えたあと、どの実測が予測の評価に使われたかを帳票で確認する。 [BP版の月次需要サンプル](../BP_DESKTOP.md#月次需要サンプルで試す) · [DS版の欠損補完と予測](../SERIES_FORECAST.md#ds版で欠損を補完する)

### 7. DS版で特徴量・状態・つながりを分析する

- シミュレーテッド・アニーリングで列を減らせるか、同じ保留行で全列モデルやランダム探索と比べる。 [焼きなまし法の操作例](../ANNEALING_CHECK.md)
- カルマンフィルタで、観測から連続量を推定する。線形の時系列トラッキングで基準との誤差を読み、EKF・UKFの入口も示す。 [カルマンフィルタの模擬例](../UNCERTAINTY_DESIGN.md#カルマンフィルタで数値の時系列を点検する) · [EKF・UKFのAPI例](../qiita/uc-automail-python-api-reference.md)
- 設備の「正常・注意・停止」を例に、マルコフ連鎖の遷移件数、将来の状態確率、現状維持との保留比較を読む。 [マルコフ連鎖の操作例](../SERIES_FORECAST.md#ds版で状態の移り変わりを予測する)
- Coraで、特徴量だけの分類と、引用関係も使うグラフニューラルネットワークを共通の保留ノードで比較する。 [GCNの操作例](../GRAPH_CLASSIFICATION.md)

## 第III部　実データでの検証とフィジカルAIへの展開

### 8. 実データの検証から分かった適用範囲

通信解約は同一入力が学習と保留にまたがる件数、自転車貸出は混雑分類の月別・クラス別成績を読む。AirPassengersの3か月先では点予測のRMSEと被覆を併記する。旧稿の図表を転用する場合は実験時の分割、分母、参照バージョンを添える。 [旧稿の主要実験](../papers/DIY_AutoML_Full_Paper_20261119/sections/experiments.tex) · [AirPassengersの区間記録](../EXPERIMENT_FAILURES.md#airpassengersの予測区間が期間によって片側へ外れた)

### 9. フィジカルAIとの相互展開

#### 9.1 軌道推定で誤差と記録を使う

Voyagerの比較から時点別の誤差と予測楕円の読み方を紹介する。Deep Discovererの遅延観測の例から、観測時刻と到着時刻、軸別誤差、被覆を記録する理由を示す。軌道や車両で見つかった観測のずれを、汎用の時系列でも点検する項目につなげる。 [Voyagerの比較](../qiita/uc-automail-iris-voyager-comparison.md) · [フィジカルAIの実験記録](../papers/DIY_AutoML_Physical_AI_20261129/README.md#実験記録と再現)

#### 9.2 kinematical fit（運動学的フィット）で観測誤差を使う

2時点の位置と速度から変位を求める例を使う。センサーの分解能と測定値の相関を共分散に反映し、線形拘束で観測値を調整して、変位に不確かさを伝播させる。等速からのずれがある合成4,000例を公開版 `0.4.1a3` で再実行した。公称95%の変位区間に真値が入ったのは、拘束なし3,815件、厳密な等速拘束3,597件、ずれを標準偏差4 cmとした近似拘束3,810件だった。残差、変位の標準不確かさ、被覆を併記する。 [使用例と検証条件](../UNCERTAINTY_DESIGN.md#物理拘束つきのフィットと観測分解能) · [合成実験の再現コード](../papers/DIY_AutoML_Physical_AI_20261129/reproduce_fit.py)

#### 9.3 ロボットのモーション校正への展望

運動学的フィットで扱った分解能・共分散・残差の考え方を、関節ゼロ点などの運動学パラメーターの推定に応用する展望を述べる。候補例では、関節角から計算した手先の位置・姿勢を外部計測と照合する。校正前後の誤差は、校正に使っていない姿勢や軌跡で確認する。既存の線形拘束の合成実験を実績として示し、ロボットの機構モデルを用いるパラメーター推定は今後の検証として記述する。 [車両の校正範囲と保留データの検証](../VEHICLE_EVALUATION.md#車両の位置方位を推定する)

校正の先行例として、関節ゼロ点とその不確かさを外部計測から推定したVan Wykらの研究と、測定誤差が校正後の位置決めに与える影響から校正条件を選んだ井本らの研究を参照する。 [Van Wyk・Falco・Cheok、2019年](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ) · [井本・武田・斎藤・一柳、2008年](https://www.jstage.jst.go.jp/article/kikaic1979/74/748/74_748_3069/_article/-char/ja/)

### 10. 結論

比較基準、評価単位、誤りの内訳を残すことで、どの条件で結果を使えるか検討できることをまとめる。運動学的フィットを例に、記録した不確かさが次の推定にも使われることを示す。

## 付録・参考文献

サンプルの入手先、コマンド、Excelのシート早見表、旧稿の業務3例を収録する。操作例はDSの公開版 `0.4.1a3` を基準とし、BPは配布ZIPと開発版で使える範囲を手順ごとに確認する。比較実験には実際に用いた版と再実行手順を添える。要旨と参考文献からGitHubの文書一覧に進み、詳しい検証はTech. Noteを参照できる。 [DS公開版](https://pypi.org/project/uc-automail/0.4.1a3/) · [BPの配布と操作](../BP_DESKTOP.md) · [旧稿の付録](../papers/DIY_AutoML_Full_Paper_20261119/sections/reproduction.tex) · [GitHubの文書一覧](https://github.com/okamasaya/DIY_AutoML/tree/main/docs) · [Tech. Note](../../output/pdf/UC_AutoMaiL_Alpha_Tech_Note.pdf)
