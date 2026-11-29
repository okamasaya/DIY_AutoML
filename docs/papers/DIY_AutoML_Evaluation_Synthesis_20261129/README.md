# 軌跡推定と時系列予測の妥当性評価

DIY_AutoMLのFull Paper初稿。深海探査機・はやぶさの既存論文に、KITTI、合成の停止判断、複数ステップ先の時系列検証を加えた。観測や参照の作り方で判断が変わる事例をまとめ、過去のISSリブーストを対象とする次の検証計画を収録した。

- [Full Paper PDF](../../../output/pdf/DIY_AutoML_Evaluation_Synthesis_Full_Paper_20261129.pdf)
- [LaTeX本文](main.tex) · [参考文献](references.tex)
- [AirPassengersの図](airpassengers-diagnostics.pdf) · [元の集計CSV](airpassengers-diagnostics.csv) · [図の生成コード](plot_diagnostics.py)

## 出典・結果・再現手順

| 論文の箇所 | 参照する資源 | 読み取れること |
| --- | --- | --- |
| 深海探査機の遅着と消費 | [Deep Discovererの実験](../../../experiments/deep_discoverer/README.md) · [エネルギー試算](../../../experiments/deep_discoverer/ENERGY.md) | 潜航・区間の定義、観測遅延の設定、軸別誤差、速度の集計間隔による変化 |
| はやぶさの再構成と運動拘束 | [はやぶさの実験](../../../experiments/hayabusa_itokawa/README.md) · [再掲図](../../../images/diy-automl/hayabusa-reconstruction-comparison.png) · [既存論文と合成フィットの再現](../DIY_AutoML_Physical_AI_20261129/README.md) | SPKとLIDAR CDRの関係、力学・比推力の仮定、推進剤相当量、ソフト拘束の被覆 |
| KITTIと合成の停止判断 | [自動運転の検証まとめ](../../VEHICLE_EVALUATION.md) · [車両補正の集計JSON](../../../experiments/planar_vehicle/motion-support-results.json) · [停止判断の集計JSON](../../../experiments/emergency_braking/feedback-stress-results.json) | 校正・保留の走行、速度と旋回の適用範囲、接触と緊急制動の件数 |
| 複数ステップと予測区間 | [時系列の手順と集計](../../SERIES_FORECAST.md#複数ステップ先を複数期間で検証する) · [診断欄の読み方](../../SERIES_FORECAST.md#点予測と予測区間の判断を検証する) | 学習・選定・校正・保留の条件、予測先別のRMSE・被覆・幅、水準変化を設定した対照実験 |
| 基準モデルの照合と株価の保留 | [AutoGluon TimeSeriesとの照合](../../../experiments/series_horizons_crosscheck/README.md) · [キオクシアの実験](../../../experiments/stock_forecast/README.md) · [株価の再開条件](../../ROADMAP.md#保留中の株価検証) | 共通起点での点予測の一致、複数銘柄や未使用期間が要る検証 |
| 次の軌道検証 | [本文「次の検証計画」](main.tex) · [NASAのISS公開データの説明](https://www.nasa.gov/general/spaceflight-nasa-gov-has-been-retired/) | 過去のリブーストの計画・再構成・比較基準、推進剤相当量を出すための情報 |

AirPassengersの図の3行は、`backtest-horizons` の3か月先について、`Window_Scores` の `last` と `seasonal_drift` のRMSE、`Window_Diagnostics` の上下別件数・校正起点数を照合して保存した。区間内件数は各期間の起点数から上下の外れを引いた値。ローカルの元帳票は `runs/series-diagnostics/air-passengers/report.xlsx` にある。図は原稿フォルダーのCSVから再生成できる。

予測区間を外した行や、比較を保留した条件は失敗集から確認できる。AirPassengersとDeep Discovererの評価行も保存している。 [実験の失敗集](../../EXPERIMENT_FAILURES.md)

後続の区間更新の検証では、AirPassengersと家電消費電力量を8ケース中の改善・悪化の両端として比較した。 [追試の集計と対比図](../../../experiments/horizon_wheel_regression/ARTICLE_DRAFT.md) · [Zennの追試記事](../../../articles/diy-automl-adaptive-forecast-intervals.md) · [DEV Communityの英語版](../../dev_community/diy-automl-adaptive-forecast-intervals.md)

## Letterと投稿用下書き

| 媒体 | 原稿と資料 |
| --- | --- |
| Letter（日本語） | [1ページのPDF](../../../output/pdf/DIY_AutoML_Evaluation_Synthesis_Letter_20261129.pdf) · [LaTeX原稿](../../letters/DIY_AutoML_Evaluation_Synthesis_Letter_20261129.tex) |
| Zenn（日本語） | [技術記事](../../../articles/diy-automl-forecast-interval-diagnostics.md) |
| DEV Community（英語） | [開発ノート](../../dev_community/diy-automl-forecast-interval-diagnostics.md) |
| 記事の図 | [AirPassengersの投稿用PNG](../../../images/diy-automl/airpassengers-interval-diagnostics.png) · [はやぶさの図](../../../images/diy-automl/hayabusa-reconstruction-comparison.png) |

両記事のPython例は同一のAirPassengers入力で実行し、`Aggregate` と `Window_Diagnostics` がFull Paperの集計元と一致することを確認した。

ZennでGitHub連携を使う場合は、原稿とはやぶさ・AirPassengersの2枚のPNGを同じ連携先に含める。Webエディターで投稿する場合は2枚をアップロードし、本文中の画像参照を差し替える。 [Zennの画像連携ガイド](https://zenn.dev/zenn/articles/deploy-github-images)

DEV版の図2点は、GitHubのコミットを固定した画像URLを使う。原稿全体をDEVのMarkdownエディターに貼り付けて、プレビューで表と図を確認する。 [DEVのエディターガイド](https://dev.to/p/editor_guide)

## PDFを再生成する

リポジトリ直下で実行する。既存の図を使う場合はPythonによる図の再生成を省略できる。図の再生成にはNumPyとMatplotlib、組版にはTectonic、和文にはHarano Aji Mincho、Yu Mincho、Noto Serif CJK JPのいずれかを使う。XeLaTeXで組版する場合は原稿フォルダーで2回実行する。

```powershell
$paperPath = 'docs/papers/DIY_AutoML_Evaluation_Synthesis_20261129'
python "$paperPath/plot_diagnostics.py"
$paperBuild = (New-Item -ItemType Directory -Force 'runs/paper-synthesis').FullName
Push-Location $paperPath
try {
    tectonic --outdir $paperBuild main.tex
    if ($LASTEXITCODE -ne 0) { throw 'Full Paperの組版に失敗しました' }
} finally {
    Pop-Location
}
Copy-Item (Join-Path $paperBuild 'main.pdf') 'output/pdf/DIY_AutoML_Evaluation_Synthesis_Full_Paper_20261129.pdf'
```

Letterは同じ図のPDFを参照する。 `docs/letters` で `tectonic DIY_AutoML_Evaluation_Synthesis_Letter_20261129.tex` を実行し、出力PDFを `output/pdf` に置く。記事のPNGは次のように生成できる。

```powershell
python "$paperPath/plot_diagnostics.py" --stacked --output images/diy-automl/airpassengers-interval-diagnostics.png
```
