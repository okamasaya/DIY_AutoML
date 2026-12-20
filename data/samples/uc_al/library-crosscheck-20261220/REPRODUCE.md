# 比較実験の再現手順

2026-12-20に実行。公開済みの合成データと照合可能な予測・採点結果を使用する事後比較である。ZIP展開先を作業ディレクトリとする。元の5本のZIPはリポジトリの `data/samples/uc_al` 以下から取得する。実行時の参照用SHA-256は `sources/source_hashes.json` に保存されている。

## 1. 実行環境

| 用途 | Python | ライブラリ |
| --- | --- | --- |
| UCおよび共通採点 | 3.13.17 | uc-automail 0.4.1b4 |
| AutoGluon表形式 | 3.13.17 | autogluon.tabular 1.6.3 |
| AutoGluon時系列 | 3.13.17 | autogluon.timeseries 1.6.3、torch 2.13.0 |
| H2O-3 | 3.14.7 | h2o 3.46.0.12、Java 17.0.21 |

`versions.json` に主要依存の実測バージョンを記録した。表形式AutoGluon実行環境とH2O実行環境には別途古いUC_AutoMaiL 0.4.1a3も存在したが、これらの比較処理はそのUC実装を呼び出していない。UCの比較・分割作成・採点は0.4.1b4の新規PyPI導入確認環境のパッケージを使用した。

H2Oサーバーはローカルのloopback、Javaヒープ上限1 GiB、1スレッドで起動する。H2OのPython 3.14.7は今回の端末で動作した実測構成である。公式対応環境はH2O-3の動作要件を別途確認すること。

## 2. 収録済みの固定結果を再採点する

次の例はPowerShell。`$uc` はUC_AutoMaiL 0.4.1b4をインストール済みのPython、`$samples` は元の公開サンプルディレクトリの絶対パス。

```powershell
& $uc scripts/prepare_sources.py --sample-root $samples --output sources
& $uc scripts/score_benchmark.py --root . --output rescored
```

各結果CSVの入力・分割・予測・参照値は、`classification/`、`classification-results/`、`series/`、`series-results/`、`physics/`、`physics-results/` と元の公開ZIPから再構成する。`manifest.json` は比較ZIP内の個々のファイルのハッシュ一覧である。`rescored/` と `summary/` の値が一致することを確認する。

## 3. 学習から再実行する

新規の作業フォルダーにZIPを展開する。各Python環境の実行ファイルを `$uc`、`$ag`、`$agts`、`$h2o` に設定する。H2O起動用にJava 17の `JAVA_HOME` を指定する。前回の予測を上書きせず、新しい比較結果フォルダーを使う。

```powershell
& $uc scripts/prepare_sources.py --sample-root $samples --output sources
& $uc scripts/prepare_classification.py --sources sources --output trial-classification
& $uc scripts/run_classification.py --cases trial-classification --output trial-classification-results --library uc
& $ag scripts/run_classification.py --cases trial-classification --output trial-classification-results --library ag
& $h2o scripts/run_classification.py --cases trial-classification --output trial-classification-results --library h2o

& $uc scripts/prepare_series.py --sources sources --output trial-series
& $agts scripts/run_series.py --cases trial-series --output trial-series-results --library ag
& $h2o scripts/run_series.py --cases trial-series --output trial-series-results --library h2o

& $uc scripts/prepare_physics.py --sources sources --output trial-physics
& $ag scripts/run_physics.py --cases trial-physics --output trial-physics-results --library ag
& $h2o scripts/run_physics.py --cases trial-physics --output trial-physics-results --library h2o

& $uc scripts/run_input_checks.py --sources sources --output trial-input-uc --library uc
& $agts scripts/run_input_checks.py --sources sources --output trial-input-ag --library ag
& $h2o scripts/run_input_checks.py --sources sources --output trial-input-h2o --library h2o
```

新規実行の採点には、元の比較ZIPとは独立したディレクトリを用意して、`sources`、`trial-classification`、`trial-classification-results`、`trial-series`、`trial-series-results`、`trial-physics`、`trial-physics-results` をそれぞれ `sources`、`classification`、`classification-results`、`series`、`series-results`、`physics`、`physics-results` として配置し、`score_benchmark.py` にそのディレクトリを指定する。

ライブラリの版・学習環境、並列実行、モデル選定での同点候補によってモデル名や数値が異なることがある。出力されたモデル選定記録を参照する。

## 4. 固定条件の詳細

- 分類の学習行・保留行・5foldは `classification/*/protocol.json`。行番号は元の入力の1始まり。Q12の加工後は会員IDに基づき分割した。他のQ9データはUCの既定行分割を用いた。未加工と加工後で利用可能列が同じ3問（Q15/Q22/Q25）は1回だけ実行した。UCは5モデル、AutoGluonはRF・XT・KNN・LRと加重アンサンブル、H2OはGLM・DRF・GBMから最大5モデルを選定。AutoGluonのgroup-based baggingとH2Oのfold_columnには同じ分割を指定し、UCの時刻順分割C03では両ライブラリでも外側の5つの拡張窓を個別に評価した。分類の共通評価はmacro F1、Accuracy、macro Precision、macro Recall。bootstrapは同じ保留行の1,000反復でseed=43。
- 時系列は `series/*/protocol.json` と `queries.csv` を参照。`origin` は最後に観測できた点の0始まり添字、`target` は予測対象の添字。各起点で未来の観測を使わないため、AutoGluonでは各起点の入力接頭辞を独立したローカル系列として予測した。時刻の並びを保持し、モデルの季節周期には元の指定（7または12）を用いた。AutoGluon・H2Oの中心化・スケーリングはfit_endまでの値だけ。H2Oの特徴は直近・季節ラグ・短期平均・順番・周期sin/cos。全モデルでUCの選定区間を使用し、直近値から5%以上のRMSE改善を選定基準にした。H2Oの区間、AutoGluonの共通校正区間は校正残差の有限標本順位統計量を用いた。AutoGluonのネイティブ分位区間を主表に記載した。
- 物理データは `physics/*/protocol.json`。共通GLSと共分散を元の申告相関から算出した。UCは元の物理制約方式。AutoGluon・H2OはGLSの標準偏差で正規化した教師あり残差を校正データから学習し、モデル選定後の別区間で符号付き残差から区間を作る。モデル選定は実際の単位のRMSEで行い、無修正GLSも候補に含めた。校正用の真値のみ利用可能で、採点行の真値は共通採点時に照合する。
- 元の受け入れ試験と拘束APIは `input-results/` に再実行の要点と採点記録を保存した。第9回B/Dは、公開された背景情報に基づく共通の層別標準化とレシート単位集計を同じ採点器側で再計算した。Dの区間は1,000反復。

## 5. 作業中の例外と対応

- AutoGluon Tabular環境にtorchがない旨の実行時警告があった。比較には学習できた表形式候補を使用し、時系列はtorchを含む独立環境で実行した。H2Oの小規模ケースでは標準GBM候補の一部が最小行数を満たさず学習できなかった。成功候補を選定し、採点行は全て予測した。
- C04の初回のH2O実行は、文字列が混じった学習列とすべて数値の保留列のCSV読み込み時の型が異なり予測時にエラーになった。元の列をカテゴリとして一貫して扱う設定でAutoGluonとH2Oを再実行し、最終結果に使用した。UCは元の入力を仕様どおり拒否した。
- AutoGluon TimeSeriesの初回試行はWindowsのログファイルが一時フォルダー解放を妨げた。ファイルロギングを無効にして15条件すべてを再実行した。H2Oでも全結果保存後に終了処理の警告が出た回があり、再現コードの接続終了処理を整理した。これらの回復は入力・分割・採点条件を変更していない。
- UCのCLI初回ログの日本語がWindowsの出力文字コードで崩れたため、UTF-8モードを指定して8ケースすべてを再実行した。保存された分類・時系列の予測と区間が比較結果と一致することを確認した。
