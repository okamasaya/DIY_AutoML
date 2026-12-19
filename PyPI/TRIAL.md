# UC_AutoMaiLの試用手順

## β版 0.4.1b4

2026年12月20日にPyPIで公開したβ版です。合成データ412ケースの正式判定（FAIL 0件・WARN 3件）、追加の改修確認、公開後の導入確認を通過しました。配布物・SHA-256、実測された区間被覆と既知の制限は[リリースノート](candidates/0.4.1b4/RELEASE_NOTES.md)を確認してください。

Python 3.12以降の仮想環境で、[PyPI公開版](https://pypi.org/project/uc-automail/0.4.1b4/)を導入できます。

```sh
python -m pip install "uc-automail==0.4.1b4"
python -m pip check
uc-automail --version
```

リポジトリに保存した正式判定時の同一wheelでも確認できます。下記の「Windowsで試す」を参照してください。

Parquet・DuckDBの操作には `python -m pip install "uc-automail[storage]==0.4.1b4"`、追加の時系列モデルには `python -m pip install "uc-automail[forecast]==0.4.1b4"` を使います。固定中のTensorFlowを使う `dl`・`dl-both` はPython 3.12・3.13を対象とします。

## α版の参照手順

α期の参照版は、本番PyPIに公開した `uc-automail` 0.4.1a3です。分類、時系列の欠損補完・状態推定・複数期先の評価、カテゴリ状態の予測、グラフ分類をCPUで試せます。Python 3.12以降の仮想環境で導入します。

```sh
python -m pip install "uc-automail==0.4.1a3"
python -m uc_automail --version
```

Irisの分類と図付きExcelの操作は、公開版のチュートリアルから試せます。 [DS版チュートリアル](../docs/tutorials/ds.md) · [配布版の変更点](candidates/0.4.1a3/RELEASE_NOTES.md)

## TestPyPIから試す

TestPyPIの `0.4.1a0` を使った当時の試用手順です。Python 3.12以降の仮想環境を有効にし、空の作業フォルダーで実行します。UC_AutoMaiLのwheelはTestPyPIから取得し、インストール時の依存はPyPIから解決します。 [TestPyPIでの依存パッケージの扱い](https://packaging.python.org/en/latest/guides/using-testpypi/#using-testpypi-with-pip)

```sh
python -m pip --isolated download --index-url https://test.pypi.org/simple/ --no-deps --only-binary=:all: uc-automail==0.4.1a0
python -m pip --isolated install --index-url https://pypi.org/simple/ ./uc_automail-0.4.1a0-py3-none-any.whl
python -m pip check
python -c "import uc_automail as uc_al; print(uc_al.__version__)"
```

最後に `0.4.1a0` が表示されます。 [TestPyPIの公開版](https://test.pypi.org/project/uc-automail/0.4.1a0/)

## Windowsで試す

リポジトリに保存した `0.4.1b4` の固定wheelで試用します。ルートから、Python 3.12以降を使ってPowerShellで実行します。Irisの比較に加え、複数ステップ先の予測区間とモデル選定の許容差を確認できます。 [変更点とwheel](candidates/0.4.1b4/RELEASE_NOTES.md)

```powershell
$wheel = 'PyPI/candidates/0.4.1b4/uc_automail-0.4.1b4-py3-none-any.whl'
$trial = "PyPI/runs/beta-local-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
python -m venv "$trial/.venv"
$python = "$trial/.venv/Scripts/python.exe"
$cli = "$trial/.venv/Scripts/uc-automail.exe"
& $python -m pip install $wheel
& $python -m pip check
& $python -I -c 'import uc_automail as uc_al; print(uc_al.__version__)'
& $cli --version
& $cli audit-data --csv data/reference/iris.csv --target target --output "$trial/iris-audit"
& $cli select --csv data/reference/iris.csv --target target --progress both --output "$trial/iris-selection"
& $cli report --run "$trial/iris-selection" --charts detail --output "$trial/iris-report"
```

点検は `iris-audit` にあります。評価と詳細図は `iris-report/report_with_figures.xlsx` を開き、`SL_CV_Mean`、`SL_Test`、`SL_Test_Intervals`、`Progress` の順に確認できます。学習中に記録した `iris-selection/progress.jsonl` も保存されます。同梱のIrisから手元のCSVに変える場合は、`--csv` と、正解ラベル列を指定する `--target` を差し替えてください。

時系列も試す場合は、Pythonの合成データ例を実行するか、下のコマンドで同じ時系列例、EKF、座標変換を一括で検証できます。時系列のExcelでは `Aggregate`、`Interval_Evidence`、`Selection_Band` を確認します。 [短いPython例](README.pypi.md#backtest-a-time-series)

```powershell
& $python -I PyPI/scripts/smoke_pypi_install.py --version 0.4.1b4 --csv data/reference/iris.csv `
    --output "$trial/smoke" --kalman --horizons --physics
```

Windowsの画面も試す場合は、Tcl/Tkが有効なPythonで `& $cli bp-preview --csv data/reference/iris.csv --output-dir "$trial/bp"` を実行します。日本語の画面で `target` を選び、点検、列の選択、5モデル比較へ進みます。 [画面の操作手順](../docs/DATA_AUDIT.md#データ点検の画面を使う)

## α版のColab・ローカルJupyterノートブック

Colabでは、試用ノートブックをCPUランタイムで開き、最初のセルで配布候補の `0.4.1a2` のwheelを選びます。ローカルJupyterでは、リポジトリのルートまたは `PyPI/` から実行すると、保存済みのwheelが自動で選ばれます。 [試用ノートブック](Alpha_Trial.ipynb) · [配布候補の準備](README.md) · [Colabのノートブック読み込み手順](https://research.google.com/colaboratory/faq.html?hl=en)

ノートブックは試用専用の仮想環境を作ります。Irisの分類、選定の進捗ログ、詳細図付きExcelと、1系列のカルマンを確認できます。必要に応じてEKF・UKF・粒子フィルタの比較とGCNのセルを実行できます。最後のセルで入力とExcel、NPZ、manifest、ログをZIPにまとめます。

時系列では `kalman/report.xlsx` でカルマンの採用理由と誤差、`horizons/report.xlsx` で複数ステップ先の区間と候補の選定を確認します。グラフでは `graph/report.xlsx` の `Comparison` に選定用と保留のスコアがあります。

## 試用後に機能範囲を決める

分類と1系列の時系列で、導入からExcelを読めるまでにかかった時間、入力に必要だった情報、採用理由の分かりやすさを確認します。詳細分析では、力学や観測モデル、グラフの辺を用意する手間と、追加の評価が判断に役立った場面を確認します。この結果を基にDS・BPの標準の入口と、詳細分析の配置を決めます。 [DS・BP向けの方針](../docs/AUDIENCE_PLAN.md#時系列とグラフで標準にする範囲)

## 2026年11月25日の試用結果

Windows x64のPython 3.13.17で、新しい環境にwheelを導入しました。ローカルに取得済みの依存wheelからの導入は約70秒、導入後の環境は約365 MiBでした。IrisのCLI実行はSVMを選定し、保留30件中29件正解、macro F1は0.9666でした。

同じWindowsのローカルJupyterカーネルで、ノートブックの全セルを実行しました。分類、線形カルマン、EKF・UKF・粒子フィルタの比較、GCNの結果を検証し、ZIPにまとめられました。インストール後の各コマンドは保存結果の検証込みで約5〜6秒でした。Colabのホスト環境での動作は未確認です。

wheelとソース配布物は `twine check --strict` を通過し、TensorFlowを含む開発環境で全282テストが通過しました。

## 2026年11月27日の試用結果

MITライセンス付きのUC_AutoMaiL候補を使い、wheelを入れたWindowsのPython 3.12.16と、ソース配布物を入れた3.13.17で、Irisの進捗ログと詳細図4点を含むExcelを確認しました。同じwheelでローカルJupyterの全5コードセルを実行し、分類、時系列、グラフの結果を含む31ファイルを最終ZIPで照合しました。Colabのホスト環境での動作確認は残っています。 [配布物の場所と検証結果](README.md#検証済みの配布候補から再開する)

## 配布の準備

公開候補のビルド、TestPyPIからの導入確認、本番PyPIへのアップロードは公開手順にまとめています。 [PyPIへの公開手順](README.md)
