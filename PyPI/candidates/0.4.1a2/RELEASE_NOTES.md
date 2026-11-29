# UC_AutoMaiL 0.4.1a2 配布候補

TestPyPIの `0.4.1a0` からの更新候補です。手元の `0.4.1a1` に収録したEKFの改修と、その後の時系列、座標・測距、学習バックエンドの変更をまとめています。 [TestPyPIの公開版](https://test.pypi.org/project/uc-automail/0.4.1a0/) · [前回の候補](../0.4.1a1/release.json)

## 0.4.1a0からの主な変更

- **時系列**。複数ステップ先を同じ起点で比較し、時系列順の複数保留期間で評価できます。`--interval-method adaptive` で確定した予測経路から区間を更新し、`--selection-tolerance 0.02` で候補のRMSE差を2%の許容差で点検します。 `Interval_Evidence` と `Selection_Band` がExcelに追加されます。 [時系列の操作と評価条件](../../../docs/SERIES_FORECAST.md)
- **状態推定と測距**。`ExtendedKalmanFilter.step` と制御入力を使えます。診断には観測が欠けた場合の状態も記録します。`uc_automail.physics` で測地座標・ECEF・ENUを変換し、GPSコード擬似距離から重み付き最小二乗で位置を推定できます。 [公開APIの使用例](../../README.pypi.md#state-estimation-and-coordinates)
- **学習バックエンド**。追加依存 `dl`、`dl-torch` でTensorFlow・PyTorchを選べます。`dl-both` を入れると `compare-dl-backends` で共通条件の比較を実行できます。 [追加依存と比較方法](../../../docs/DL_BACKENDS.md)

区間更新は任意です。同じ点予測で比べた実験では、AirPassengersで95%区間スコアが74.5%改善し、家電消費電力量では30.9%悪化しました。Excelの被覆、平均幅、上下別の外れを確認できます。 [8ケースの比較](../../../experiments/horizon_wheel_regression/README.md#記事用の比較)

## 最初に試す

Python 3.12以降の仮想環境で、wheelを置いたフォルダーから実行します。

```sh
python -m pip --isolated install --index-url https://pypi.org/simple/ ./uc_automail-0.4.1a2-py3-none-any.whl
python -m pip check
python -m uc_automail --version
```

Irisで既存の比較を確かめる手順と、合成時系列からExcelを作る短い例を用意しました。 [Windows・Colabの試用手順](../../TRIAL.md) · [英語の時系列例](../../README.pypi.md#backtest-a-time-series) · [試用ノートブック](../../Alpha_Trial.ipynb)

## 検証と公開手順

| Windowsの新規環境 | 導入と検証 |
| --- | --- |
| Python 3.12.16 | wheelを導入。Iris、進捗と詳細図、EKF、座標変換・測距、時系列の区間と選定を確認 |
| Python 3.13.17 | ソース配布物から導入。同じ項目のほか、Parquet・DuckDBとAirPassengersの過去結果の再現を確認 |

TensorFlowとPyTorchを入れた開発環境で361件のテストが通過しました。配布物は `twine check --strict` を通過し、収録した86個のPythonモジュール、MITライセンス、英語説明を照合しました。

試用ノートの全5コードセルと英語説明のPython例4件をローカルで実行しました。結果ZIPの35ファイルに時系列のExcel・配列・設定が含まれることを確認しました。Colabで試す場合は同じwheelをノートの最初のセルで選びます。

wheelとソース配布物のSHA-256、検証項目、ソースの識別情報を配布記録に保存しています。TestPyPIで確認するときは、この2つのファイルを選び、再取得後にローカルのハッシュと照合します。 [wheel](uc_automail-0.4.1a2-py3-none-any.whl) · [ソース配布物](uc_automail-0.4.1a2.tar.gz) · [検証記録](release.json) · [TestPyPIの手順](../../README.md#testpypiで導入を確認する)
