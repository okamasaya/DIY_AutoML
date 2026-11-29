# BPプレビューの処理時間とメモリを測る

点検、列の抽出と再点検、評価Excelの保存まで、BPプレビューと同じ処理を新しいPythonプロセスで毎回実行します。IrisやRaisinで5モデル比較、TensorFlow、PyTorchを計測できます。ニューラルネットは画面と同じCPU設定で30エポック学習します。

## 実行手順

UC_AutoMaiLを使う環境に必要な追加依存を入れます。両方のニューラルネットを比べる場合は `dl-both`、一方を試す場合はTensorFlowに `dl`、PyTorchに `dl-torch` を使います。5モデル比較はコアだけで実行できます。計測側には `psutil` が必要です。計測用のPythonを分ける場合、学習に使うPythonは `--python` で指定できます。 [バックエンドの導入](../../docs/DL_BACKENDS.md) · [psutilの公式手順](https://psutil.readthedocs.io/stable/#install)

macOSで、リポジトリを開いて初回から計測する例です。

```sh
python3.13 -m venv .venv-dl
.venv-dl/bin/python -m pip install -e ".[dl-both]"
.venv-dl/bin/python -m pip install psutil
.venv-dl/bin/python experiments/bp_preview_resources/run.py --csv data/reference/iris.csv --mode five-models --mode tensorflow --mode pytorch --repeats 3 --output runs/bp-iris-mac
```

WindowsではPythonに `./.venv-dl/Scripts/python.exe` を使います。Raisinを測る場合は `--csv data/reference/raisin.csv` と新しい出力先を指定します。コアの環境では `--mode five-models` だけを指定します。

## 記録を読む

- `results.json` は端末、メモリ容量、反復ごとの時間とメモリ、実行結果、依存バージョンを記録します。各反復のフォルダーにはコンソール出力と評価Excelが入ります。
- `workflow_seconds` は点検開始から評価Excelとmanifestの保存までです。点検、抽出と再点検、評価の内訳も記録します。`wall_seconds` にはPythonの起動・依存の読込と、保存後の結果検証も入ります。ファイル選択や画面の描画に要する時間は計測範囲外です。
- `peak_tree_rss_bytes` は、親と子孫プロセスのRSSを約50ミリ秒ごとに足した観測値の最大です。共用ページはプロセスごとのRSSに入る場合があり、短いピークが観測間隔に収まる場合もあります。 [psutilのRSSの定義](https://psutil.readthedocs.io/stable/#psutil.Process.memory_info)
- 初回の導入・ダウンロード時間は別に確認します。メモリや時間を比較する場合は、同じ端末、CSV、設定で複数回実行し、各反復の値も残します。

## 2026年11月29日のWindows計測

Windows 11 x64、物理メモリ約15.7 GiB、Python 3.13.17。TensorFlow CPU 2.20.0・Keras 3.15.1とPyTorch 2.14.0+cpuで、各データ・各方式を2回ずつ実行した。時間は点検開始から保存までの範囲、メモリは2回のうち大きいRSS合計の観測値。

| CSV | 方式 | 処理時間 | RSS合計の最大観測値 | 保留テストの正解 |
| --- | --- | ---: | ---: | ---: |
| Iris（150行） | 5モデル比較 | 1.9秒 | 182 MiB | 29 / 30 |
| Iris（150行） | TensorFlow | 9.6〜10.5秒 | 613 MiB | 25 / 30 |
| Iris（150行） | PyTorch | 7.5〜8.0秒 | 587 MiB | 25 / 30 |
| Raisin（900行） | 5モデル比較 | 2.4秒 | 183 MiB | 160 / 180 |
| Raisin（900行） | TensorFlow | 11.8〜12.2秒 | 614 MiB | 159 / 180 |
| Raisin（900行） | PyTorch | 8.1〜8.8秒 | 586 MiB | 159 / 180 |

MacBook Airでの初回起動・画面操作・負荷は実機で計測する。Windowsの結果はこの端末と2つの小規模CSVの記録として扱う。
