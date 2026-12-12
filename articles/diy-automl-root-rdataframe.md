---
title: "CERN ROOTのTTreeから学習データを作る｜RDataFrameでの選別とParquet出力"
emoji: "🔬"
type: "tech"
topics: ["python", "root", "rdataframe", "parquet", "データ分析"]
published: false
---

装置の測定値がCERN ROOTのTTreeに入っているとき、学習用の表を作る段階で、どのイベントを使い、測定値からどんな特徴量を作るかが決まります。あとで学習結果を見直す際には、その条件と選別前後の件数も一緒に読みたい。UC_AutoMaiLの開発版に、ROOTの中で選別と派生列の作成を行い、処理条件を記録する入口を加えました。 [前回のParquet・DuckDB編](https://zenn.dev/okamasaya/articles/diy-automl-development-note-03-parquet-duckdb)

## 4イベントから2イベントを選ぶ

入力は、イベントIDの `event` と測定値の `reading` を持つ小さな合成データです。`scaled = reading * 2.0` を定義し、`scaled > 1.0` のイベントを選びます。出力列は `event` と `scaled` です。IDには、倍精度浮動小数点では連続する全整数を表せない範囲の値を使い、数値型も確認します。

以下はLinuxのシェルで、PyROOTを利用できるPython環境を使った例です。検証に使ったROOTはDebian上の6.40.00です。UC_AutoMaiLは `prepare-root` を含む開発ソースを使います。そのソースのルートで `python -m pip install -e ".[root-io,storage]"` を実行すると、抽出に使うUprootとParquet用の依存を導入できます。PyROOTは環境に合わせて別途用意します。 [UC_AutoMaiLのリポジトリ](https://github.com/okamasaya/DIY_AutoML) · [CERN ROOTの導入手順](https://root.cern/install/)

空の作業ディレクトリで、次のコードを `make_sensor_root.py` として保存します。

```python
from array import array

import ROOT

event = array("Q", [0])
reading = array("d", [0])

with ROOT.TFile("sensor.root", "CREATE") as file:
    directory = file.mkdir("run")
    directory.cd()
    tree = ROOT.TTree("raw", "Example sensor readings")
    tree.Branch("event", event, "event/l")
    tree.Branch("reading", reading, "reading/D")

    for index, value in enumerate([-2.0, 0.5, 1.25, 2.5]):
        event[0] = 2**54 + index
        reading[0] = value
        tree.Fill()
    tree.Write()
```

### ROOT内で選別し、Parquetに取り出す

```bash
python make_sensor_root.py

uc-automail prepare-root \
  --source sensor.root --tree 'run/raw;1' \
  --columns event scaled --define scaled 'reading * 2.0' \
  --filter 'scaled > 1.0' --output runs/sensor-selected

uc-automail extract-data \
  --source runs/sensor-selected/data.root --tree events \
  --columns event scaled --output-format parquet --output runs/sensor-parquet
```

`prepare-root` は、ROOTの `Define` と `Filter` を適用し、`Snapshot` で選んだ列を中間ROOTの `events` に保存します。`extract-data` は中間ROOTから指定した列を読み出します。抽出だけを行う場合はUprootで読み取れるため、PyROOTのない環境でも実行できます。 [RDataFrameによる変換と選別](https://root.cern/doc/v640/classROOT_1_1RDataFrame.html) · [Uprootの読み出し手順](https://uproot.readthedocs.io/en/stable/basic.html)

Parquetを読み戻すと、次の2行になります。`reading = 0.5` の行は `scaled = 1.0` で、今回の条件は境界値を含みません。

| event（符号なし64ビット整数） | scaled（倍精度） |
| ---: | ---: |
| 18014398509481986 | 2.5 |
| 18014398509481987 | 5.0 |

```bash
python -c 'from pyarrow.parquet import read_table; print(read_table("runs/sensor-parquet/data.parquet").to_pylist())'
```

CSVが必要なら、抽出時の `--output-format` を `csv` にして新しい出力先を指定します。現行の `select` に渡す形式はCSVです。実データで分類に使う場合は、選択列に正解ラベルも含めます。この例の `event` は元データに戻るためのIDです。

## 選別後に残す記録

| 出力 | `manifest.json` で確認できること |
| --- | --- |
| `runs/sensor-selected/` | 元ROOTのSHA-256、ツリーとサイクル、派生式と選別式、処理前4件・処理後2件、中間ROOTのSHA-256 |
| `runs/sensor-parquet/` | 入力にした中間ROOTのSHA-256、抽出した列の名前と型、入出力の件数、ParquetのSHA-256 |

前処理の `artifacts["data.root"]` と抽出の `input_sha256` が一致すれば、どの中間ROOTを使って表を作ったかが確かめられます。選別を変えて再計算するときも、出力先を分けておくと各回の条件と件数を照合できます。

## どこまで確かめたか

DebianのPyROOTで、4件から2件への選別、派生列、64ビット整数IDの保持を確認しました。別の抽出試験では、CERN ROOTの公開TNtuple `hsimple20.root` から `px`、`pz`、`i` の3列をParquetへ出し、25行すべてで値と型が一致しました。 [ROOTの公開テストファイル](https://github.com/root-project/roottest/blob/master/root/io/evolution/versions/hsimple20.root)

Windowsでの抽出計測では、乱数から作った12万行・24列のTTreeから、CSVとParquetにそれぞれ同じ3列を取り出しました。入力・出力のハッシュ計算を含む3回の中央値は、CSV出力が0.44秒・6.99 MB、Parquet出力が0.16秒・2.67 MBでした。この計測の対象はUprootからの抽出です。RDataFrameでの選別から学習までを一括で回す場合の時間とピークメモリは、別途測ります。
