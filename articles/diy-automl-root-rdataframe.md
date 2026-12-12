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

以下はLinuxのシェルで、PyROOTを利用できるPython環境を使った例です。検証に使ったROOTはDebian上の6.40.00です。この手順は、公開前の `prepare-root` を含むUC_AutoMaiLの開発ソースで検証しました。そのソースのルートで `python -m pip install -e ".[root-io,storage]"` を実行すると、抽出に使うUprootとParquet用の依存を導入できます。PyROOTは環境に合わせて別途用意します。 [UC_AutoMaiLのプロジェクト情報](https://github.com/okamasaya/DIY_AutoML) · [CERN ROOTの導入手順](https://root.cern/install/)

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

Windowsでの抽出計測では、乱数から作った12万行・24列のTTreeから、CSVとParquetにそれぞれ同じ3列を取り出しました。元のTTreeのファイルは11.43 MBでした。Uprootでの読み出し、出力ファイルへの保存、入出力のハッシュ計算を含む3回の中央値は、CSV出力が0.44秒・6.99 MB、Parquet出力が0.16秒・2.67 MBでした。 [抽出計測の記録](https://github.com/okamasaya/DIY_AutoML/blob/7c3058b4a73fa72af333dbb068e543240fc1499d/experiments/root_crosscheck/extract-windows-20261212.json)

## まとめと考察

CSVとParquetはファイル形式です。DuckDBはParquetなどをSQLで処理し、必要ならテーブルを `.duckdb` ファイルに保存できます。RDataFrameはROOTの処理インターフェースで、この記事ではTTreeのイベントを選別し、学習に使う特徴量を作るために使いました。

| 選択肢 | メリット | 注意点 | UC_AutoMaiLでの使い方 |
| --- | --- | --- | --- |
| CSV | テキストで中身を確認しやすく、他のツールと受け渡ししやすい | 列型はファイルに記録されず、読み込むたびに文字列から解釈する。空欄や文字コードの扱いも確認する | `audit-data` で点検し、現行のCLI学習やGUIに渡す |
| Parquet | 列型を保って圧縮でき、必要な列だけ読みやすい | CSVなどから変換する場合は初回の書き出しに時間がかかり、閲覧には対応ツールが必要 | 繰り返し使う学習候補の表を保存し、実行ごとに必要な行と列を抽出する |
| DuckDB | Parquetを直接開き、必要な列や条件に絞ってSQLで扱える | 閲覧と実行にはDuckDBが必要。`.duckdb` ファイルに保存する場合は作成・更新の手間が加わる | `extract-data` でParquetやDuckDBの表を絞り、同じ表を繰り返し使う必要があれば `.duckdb` に保存する |
| RDataFrame | TTree内の可変長配列を扱い、選別・特徴量計算・集計を同じ走査にまとめられる | ROOT／PyROOTの環境準備が必要で、この記事の選別や派生列にはC++式を使う | `prepare-root` でイベントを選別し、派生列と件数を保存する。表に渡す列はイベントごとに数値や真偽値が1つになる形にまとめる |

CSVとParquetの変換・抽出、およびDuckDBの利用は、先に書いた開発メモにも手順をまとめています。 [Parquet・DuckDB編](https://zenn.dev/okamasaya/articles/diy-automl-development-note-03-parquet-duckdb) · [CSVの読み書き](https://docs.python.org/3/library/csv.html) · [Parquetの仕様](https://parquet.apache.org/docs/overview/) · [DuckDBによるParquetの読み出し](https://duckdb.org/2021/06/25/querying-parquet#automatic-filter--projection-pushdown) · [RDataFrameのガイド](https://root.cern/manual/data_frame/)

### 今回の数字から分かること

同じ12万行・24列の模擬データを使い、保存済みのTTreeとParquetから同じ3列を扱う読み出し試験も行いました。Windowsでファイルキャッシュを温め、読み出し順を交互にして15回測った中央値です。容量は全24列を保存したファイル全体の値です。

| 保存時の設定 | TTree（Uproot） | Parquet（PyArrow） |
| --- | ---: | ---: |
| 元の保存設定 | 11.43 MB／36.58 ms | 17.06 MB／13.22 ms |
| 両方ともZSTDレベル3 | 11.316 MB／24.24 ms | 11.313 MB／10.74 ms |

元の保存設定ではTTreeの方が小さく、圧縮方式と圧縮レベルをそろえると容量差は約3.3 kBでした。今回の3列読み出しではPyArrowの方が短時間でした。上のミリ秒は保存済みファイルを対象にした読み出し試験で、先に示した0.44秒と0.16秒は変換・保存までを含む値です。RDataFrameによる派生列作成と選別の速さを比べるには、両方の処理経路で同じ入力、選別条件、特徴量、出力をそろえて測る必要があります。

列が多いときは、**ファイル全体の列数に加え、実際に読む列とその型**が効きます。日時順にまとまったParquetでは、DuckDBが条件に合わない行グループを読み飛ばせる場合があります。条件に合うイベントが全体に散ると、その効果は小さくなります。ROOTで前処理する価値が出やすいのは、粒子の発生がランダムかどうかより、1イベントに複数のヒットがあり、選別や組み合わせから特徴量を作る場面です。 [DuckDBの行グループ選別](https://duckdb.org/2021/06/25/querying-parquet#automatic-filter--projection-pushdown) · [ROOTの可変長データの扱い](https://root.cern/manual/data_frame/#working-with-collections)

UC_AutoMaiLでは、**元のTTreeを保管し、RDataFrameでイベントと特徴量を整え、繰り返し使う表をParquetに置く**という流れにしています。必要な行と列をDuckDBで絞り、現行のCLI学習やGUIに渡す段階でCSVにします。元から小さな表データを一度だけ使う場合は、CSVを点検してそのまま学習に進めます。
