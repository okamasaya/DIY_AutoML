# サルでも使えるUC_AutoMaiL(Which Even Monkeys Can Use)

**GUI版（旧BP版） · アプリではじめる**

IrisのCSVを開いて分類を実行し、結果をExcelに保存します。次は月次需要のCSVで、3か月先までの予測を画面に出します。 [CLI版のチュートリアル](ds.md)

## 準備

[BP 0.1.3の配布ページ](https://github.com/okamasaya/DIY_AutoML/releases/tag/bp-v0.1.3)から、PCに合うZIPを選びます。フォルダーごと展開し、Windowsでは `DIY-AutoML-BP.exe`、Macでは `DIY-AutoML-BP.app` を開きます。

| PC | ZIPのファイル名の末尾 |
| --- | --- |
| Windows x64 | `windows-x64.zip` |
| Apple Silicon搭載のMac | `macos-arm64.zip` |
| Intel搭載のMac | `macos-x64.zip` |

次の2つのCSVをダウンロードします。

- [IrisのCSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/iris.csv)（`iris.csv`）
- [月次需要のCSV](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/samples/bp/monthly-demand.csv)（`monthly-demand.csv`）

CSVがブラウザーに表示されたときは、上に示したファイル名で保存してください。

## Irisを分類してExcelに保存する

1. 画面上に `iris.csv` をドロップするか、「CSV ファイルを選ぶ…」から開きます。「入力データ」で `iris.csv` と「150行 × 5列」を確認します。
2. 「学習比較」タブに移り、「学習方法」を「教師あり」、「探索の深さ」を「普通」、「正解列」を `target` にします。`target` はアヤメの品種を表す列です。
3. 「比較を実行」を押します。「速報」に選ばれた手法と保留評価の件数が出ます。
4. 「名前を付けて保存…」を押して、保存場所と名前を選びます。初期名は `iris_YYMMDD.xlsx` です。

![BP版の学習比較。Irisを読み込み、教師あり・普通・targetを選んで比較した後の速報と保存ボタン](images/bp-iris-comparison.png)

### Excelはここから読む

「まず読む」と「保留評価」を開きます。保留評価の「評価した行」が答え合わせをした件数です。その下に正解と誤分類の件数が並びます。この画面例ではSVMが選ばれ、保留30件はすべて正解でした。

候補を見比べるときは「教師あり」、図を見たいときは「評価グラフ」を開きます。別のCSVに切り替えたら、「入力データ」でファイル名と行・列数を確かめてから次の比較を始めます。

## 月次需要を3か月先まで予測する

1. `monthly-demand.csv` を開き、「時系列（Lite）」タブに移ります。
2. 「日時列」を `Date`、「数値列」を `Actual` にします。「何期先まで予測するか」を「3 期先まで」にします。
3. 「予測する」を押します。このCSVは月次なので、1期は1か月です。最後の実績は2025年12月で、予測期間は2026年1月から3月になります。
4. 予測値と予測区間が出たら、「名前を付けて保存…」からExcelを保存します。

![BP版の時系列Lite。DateとActualを指定し、月次需要を3期先まで予測した結果](images/bp-monthly-demand.png)

Excelの「時系列」では、過去の実績と予測の境目を見ます。「採用結果」には予測先ごとの方式と過去の評価件数があり、3期先の行を読むと3か月先の評価が分かります。この例では季節ナイーブが採用され、2026年3月1日の予測値は200件でした。

画面例はBP 0.1.3のソースをWindowsで実行したものです。予測方式や期間を細かく指定したいときは「時系列（詳細）」へ進めます。 [BP版の操作ガイド](../BP_DESKTOP.md) · [月次需要の比較ガイドと追加サンプル](https://github.com/okamasaya/DIY_AutoML/tree/main/data/samples/bp)
