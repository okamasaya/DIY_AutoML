# BPデスクトップ

配布ZIPは [GitHub Releases](https://github.com/okamasaya/DIY_AutoML/releases) で管理します。Windows x64、MacのApple Silicon、MacのIntelに対応するZIPを選び、フォルダーごと展開してから、Windowsでは `DIY-AutoML-BP.exe`、Macでは `DIY-AutoML-BP.app` を開きます。

## 開発環境から起動する

Python 3.12以降の仮想環境で、リポジトリのルートから起動します。`--csv` を指定すると初めに読み込むCSVを選べます。

```sh
python -m pip install -e ".[bp-desktop]"
python -m uc_automail bp-desktop
```

上部の入力欄にCSVをドロップするか、ファイルを選びます。UTF-8（BOM付き・なし）とShift_JIS系（WindowsのCP932）を自動判定します。学習比較では、学習方法に応じて正解列や強化学習の環境CSVを選びます。時系列の2タブでは、同じCSV・日時列・数値列・単位を使います。タブを切り替えると、それぞれの設定と実行済みの結果が表示されます。

| タブ | 操作 |
| --- | --- |
| 学習比較 | 学習方法と探索の深さを選び、比較を実行します。速報とグラフ付きExcelで結果を確認できます。 |
| 時系列（詳細） | 比較する方式を個別または「全部」で指定します。季節周期、移動平均の窓幅、予測の長さを指定できます。評価の開始・終了にはCSVに記載された日時を入力します。開始が空欄なら評価期間を自動で選び、終了が空欄ならCSVの最新日時まで使います。 |
| 時系列（Lite） | 「推移を見る」で実績、移動平均、比較可能な前期と前年同期を表示します。「予測する」では直近値、季節ナイーブ、単純指数平滑を比較します。 |

時系列は日時順に並んだ単一系列を使用します。予測には規則的な観測間隔が必要です。月次・週次・日次などでは間隔から季節周期の候補を決めます。例として、月次は12観測、日次は7観測を1周期とします。詳細では季節周期を上書きできます。同じ予測先では全候補を共通の起点で評価し、方式の選定は評価期間より前の観測だけで行います。予測の幅は、その起点までに結果が分かった予測の誤差を使い、予測値の上下に表示します。 [DS版の評価条件](SERIES_FORECAST.md)

「名前を付けて保存」で、`入力ファイル名_YYMMDD.xlsx` を初期名として保存できます。「時系列」シートには実績の表とグラフ、予測した場合は予測と予測区間が入ります。詳細タブのExcelには方式別の誤差や候補設定、データ不足・収束失敗などの理由も入ります。

## 配布ZIPを検証する

各対象OSのPython 3.13環境で、開発コマンドとは別の仮想環境を作って実行します。

```sh
python -m pip install --only-binary=:all: -r requirements-bp-release.txt
python -m pip install --no-build-isolation --no-deps .
python scripts/build_bp_release.py --output dist/bp --work-dir runs/bp-package
```

ビルド用スクリプトはZIPを展開して、同梱の実行ファイルで学習比較・Liteの推移と予測・詳細の予測を起動し、グラフ付きExcelを確認します。作り直す場合は作業先と成果物の出力先を変えます。GitHub Actionsは3つの対象OSの結果が揃うと、ZIP・検証JSON・SHA-256を同じGitコミットに紐づくリリース下書きへ登録します。 [ビルドワークフロー](../.github/workflows/bp-release.yml)
