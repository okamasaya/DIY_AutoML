# サルでも使えるUC_AutoMaiL(Which Even Monkeys Can Use)

**CLI版（旧DS版） · コマンドラインとPython APIではじめる**

Irisを分類して図付きExcelを開きます。同じ手順で自分のCSVを使う前に、どの列を指定し、結果のどこを読むか確かめましょう。後半では、月次需要を3か月先まで予測します。 [GUI版のチュートリアル](bp.md)

## 準備

Python 3.12以降を使います。空の作業フォルダーを作り、2つのCSVをそこに保存してください。

- [IrisのCSVをダウンロード](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/reference/iris.csv)（`iris.csv`）
- [月次需要のCSVをダウンロード](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/samples/bp/monthly-demand.csv)（`monthly-demand.csv`）

CSVがブラウザーに表示されたときは、上に示したファイル名で保存してください。そのフォルダーで仮想環境を作り、公開版 `0.4.1a3` を入れます。 [PyPIの公開ページ](https://pypi.org/project/uc-automail/0.4.1a3/)

**Windows（PowerShell）**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install "uc-automail==0.4.1a3"
```

Windowsで `py` が使えない環境では、最初の行を `python -m venv .venv` に置き換えます。

**macOS・Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install "uc-automail==0.4.1a3"
```

## Irisを分類してExcelを作る

IrisのCSVには花の寸法が4列と、品種を表す正解列 `target` があります。次を `iris_demo.py` として保存します。

```python
import uc_automail as uc_al

run = uc_al.select_csv("iris.csv", "target", "iris-run")
report = uc_al.render_excel_report(run, "iris-report")
print(report / "report_with_figures.xlsx")
```

Windowsでは `.\.venv\Scripts\python.exe iris_demo.py`、macOS・Linuxでは `.venv/bin/python iris_demo.py` を実行します。

### Excelはここから読む

`iris-report/report_with_figures.xlsx` を開きます。今回の実行例ではSVMが選ばれ、保留した30件のうち29件が正解でした。

| シート | 読むところ |
| --- | --- |
| `SL_CV_Mean` | 学習側で比べた各候補の成績。どの候補が選ばれたかを見ます。 |
| `SL_Test` | 選定したモデルを、最後に取り置いた行で採点した結果です。混同行列の図で誤分類も確認できます。 |
| `SL_Test_Intervals` | 学習済みモデルを固定して、保留行を再標本化して求めたスコアの区間です。 |

もう一度実行するときは、コードの `iris-run` と `iris-report` を、それぞれ未使用のフォルダー名に変えてください。自分のCSVで試すときは、`iris.csv` をそのファイル名に、`target` を自分の正解列の名前に変えます。

## 月次需要を3か月先まで予測する

`monthly-demand.csv` の `Date` は月初の日付、`Actual` は需要件数です。次を `demand_demo.py` として同じフォルダーに保存します。

```python
import uc_automail as uc_al

report = uc_al.forecast_horizons_csv(
    "monthly-demand.csv",
    "demand-report",
    time_column="Date",
    value_column="Actual",
    horizons=(1, 3),
    models=("seasonal", "ses"),
    season_length=12,
)
print(report / "report.xlsx")
```

Windowsでは `.\.venv\Scripts\python.exe demand_demo.py`、macOS・Linuxでは `.venv/bin/python demand_demo.py` を実行します。

`demand-report/report.xlsx` の `Next_Forecast` で、`Selected` が `TRUE` の行を見ます。今回の実行では季節ナイーブが選ばれ、最後の観測月から3か月先の予測値は200件でした。`Scores` で過去の実測に対する誤差と評価件数を、`Forecasts` で答え合わせの対象を確認できます。

月次なので1期は1か月、季節周期の `12` は1年分です。`horizons=(1, 3)` は1か月先と3か月先を指定する設定です。

もう一度試すときは `demand-report` を未使用の名前に変えます。日付の行が抜けているデータや値が空欄のデータを扱うときは、時系列ガイドの欠損補完の手順へ進んでください。 [データ点検](../DATA_AUDIT.md) · [評価値の不確かさ](../METRIC_UNCERTAINTY_GUIDE.md) · [時系列の予測と欠損補完](../SERIES_FORECAST.md)
