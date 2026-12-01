# PyPI版のUC_AutoMaiL 0.4.1a2でIrisを分類し、図付きExcelを作る

DIY_AutoMLとして開発してきたPythonパッケージ **UC_AutoMaiL** のα版 `0.4.1a2` を本番PyPIに公開しました。この記事ではWindows PowerShellで公開版を導入し、IrisのCSV点検から、5つの分類モデルの比較と図付きExcelの出力までを試します。 [UC_AutoMaiL 0.4.1a2の公開ページ](https://pypi.org/project/uc-automail/0.4.1a2/)

## 1. PyPIから導入する

Python 3.12以降が入ったPCで、空の作業フォルダーを開きます。以降は仮想環境のPythonを直接指定します。

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install 'uc-automail==0.4.1a2'
& $python -m pip check
& $python -m uc_automail --version
```

最後の行で `UC_AutoMaiL 0.4.1a2` と表示されます。`pip` で指定する配布名は `uc-automail` です。Pythonのコードでは `import uc_automail as uc_al` と書きます。 [公開APIの使用例](https://github.com/okamasaya/DIY_AutoML/blob/426710f5cf8633c34feb43c15a7c91cad75b0699/PyPI/README.pypi.md)

## 2. IrisのCSVを点検してモデルを比較する

公開元リポジトリから、検証に使ったIrisのCSVを取得します。150行あり、4列の計測値から、`target` 列にある3種類のラベルを予測します。

```powershell
$iris = 'https://raw.githubusercontent.com/okamasaya/DIY_AutoML/426710f5cf8633c34feb43c15a7c91cad75b0699/data/reference/iris.csv'
Invoke-WebRequest -Uri $iris -OutFile 'iris.csv'

& $python -m uc_automail audit-data --csv iris.csv --target target --output runs/iris-audit
& $python -m uc_automail select --csv iris.csv --target target --progress both --output runs/iris-selection
& $python -m uc_automail report --run runs/iris-selection --charts detail --output runs/iris-report
```

`audit-data` は欠損・重複・クラス件数を点検します。`select` は学習側の5分割で候補を比べ、選んだ1モデルを保留行で評価します。同じ手順を再実行する場合は、各 `--output` に新しいフォルダー名を使い、`--run` にもその回の選定結果の場所を指定します。 [公開版の試用手順](https://github.com/okamasaya/DIY_AutoML/blob/426710f5cf8633c34feb43c15a7c91cad75b0699/PyPI/TRIAL.md)

## 3. Excelで選定結果と保留評価を見る

`runs/iris-report/report_with_figures.xlsx` を開きます。この手順をWindowsのPython 3.13.17で実行すると、SVMが選ばれ、保留30件中29件が正解でした。保留macro F1は約0.967で、図は4点出力されました。

| シート | 確認する内容 |
| --- | --- |
| `SL_CV_Mean` | 学習側の5分割で比べた各候補の成績 |
| `SL_Test` | 選定したモデルの保留成績 |
| `SL_Test_Intervals` | 学習済みモデルを固定して求めた保留成績の区間 |
| `Progress` | モデル比較と選定の進捗 |

まず `SL_CV_Mean` と `SL_Test` を続けて読むと、どの成績でモデルを選び、何件で最後に確認したかを追えます。 [分類の評価設計と条件付き区間](https://zenn.dev/okamasaya/articles/diy-automl-ds-uncertainty)
