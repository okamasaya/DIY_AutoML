# UC_AutoMaiL 0.4.1a3 リリースノート

2026年12月3日に本番PyPIで公開したα版です。Python 3.12以降で `uc_automail` として使えます。 [PyPIの公開ページ](https://pypi.org/project/uc-automail/0.4.1a3/) · [前回の公開版](https://pypi.org/project/uc-automail/0.4.1a2/)

## 変更点

- `impute-series` で、実測に挟まれた短い欠損を線形、PCHIP、回帰で補完できます。準備済みCSVと、実測・補完・未解決の区別を記録したExcelを出力します。
- `forecast-horizons` は補完の実行結果を読み込み、実測した評価対象でモデルを比較します。補完した観測枠はExcelに残ります。
- `forecast-markov` で、観測済みのカテゴリ状態の遷移から、指定した期数先の状態確率を推定できます。時系列順の保留データで、直前の状態が継続する予測と比較します。
- `trading-calendar` を追加すると、`--calendar XTKS` で東京証券取引所の取引日を使えます。休場日と欠けた取引日を区別します。

[時系列機能の入出力と操作例](../../../docs/SERIES_FORECAST.md)

## 配布物の確認

wheelとソース配布物を別々のWindowsの新規Python 3.13環境に入れ、公開API、EKF、IrisのExcelレポート、時系列予測を確認しました。両ファイルは `twine check --strict` を通過し、収録したPythonモジュール103個とMITライセンスをビルド元と照合しました。 [wheel](uc_automail-0.4.1a3-py3-none-any.whl) · [ソース配布物](uc_automail-0.4.1a3.tar.gz) · [SHA-256と検証記録](release.json)

本番PyPIから両ファイルを取得し、このディレクトリに収録した配布物とSHA-256が一致することを確認しました。

## インストールと動作確認

使用先のPython環境を有効にして、配布版を指定してインストールします。

```sh
python -m pip install "uc-automail==0.4.1a3"
python -m uc_automail --version
python -c "import uc_automail; print(uc_automail.__file__)"
```
