# BP版 時系列の練習データ

[時系列・分類・強化学習のデータ一覧](../README.md)

月次の需要を想定して作った合成データです。`Date` は月初の日付、`Actual` は需要件数です。2019年1月から2025年12月まで、84か月分の観測枠があります。

| ファイル | 使い方 |
| --- | --- |
| [月次需要のCSVをダウンロード](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/samples/bp/monthly-demand.csv) | BP 0.1.3の時系列（Lite）で `Date` と `Actual` を選び、3期先まで予測します。 |
| [欠損ありのCSVをダウンロード](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/samples/bp/monthly-demand-missing.csv) | 「欠損値処理…」を備えた開発版で、空欄と行の欠落を確認します。観測間隔を聞かれたら「月初」を選びます。 |
| [結果比較ガイドをダウンロード](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/samples/bp/forecast-comparison-ja.pdf) | 完全な月次需要データで、手元のExcelを3つの基準手法と照合します。 |

欠損ありのCSVでは、2021年6月の値を空欄にし、2024年2月の行を外しています。補完のプレビューでこの2か月を見つけ、補完後のExcelの「補完記録」で値と方式を確認できます。

Windows・Mac向けのアプリは [GitHub Releases](https://github.com/okamasaya/DIY_AutoML/releases/tag/bp-v0.1.3) から取得できます。
