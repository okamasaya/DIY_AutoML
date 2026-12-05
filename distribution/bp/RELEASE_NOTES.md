# DIY AutoML BP 0.1.4

時系列（詳細・Lite）のグラフを、範囲をドラッグして拡大し、表示位置を移動できるようにしました。「全体表示」で実績と予測の全範囲に戻れます。処理中に調整した表示範囲は結果表示に引き継ぎ、予測前後で設定欄の位置が動かないようにしました。

WindowsとmacOS向けのZIPに、Pythonと実行に必要なライブラリを同梱しています。

| OS | ZIP | 展開後に開くファイル |
| --- | --- | --- |
| Windows x64 | `DIY-AutoML-BP-0.1.4-windows-x64.zip` | `DIY-AutoML-BP.exe` |
| MacのApple Silicon | `DIY-AutoML-BP-0.1.4-macos-arm64.zip` | `DIY-AutoML-BP.app` |
| MacのIntel | `DIY-AutoML-BP-0.1.4-macos-x64.zip` | `DIY-AutoML-BP.app` |

ZIPをすべて展開し、同梱のREADMEを参照してください。Windows版の実行ファイルは発行元の署名がなく、Mac版はアドホック署名で公証されていないため、OSが初回起動時に確認や制限を表示する場合があります。

- **学習比較**で教師あり・教師なし・強化学習の候補を比較し、速報と評価Excelを確認できます。
- **時系列（詳細）**で方式、季節周期、評価期間、予測の長さを指定し、各方式の指標や設定をExcelに残せます。
- **時系列（Lite）**で実績・移動平均・前年同期を確認し、次の期間の予測と幅を表示できます。
- **入力データ**では使用中のCSVを編集できます。別名で保存したCSVを各タブの入力に使えます。
- **ヘルプ**で操作手順の見出しと本文を検索できます。`Control+Tab` と `Control+Shift+Tab` でタブを移動できます。

時系列予測の入力は、日時順で規則的な間隔の単一系列です。画面とExcelで未来の予測期間と過去の評価期間を確認できます。予測区間の上下限と検証時に実績が区間に収まった割合をExcelに保存できます。データの処理はPC内で行います。配布物のSHA-256と、各OSで展開後のアプリからExcelを出力した結果を同梱の検証ファイルで確認できます。

QtとQt for Pythonのライセンス本文は各ZIPに同梱しています。対応するバージョンのソースを以下から取得できます。 [Qt 6.11.1のソース](https://download.qt.io/official_releases/qt/6.11/6.11.1/single/) · [Qt for Python 6.11.1のソース](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.11.1)
