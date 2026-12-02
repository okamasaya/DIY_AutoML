# DIY AutoML BP 0.1.3

東証の日足を、取引日単位で予測できるようにしました。「日付の扱い」で「東証の取引日（日足）」を選ぶと、土日・祝日・年末年始の休場日を飛ばして予測します。期間内の取引日にデータの欠けがあれば、該当日を表示します。WindowsとmacOS向けのZIPに、Pythonと実行に必要なライブラリを同梱しています。

| OS | ZIP | 展開後に開くファイル |
| --- | --- | --- |
| Windows x64 | `DIY-AutoML-BP-0.1.3-windows-x64.zip` | `DIY-AutoML-BP.exe` |
| MacのApple Silicon | `DIY-AutoML-BP-0.1.3-macos-arm64.zip` | `DIY-AutoML-BP.app` |
| MacのIntel | `DIY-AutoML-BP-0.1.3-macos-x64.zip` | `DIY-AutoML-BP.app` |

ZIPをすべて展開し、同梱のREADMEを参照してください。Windows版の実行ファイルは発行元の署名がなく、Mac版はアドホック署名で公証されていないため、OSが初回起動時に確認や制限を表示する場合があります。

- **学習比較**で教師あり・教師なし・強化学習の候補を比較し、速報と評価Excelを確認できます。
- **時系列（詳細）**で方式、季節周期、評価期間、予測の長さを指定し、各方式の指標や設定をExcelに残せます。
- **時系列（Lite）**で実績・移動平均・前年同期を確認し、次の期間の予測と幅を表示できます。
- **入力データ**では使用中のCSVを編集できます。別名で保存したCSVを各タブの入力に使えます。
- **ヘルプ**で操作手順の見出しと本文を検索できます。`Control+Tab` と `Control+Shift+Tab` でタブを移動できます。

時系列予測の入力は、日時順で規則的な間隔の単一系列です。画面とExcelで未来の予測期間と過去の評価期間を確認できます。予測区間の上下限と検証時に実績が区間に収まった割合をExcelに保存できます。データの処理はPC内で行います。配布物のSHA-256と、各OSで展開後のアプリからExcelを出力した結果を同梱の検証ファイルで確認できます。

QtとQt for Pythonのライセンス本文は各ZIPに同梱しています。対応するバージョンのソースを以下から取得できます。 [Qt 6.11.1のソース](https://download.qt.io/official_releases/qt/6.11/6.11.1/single/) · [Qt for Python 6.11.1のソース](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.11.1)
