# Qiitaに投稿する原稿と図

## β版公開時の原稿（2026年12月20日）

| 原稿 | タグ候補 | 検証の記録 |
| --- | --- | --- |
| [UC_AutoMaiL β版の使い方とブラインド解析で見つかった改善点](uc-automail-beta-blind-validation.md) | `Python` `機械学習` `AutoML` `テスト` `OSS` | [正式判定・既知の制限](../../PyPI/candidates/0.4.1b4/RELEASE_NOTES.md) · [公開検証サンプル](../../data/samples/uc_al/README.md) |

対応するZenn原稿は[ChatGPTとClaudeによるブラインド検証](../../articles/diy-automl-beta-blind-validation.md)です。2026年12月20日のPyPI公開・取得確認、および[β版論文の日英版](../beta/README.md)へのリンクを反映しました。

## 2026年12月12日の下書き

| 原稿 | タグ候補 | 検証の記録 |
| --- | --- | --- |
| [Pythonでクォータニオンから座標と共分散を変換する](uc-automail-quaternion-coordinate-transform.md) | `Python` `クォータニオン` `座標変換` `SciPy` `ROOT` | [ROOTとの座標変換・SVDの照合結果](../../experiments/root_crosscheck/debian-20261212.json) |
| [UC_AutoMaiL GUIで月次のCSVを3か月先まで予測する](uc-automail-gui-monthly-forecast-excel.md) | `時系列解析` `Excel` `Qt` `Python` | [GUI版の使い方](../BP_DESKTOP.md) · [Windowsでの計測結果](../../experiments/bp_preview_resources/gui-0.1.5-windows-20261212.json) |

GUI編の原稿は、GitHubのコミットを固定した画像URLを使います。 [元の画面PNG](images/gui-015-monthly-lite.png) [Qiitaの画像アップロード手順](https://help.qiita.com/ja/articles/qiita-image-upload)

## α版の原稿

| 投稿順 | 原稿 | タグ候補 |
| --- | --- | --- |
| 1 | [紹介編](uc-automail-alpha-introduction.md) — 開発の目的、α版の機能、評価の不確かさ | `Python` `機械学習` `AutoML` `OSS` |
| 2 | [使い方編](uc-automail-alpha-iris-excel.md) — IrisのCSV化、分類、図付きExcelの確認 | `Python` `機械学習` `scikit-learn` `AutoML` `Excel` |
| 3 | [比較編](uc-automail-iris-voyager-comparison.md) — IrisとVoyager 1でAutoGluon・H2Oと比較 | `Python` `AutoML` `時系列解析` `カルマンフィルタ` `機械学習` |
| 4 | [主要関数と引数のリファレンス](uc-automail-python-api-reference.md) — 分類、整合性診断、Voyager 1のEKF実行例 | `Python` `AutoML` `カルマンフィルタ` `機械学習` |

Qiitaでのパッケージ表記は `UC_AutoMaiL`、Pythonでの読み込みは `import uc_automail as uc_al` とします。開発名とZenn・Dev Communityの記事名には `DIY_AutoML` を使います。 [TestPyPIで配布しているα版](https://test.pypi.org/project/uc-automail/0.4.1a0/) · [Qiitaのタグ設定](https://help.qiita.com/ja/articles/qiita-tag)

## 投稿前の確認

初回は紹介編、使い方編、比較編の順に投稿し、第4稿のリファレンスは後続に回します。コード例の対象はTestPyPIから取得できる `0.4.1a0` です。

- [ ] `0.4.1a1` の試験配布と再取得確認が済んだら、EKFの1ステップ処理と制御入力を第4稿に追記する。

## Qiitaエディタへの転記

1. 原稿の先頭見出しをタイトル欄に入れ、次の段落から末尾までを本文欄に貼り付けます。 [Qiitaの記事投稿手順](https://help.qiita.com/ja/articles/qiita-post)
2. 使い方編の混同行列と比較編のVoyager 1の分割図には、GitHubのコミットを固定した画像URLを使います。Qiitaに画像をアップロードする場合は、原稿の画像URLを差し替えます。 [混同行列のPNG](images/iris-holdout-confusion.png) · [Voyager 1の分割図のPNG](images/voyager-horizons-split.png) · [Qiitaの画像アップロード手順](https://help.qiita.com/ja/articles/qiita-image-upload)
3. 公開URLが揃ったら、関連記事として相互リンクを追加します。公式サイトの公開URLが決まったら、各記事からも案内します。

## 実行結果

使い方編のスクリプトは、WindowsのPython 3.12.16と3.13.17で、TestPyPIの `0.4.1a0` を使って実行しました。scikit-learnはいずれも1.9.1です。両環境でSVMが選ばれ、保留30件中29件正解、macro F1は0.967で、図4点付きのExcelが出力されました。

掲載する混同行列はPython 3.13.17で作成した `SL_Test` の図です。元のExcelは作業端末の `PyPI/runs/qiita-iris-20261127T131534687Z/runs/iris-20261127-221620-899467/report/report_with_figures.xlsx` にあります。

比較編のIrisは、開発版 `0.4.0a7` の共通保留30件での比較に基づきます。保存済みの行番号、正解、予測から採点と区間を照合しました。 [AutoGluon比較記録](../../experiments/autogluon_sl_crosscheck/README.md) · [H2O比較記録](../../experiments/h2o_sl_crosscheck/README.md)

比較編のVoyager 1は、JPL Horizonsの公開軌道を参照位置とし、模擬観測を入力した追加実験です。公開軌道の座標から参照位置を再計算し、保留44時点の位置RMSEと予測楕円の内外を照合しました。 [再実行手順](../../experiments/voyager_crosscheck/README.md#jpl-horizonsの公開軌道を参照した比較) · [数値と取得条件](../../experiments/voyager_crosscheck/horizons-results.json)

第4稿のコード例は、TestPyPIの `0.4.1a0` を導入したWindowsのPython 3.12.16と3.13.17で実行しました。Irisは保留30件中29件正解で図付きExcelを出力し、一次元モデルでは欠測時の推定、観測ペア数、NEESを確認しました。Voyager 1はJPLから軌道を再取得し、両環境で比較実験の通常条件と同じ位置RMSE 884,611 km、予測楕円の被覆0/44時点を再現しました。
