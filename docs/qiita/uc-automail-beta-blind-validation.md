# UC_AutoMaiL β版の使い方とブラインド解析で見つかった改善点

機械学習モデルを比較し、評価値の不確かさや予測の誤差を確認できるPythonパッケージ **UC_AutoMaiL** を開発しています。旧名はDIY AutoMLです。

2026年12月20日にβ版 **0.4.1b4** をPyPIで公開しました。モデルのスコア、学習と評価の分割、保存された予測、評価区間をExcelや機械可読データで確認できることを重視しています。

CLIとPython APIでは、分類モデルの比較、時系列予測、状態推定・線形拘束などを扱えます。GUI版はWindows・macOS向けの別配布アプリとして提供しています。この記事ではPyPIから導入するCLI版を使用します。

β版では通常のテストに加えて、ChatGPTとClaudeに役割を分担してもらい、真値を伏せた状態で検証を行いました。この記事では、導入方法と、その検証で実際に見つかった問題を紹介します。

[GitHub](https://github.com/okamasaya/DIY_AutoML) · [β版の変更点・正式判定・既知の制限](https://github.com/okamasaya/DIY_AutoML/blob/main/PyPI/candidates/0.4.1b4/RELEASE_NOTES.md)

## 1. インストール

Python 3.12以降の仮想環境で実行します。

```sh
python -m pip install "uc-automail==0.4.1b4"
python -m pip check
uc-automail --version
```

バージョンは `UC_AutoMaiL 0.4.1b4` です。Python APIは次のように読み込めます。

```python
import uc_automail as uc_al
```

Parquet・DuckDBの入出力や追加の時系列モデルを利用する場合は、それぞれ必要な追加依存を導入します。

```sh
python -m pip install "uc-automail[storage]==0.4.1b4"
python -m pip install "uc-automail[forecast]==0.4.1b4"
```

TensorFlowを利用する `dl`・`dl-both` は、現在固定している依存バージョンのためPython 3.12・3.13を対象としています。

[PyPI](https://pypi.org/project/uc-automail/0.4.1b4/) · [導入と試用手順](https://github.com/okamasaya/DIY_AutoML/blob/main/PyPI/TRIAL.md)

[対応するソースタグ](https://github.com/okamasaya/DIY_AutoML/tree/v0.4.1b4) · [配布物のSHA-256](https://github.com/okamasaya/DIY_AutoML/blob/main/PyPI/candidates/0.4.1b4/release.json)

公開後にwheelとソース配布物を再取得し、正式判定時のSHA-256と一致することを確認しました。Windowsの新規Python 3.13.17環境へのインストール、`pip check`、スモークテストも通過しました。

## 2. Irisでデータの点検からExcelの報告まで試す

GitHubからサンプルを取得し、リポジトリのルートで実行します。

```sh
git clone https://github.com/okamasaya/DIY_AutoML.git
cd DIY_AutoML

uc-automail audit-data --csv data/reference/iris.csv --target target --output runs/qiita-beta/iris-audit
uc-automail select --csv data/reference/iris.csv --target target --progress both --output runs/qiita-beta/iris-selection
uc-automail report --run runs/qiita-beta/iris-selection --charts detail --output runs/qiita-beta/iris-report
```

点検されたデータ、モデル候補の比較、採用モデルの保留評価とその区間、進捗、予測値を確認できます。

| 確認するもの | 主な内容 |
| --- | --- |
| `iris-audit/report.xlsx` | 欠損、列・行の状態、重複など |
| `iris-selection/report.xlsx` | モデル候補、保留評価、評価区間 |
| `iris-selection/arrays.npz` | 分割や予測・ラベルなどの再検証用データ |
| `iris-selection/manifest.json` | 使用版、設定、各出力ファイルのハッシュ |
| `iris-report/report_with_figures.xlsx` | 図と評価結果をまとめたExcel |

β版では、このような結果の保存と確認に加え、誤った入力や不足した追加依存に対する情報の表示も改善しました。

今回のWindows・Python 3.13での実行例では、SVMが選ばれ、保留した30件中29件が正解でした。Irisでも同一の行と数値特徴の重複が各1件見つかり、警告が表示されました。重複が同じ観測の再送なのか、別々に測定した結果が偶然一致したのかを確認する手がかりになります。

[CLI版のチュートリアル](https://github.com/okamasaya/DIY_AutoML/blob/main/docs/tutorials/ds.md)

## 3. ブラインド検証で見つかった入力エラーを再現する

β版開発中に、実際に公開した受け入れテストのケースC04を使ってみます。特徴量の `測定メモ` に文字列が1行混在している合成データです。

```sh
uc-automail select --csv data/samples/uc_al/beta-acceptance-20261217/input/data/C04.csv --target 等級 --output runs/qiita-beta/C04
```

正式判定済み0.4.1b4のwheelで再実行したところ、次のメッセージが表示され、終了コードは2でした。

```text
Only numeric features are supported; check '測定メモ' (data row 40)
```

以前の開発版でもこの入力は拒否できていましたが、原因列が表示されず、トレースバックが出ていました。受け入れテスト全8件のうち、これと時系列の連続欠損・重複時刻を含む3件がFAILとなりました。

原因の分かるメッセージを表示することで、利用者は入力の修正へ進めるようになります。

[受け入れテストの入力・結果・正解資料・総評](https://github.com/okamasaya/DIY_AutoML/tree/main/data/samples/uc_al/beta-acceptance-20261217)

## 4. データの重複やリークをどう考えるか

現場を想定した別の合成データ28問では、同じ会員の反復記録や、予測時点より後に更新される列などを仕込みました。

加工前の入力を使ったモデルのF1が0.9を超えるケースもありました。独立データによる事後の近似比較では、スコアが大きく下がった事例がありました。この結果を受けて、β版では学習時にも重複・反復IDなどの警告を表示します。

また、同じ受け入れテストのC02ではロットID単位、C03では取得日時に基づく分割を指定できます。

```sh
uc-automail select --csv data/samples/uc_al/beta-acceptance-20261217/input/data/C02.csv --target 等級 --group-column ロットID --output runs/qiita-beta/C02

uc-automail select --csv data/samples/uc_al/beta-acceptance-20261217/input/data/C03.csv --target 等級 --time-column 取得日時 --output runs/qiita-beta/C03
```

同じ人やロットの情報が学習・評価の両側に分かれないようにする場合は、グループ分割を検討します。未来のデータを評価する場合は時刻順の分割を検討します。

0.4.1b4で両ケースを再実行し、保存結果の再検証も通過しました。C02では反復する48のIDが警告され、指定したロット単位の分割で評価されました。C03では時刻順の分割で点推定を評価します。時間依存を考慮した分類の評価区間は今後の課題です。

目的変数に由来する列や予測時点で利用できない列などのデータリークは、`audit-data`・`select` が自動検出する範囲に含まれていません。利用する特徴量の意味と取得時点は確認してください。

公開版0.4.1b4で行った第9回データの追加調査では、仕掛けのある問題のうちツール単体で解ける形式の10問中8問で答えが外れ、うち5問は警告が出ませんでした。利用者自身のデータ点検が重要であることを、β版のTech. Noteに記録しています。

[第9回データの0.4.1b4再実行明細（CSV）](https://github.com/okamasaya/DIY_AutoML/blob/main/docs/beta/data/round9-b4-rerun.csv)

利用列を明示したデータは `extract-data --columns` やPythonでの前処理を使って準備できます。

[第8・9回 履歴・業務データのブラインド検証総評](https://github.com/okamasaya/DIY_AutoML/blob/main/data/samples/uc_al/blind-round8-9-20261218/RESULTS.md)

## 5. どのような検証を行ったか

ChatGPTとClaudeの一方が観測データと参照値を作成し、もう一方が参照値を伏せた入力で解析します。回によって役割を交代させ、相手が苦手としそうな入力を含める敵対的テスト（adversarial testing）の考え方も取り入れました。

私は題材、検証開始、基準、鍵、改修と公開の判断を担当しました。データ作成から提出・採点までの手順は以下のように統一しています。

1. 入力、参照値、使用バージョンと採点条件を固定する。
2. 解析担当が入力の点検・実行結果、設定・ログを提出する。
3. 提出ZIPのSHA-256と固定時刻を照合し、真値を開封・採点する。
4. 相互に結果を確認し、改善候補を記録して改修する。
5. 採点済みの入力・参照値・結果・再現方法を公開する。

この方法では、同じデータを繰り返し使う回帰確認と、新しいデータに対する検証を使い分けます。

[公開用の検証ワークフローと記録のひな形](https://github.com/okamasaya/DIY_AutoML/blob/main/data/samples/uc_al/WORKFLOW.md)

## 6. 最終候補 0.4.1b4 の検証結果

ブラインド検証で得られた課題を改修した後、未使用シードを事前に固定し、別途正式な自動判定を行いました。正式自動判定はClaudeによる作成・採点です。

| 項目 | 結果 |
| --- | --- |
| 正式バッチ | 412ケース、FAIL 0件、WARN 3件 |
| 追加の改修確認 | FAIL 0件 |
| 追加依存のない環境での確認 | Python 3.12・3.13・3.14、計180条件 |
| 1ステップ予測区間の平均被覆 | forecast 96.5%、backtest 96.6% |

1ステップ予測区間の補正では、同じ118系列の補正前の被覆92.0%・91.7%に対し、補正後に96.5%・96.6%となりました。点予測の結果を保持し、区間を広げることで被覆を改善しています。

分類については、公称95%の評価区間が評価データの少ない条件でやや不足することがあります。正式判定3回と事後追加調査1回を合わせた860回の参考集計は以下のとおりです。

| 指標 | 被覆率（事後参考集計） |
| --- | ---: |
| F1 | 94.1% |
| Accuracy | 93.8% |
| Precision | 93.4% |
| Recall | 93.8% |

β版では、この制限をリリースノートに明記し、4指標の区間の補正を次版の課題としています。時間順分類の区間評価、少数クラス、時系列の水準・単位変化への対応にも課題が残っています。

今回の判定は合成データ中の試験条件についての結果です。実際の業務データを利用する際には、データの品質とモデル・評価条件の妥当性を確認してください。

[0.4.1b4の正式判定結果・対応状況](https://github.com/okamasaya/DIY_AutoML/blob/main/PyPI/candidates/0.4.1b4/RELEASE_NOTES.md)

## 7. 検証データと結果を公開しています

| 内容 | 公開資料 |
| --- | --- |
| 受け入れテスト8ケース | [分類・時系列・異常入力](https://github.com/okamasaya/DIY_AutoML/tree/main/data/samples/uc_al/beta-acceptance-20261217) |
| 第6・7回 | [オームの法則と追加ストレステスト](https://github.com/okamasaya/DIY_AutoML/tree/main/data/samples/uc_al/ohm-law-blind-20261218) |
| 第8・9回 | [近似拘束の校正と現場データの28問](https://github.com/okamasaya/DIY_AutoML/tree/main/data/samples/uc_al/blind-round8-9-20261218) |

ZIPのハッシュ、入力と参照値、提出結果、総評、再現方法を調べられるようにしました。元の解析結果の再採点と、β版での改修後の再実行をそれぞれ確認できます。

公開前の検証をまとめた論文（Letter、Full Paper、Tech. Note）は、日本語版・英語版を公式サイトから読めます。Full Paperには操作手順と使う前の12の確認項目を掲載しています。

- [β版の論文3種類・日英版・集計データ](https://github.com/okamasaya/DIY_AutoML/tree/main/docs/beta)
- [公式サイトの論文案内](https://ucautomail-creator.github.io/UC_AutoMaiL/#papers)

β版は、こうした検証を繰り返している開発途中のパッケージです。利用中に疑問や不具合を見つけた場合、次の情報をIssueで共有いただけると助かります。

- UC_AutoMaiL・Pythonのバージョン
- 実行したコマンド・主要な設定
- 期待した動作と実際の動作
- 可能であれば再現に必要な小さな合成データ

[公式サイト](https://ucautomail-creator.github.io/UC_AutoMaiL/) · [GitHub Issues](https://github.com/okamasaya/DIY_AutoML/issues)
