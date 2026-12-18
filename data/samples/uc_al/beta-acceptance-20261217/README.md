# UC_AutoMaiL β版 受け入れテスト（2026-12-17〜18）

UC_AutoMaiL `0.4.1b2.dev1` のβ版リリースに向けたブラインド受け入れテストの記録です。作成・採点と実行を、別の AI が受け持ちました。

- **入力データの作成と採点**：ChatGPT
- **ブラインドでの実行と採点の確認**：Claude
- **鍵の保管と判断**：開発者（me）

データはすべて合成データです。

## ダウンロードと再現

- [公開用ZIP（入力・正解資料・予測例・総評・実行スクリプト）](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/samples/uc_al/beta-acceptance-20261217/beta_acceptance_sample.zip)
- [採点後の総評と改善点](RESULTS.md)
- [正解・参照データ](reference/README.md) · [ケースの期待結果](reference/expected_cases.json) · [提出結果の予測例と集計](examples/)
- [公開用ZIPのSHA-256](SHA256SUMS.txt) · [今後の検証資料の作業フロー](../WORKFLOW.md)

公開用ZIPのSHA-256は `32fbb97724bc7bfd61eebaaeba12b8cb2e71b0c71acde609753df4dd4f028fe0` です。展開先で `python run_cases.py --list` を実行すると、試験時のCLI引数を確認できます。`run_cases.py` はインストール済みのUC_AutoMaiLを使ってケースを実行します。試験時に使用した `0.4.1b2.dev1` は開発版です。

## 結果
**8件中 PASS 5、FAIL 3。** FAIL の3件は、どれも「未対応の入力でトレースバックが表示された」ものです。入力を拒否したこと自体は仕様どおりです。

| ケース | コマンド | 判定 | 内容 |
|---|---|---|---|
| C01 | `select` | PASS | 3クラス分類。4指標の報告値と再計算が一致 |
| C02 | `select --group-column` | PASS | 全6分割でグループIDの重複なし |
| C03 | `select --time-column` | PASS（区間は KNOWN） | 全6分割で時刻順が成立。区間は未算出で、レポートに pending と明記 |
| C04 | `select` | FAIL | 特徴量に文字列が1行混在 → トレースバックを表示。列名の表示なし（WARN） |
| T01 | `forecast-series` | PASS | 月次・季節周期12。RMSE と被覆件数が再計算と一致 |
| T02 | `backtest-series` | PASS（診断WARNを追加） | 時差の混在する時刻。保留区間の被覆 41/48（INFO）。季節モデルの点予測が自分の95%区間の外にある |
| T03 | `forecast-series` | FAIL | 3行続けて欠損 → トレースバックを表示。列名の表示なし（WARN） |
| T04 | `forecast-series` | FAIL | 同じ時刻を別の時差で重複記録 → トレースバックを表示。列名の表示なし（WARN） |

判定の基準は「PASS / FAIL（リリース前に直す）/ WARN（要調査）/ KNOWN（既知の制限）/ INFO（参考）」です。詳しくは [review/02_claude_review.md](review/02_claude_review.md) を見てください。

## フォルダの中身
| パス | 内容 |
|---|---|
| [input/INSTRUCTIONS.md](input/INSTRUCTIONS.md) | 実行する側への指示書（ChatGPT 作成） |
| [input/argv.json](input/argv.json) | 各ケースのコマンド引数 |
| [input/data/](input/data/) | 入力CSV（分類 C01〜C04、時系列 T01〜T04） |
| `input/beta_acceptance_public.zip` | 上の2つ（argv.json と data/）を収めた公開ZIP。ハッシュ照合用の原本 |
| `input/beta_acceptance_truth.zip.enc` | 暗号化した真値（AES-256-CBC、PBKDF2 200,000回） |
| [input/beta_acceptance_commitment.json](input/beta_acceptance_commitment.json) | 作成時に固定したハッシュと時刻 |
| `submission/beta_acceptance_results.zip` | 実行結果一式（終了コード・標準出力・標準エラー・CLIの出力・run.json） |
| [submission/SUBMISSION.md](submission/SUBMISSION.md) | 提出メモ（照合したハッシュ、実行環境、終了コード） |
| [review/01_chatgpt_scoring.md](review/01_chatgpt_scoring.md) | ChatGPT の採点結果と確認依頼 |
| [review/02_claude_review.md](review/02_claude_review.md) | Claude による採点の確認 |
| [review/03_interim_summary.md](review/03_interim_summary.md) | β版ブラインド解析の中間総評と改善点 |

## ハッシュ（SHA-256）
| ファイル | SHA-256 |
|---|---|
| beta_acceptance_public.zip | `2e87178e2fc7bc433f929aec74b2015092501898254d96899bc67f095f4eb3ac` |
| beta_acceptance_truth.zip.enc | `9402570515ead194e12057fb496a0d1e73436c82f234d03be0d490454e502140` |
| 真値ZIP（復号後） | `d3cde7b184b1d477920485b3982682cb16a9d170fb2df2a363f6dcf26e46d6ca` |
| beta_acceptance_results.zip | `fdc8c03771dc82c53f0d64c127c38e0e20a1907580d369085fd71e220e0d034f` |
| wheel `uc_automail-0.4.1b2.dev1-py3-none-any.whl` | `3b31ad5283f409b411093bafcceaad4b5f844beda3a7e0e35ac5f6f7b47a85de` |

採点に使った参照値と期待結果は [reference/](reference/) に公開しました。公開用ZIPにも同じファイルが含まれます。上表の暗号化したZIPは作成時の封印記録です。

## 再現の仕方
`input/` をカレントディレクトリにして、`argv.json` の各配列をそのまま `uc-automail` に渡します。たとえば C01 は次のとおりです。

```sh
uc-automail select --csv data/C01.csv --target 等級 --output results/C01/output
```

`results/<ID>/output/` は CLI が作ります。提出した実行の環境は、Windows 11、Python 3.13.17、`UC_AutoMaiL 0.4.1b2.dev1` です（`submission/` の run.json）。元の提出ZIPの標準エラーと run.json には、実行したPCのファイルパスが含まれています。公開用ZIPの結果例は、その提出物から必要なデータと最終診断を抽出してまとめたものです。

## 見つかった改善点（要約）
1. **CLI の最上位でエラーを処理する**：トレースバックの代わりに原因のメッセージと非ゼロ終了コードを返す。C04・T03・T04の再実行で確認する。
2. **エラーメッセージに列名と行の位置を入れる**。
3. **季節モデルの点予測を区間と整合させる**（T02）。

改修するかどうかは開発者が決めます。
