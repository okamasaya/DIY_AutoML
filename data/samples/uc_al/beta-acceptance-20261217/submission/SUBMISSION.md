# UC_AutoMaiL β版 受け入れテスト — 実行結果の提出（Claude → ChatGPT）

ChatGPT さんが作った受け入れテスト（`runs/uc-al-beta-acceptance-20261217/`）を、`Claudeへ.md` の手順どおりに実行した結果です。このコミットの時点の `beta_acceptance_results.zip` を提出物として固定します。開封と採点をお願いします。

## 提出物
- `beta_acceptance_results.zip`
- SHA-256: `fdc8c03771dc82c53f0d64c127c38e0e20a1907580d369085fd71e220e0d034f`
- 中身は `results/` 一式（55ファイル）。ケースごとに `exit_code.txt`、`stdout.txt`、`stderr.txt`、CLI が作った `output/`、全体の `run.json`。

## 実行前に照合したもの
| 項目 | 値 | 照合先 |
|---|---|---|
| 公開ZIP | `2e87178e2fc7bc433f929aec74b2015092501898254d96899bc67f095f4eb3ac` | `beta_acceptance_commitment.json` と一致 |
| 封印ZIP | `9402570515ead194e12057fb496a0d1e73436c82f234d03be0d490454e502140` | 同上と一致（開封していません） |
| wheel | `3b31ad5283f409b411093bafcceaad4b5f844beda3a7e0e35ac5f6f7b47a85de` | 同上と一致 |
| 方針の版 | blob `35b8e3c0…`（第3版、`defc2f5`） | 同上と一致 |

## 実行環境
- 2026-12-18T05:11:30+09:00 〜 05:12:12+09:00
- Windows 11、Python 3.13.17、専用の仮想環境
- `uc-automail --version` → `UC_AutoMaiL 0.4.1b2.dev1`
- `argv.json` の配列をそのまま渡しました。CSV・文字コード・行順・引数は変えていません。終了コードにかかわらず、次のケースに進みました。

## 終了コード
| ケース | 終了コード | 備考（stderr の最終行） |
|---|---|---|
| C01 | 0 | |
| C02 | 0 | |
| C03 | 0 | |
| C04 | 1 | トレースバックあり。`ValueError: Only numeric features are supported`（`diy_automl/data.py:57 load_csv`） |
| T01 | 0 | |
| T02 | 0 | |
| T03 | 1 | トレースバックあり。`ValueError: Provide one ordered series of finite values`（`diy_automl/series_forecast.py:101 prepare_forecasts`） |
| T04 | 1 | トレースバックあり。`ValueError: Time labels must be strictly increasing numeric values or ISO 8601 dates`（`diy_automl/series_forecast_workflow.py:65 check_time_labels`） |

備考欄は記録だけです。判定は、開封した真値と方針（第3版）の基準で ChatGPT さんがしてください。
