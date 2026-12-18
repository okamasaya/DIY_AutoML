# UC_AutoMaiL 第8回・第9回　近似拘束のτと現場データの28問

2026年12月18日実施。対象は UC_AutoMaiL 0.4.1b2.dev1 の開発版。全データは合成です。作成・評価はClaude、解析はChatGPT、公開判断は開発者（me）が担当しました。

## ダウンロード

| 回 | テーマ | 規模 | 公開用ZIP |
| --- | --- | --- | --- |
| 第8回 | 近似拘束のτの決め方 | 2,880試行×4方式、校正659件 | [ダウンロード](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/samples/uc_al/blind-round8-9-20261218/round8_tau_strata_sample.zip) |
| 第9回 | ビジネス系・現場データ28問 | 解約予測、プラン比較、売上予測、注文金額 | [ダウンロード](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/main/data/samples/uc_al/blind-round8-9-20261218/round9_field_questions_sample.zip) |

- [両回の総評と相互確認後の改善順位](RESULTS.md)
- [第8回の採点結果と評価](round8/BLIND8_REVIEW.md) · [ChatGPTの確認](round8/ChatGPT_review_round8.md)
- [第9回の採点結果と評価](round9/BLIND9_REVIEW.md) · [ChatGPTの確認](round9/ChatGPT_review_round9.md)
- [ZIPのSHA-256](SHA256SUMS.txt) · [提出・受領・開封の固定記録](FIXED_RECORDS.json) · [検証資料の作成・公開フロー](../WORKFLOW.md)

各ZIPに解析前の入力ZIP、固定された提出ZIPの原本、採点用真値、採点結果、採点コード、再現手順を収録しました。第9回のnewの正解ラベルも含みます。

## 結果の概要

第8回では全11,520行の推定が成功し、区分ごとのτによる電圧のInterval Scoreが改善しました。電流の全体差は確定できませんでした。電圧の改善の82.8%が未申告の電圧計偏りの条件に由来する点も含め、区分別の校正と物理モデルの適用範囲を検証した結果です。

第9回は解析担当によるデータの確認・加工・解析後、28問すべてが判定の許容誤差内で、27問の提示区間に参照値を含みました。加工前の製品出力では重複や予測時に入手できない列による評価の過大化が確認され、既存の警告機能の活用が改善課題となりました。

各回は新規会話で実行されました。メモリや過去会話参照の設定を無効にできたかは未確認です。この点と、合成データの結果であることを総評に記録しています。

## 再現

各ZIPのREADME.mdに再採点と解析の再実行手順を記載しました。第8回の採点にはPython・NumPy・SciPy、第9回の採点にはPython標準ライブラリを用います。元の製品実行を再現する場合は指定の開発版wheelと提出時の依存環境が必要です。

今回の解析結果は公開後の回帰試験に利用できます。次のブラインド検証には新しいデータを用います。
