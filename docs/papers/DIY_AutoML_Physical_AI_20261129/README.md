# 深海探査機とはやぶさの軌道推定

Deep Discovererの公開航跡とはやぶさの公開軌道を使い、DIY_AutoMLで位置推定の誤差と不確かさを評価した。公開航跡を基準とした比較、外力モデルに基づく消費量の試算、真値を持つ合成データによる運動学的フィットの検証をまとめた。

## 投稿用原稿

| 原稿 | ファイル |
| --- | --- |
| Full Paper（日本語、英語要旨付き） | [PDF](../../../output/pdf/DIY_AutoML_Physical_AI_Full_Paper_20261129.pdf) · [LaTeX](main.tex) · [参考文献](references.tex) |
| Letter（日本語） | [PDF](../../../output/pdf/DIY_AutoML_Physical_AI_Letter_20261129.pdf) · [LaTeX](../../letters/DIY_AutoML_Physical_AI_Letter_20261129.tex) |
| Zenn（日本語） | [Markdown](../../../articles/diy-automl-physical-ai-uncertainty.md) |
| DEV Community（英語） | [Markdown](../../dev_community/diy-automl-physical-ai-uncertainty.md) |

Full Paper、Letter、両記事で[はやぶさの軌道比較図（PNG）](../../../images/diy-automl/hayabusa-reconstruction-comparison.png)を共用している。

- ZennのGitHub連携では、原稿とPNGを連携先の同じブランチに含める。`/images/` で始まるパスはそのまま使う。ZennのWebエディタへ手動で貼る場合は、PNGをアップロードし、本文の画像URLを差し替える。[Zennの画像連携ガイド](https://zenn.dev/zenn/articles/deploy-github-images)
- DEV Communityの原稿は、同じPNGをGitHubのコミット固定URLで参照する。原稿を貼り付けた後、DEVのエディタのプレビューで図を確認する。[DEVのエディタガイド](https://dev.to/p/editor_guide)

## 実験記録と再現

- [Deep Discoverer](../../../experiments/deep_discoverer/README.md)に遅延観測の再生手順と結果を収録した。[エネルギー試算](../../../experiments/deep_discoverer/ENERGY.md)には抵抗モデルの仮定と再計算手順を記載した。
- [はやぶさ](../../../experiments/hayabusa_itokawa/README.md)に軌道データの取得、参照軌道の条件、推薬相当量と安全余裕の試算手順を収録した。
- [運動学的フィットの再現コード](reproduce_fit.py)は、リポジトリ内の開発版を読み込んで合成試験結果をJSONで出力する。NumPyとSciPyを含むPython環境で、リポジトリ直下から次を実行する。

  ```powershell
  $env:PYTHONPATH = (Resolve-Path src).Path
  python docs/papers/DIY_AutoML_Physical_AI_20261129/reproduce_fit.py
  ```

## 次の検証

1. 平面車両の合成データに直進・旋回・停止の区間を設け、横滑りなどで制約から外れるケースを加える。制約なし、厳密制約、ソフト制約を同じ観測列で比較し、位置・姿勢の誤差、95%区間の被覆率、制約逸脱の検出率と誤検知率を記録する。
2. 合成データで比較条件を決めた後、KITTIの短い区間で同じ比較を行う。入力と評価用の参照軌跡が観測を共有する場合は、共有範囲と指標への影響を記録する。
3. 同じ評価の枠組みを外場が時間・場所で変わる公開データへ広げる。大気の鉛直変化はNOAAラジオゾンデ、低軌道はISS・Swarmを候補とする。金融の一次元時系列は別の評価課題として扱う。
4. フィットの拡張は、車両の検証で見えた課題から順に進める。候補は時刻間の共分散、非線形制約、姿勢の表現、外力モデルの不確かさである。
