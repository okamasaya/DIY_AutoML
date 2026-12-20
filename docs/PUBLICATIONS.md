# 記事と投稿資料

記事は各時点に何を作り、どんな条件で確かめたかを伝える開発ログです。現行の導入・操作手順は[文書案内](README.md)からたどれます。

## β版公開時の記事と論文（2026年12月20日）

β版0.4.1b4をPyPIで公開し、正式判定とブラインド検証の結果をまとめた投稿原稿を用意しました。

- [Zenn向け：ChatGPTとClaudeによるブラインド検証](../articles/diy-automl-beta-blind-validation.md)
- [Qiita向け：β版の使い方とブラインド解析で見つかった改善点](qiita/uc-automail-beta-blind-validation.md)
- [β版論文3種類（日本語・英語）](beta/README.md) · [公開版0.4.1b4](https://pypi.org/project/uc-automail/0.4.1b4/) · [正式判定・既知の制限](../PyPI/candidates/0.4.1b4/RELEASE_NOTES.md)

## α版の最終資料

2026年12月3日のソースを基準に、全体向けのLetter、利用者向けのFull Paper、開発者・研究者向けのTech. Noteにまとめました。 [3本の原稿とPDF](alpha/README.md) · [UC_AutoMaiL紹介ページのソースと確認手順](../site/README.md)

## 2026年12月12日のZenn下書き

| 原稿 | 検証の記録 |
| --- | --- |
| [CERN ROOTのTTreeから学習データを作る](../articles/diy-automl-root-rdataframe.md) | [ROOTからCSV・Parquetへの抽出計測](../experiments/root_crosscheck/extract-windows-20261212.json) |
| [マルコフ連鎖で遷移が0件だったとき、0%をどう読むか](../articles/diy-automl-markov-zero-transitions.md) | [QuantEcon・PyMCとの照合と再実行手順](../experiments/markov_reference_validation/README.md) |
| [振り子の軌道が合っていても、力学係数は合っているか](../articles/diy-automl-pendulum-coefficient-recovery.md) | [条件別の集計](../experiments/kalman_sensitivity/parameter-recovery-results.json) · [振り子の再実行コード](../experiments/kalman_sensitivity/parameter_recovery.py) |
| [256回だけ評価できるとき、焼きなまし法はどこまで効くか](../articles/diy-automl-continuous-annealing-budget.md) | [比較と保留評価の集計](../experiments/continuous_annealing/results.json) · [探索の再実行コード](../experiments/continuous_annealing/benchmark.py) · [作図コード](../experiments/continuous_annealing/plot_convergence.py) |

## 2026年12月3日のZenn原稿

2026年12月3日のソースを起点に、Zenn向けに2本を整理しました。下書きは `published: false` です。

| 原稿 | 読者に伝えること | 照合先 |
| --- | --- | --- |
| [休場日とデータの欠損を分けて、時系列を予測し直す](../articles/diy-automl-time-series-gaps.md) | 東証の日足で取引日を数える理由と、BP版で月次需要の欠損を確認してから再予測する流れ | [BP版の月次需要サンプル](BP_DESKTOP.md#月次需要サンプルで試す) · [DS版で補完する手順](SERIES_FORECAST.md#ds版で欠損を補完する) |
| [いま「注意」なら、3日後は何の状態か](../articles/diy-automl-markov-state-forecast.md) | 遷移確率を支える件数と、1日先・3日先で現状維持との比較結果が変わった理由 | [DS版の状態予測](SERIES_FORECAST.md#ds版で状態の移り変わりを予測する) · [数値検証の方針](ROADMAP.md#実装範囲と数値検証の方針) |

東証カレンダーは配布版BP 0.1.3の機能です。BPでの欠損補完とDSでのマルコフ連鎖は、記事で指定した開発版ソースを対象にしています。 [2026年12月3日の基準と配布状況](HANDOFF_20261203.md)

## これまでの開発ログと投稿原稿

- **Zenn**。評価の目的と途中経過、DS向けの不確かさ、BP向けの実例を3本で説明しています。 [親記事](https://zenn.dev/okamasaya/articles/diy-automl-evaluation-framework) · [DS向け](https://zenn.dev/okamasaya/articles/diy-automl-ds-uncertainty) · [BP向け](https://zenn.dev/okamasaya/articles/diy-automl-business-three-experiments) · [PyPI公開の告知原稿](../articles/diy-automl-pypi-041a2.md)
- **DEV Community**。英語の評価記事、開発メモ、複数期先の予測や予測区間の比較原稿をまとめています。 [DEV Communityの原稿一覧](dev_community/README.md) · [予測先ごとの比較](dev_community/diy-automl-pypi-forecast-horizons.md)
- **Qiita**。パッケージの導入、IrisとExcel、Python APIの例をまとめています。 [Qiitaの原稿一覧](qiita/README.md) · [PyPI版のIrisとExcel](qiita/uc-automail-pypi-041a2-iris-excel.md)

Zennのリポジトリ原稿と掲載ページは、それぞれの状態を確認します。過去の原稿編集や投稿準備の経緯は[文書アーカイブ](archive/README.md#過去の原稿と掲載準備)から参照できます。

## 論文と技術短報

- [分類の評価設計をまとめたFull Paper（2026年11月19日）](papers/DIY_AutoML_Full_Paper_20261119/README.md)
- [時系列と軌跡推定のFull Paper・Letter・投稿原稿（2026年11月29日）](papers/DIY_AutoML_Evaluation_Synthesis_20261129/README.md)
- [フィジカルAI向けの論文と再現資料](papers/DIY_AutoML_Physical_AI_20261129/README.md)
