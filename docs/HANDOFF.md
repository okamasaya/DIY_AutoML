# 引継ぎと再開の入口

> 2026年11月30日までの記録です。現在の作業は[2026年12月3日の再開記録](HANDOFF_20261203.md)からたどれます。 [文書アーカイブ](archive/README.md)

更新日：2026-11-30（日本時間）

新しい環境で再開するときは、Gitの復元、配布候補の試用、次の作業をまとめた文書から始める。 [環境移行用の引継ぎ](HANDOFF_20261130_MIGRATION.md)

軌跡推定と時系列予測の知見をFull Paper、図付きのLetter、Zenn・DEV Community向け下書きにまとめた。深海探査機、はやぶさ、KITTI、合成の停止判断、AirPassengersの出典と再現手順を原稿と一緒にたどれる。 [論文・投稿原稿・資料一覧](papers/DIY_AutoML_Evaluation_Synthesis_20261129/README.md)

地球周回軌道では、ISSの低軌道リブースト、Sentinel-1Aの太陽同期軌道投入、ARTEMISの静止軌道復旧を公開記録から照合した。ISSの速度変化は計画1.09 m/sに対し加速度計から1.097 m/s。Sentinel-1Aの投入長半径は計画より7.8264 km短く、ARTEMISの静止トランスファー軌道の遠地点は18,366 km低かった。入力と計算を保存し、軌道の時系列評価は同時刻の飛行後再構成データを確保できたときに再開する。 [3事例の出典と再計算手順](../experiments/orbital_mission_review/README.md)

みちびき2号機では、内閣府の確定軌道2日分から8の字と北半球の滞在13時間07分を確認した。最初の2時間で初期状態を合わせ、残り183点の3次元RMSEは二体楕円12.71 km、J2込み4.49 kmだった。別機関CODEの確定軌道との位置差のRMSは同時刻97点で0.234 m。 [地上軌跡・位置誤差と再実行手順](../experiments/qzss_ground_track/README.md)

低軌道では「つばめ」の過去TLEを1,606時点取得し、約217 kmの区間で90分の飛跡をSGP4で復元した。ESAのSwarm-Aは高度約428〜457 kmの精密軌道1日分を取得し、10秒間隔8,640点の位置・速度を読めた。200 km台の精密軌道はESAのGOCE Level 2が候補。 [取得元、参照データの種類と再実行手順](../experiments/vleo_data_check/README.md)

「つばめ」の公開TLEをJAXAの論文と運用報告に照合した。216.8 km保持中の71時点の中央値は216.861 km。8月26日の降交点経度は直前・直後のTLEで0.00368°異なり、公表の経度保持精度を検証するには目標経度とGPS軌道決定値が要る。 [文献、計算条件、比較図](../experiments/vleo_data_check/LITERATURE_COMPARISON.md)

GPS測位の高さ方向を評価するため、`uc_automail.physics` に測地座標・ECEF・ENUの変換と測距の重み付き最小二乗を追加した。既知の遅延を補正した合成データのUp RMSEは、仰角が広い配置で1.53 m、集中した配置で3.31 m。CLASLIBのRINEX・航法暦・L6を取得した。 [API、実験と実測サンプル](../experiments/gnss_height/README.md)

つくば3の同日GEONET F5.1座標を取得し、RTKLIBとCLASLIBの実測比較を行った。RTKLIBのGPS単独測位は共通3,580時点で大気補正なし9.72 m、電離圏・対流圏補正あり1.21 mのUp RMSE。CLASLIBは最初の観測から5秒でFIXし、FIX時点のUp RMSEは4.29 cm、絶対誤差P95は5.23 cmだった。UC_AutoMaiLでの測距再構築はこの結果を比較基準に使う。 [集計、図、再実行手順](../experiments/gnss_height/RTKLIB_COMPARISON.md)

UC_AutoMaiL側でRINEXのGPS L1コードと放送暦から送信時刻の衛星位置・時計、地球自転、大気補正を再構築した。RTKLIBとはGPS衛星の選択が全3,580時点一致し、大気の両補正時のUp差RMSEは0.065 mm。同日に公開されたHERT局の係数を取り寄せて置き換えたが、つくばの観測は電離圏モデルの夜間分岐にあり、測距補正・位置解が同じだった。係数の効果を比較する次の実測には昼間の時間帯を入れる。 [測距再構築と残差の照合](../experiments/gnss_height/GPS_BROADCAST_CROSSCHECK.md)

同じGPSコード擬似距離を直接使うEKFを試した。先行640時点でプロセス雑音を選び、保留2,880時点のUp RMSEは単独測位1.268 m、擬似距離EKF 0.860 m、単独測位解の累積平均0.539 m。EKFの公称95%区間の被覆は14.9%。次は国土地理院の30秒RINEXとF5.1日座標を組にし、昼間の時間帯と別局で再検証する。 [測距EKFの評価・図・再実行](../experiments/gnss_height/GPS_KALMAN_TUNING.md)

AutoGluonとH2Oの公式チュートリアルから、M4 Hourlyの部分集合、HIGGS、Knot Theoryの学習・テストCSVを取得して構成を確認した。ライブラリ間の比較は、時系列ならM4の48時間先、表形式ならHIGGSの公式分割で評価を揃える。 [公開データ、検証項目、取得時のハッシュ](PUBLIC_AUTOML_SAMPLES.md)

M4の200系列・保留9,600点で、初期に広く、実測誤差が増えると広げ直せる予測区間を試した。季節ナイーブの点予測を共通にした公式保留では、固定方式の被覆は97%台で区間スコアも最良だった。残差を2倍にした感度試算では、変化が校正時の直近2ブロックに出ていれば、直近誤差を反映した方式の被覆は97.24%。 [条件別集計・図・再実行](../experiments/m4_hourly_intervals/README.md)

多段時系列のPython・CLIに、`interval_method="adaptive"` と `selection_tolerance` を追加した。Excelの `Interval_Evidence` と `Selection_Band` で、使えた実測と選定を確認できる。AirPassengersの3か月先は、同じ点予測で被覆が9/39から29/39、幅が36.12千人から73.32千人になった。証拠不足のたびに直近値へ切り替えた試算ではRMSEが16.88千人から37.76千人に悪化したため、差が未確定の場合は候補を残し、選定RMSEによる暫定モデルを使う。 [オプション、条件と検証結果](SERIES_FORECAST.md#実測に応じて区間を更新し同程度の候補を残す)

ローカル検証用wheel `0.4.1a1+adaptive.20261130` を作り、以前の時系列検証用wheelと同じ依存を使う別環境に導入した。AirPassengers・キオクシア・合成2系列で既定設定の数値11,257値が過去結果と一致した。区間更新、許容差2%、両方を個別に確認した。キオクシアの5取引日先は被覆34/48から39/48、水準変化の3ステップ先は34/36で、平均区間幅は5.88から19.17になった。 [全条件の比較と再実行](../experiments/horizon_wheel_regression/README.md)

同じwheelでNYC Taxiと公式M4 Hourly 200系列を追加検証し、既定結果は旧wheelと166,116値で一致した。M4の区間更新では、1系列で確定した48時間経路が3本または5本で、被覆が91.3%から79.5%に下がった。NYC Taxiの3時間先を同じ点予測・6,147起点で比べると、24時間経路で校正した被覆87.8%から、3時間経路で校正した95.4%になった。次に予測先ごとの校正長と、経路が少ない系列で使える校正方法を比較する。 [追加結果と再実行](../experiments/horizon_wheel_regression/ADDITIONAL.md)

UCIの家電消費電力量とNABの機械温度を加え、8ケースを95%区間スコアで比較した。改善が最も大きかったAirPassengersは−74.5%、悪化が最も大きかった家電消費電力量は+30.9%。この2ケースをZenn用の日本語原稿とDEV Community用の英語原稿にし、比較図と再実行例を添えた。次の探索空間の検証に向け、追加2系列の各期間・予測先で候補別の選定RMSEも保存した。 [Zennの下書き](../articles/diy-automl-adaptive-forecast-intervals.md) · [DEV Communityの下書き](dev_community/diy-automl-adaptive-forecast-intervals.md) · [8ケースの比較と再実行](../experiments/horizon_wheel_regression/README.md#記事用の比較)

失敗集には、予測区間が実測を外した事例や、参照データの照合が取れず結論を保留した事例を収録した。AirPassengers、合成の水準変化、Deep Discovererの遅着については、対照や区間内の行も含めた評価データを保存した。地球周回軌道については参照データの制約と、みちびきの円軌道近似で生じた差も記録した。 [実験の失敗集と保存データ](EXPERIMENT_FAILURES.md)

**配布名はUC_AutoMaiL、pipでは `uc-automail`。** TestPyPIの公開版は `0.4.1a0`。以前の候補 `0.4.1a1` を経て、次の配布候補 `0.4.1a2` にEKF、複数ステップ先の時系列評価、区間更新、選定の許容差、座標変換と測距をまとめた。WindowsのPython 3.12でwheel、3.13でソース配布物を試用し、TensorFlow・PyTorch入りの開発環境で361件のテストが通過した。 [0.4.1a2の差分と配布物](../PyPI/candidates/0.4.1a2/RELEASE_NOTES.md) · [試用手順](../PyPI/TRIAL.md) · [TestPyPIの公開版](https://test.pypi.org/project/uc-automail/0.4.1a0/)

開発版にはTensorFlowとPyTorchの単独学習、共通条件での比較、およびBP画面で一方を選ぶ入口を追加した。新規ライブラリの導入・結果・負荷を確認するチェック表とスモーク確認を整備し、Windowsでコアのみと両エンジン入りの環境を検証した。Iris・RaisinではBPの標準5モデルと任意のニューラルネットを各2回測った。次の端末確認ではMacBook Airで同じ2つのCSVを実行し、画面での初回利用も試す。 [ライブラリの追加・更新チェック](DL_BACKENDS.md#新しい学習ライブラリの追加更新チェック) · [負荷計測の実行手順と結果](../experiments/bp_preview_resources/README.md)

キオクシアの終値を使った1系列の検証を開始した。元のColabノートブックの2026年8月一括予測を再現し、月初の情報で固定する比較と、毎取引日に更新する翌取引日の比較を実施した。今回の翌取引日予測では先行区間で前日終値を採用し、8月の保留20日でもカルマンよりRMSEが小さかった。 [再現手順と数値](../experiments/stock_forecast/README.md)

株価実験の翌取引日評価とMAE差の計算を共通化し、`forecast-series` と `uc_al.forecast_series_csv` から、1状態カルマンを含む1系列予測として利用できるようにした。キオクシアの1状態カルマンは保留RMSEが約3,604円、前日終値が約3,597円だった。AirPassengersと合成周期データでも比較・選定を確認した。 [1系列の予測とモデル比較](SERIES_FORECAST.md)

Microsoft Fabric応募デモの要件定義と基本設計を `doc/ms_fabric` に保存した。デモ設計は1取引日先を対象にする。AutoML本体では、期間ごとに選定をやり直す `backtest-series` と、複数ステップ先を比較する `backtest-horizons` をキオクシアとAirPassengersで検証した。 [Fabric要件定義](../doc/ms_fabric/requirements.md) · [Fabric基本設計](../doc/ms_fabric/design.md) · [複数ステップ先の検証手順](SERIES_FORECAST.md#複数ステップ先を複数期間で検証する)

時系列の候補に、単純指数平滑、成長補正付き季節ナイーブと、焼きなまし法またはランダム探索でラグを選ぶ自己回帰を追加した。学習時の当てはまり、選定・保留の誤差と探索履歴を照合できる。AirPassengersで採用方式の保留RMSEは28.06千人、キオクシアの採用方式は引き続き前取引日の終値。焼きなまし法は同一予算の乱数10条件で一貫した改善を示さなかった。 [比較条件と結果](SERIES_FORECAST.md#基準モデルと同一予算でのラグ探索)

同じ起点から複数ステップ先を予測する `forecast-horizons` と、時期を変えて選定・校正する `backtest-horizons` を追加した。キオクシアの5取引日先の95%区間の被覆は期間ごとに6/16、12/16、16/16だった。AirPassengersでは3か月先の被覆が9/39。絶対残差で校正する試算では34/39で、平均の区間幅は約2倍だった。 [手順と結果](SERIES_FORECAST.md#複数ステップ先を複数期間で検証する)

株価はキオクシア1銘柄・3期間で一区切りとし、他銘柄や外生情報の追加はToDoに残した。時系列全般では、学習に必要な情報とモデル・区間の判断根拠を明らかにする。`Window_Diagnostics` で上下別の区間外件数や直近値との差を確認できる。AirPassengersと、途中で水準が変わる合成系列で確認した。 [時系列の点検手順](SERIES_FORECAST.md#点予測と予測区間の判断を検証する) · [株価の再開条件](ROADMAP.md#保留中の株価検証)

AutoGluon TimeSeries 1.6.3の直近値・季節ナイーブとの照合では、同じ起点と予測先の点予測456件が一致した。比較用環境は本体と分けて用意する。 [比較手順](../experiments/series_horizons_crosscheck/README.md)

11月24日時点のDS・BPの合意、時系列とGNNの実装状況、環境の復元手順と4媒体向けの資料を保存してある。 [再開用セーブポイント](RECOVERY_CHECKPOINT_20261124.md) · [Full Paper・Letter・Zenn・DEV Communityの資料一覧](PUBLICATION_HANDOFF_20261124.md)

11月24日までに、ボイジャー・NYC Taxi・Iris・UCI Pedal Meで、GCNが辺を使う効果を比較した。ボイジャーの過去観測混入では辺なしより誤差が下がり、他のデータや通常条件では基準が上回った。 [4データの比較](../experiments/gnn_application_checks/README.md) · [Coraの結果と手順](GRAPH_CLASSIFICATION.md) · [ロードマップ](ROADMAP.md)

Zenn開発メモの投稿前の確認記録は編集メモにある。BP向けアプリの初回利用の確認と、日付順の分類での性能差の区間はロードマップから再開できる。 [Zenn編集メモ](ZENN_EDITORIAL_NOTES.md) · [ロードマップ](ROADMAP.md)

Full Paperの処理フロー図、BP画面の結果グラフ、詳細グラフのTo Doは11月19日の作業ログにある。 [11月19日の作業ログと再開手順](THREAD_SUMMARY_20261119.md) · [BP版の分類評価マイルストーン](BP_CLASSIFICATION_MILESTONE_20261119.md)

分類の順位付け、不確かさ、混同行列、AutoGluonとDLバックエンドの比較は11月18日の作業ログ、3記事の改稿と実物出力の統合は11月12日の作業ログにある。 [11月18日の作業ログ](THREAD_SUMMARY_20261118.md) · [11月12日の作業ログ](THREAD_SUMMARY_20261112.md)

## 当面の運用

引継ぎ資料は、Gitと作業したチャット（スレッド）の両方に残す。リポジトリへ再接続した際、この文書から状態を確認して再開できる形にする。この運用は本人が見直すまで継続する。

- Gitには、合意した方針、完了した作業、成果物の場所、実施した確認、未完了事項、次の一手を残す。
- チャットの終了報告にも、その要約、引継ぎ文書へのリンク、コミット・リモート反映の状態、次に始めることを残す。
- ローカルでの保存、コミット、リモートへの反映、検証の実施を区別して記録する。保存できなかったものはチャットで所在と状態を伝える。
- 方針の変更は、理由と変更点をGit・チャットの双方へ記録する。
- グラフは最初に広めの軸範囲で全体を確認し、その後に必要な範囲へズームする。点群・外れ値・楕円などの輪郭の見切れを確認し、拡大表示の範囲を明記する。利用者からの作図方針として今後も適用する。
- この文書は最新状態へ更新する入口とし、詳しい設計や過去の経緯は関連文書とGit履歴へつなぐ。

## 再接続したときの読み方

1. 接続先のリポジトリ、ブランチ、コミット、未コミット変更、リモートの更新を確認する。本人のWeb編集や別の作業と照合する。
2. 本書の「現在の引継ぎ」と関連する作業ログを読み、[修正方針](REVISION_POLICY_20261110.md)と[ROADMAP](ROADMAP.md)で作業範囲を確認する。
3. 関連する前のチャットが参照できれば、終了報告とコミットを照合する。最新の本人の指示を優先する。
4. 完了済みの作業を繰り返さず、未完了の次の一手から再開する。状態が変わっていれば、本書を更新する。
5. 実行が必要な作業では、依存関係と再実行手順を確認する。前の一時環境が残っていることは前提にせず、Git内のファイルや取得先から必要なものを揃える。

## 作業を区切るときの記録項目

| 項目 | 残す内容 |
| --- | --- |
| 目的と方針 | 今回の対象、決まったこと、方針変更の理由 |
| 完了 | 変更した内容と、参照するファイル・成果物 |
| 確認 | 実施したテスト・リンク確認等と結果。未実施は未実施と記録 |
| 保存状態 | 作業ブランチ、コミット、リモート反映、未コミット・未保存の有無 |
| 未完了 | 残る課題、途中の状態、本人の作業との分担 |
| 次の一手 | 最初に読むものと、次に行う具体的な作業 |

実装を伴う作業では、再開に必要な依存版・実行コマンド・入力や保存先も関連する手順へ残す。

## 現在の引継ぎ

### 2026年11月28日

- 配布候補 `0.4.1a1` は、wheelとソース配布物に対応するGitコミット `3820ecf` を確認した。配布物とSHA-256は `PyPI/candidates/0.4.1a1/` にある。次はTestPyPIに登録し、再取得・ハッシュ照合、公開wheelでのIris・EKF、Colabでの試用を確認する。 [リリース記録](../PyPI/candidates/0.4.1a1/release.json) · [配布手順](../PyPI/README.md#検証済みの配布候補から再開する)
- 欠測と遅着を12本の2軸合成系列で確認した。遅着を到着時の値として使う条件は、時刻を守る条件より遅延区間の位置RMSEが小さく、95%位置推定楕円の被覆率は92.1%から13.3%に下がった。Python 3.12と3.13の配布候補で集計が一致した。 [再実行と結果](../experiments/kalman_sensitivity/README.md#欠測と時刻の遅れを同じ系列で比べる)
- DEVの新規英語記事は公開済み。Qiitaの4稿はGitに保存済み。次の資料発表と原稿作成はα版の試用状況を見てから進める。 [DEVの公開記事](https://dev.to/masaya_oka/try-ucautomail-from-testpypi-with-iris-and-excel-3bg3) · [Qiita原稿](qiita/README.md)
- 表形式の実務対応は、既存のホテル予約キャンセル、クーポン利用、購入履歴からの再購入などを使って、利用者が必要とする列や欠損処理を聞く案を持つ。BP向けアプリはDS版の完成度を上げてから再開する。 [既存の業務例](BUSINESS_QUICK_RESULTS.md) · [ロードマップ](ROADMAP.md)

### 2026年11月27日

記事を含む `main` の `604983d` を基点に、開発側の5コミットと、11月26日の実装・テスト・実験記録を保存した `1d6282f`、掲載ログの保存形式を整えた `2948e1d` を統合した。標準分類と外部比較のログ11点は、統合した作業ツリーとGitの内容が記録済みのSHA-256に一致した。元の開発フォルダーの `output/` には、別件の論文出力がある。

統合後のソースで回帰テスト304件が通過した。Wineの再現手順では、135件のCV記録と詳細図5点のExcelを作り、元のセル値の一致も確認した。検証結果のローカル保存先は元の開発フォルダーの `runs/git-sync-20261127/`。

| 順序 | 作業 | 現状と次の一手 |
| --- | --- | --- |
| 1 | PyPI候補の試用と公開 | `0.4.1a1` のwheelとソース配布物を検証済み。次はソースと候補をGitHubに反映し、TestPyPI登録後の再取得とColabでの試用を行う。 [配布手順](../PyPI/README.md#検証済みの配布候補から再開する) |
| 並行 | Zenn・DEV Community | Zennの学習進捗記事と図は [PR #13](https://github.com/okamasaya/DIY_AutoML/pull/13)、DEVの評価記事3本と目次は [PR #14](https://github.com/okamasaya/DIY_AutoML/pull/14) で統合済み。対象4記事のGit原稿は `published: false`。Zennの再現手順は進捗と詳細図を含む開発コミットへのリンクに差し替えた。Zenn・DEVの投稿画面での表示確認が残る。 [DEV原稿一覧](https://github.com/okamasaya/DIY_AutoML/tree/main/docs/dev_community) |
| 後続 | 評価・BP・研究資料 | 表形式ではfoldの学習側で完結する欠損補完とカテゴリ変換が次の候補。日付順評価の差の区間、モデルの保存・再利用、探索予算も検討する。BPはQt試作とMacBook Air実機検証、フィジカルAIはカルマン系・GCNの適用先ごとの検証を計画として持つ。Full PaperとLetterの改稿に使う実験資料は保存済み。 [開発ロードマップ](ROADMAP.md) · [追加検証](MODEL_VALIDATION_TODO.md) · [投稿資料](PUBLICATION_HANDOFF_20261124.md) |

Qiitaの使い方編は今後の課題。配布名 **UC_AutoMaiL** で紹介し、使用例は `import uc_automail as uc_al` を使う。導入、主な機能、操作例、事例を扱い、詳しい評価や実験は **DIY_AutoML** のZenn記事に案内する。 [TestPyPIで確認した導入手順](../PyPI/TRIAL.md#testpypiから試す)

simulation_AMBACでの歩行・振り子の外部試用を踏まえ、次のフィルタ開発候補を記録した。残差の大きさと時間相関の診断を先に検討し、閉ループ用のステップ実行と制御入力は性能測定を基に設計する。 [試用結果と開発課題](MODEL_VALIDATION_TODO.md#フィジカルaiでの試用から見つかった課題)

### 2026年11月26日

- DS向けに木の深さ・CPU並列度、JSONによる列抽出、進捗の保存先とExcelの図の量を設定できるようにした。BPの現在の画面はCPUを抑える設定で、MacBook Air実機とQt版は後続の作業。
- Wine・Seeds・Breast Cancer Wisconsinで途中経過とレポートを照合した。AutoGluon・H2Oとは軽量な分類の保留予測と合成Voyagerの途中記録を比較した。日常の回帰確認はDIYで進め、評価条件やモデルを変えたときに必要に応じて外部と照合する。
- 開発版の全304テストが通過した。ローカルの配布候補は木の深さ・CPU・JSON抽出を含む時点のもの。進捗と詳細図を含めた候補の再ビルドと新規環境での導入確認が残っている。
- 本日の変更は作業ツリーに保存してある。作業ブランチとベースコミット、参照すべき実測ファイル、再開時の手順は日付別の記録にある。 [11月26日のHANDOFF](HANDOFF_20261126.md)

### 2026年11月24日

- `experiments/gnn_application_checks` で、ボイジャー・NYC Taxiに過去時点の有向辺、Irisに特徴量5近傍、Pedal Meに配布の地域近接重みを使った。辺なしとの比較、未来入力の変更に対する先行予測の一致、保存結果の再計算・再現を確認した。出力は `runs/gnn-crosscheck-20261124/evaluation`。共有化した学習コードでCoraの元の予測を再現し、関連35テストが通過した。 [条件と結果](../experiments/gnn_application_checks/README.md)
- 開発ブランチ `codex/gnn-node-classification` で、既知グラフ用の2層GCNとロジスティック回帰の比較を追加した。Coraのseed 42・43・44で保留macro F1はGCNが0.7527・0.8068・0.7771。seed 42の引用エッジを外すと0.5102だった。分割と予測の再現、勾配、保留ラベルの分離、保存結果を照合した。 [実行手順と検証結果](GRAPH_CLASSIFICATION.md)
- ボイジャー合成軌道と公開時系列の比較を、投稿用の技術下書きにまとめた。タクシーの保留区間は、同じ時刻の絶対誤差でDIYの直近値がH2Oより小さい時点が2,056/6,288だった。ChatGPTで記事化するときの日本語の骨子、英語版の構成、出典と実測表を残した。 [投稿用の技術下書き](development-notes/time-series-crosscheck-draft.md)
- AirPassengers・NYC Taxiの既存分割を保ち、AutoGluon TabularとH2O AutoMLを実行した。保留RMSEは航空でAutoGluon 27.49千人、DIYの季節候補27.89千人、H2O 42.34千人。タクシーではAutoGluon 1,115.22人、H2O 1,171.83人、DIYの直近値1,708.36人。ラグ、時刻、指標を照合し、保存済み予測からの集計とフィルタ関連32テストを確認した。出力は `runs/seasonal-forecast-crosscheck-20261124`。 [比較条件と結果](../experiments/seasonal_forecast_crosscheck/README.md)
- `scripts/check_kalman_selection.py` で、Rの `AirPassengers` とNABの `nyc_taxi.csv` を既存の `kalman-track` で評価した。両方で直近観測を選び、保留区間のRMSEは航空で65.69から48.04千人、タクシーで1,962.19から1,708.36人になった。航空の追加比較で選ばれた前年同月×成長倍率のRMSEは27.89千人。両レポート、集計の再現、フィルタ関連32テストを確認した。結果は `runs/seasonal-selection-20261124/evaluation`。 [比較表と再現手順](UNCERTAINTY_DESIGN.md#公開時系列でカルマンを選ばない条件を確かめる)
- ボイジャー比較の `diy` に、EKFの7日先位置の95%予測楕円を採点する出力を追加した。被覆率は通常100%、系統バイアス2.3%、過去観測混入0%。入力と既存の点予測が一致し、共分散による楕円内判定と先行予測時点を照合した。フィルタ関連32テストが通過した。結果は `runs/voyager-crosscheck-uncertainty-20261124`。 [評価条件と再実行](../experiments/voyager_crosscheck/README.md#ekf自身が見積もった誤差の評価)
- ボイジャー合成軌道の7日先位置を、DIY AutoMLのEKF、AutoGluon Tabular、H2O AutoML、力学のみ、時刻の線形外挿で比較した。保留44時点を通常・系統バイアス・過去観測の混入で採点した。入力の整合性点検で通常2/44、混入42/44が閾値を超えた。分割・集計・先行予測を照合し、フィルタ関連32テストが通過した。出力は `runs/voyager-crosscheck-20261124`。 [条件・結果・再実行](../experiments/voyager_crosscheck/README.md)
- `scripts/check_voyager_bias.py` で、バイアスを0に固定するEKFと、距離・距離変化率の片方または両方を推定するEKFを比較した。10 seedで、両方を推定したときの位置RMSEはバイアスありで520,214 kmから279,016 km、通常で125,048 kmから136,131 km。結果は `runs/voyager-bias-20261124/result.json` に保存した。従来のEKFとの一致、バイアス注入前の一致、JSONの再現を確認し、フィルタ関連32テストが通過した。 [検証条件と結果](UNCERTAINTY_DESIGN.md#合成追跡データでセンサーのバイアスを推定する)
- 利用者の方針に沿って、状態推定のコマンドとPython APIを遅延読み込みにした。フィルタ関連モジュールの読み込みを拒否したプロセスで通常の分類CLIを実行できた。フィルタ関連32テストが通過し、専用CLIの4出力を検証した。線形カルマンの予測配列は以前の出力と一致した。全体テストで残った8件は、この環境にTensorFlowがないためで、変更前のソースでも同じ8件を再現した。 [実行方法](../README.md#カルマンフィルタによる時系列の予測と推定)
- `scripts/make_voyager_demo.py` を追加した。`runs/voyager-synthetic-20261124` に真値105行、4条件の観測計416行、誤差集計と図を保存した。seed 42のEKF位置RMSEは通常138,474 km、欠測141,296 km、外れ値199,007 km、系統バイアス355,344 km。seed 2026でも系統バイアスのRMSEが最大だった。真値の保存量と観測式を照合し、フィルタ関連31テストが通過した。 [データ仕様と比較](UNCERTAINTY_DESIGN.md#ボイジャーを題材にした合成追跡データ)
- NOAAのマウナロアCO₂を、1985〜1989年と1995〜1999年で評価した。季節・傾向を入れた線形カルマンのRMSEは0.282、0.404 ppm、256粒子の中央値は0.284、0.452 ppm。2048粒子でも確認した。結果は `runs/co2-seasonal-trend-20261124/particles-256.json` と `particles-2048.json`。256粒子の再実行と前回の公開時系列のJSONは一致した。回帰とカルマンの計算を別の式で照合し、フィルタ関連31テストが通過した。 [比較条件・区間の結果・再実行手順](UNCERTAINTY_DESIGN.md#マウナロアco₂の季節性と傾向を両フィルタに入れる)
- Rの `Nile` とNOAAのMauna Loa CO₂で、直前値、線形カルマン、粒子フィルタの1ステップ先予測を比較した。入力と結果は `runs/public-series-20261124` にある。2系列のJSONが再実行で一致し、共通化したUCIのスクリプトも以前のJSONと一致した。線形カルマンのRMSEと被覆率は独立した再帰式で照合し、フィルタ関連31テストが通過した。 [出典・実行手順・結果](UNCERTAINTY_DESIGN.md#uci以外の公開時系列で比較する)
- `bootstrap_particle_filter` と `particle-benchmark` を追加した。seed 42のGordonは、128粒子でRMSE 5.306・被覆率90.2%・処理0.26秒、512粒子で4.833・93.6%・0.34秒。第1系列の21ステップ目に正負の山を確認した。seed 2026でも512粒子で再計算した。出力先は `runs/particle-theory-20261124-n128`、`runs/particle-theory-20261124-n512`、`runs/particle-theory-seed2026-n512`。 [比較結果と粒子の記録](UNCERTAINTY_DESIGN.md#粒子フィルタの理論比較とuci再現)
- UCI Bike Sharingの既存ZIPを使い、先頭60日で設定を決め、後続90日で1日先の観測値を評価した。線形カルマンと256粒子のRMSEは705.6台と703.0台、被覆率は76.7%と73.3%。実行結果は `runs/particle-bike-uci-20261124/result.json`。 [UCIの再実行手順](UNCERTAINTY_DESIGN.md#粒子フィルタの理論比較とuci再現)
- 全278テストが通過した。線形ガウスモデルでの理論値、二乗観測での正負の重み、欠測、先行予測の独立性、保存済み結果の再現を確認した。UCIのJSONは同じ設定で再実行し、ファイル内容が一致した。
- 利用者の指定で、GNNはロードマップのTo Doに記録した。CoraでのGCNとロジスティック回帰の比較、既知グラフと新規ノードの分割設計が再開点。 [GNNのロードマップ](ROADMAP.md#グラフニューラルネットワーク)
- `unscented_kalman_filter` と `ukf-benchmark` を追加した。seed 42と2026で真値、観測、EKFの出力が前回と一致した。GordonのUKFはRMSEが8.021と7.512、95%被覆率が97.6%と98.9%で、平均区間幅は約51。フィルタ処理は今回の計測でEKFの約1.8〜2.1倍。出力は `runs/ukf-theory-20261124-seed42` と `runs/ukf-theory-20261124-seed2026` にある。 [実測条件と結果](UNCERTAINTY_DESIGN.md#アンセンテッドカルマンフィルタの理論比較)
- 全274テストが通過した。UKFは線形モデルとの一致、不等間隔、部分欠測、階数の不足した共分散と二乗観測の理論モーメントを確認した。既存の線形カルマンとEKFの保存結果も検証した。
- 利用者の指定で実用データとの接続を後に置き、`extended_kalman_filter` と `ekf-benchmark` を追加した。既存の線形カルマンと同じ条件での一致を照合し、2モデル×32系列×50ステップをseed 42と2026で別々に再生成・検証した。観測後の95%区間の被覆率は、単調モデルで93.9%・96.1%、Gordonの二乗観測で50.8%・48.0%。結果は `runs/ekf-theory-20261124` と `runs/ekf-theory-seed2026` にある。 [手順と比較結果](UNCERTAINTY_DESIGN.md#拡張カルマンフィルタの理論ベンチマーク)
- 全269テストが通過した。ヤコビアンの別計算、線形カルマンとの一致、部分欠測、保存結果の再計算を確認した。以前の線形カルマンの判定付き出力も現行の検証器で照合した。
- 利用者の依頼を受け、`kalman-track` に `--pilot-rows`、`--min-rmse-gain`、`--compact-report` を追加した。先頭での観測値予測の改善に応じて、後続区間のフィルタを継続するか決める。模擬軌道では39.0%改善して継続し、5万行のランダムウォークでは直近観測を選んだ。後者での保存込みの時間は、全行と詳細Excelで8.74秒、判定と集計Excelで0.11秒だった。ローカル出力は `runs/kalman-axis-20261124/pilot-compact` と `runs/kalman-cost-20261124` にある。 [判定と処理時間](UNCERTAINTY_DESIGN.md#先頭区間でフィルタを続けるか決める)
- 全260テストが通過した。判定後のフィルタ継続と打ち切り、集計Excel、以前の保存形式の再検証をWindowsで確認した。
- 利用者の指示により、アニーリングの追加検証を保留し、カルマンフィルタを優先した。作業ブランチ `codex/kalman-time-series` の起点は `main` の `41cbbb1`。`kalman-track` と `diy_automl.kalman_track_csv` から、1ステップ先予測、観測後の状態推定、95%区間を実行できる。 [時系列の設計と実行例](UNCERTAINTY_DESIGN.md#カルマンフィルタで数値の時系列を点検する)
- WindowsのPython 3.13.17で模擬軌道10本を確認した。全6,000点の真値への1ステップ先のRMSEは、直近観測0.181度、カルマンフィルタ0.050度。95%状態予測区間の被覆率は軌道ごとに92.0〜98.3%。seed 42のレポートと検証結果は `runs/kalman-axis-20261124/evaluation`、10本の結果は同じ親フォルダーの `ten-trajectories.json` にある。
- 全254テストが通過した。実行ガイドのコマンド、日本語列名で欠測を含む模擬需要CSV、保存結果の検証器もWindowsで確認した。
- DEV Community用の初回原稿は `codex/dev-community-iris` のローカルコミット `3ce4f7a` に保存済み。投稿の準備は利用者がChat側で進める。

### 2026年11月20日

- Zenn開発メモ全5回を `published: false` で用意した。全体の処理フロー、他ライブラリとの照合、Parquet・DuckDB、焼きなまし法、BP向け試作画面を扱う。最終回には無料のBI・作図ツールと、PyGWalker・Streamlitを使う詳細グラフの構想を載せた。旧原稿5本は `articles/backup/` に保管した。 [編集メモ](ZENN_EDITORIAL_NOTES.md)
- H2O AutoMLのIris・Wine照合に使った実験コードと、実行条件・結果・再実行手順を保存した。 [検証記録](../experiments/h2o_sl_crosscheck/README.md)

### 2026年11月19日

- Full Paper初稿・TeXバックアップをPR #4で統合した。続く改訂稿にDS・BPに分かれる運用フロー図を追加し、BP画面に候補比較の棒グラフと日付順の月別推移を実装した。PyGWalker＋Streamlitによる詳細グラフをTo Doに記録した。区切りの収録対象と再開コマンドは作業ログにある。 [11月19日の作業ログ](THREAD_SUMMARY_20261119.md)

- Raisinで、元の900行、面積条件のみの665行、先頭250行の品種別件数を照合した。抽出後に内訳を点検するBP向けの未公開原稿を追加した。 [BP向け原稿](../articles/backup/diy-automl-bp-filtered-rows.md) · [再実行手順](DATA_AUDIT.md#学習用csvを抽出する)
- TensorFlowとPyTorchの予測確率を比べるDS向けの未公開原稿を追加した。保存済みlogitからlog lossとBrier scoreを再計算し、Wineで再標本化を1,000回から20,000回に増やすと、95%区間がわずかにゼロをまたぐことを確認した。 [DS向け原稿](../articles/backup/diy-automl-ds-backend-probabilities.md) · [比較実験の手順](../experiments/dl_backend_crosscheck/README.md)
- 16 GBのPCで、模擬CSVを最大100万行まで点検・圧縮し、抽出した最大1万行で5モデルを比較した。各条件3回の計測と出力検証を行い、全体向けの「開発メモ (2)」を下書きした。 [原稿](../articles/backup/diy-automl-development-note-02.md) · [測定コードと実測値](../experiments/tabular_scale_benchmark/README.md)
- Iranian Churnの公開CSV 3,150行を使い、点検・圧縮・抽出・学習の負荷を実測した。学習用の7特徴量で解約ラベルが異なる組を点検し、今回の実験用に2,754行に整理した。モデル比較の保留テストでは解約80件のうち54件を拾い、26件を見逃した。 [計測と検証](../experiments/bp_churn_pilot/README.md) · [BP向け原稿](../articles/backup/diy-automl-bp-churn-pilot.md)
- 区切りの検証では、WindowsのPython 3.13.17でTensorFlow・DuckDB・PyArrowを使い、pytest全229件が通過した。変更したZenn原稿7本はHTML変換と未公開設定を確認した。
- Annealing check、サンプルCSV、データ点検・圧縮・抽出、Windowsでの実測とZenn下書きをPR #1で `main` に統合した。Zennの原稿は未公開。 [統合したPR](https://github.com/okamasaya/DIY_AutoML/pull/1)
- Windows向けのBP画面 `bp-preview` を `codex/bp-audit-preview` に追加した。CSVと正解列を選び、既存の `prepare_bp_csv` を呼んで点検結果を画面とExcelで確認する。 [画面の起動と使い方](DATA_AUDIT.md#データ点検の画面を使う)
- Windows画面でRaisinの正解列を選び、900行・2品種各450件の表示と、Parquet・Excelの保存を確認した。Iranian Churnと不正なCSVでも画面の出力を検証し、既存のpytest全229件が通過した。画面の変更は作業ブランチに保存している。
- 続いて学習に使う列を選び、抽出後を再点検する画面を追加した。Iranian Churnの3,150行で特徴量13列から7列に絞ると、行順・正解ラベルを保ったままラベル不一致が14組から20組になった。CSV・Parquetからの抽出と再点検、点検後の入力変更の検出を含め、pytest全233件が通過した。
- 抽出後の点検から既存のCPU 5モデル比較へ接続し、日本語の評価Excelを追加した。Iranian Churnの7特徴量・3,150行をWindows画面で実行し、保留630行の581正解、49誤分類、学習側にも同じ入力値があった107行を保存配列・元データ・Excelと照合した。pytest全235件が通過した。 [画面からのモデル比較](DATA_AUDIT.md#画面からのモデル比較)
- BP画面と `select` に、IDまたは同じ数値入力でグループ化する分割を追加した。Iranian Churnの同じ3,150行をWindows画面で使い、学習側にも同じ入力があった保留行が107件から0件になった。保留564グループ・628行の結果、学習側5分割でのグループの分離、別計算したF1の再標本化1,000回を保存結果と照合した。pytest全239件が通過した。 [グループ単位の分割](DATA_AUDIT.md#グループ単位の分割)
- 日付順の分類評価をBP画面と `select --time-column` に追加した。UCI Bike Sharingの2,913行で、最新146観測日・582行を保留し、点検、Parquetからの抽出、期間順のモデル比較、通常・日本語・図付きExcelを照合した。ランダムフォレストのmacro F1は0.638、多数派だけで答えた場合は0.448。pytest全244件が通過した。保留期間の性能値を出し、時間依存を考慮した区間やラベル確定までの待機期間は今後の課題とした。 [日付順の分割](DATA_AUDIT.md#日付順の分割)
- 日付順の保留テストに、学習側の曜日・時間帯別の多数決と、月別・ラベル別の成績を追加した。Bike Sharingの同じ582行で、曜日・時間帯の多数決は430件正解・macro F1 0.656。前回のモデル予測が一致すること、別計算した曜日・時間帯の多数決、通常・日本語・図付きExcelを照合した。pytest全246件が通過した。 [月別の成績と単純ルール](DATA_AUDIT.md#月別の成績と単純ルール)
- CSV点検から評価Excelまでを11月19日のマイルストーンとして記録した。保存済みの行単位・グループ単位・日付順の評価と図付きExcelを再検証した。対応する作業ブランチは `codex/bp-audit-preview`。再開時は日付順の評価に合う差の区間と、ラベル確定までの時間を考慮した分割の設計から始める。 [マイルストーン](BP_CLASSIFICATION_MILESTONE_20261119.md)

### 2026年11月18日

- WindowsのPython 3.13.17で `rank-sl`、`audit-uncertainty`、分類品質レポートを検証した。AutoGluon、TensorFlow、PyTorchとの同一条件の比較と、依存の再構築手順を[11月18日の作業ログ](THREAD_SUMMARY_20261118.md)に記録した。
- 続いてCPU版の `annealing-check` を実装した。Irisでは全15候補を照合し、Wineでは探索手法ごとに320回のCV学習で比較した。QUBOとQuantum Annealingは将来テーマとする。 [実装と検証結果](ANNEALING_CHECK.md)
- 親記事にWineの例、DS向け記事にIris・Wineの同予算比較と再実行手順を追記した。探索seedを変えた結果と固定モデルの保留テスト区間を記載し、実装・原稿を `codex/annealing-check` にまとめている。次の開発項目は、欠損・重複・クラス件数や評価単位を記録するデータ点検。 [親記事](../articles/diy-automl-evaluation-framework.md) · [DS向け記事](../articles/diy-automl-ds-uncertainty.md) · [ロードマップ](ROADMAP.md)
- 軽量な分類サンプルとして、UCIのSeedsとRaisinを数値7列のCSVに変換して追加した。WindowsのCPUで `select` と `rank-sl` の計4出力を検証した。BP向けの初回比較はCPUの主要モデルを使い、Annealing checkはDS向けの任意実行として扱う方針を記録した。 [出典・負荷・再実行手順](../data/reference/README.md) · [利用者別の設計](AUDIENCE_PLAN.md)
- 学習前の `audit-data` を追加した。欠損・非有限値・重複・ラベルの不一致候補・クラス件数・指定したIDと時刻をExcelとJSONに残す。次の開発項目は、点検で分かった評価単位に合わせた顧客・回答者・時間の分割。 [データ点検の手順](DATA_AUDIT.md)
- `audit-data --convert` でParquetとDuckDBを任意出力できるようにした。既定ではCSVの値を文字列として保持し、`numeric` 指定時は型を付けても精度を保てる特徴量を変換する。中継ファイルの元CSVと行数・列型はmanifestで照合する。 [変換手順](DATA_AUDIT.md#parquetとduckdbへの変換)
- 元CSVを原本として保管し、大きいデータの反復処理には圧縮Parquetを優先する。DuckDBでParquetを直接読み、絞った行と列を後工程に渡す。 [Parquetでの作業手順](DATA_AUDIT.md#parquetとduckdbへの変換)
- `extract-data` を追加した。Parquet・DuckDBから列・AND条件・件数を指定してCSVを生成できる。抽出条件と元ファイルのハッシュを保存し、Raisinで抽出から再点検・学習まで照合した。 [抽出手順](DATA_AUDIT.md#学習用csvを抽出する)
- BP向けに `prepare-bp` を追加し、日本語要約と任意の作業用Parquet圧縮を検証した。全体向け開発メモ (1) の下書きと、全体・DS・BPそれぞれの次の投稿候補を保存した。 [BP向けの手順](DATA_AUDIT.md#ビジネス向けの点検と圧縮) · [開発メモ (1)](../articles/backup/diy-automl-development-note-01.md) · [投稿候補](ZENN_EDITORIAL_NOTES.md)

### 2026年11月12日

- 対象リポジトリ：`okamasaya/DIY_AutoML`。通常の参照先は`main`、対象版は0.4.0a7。
- [修正方針](REVISION_POLICY_20261110.md)を保存済み。方針文書を追加したコミットは[e7d7e07](https://github.com/okamasaya/DIY_AutoML/commit/e7d7e071ca9541727e59304c1d42723746b4a700)。
- 2026年11月12日、利用者から親・DS・BPのZenn URLと、記事リンクを掲載先へ統一する依頼を受けた。3原稿、Letter資料、README内の該当リンク13か所をローカルで修正した。
- 続く依頼で、親記事を誤差の重要性→途中経過の保存→scikit-learn/TensorFlowのサンプル→誤差を添えた読み方、という流れへ改稿した。素粒子実験の視点は導入に用い、著者の経歴は創作していない。詳しくは[編集メモ](ZENN_EDITORIAL_NOTES.md)の「親記事の改稿と実測図」。
- 追加方針を受け、定番データでの検証から、性質をまだ把握しきれていないデータの理解・品質の議論へ進む方向を親記事の導入・結論に追記した。統計量・処理による変化・誤差を順に確認する将来の流れを示し、誤差伝搬の公式は今回は載せていない。
- 保存済みの3データ・全2学習seedから区間表示の比較図、乳がんの学習履歴と2指標のbootstrap図を追加した。再描画コードは `scripts/render_evaluation_article_figures.py`、図は `images/diy-automl/evaluation-*.png`、根拠とハッシュは [描画記録](figures/evaluation-article-data.json)。新しい学習やアプリ機能の追加はしていない。
- 利用者が親記事の改稿を確認し、commit・push・mainへのmergeを依頼した。作業ブランチは `docs/evaluation-uncertainty-process`、反映先は `main`。対応するコミットと統合履歴は、親記事と本書のGit履歴で確認できる。
- 記事の `published: false` とアプリ本体は変更していない。Zenn掲載版の更新操作は行っておらず、GitHubへの反映とは区別する。
- 親記事の改稿はコミット `81feaa9`、mainへのマージは `1d2d65a`。その後、利用者からZennでの公開完了の共有があった。
- 公開後の依頼により、相関図の両軸を0.75〜1.25に広げ、楕円を0〜1で切り落としていた制限を解除した。図・本文の図注・再描画コード・描画記録を更新した。点群・統計量・元データ・他の2図は不変で、楕円全体が新しい表示範囲内に収まることを確認済み。追加修正のブランチは `docs/joint-bootstrap-axis-range`、反映先は `main`。
- 利用者が広い範囲の図を確認した後、両軸を0.80〜1.05にズームする依頼を受けて調整した。図注に拡大表示であることを追記し、楕円を0〜1で切り落とす制限は戻していない。今回のブランチは `docs/joint-bootstrap-zoom`、反映先は `main`。
- DS記事を、誤差の分類と系統的な偏りの確認→AutoGluonのstddevの定義→親記事の図の表記・数式・再計算例→実行と検証、の順へ更新した。DS志望者向けの用語説明を加え、配布・別frameworkの展望は折りたたみへ移した。
- 公式資料6件の版と内容を確認し、Irisの1,000反復とCLI/APIの実行例を検証した。裏付けは [DS_UNCERTAINTY_EVIDENCE.md](DS_UNCERTAINTY_EVIDENCE.md)、結果は [検証記録](../tests/results/editorial-ds-uncertainty-20261112.json)。今回のブランチは `docs/ds-uncertainty-guide`、反映先は `main`。既存図やアプリ本体は変更していない。
- DS記事はZennローカルプレビューの1280px/390px幅で4画像と数式31か所を確認済み。KaTeX構文・ページ内JavaScriptエラーなし。検証時のCDN取得とCLI固有の幅への対応、公開サイト未検証の範囲は上記裏付け文書に記載した。
- 利用者の依頼で、DS記事に「今後の課題：時系列の予測区間と性能評価」を追記した。予測範囲は最大誤差の上限とはしないこと、将来の値と性能指標の区間の違い、rolling-origin・先の長さ別の被覆率/幅・依存を保つ再標本化・時点別と経路全体の違いを記載した。ROADMAPと評価設計にも未実装の課題として反映した。今回のブランチは `docs/timeseries-uncertainty-roadmap`、反映先は `main`。
- BP記事を「何が不確実なのかを見える形にし、次の確認へつなげる」語り口へ更新した。Irisで現行APIを実行し、日本語要約を加えた実物Excel・先頭シートのPDF・表示画像を追加した。学習側120件で選んだSVMは評価30件中29件正解、1件誤り。親記事のMLPとは別例で、要約の追加はIris専用の記事用スクリプトである。
- ホテル・カフェ券・通販の既存予測は変更せず、同じ行でのモデル−参考ルールの差を2,000反復で補足集計した。全範囲−1〜1を確認後、−0.13〜0.13へ拡大した比較図を追加。学習・選定の変動や人/時間の依存は含まず、パッケージ本体の比較機能を実装した記録ではない。
- BP向けの過去のトレンド・季節性の整理を、将来予測や施策の因果効果と分けて今後の予定へ追記した。再現手順・範囲は [BP_OUTPUT_EXAMPLE.md](BP_OUTPUT_EXAMPLE.md)、数値・ファイル・PC/モバイル表示の確認は [検証記録](../tests/results/editorial-bp-output-20261112.json)。ブランチは `docs/bp-output-example`、反映先は `main`。アプリ本体・依存とZenn公開フラグは変更していない。
- 利用者がBP記事とIrisの出力見本を確認し、そのままcommit・push・mainへのmergeを依頼した。保存・統合の対象は原稿、実物出力、作成スクリプト、確認記録と関連文書。対応するコミットと統合履歴はGitで確認する。Zenn掲載版への反映は別操作として扱う。
- 保存時には、この見本のCSVに限ってGitの改行自動変換を無効にし、入力・図付き出力の検証用ハッシュを維持する設定を追加した。
- BP改稿は`da71286`でコミット・pushし、`57412b5`でmainへmerge・push済み。別フォルダへのcloneで変更38ファイルのバイト一致、成果物28ファイルのハッシュ一致、リモートmainのSHA一致と作業ツリーのクリーンを確認した。
- 利用者の依頼で、スレッド全体のまとめと新しいスレッドでの再開手順を [THREAD_SUMMARY_20261112.md](THREAD_SUMMARY_20261112.md)へ保存した。記事・数値・出力は保持し、今回の追加は引継ぎ文書と現状表示の更新のみ。

| 作業 | 状態・分担 |
| --- | --- |
| 記事間リンクをZennへ統一 | 利用者指定の3 URLへローカル原稿・案内資料を修正済み。Zennへの接続はプロキシ403で、掲載版との照合は未実施 |
| 親記事の誤差評価の導入 | 改稿済み。誤差の由来と影響、データ品質、途中経過の保存を説明し、実測の3図へつないだ |
| 結果の解釈・結論の修正 | 親・DS・BPの記事で、誤差の意味・条件・次の確認を整理済み |
| 実行結果・Excelの紹介 | BP記事にIrisの実物Excel/PDFと、その先頭シートの画像を追加。日本語シートの追加は記事用アダプタ |
| 差の区間等の実装 | BP記事用の補足集計・比較図は追加済み。パッケージ本体の汎用比較機能は後続 |

次の一手：利用者がZenn掲載版へBP記事・画像・実物出力へのリンクを反映する。Zenn掲載版との照合・更新は、GitHubでの保存・main統合と区別して扱う。

親記事の今回の図は、保存済み学習3出力・誤差評価3出力を既存検証器で再検証し、点推定と一部再標本化をscikit-learnで計24照合して生成した。入力ファイルのハッシュ不変、記事の数値・画像パス・Zenn形式を確認済み。Zenn CLI 0.5.14とChromium/Playwrightで1280px/390px幅の表示、全3画像、details変換を確認した（モバイル幅ではプレビュー用サイドバーを閉じた）。新しい学習やパッケージ全テストの再実行は対象に含まない。

## 関連する記録

- [11月19日の作業ログ・再開手順](THREAD_SUMMARY_20261119.md)

- [このスレッドのまとめ・新しいスレッドでの再開手順](THREAD_SUMMARY_20261112.md)
- [今回の修正方針・レビュー17件の扱い](REVISION_POLICY_20261110.md)
- [完了事項と開発ロードマップ](ROADMAP.md)
- [誤差評価の設計](UNCERTAINTY_DESIGN.md)
- [Gitからの再開・コミット手順](COMMIT_GUIDE.md)
- [再実装・復旧の経緯](RESET_HANDOFF.md)
