# Zenn紹介記事の下書き

> 初期記事のレビューと掲載準備の記録です。原稿の一覧と今回の下書きは[記事と投稿資料](PUBLICATIONS.md)にあります。 [文書アーカイブ](archive/README.md#過去の原稿と掲載準備)

2026年11月12日の更新：親・DS・BPの改稿は利用者確認後にmainへ統合済み。掲載先URLは共有済みで、親記事は利用者から公開完了の共有がある。以下には各版を作成した当時の記録も含むため、現在の完了・残件は[スレッドまとめ](THREAD_SUMMARY_20261112.md)と[HANDOFF](HANDOFF.md)を優先する。Git原稿の`published: false`は維持し、Zenn側の更新操作は別に扱う。

新規下書きは `articles/diy-automl-evaluation-framework.md` です。過去に作成したとされる5本の原稿は未取得であり、それらを復元したものではありません。今回のコードと実測記録を基に、リポジトリ紹介を1本新しく作成しています。

利用者の追加依頼により、3業務テーマのQuick & dirty実験を親記事へ追記し、`articles/diy-automl-business-three-experiments.md` をビジネス向けの実験解説下書きとして追加しました。両方published=falseです。図はimages/business-quick-20261108/associations.png、加工・評価条件はdocs/BUSINESS_QUICK_RESULTS.md、再実行はexperiments/business_quick_20261108/README.mdにあります。アプリ画面の利用手順とは区別します。

親記事の目的を、利用者が示した「実行結果に誤差評価を含め、データ量・品質について議論したい」という軸で追記しました。現行の条件付き区間と、未実装の学習曲線・再学習/選定の変動は区別します。他のAutoMLにも不確かさを扱う機能があるため、未調査の市場全体について有無を断定せず、評価対象・由来・前提・記録を説明する設計を重視します。詳しくはdocs/UNCERTAINTY_DESIGN.mdです。

続く依頼により、親記事へ統計的な不確かさ、学習手順の変動、数値計算誤差、系統的な偏りの区別を追記しました。ビジネス記事は誤差の平易な説明と公開例/持ち込みデータの対比、DS向けの新規下書き `articles/diy-automl-ds-uncertainty.md` は推定対象・式・評価単位・計算条件・保存結果を扱います。現在の下書きは3本で、すべてpublished=falseです。簡易版は計算量と説明を絞る方針で、重要な前提を省略したり、価格や画面機能を決定した意味ではありません。

Front MatterはZenn公式の形式に合わせ、`published: false` としています。記事の投稿、ZennとのGitHub連携、公開予約、公開操作は行いません。この設定はZenn上の公開設定です。ファイル自体は公開GitHubリポジトリの作業ブランチで閲覧できます。

公式ガイド: https://zenn.dev/zenn/articles/zenn-cli-guide

画像は公式の `/images/` 形式に合わせています（https://zenn.dev/zenn/articles/deploy-github-images）。フロー図はimages/diy-automl/selection-flow.png、編集用ソースはdocs/figures/selection-flow.dotと.mmdです。DOTから生成したPNGで、外部の埋込描画サービスを使わずローカルプレビューでも確認できます。

## レビューとプレビュー

```sh
npx --yes zenn-cli@0.5.14 preview
```

リポジトリのルートで実行し、表示されたローカルURLで下書きを確認します。Pythonの学習環境にNode依存を追加する必要はありません。Webエディタを使う場合は、タイトル・絵文字・topicsを画面側に設定し、Front Matterを除いた本文を貼り付けます。Webエディタを使う場合はPNGをZenn側へアップロードし、本文中の画像URLを差し替えます。GitHub連携の `/images/` 指定をそのままWebエディタへ貼る手順とは区別してください。

## 現在の案内先

2026年11月8日（日本時間）、利用者の依頼により復旧ブランチの成果物をmainへ反映し、記事のリンクとcloneコマンドもmainへ統一しました。既定ブランチは元からmainで、設定の変更は不要でした。`recovery/reimplemented-0.4.0a1-post1` は移行前の履歴として残しています。この移行でZennの公開設定は変更せず、3記事ともpublished=falseです。

温度感を確認した0.4.0a4原稿はGit履歴に残し、今回の親記事は実装済みの図付きExcelに合わせ0.4.0a5へ更新しました。利用者の追加方針に従い、新しいモデルでの改善幅について2022年の木系モデル比較、2025年のTabArena、2025年のTabPFN論文を引用しています。従来手法が有力な条件と新手法が改善した条件の両方を扱い、本リポジトリで最新モデルを比較済みとは説明しません。

DS向けは既存から新しいモデルまで任意の比較範囲、ビジネス向けは扱いやすい業務データと主要モデルを中心にします。ビジネス向け実験解説とDS向け誤差評価の下書きは追加しました。DS向け全コマンドの利用ガイド、画面アプリ・その手順は今後です。方針はdocs/AUDIENCE_PLAN.md、追加モデル・特に重い実験のTo Doはdocs/MODEL_VALIDATION_TODO.mdに記録しています。

データセットは繰り返し参照した開発用、モデル/設定の選定は学習側CVだけ、test区間は固定モデルに条件付き、と区別しています。未見データでの一般的な性能保証や、旧0.4ソースの復元を主張していません。

ライセンスは未選定のままで、記事でも自由利用可能なOSSという説明はしていません。今回の作業でライセンスや配布先、リポジトリ公開範囲を変更していません。

0.4.0a4原稿の手順検証・ローカルプレビューの確認結果は `tests/results/0.4.0a4/`、図付きExcelの実行検証は `tests/results/0.4.0a5/` に保存しています。これらに含まれる記事のハッシュは当時の原稿の記録で、今回の編集後の記事と同一という意味ではありません。記事をZennへ投稿した事実や、利用者が編集後の公開内容を最終確認した事実とも区別します。

3テーマの実験と原稿変換の記録は `tests/results/business-quick-20261108/`、今回の目的・設計の追記は `tests/results/editorial-uncertainty-20261108.json` です。記事や文書のハッシュは各記録作成時点のスナップショットであり、後の編集で過去の検証記録を書き換えません。

利用者別の誤差評価説明を反映した3原稿と関連文書の今回の変換・整合性確認は `tests/results/editorial-uncertainty-audiences-20261108.json` に記録します。新しいモデル学習や、追加診断機能の検証を行った記録ではありません。

0.4.0a6では`uncertainty`を実装し、親・DS記事の対象版を更新しました。bootstrap SE・クラス別区間・通常/層化の2方式・保存結果入口を追記し、ビジネス記事には3テーマで実際に計算したSEと出力先を追加しました。今回の原稿の変換・数値照合は `tests/results/0.4.0a6/editorial.json`、実装の検証は `tests/results/0.4.0a6/verification.json` です。3本ともpublished=falseを維持します。

利用者の追加依頼により、親記事とDS記事に「ビジネス向けは使い勝手を重視した廉価版アプリ、DS向けはPythonで駆動しPyPIへ公開するパッケージ」という完成目標を追記しました。共通の評価コア、DS版の導入から結果検証までの完成条件、TestPyPI→PyPIのα版→正式版という配布方針を記載しています。公開名・ライセンスは未確定で、PyPI/TestPyPIへの公開やアプリ提供を完了した記述にはしません。今回の文書確認は `tests/results/editorial-distribution-goals-20261108.json` です。Zennの3下書きも未公開のままです。

原稿下書きの依頼を受け、親記事を動機→実例→誤差評価→完成形の順で読める一次稿へ整えました。仮題は「機械学習のスコアに、誤差評価まで添えたくてAutoMLを自作しています」です。詳細な導入手順とCVフロー図はDS記事へ移し、ビジネス記事は導入と締めを整えています。外部の参考記事との文体比較は未実施で、これまで確認された語り口を基準にしています。編集意図と確認する観点は[ZENN_EDITORIAL_NOTES.md](ZENN_EDITORIAL_NOTES.md)、今回の変換・数値照合は `tests/results/editorial-readable-drafts-20261108.json` です。公開設定は変更しません。

0.4.0a7では、親/DS記事へPyTorch追加の準備を追記しました。共通処理とTensorFlow学習処理を分離した段階で、実際に使える学習バックエンドはTensorFlowだけです。DS記事にはJAXを未経験の検討候補、Julia/Rust版を方式・時期未定の展望として記載し、公式資料へリンクしています。実装の範囲は[DL_BACKENDS.md](DL_BACKENDS.md)、検証は[VALIDATION_DL_BACKEND_PREPARATION.md](VALIDATION_DL_BACKEND_PREPARATION.md)、原稿の変換・リンク確認は `tests/results/0.4.0a7/editorial.json` です。3原稿ともpublished=falseです。
