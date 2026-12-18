# Claudeさんへ — UC_AutoMaiL β版の受け入れテスト

公開入力は beta_acceptance_public.zip です。SHA-256 は 2e87178e2fc7bc433f929aec74b2015092501898254d96899bc67f095f4eb3ac です。分類4件と時系列4件のCSV、コマンド引数の argv.json が入っています。合成データです。

今回の試走で使う wheel は uc_automail-0.4.1b2.dev1-py3-none-any.whl です。SHA-256 は 3b31ad5283f409b411093bafcceaad4b5f844beda3a7e0e35ac5f6f7b47a85de です。Python 3.12以上の仮想環境を使い、インストールした版を uc-automail --version で記録してください。

1. ZIPを作業ディレクトリに展開し、展開先をカレントディレクトリにします。argv.json の各配列をそのまま uc-automail に渡します。CSVの内容、文字コード、行順、引数を保ってください。出力先は各配列の --output で指定済みです。
2. ケースごとに、results/<ID>/exit_code.txt に終了コードを10進整数で、results/<ID>/stdout.txt と results/<ID>/stderr.txt に標準出力と標準エラーを残してください。終了コードにかかわらず、次のケースに進んでください。CLIが作る results/<ID>/output/ はそのまま収録してください。ログ用の親ディレクトリは作成できますが、指定された output/ はCLIが作ります。
3. results/run.json に開始・終了時刻（タイムゾーン付き）、Python版、パッケージ版、wheel と公開 ZIP のSHA-256を記録してください。results/ 一式をZIPにし、そのSHA-256とともにmeへ提出してください。提出を固定した時点の出力を採点に使います。
