# DIY_AutoML 新しい環境への引継ぎ

2026年11月30日（日本時間）の再開地点です。開発とZenn・DEV Communityでは **DIY_AutoML**、配布とQiitaでは **UC_AutoMaiL** を使います。pipの名前は `uc-automail`、Pythonの入口は `import uc_automail as uc_al` です。 [開発リポジトリ](https://github.com/okamasaya/DIY_AutoML)

## Gitを復元する

移行用の `DIY_AutoML-handoff-20261130.bundle` を新しい環境へコピーします。bundleにはこの文書、作業ブランチの全履歴、ローカルで追加した配布候補・検証資料・投稿原稿が入っています。空の作業フォルダーで、下の例の `$bundle` を実際の保存先に合わせて実行します。

```powershell
$bundle = 'C:/path/to/DIY_AutoML-handoff-20261130.bundle'
git clone --branch codex/evaluation-synthesis-publication $bundle DIY_AutoML
Set-Location DIY_AutoML
git remote set-url origin https://github.com/okamasaya/DIY_AutoML.git
git fetch origin
git status --short --branch
git log -3 --oneline
```

すでにGitHubから作業フォルダーを用意した場合は、そのフォルダーでbundleを取り込んで新しいブランチを作れます。

```powershell
$bundle = 'C:/path/to/DIY_AutoML-handoff-20261130.bundle'
git bundle verify $bundle
git fetch --no-tags $bundle refs/heads/codex/evaluation-synthesis-publication
git switch -c codex/resume-20261130 FETCH_HEAD
```

| コミット | 内容 |
| --- | --- |
| `9f10d2d` | 作業ブランチのリモート追跡上の基点。前回の論文と図付き記事は `main` の `4a18cd0` までに反映 |
| `50de948` | `0.4.1a2` の配布候補、時系列・GNSS・軌道の検証、失敗例、Fabric設計 |
| `b75cabd` | 予測区間の対比を扱うZenn・DEV Communityの原稿と図 |

bundleの先頭にはこの引継ぎを追加したコミットがあります。移行前の作業フォルダーで取得した大容量の入力や帳票は、必要な実験から再取得します。出典、チェックサム、再実行手順は下の各資料にあります。 [研究と開発全体の引継ぎ](HANDOFF.md)

## 配布候補を試す

配布候補を作った時点のTestPyPI公開版は `0.4.1a0` です。次の候補は `0.4.1a2`。以前の `0.4.1a1` 候補も保存されています。候補のwheelはWindowsのPython 3.12、ソース配布物は3.13で確認しました。TensorFlowとPyTorchを入れた開発環境で361件のテストが通過し、試用ノートもローカルで全5コードセルを実行しています。 [配布物と変更点](../PyPI/candidates/0.4.1a2/RELEASE_NOTES.md) · [SHA-256と検証記録](../PyPI/candidates/0.4.1a2/release.json)

Python 3.12以降で、まずwheelを新規環境に入れて版を確認します。

```powershell
python -m venv .venv-release
$trialPython = '.venv-release/Scripts/python.exe'
$wheel = 'PyPI/candidates/0.4.1a2/uc_automail-0.4.1a2-py3-none-any.whl'
& $trialPython -m pip --isolated install --index-url https://pypi.org/simple/ $wheel
& $trialPython -m pip check
& $trialPython -m uc_automail --version
```

Irisや複数ステップ先の評価は試用手順から実行できます。TestPyPIで候補を公開する際はwheelとソース配布物を使い、登録後に再取得してハッシュを照合します。 [Windows・Colabの試用手順](../PyPI/TRIAL.md) · [TestPyPIでの導入確認手順](../PyPI/README.md#testpypiで導入を確認する)

開発を続ける環境は、試用環境と別に作ります。

```powershell
python -m venv .venv
$devPython = '.venv/Scripts/python.exe'
& $devPython -m pip install -e '.[dev]'
& $devPython -m pytest -q tests/test_series_horizons.py tests/test_series_backtest.py tests/test_series_forecast.py tests/test_series_model_search.py
```

## 記事と検証結果の入口

- **ZennとDEV Community**。予測区間の更新を対比した新規の下書きです。本文のPython例は `0.4.1a2` で再実行済みです。DEV版の固定画像URLは `50de948` がGitHubに反映された時点から使えます。 [Zennの日本語原稿](../articles/diy-automl-adaptive-forecast-intervals.md) · [DEV Communityの英語原稿](dev_community/diy-automl-adaptive-forecast-intervals.md) · [投稿用PNG](../images/diy-automl/adaptive-interval-comparison.png)
- **時系列の区間更新**。点予測を固定した8ケースで、区間スコアの変化はAirPassengersで−74.5%、家電消費電力量で+30.9%。NYC Taxiの3時間先は、同じ点予測で短い経路を使って校正すると被覆が87.8%から95.4%になりました。M4は使える経路が各系列3本または5本の場合に被覆が低下しました。 [8ケースの集計](../experiments/horizon_wheel_regression/README.md#記事用の比較) · [NYC Taxi・M4の比較](../experiments/horizon_wheel_regression/ADDITIONAL.md)
- **その他の資料**。Full Paper・Letter、失敗例と個々の評価行、GPS測距の再構築、Fabricの1取引日先デモ設計を参照できます。 [論文と再現資料](papers/DIY_AutoML_Evaluation_Synthesis_20261129/README.md) · [失敗例の記録](EXPERIMENT_FAILURES.md) · [GNSSの検証](../experiments/gnss_height/README.md) · [Fabricの要件定義](../doc/ms_fabric/requirements.md)

## 次は時系列モデルの探索空間を絞る

予測先ごとに直近値と季節ナイーブを基準に置き、既存の全候補と、自己回帰やカルマンを必要に応じて追加した候補集合を比べます。同じ時系列分割で保留RMSEと探索・学習時間を測ります。まず保存済みの期間別・予測先別・候補別の選定RMSEを使い、評価条件を決めます。

区間校正を比較するときは点予測を固定し、校正に使えた経路数、被覆、区間幅と上下別の外れを記録します。 [探索空間の検証計画](ROADMAP.md#次の時系列検証で探索空間を絞る) · [候補別の選定RMSE](../experiments/horizon_wheel_regression/article-results.json)

新しいスレッドの最初の依頼には、この文書の場所を添えて「時系列モデルの探索空間を絞る検証から再開したい」と伝えると、配布と記事の状況も一緒に引き継げます。
