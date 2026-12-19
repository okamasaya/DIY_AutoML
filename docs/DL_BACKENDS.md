# TensorFlowとPyTorchでのニューラルネットワーク学習

UC_AutoMaiLでは、数値CSVの分類用MLP（隠れ層32・16・8）をTensorFlowまたはPyTorchで学習できます。下記はこのリポジトリの開発版の手順です。Pythonの入口は両方とも `import uc_automail as uc_al` です。

現在固定しているTensorFlow 2.20.0を使う `dl`・`dl-both` はPython 3.12または3.13の環境を対象とします。Python 3.14では `dl-torch` の依存解決を確認済みです。PyPIからパッケージを入れた場合は、利用するPython環境で `python -m pip install "uc-automail[dl]"`、`python -m pip install "uc-automail[dl-torch]"`、または `python -m pip install "uc-automail[dl-both]"` を実行してください。

## BP向けに一方を選ぶ

既存のTensorFlow環境でこれまでの結果を再現したい場合はTensorFlowを選びます。PyTorch環境を使っているチームはPyTorchを選べます。どちらも学習に使った行で標準化し、保留したテスト行の指標と各エポックの履歴をExcelに出します。

| 選択 | 特徴 | リポジトリから入れる追加依存 |
| --- | --- | --- |
| `tensorflow` | 既定。Kerasでモデルを構築し、`tf.data` で学習行を並べ替えます。 | `python -m pip install -e ".[dl]"` |
| `pytorch` | CPUで実行し、PyTorchの層・損失・Adamを使う学習ループです。モデル内部や学習ループを調べるときに使えます。 | `python -m pip install -e ".[dl-torch]"` |

選んだ方の追加依存を入れます。BPプレビューでは、点検と列の抽出後に「ニューラルネット…」を押すと選べます。行単位の分割を使い、選んだ一方でCPU学習を30エポック実行します。CLIまたはPython APIからも選べます。CLIでTensorFlowを選ぶ場合は `--dl-backend tensorflow` にします。 [画面での操作](DATA_AUDIT.md#画面からニューラルネットを試す)

```sh
python -m uc_automail run --csv data/reference/iris.csv --target target --methods dl --dl-backend pytorch --epochs 30 --output runs/iris-pytorch
```

```python
import uc_automail as uc_al

result = uc_al.run_csv(
    "data/reference/iris.csv", "target", "runs/iris-pytorch-api",
    methods="dl", dl_backend="pytorch", epochs=30,
)
```

`report.xlsx` の `DL_Result` に保留テストの指標、`DL_History` に学習・検証の推移が入ります。`manifest.json` には選択したバックエンドと依存バージョンを記録します。`repeat-dl` と `uc_al.repeat_deep_learning_csv` でも同じ選択ができます。選択した環境を再利用するときは記録されたバージョンと学習条件を揃えてください。CPU版の導入方法と対応環境は各公式ガイドで確認できます。 [TensorFlowのインストール](https://www.tensorflow.org/install/pip) · [PyTorchのインストール](https://pytorch.org/get-started/locally/)

## DS向けに両方を比較する

`python -m pip install -e ".[dl-both]"` で比較用の依存を入れてから、専用の比較を実行します。PyTorchのCPU版を明示して導入するWindows手順もあります。 [CPU比較のセットアップ](../experiments/dl_backend_crosscheck/README.md)

```sh
python -m uc_automail compare-dl-backends --csv data/reference/iris.csv --target target --training-seeds 42 43 44 --output runs/iris-dl-comparison
```

```python
import uc_automail as uc_al

result = uc_al.compare_dl_backends_csv(
    "data/reference/iris.csv", "target", "runs/iris-dl-comparison-api",
    split_seed=42, training_seeds=[42, 43, 44], epochs=100, batch_size=16,
)
```

別々のCPUプロセスで同じ分割、標準化、Float32入力、初期重み、ミニバッチ順を使います。Adamの設定値を揃え、更新は各フレームワークが実行します。通常の単独実行では各バックエンドの初期化と学習順を使うので、条件を揃える場合はこの比較コマンドを使います。

| Excelのシート | 確認できる差 |
| --- | --- |
| `Forward_Parity` | 共通の初期重み、または学習済み重みで予測したときのlogit・確率・ラベルの差 |
| `Trained_Comparison` | 各バックエンドで学習した後の予測確率・logitの最大差と、予測ラベルの不一致数 |
| `Test_Scores` / `Backend_Differences` | 各seedの指標と、同じテスト行を再標本化した指標差の区間 |
| `Epoch_History` | 学習・検証の精度と損失の推移 |

予測ラベルがすべて一致したかは `manifest.json` の `classification_agreement` でも確認できます。IrisとWineでは3つの学習seedでラベルとmacro F1が一致し、予測確率の最大差はそれぞれ0.03053、0.00211でした。モデルやseedを評価結果から選ぶ場合は、保留テストと別のデータで選定してください。 [実行条件と比較結果](../experiments/dl_backend_crosscheck/README.md)

## 保存形式

共通コードが分割と標準化を管理し、各アダプターが返す指標・履歴・予測・重みの整合性を検査します。両方の重みは `(入力次元, 出力次元)` の共通形式で保存します。学習seedの反復は、途中で失敗した場合にも取得できた履歴を出力します。従来のTensorFlowで保存したschema 2・5のレポートも引き続き読み込めます。 [学習seedの反復](DL_REPEAT_GUIDE.md) · [評価値の誤差評価](METRIC_UNCERTAINTY_GUIDE.md)

## 新しい学習ライブラリの追加・更新チェック

1. **導入できる環境**を確認する。対象バージョン、ライセンス、Python、OS・CPUアーキテクチャ、CPU/GPUの対応と配布元を公式情報で照合する。コア・既存バックエンド・追加候補を、実際のwheelから新規仮想環境に入れて `pip check` を実行する。導入を試した組み合わせと未確認の組み合わせを記録する。
2. **呼び出しと依存の分離**を確かめる。学習時に選んだライブラリを読み込む。コアで通常の分類が動くこと、片方だけの環境で学習できること、未導入時に対応する追加依存を案内することを確認する。追加依存は `pyproject.toml`、バックエンド名とimport名は `deep_learning.py`、依存の配布名はアダプターからたどれるようにする。
3. **同じ用途として比較できる条件**をそろえる。学習行だけで標準化し、分割・クラス順・dtype・乱数条件を記録する。共通MLPなら重みの向き、学習履歴、予測・指標の契約と失敗時の部分保存を確認する。共通の初期重みと学習順を渡せるなら、同じ重みでの推論差と、独立学習後のラベル・確率・指標差を調べる。TensorFlowとPyTorchの既存比較は既存ペアで引き続き実行できることを確認する。
4. **変わった結果と所要資源**を確認する。通常の入口、単回・反復、既存レポートの検証、Excel、BPで採用する場合は画面と導入案内を試す。少なくとも同じ入力と条件で時間・メモリ・エラーを記録し、既定値の変更や対応環境の追加は、その結果を基に判断する。

### 実行できる確認

リポジトリのルートから、各仮想環境のPythonで以下を実行します。`--profile` は環境に入れた追加依存に合わせ、`--output` には新しいフォルダーを指定します。配布検証時はwheelを入れた仮想環境を使い、開発ソースへの `PYTHONPATH` を外します。`check.json` に実際に使ったパッケージの場所、実行環境、確認結果が残ります。

| プロファイル | 仮想環境に入れる追加依存 | スモーク確認 |
| --- | --- | --- |
| `core` | コアのみ | 通常の分類、任意ライブラリの遅延読込、未導入時の案内 |
| `tensorflow` | `dl` | TensorFlowの単回・反復、PyTorch未導入時の案内 |
| `pytorch` | `dl-torch` | PyTorchの単回・反復、TensorFlow未導入時の案内 |
| `both` | `dl-both` | 両方の単回・反復と同一条件比較。共通重みのFloat32予測確率差はIrisで `1e-6` 以下を確認し、学習後の差は記録する |

```sh
python scripts/check_dl_backends.py --profile both --output runs/check-dl-both
```

スモーク確認はIrisの短い学習で行います。開発環境では別途 `python -m pytest -q` で全体を確認します。精度や再現性を比較する変更では、Iris・Wineの100エポック比較も実行し、学習後のラベルや確率に出た差を調べます。 [比較の再現手順](../experiments/dl_backend_crosscheck/README.md)
