# β版 Tech. Note　力学モデルと運動学的フィットのブラインド解析

2026年12月5日作成。試験の事前登録から開示後の採点までを定める。合成振り子の保存結果と変位推定の合成例を使い、真値が既知の状態で採点手順を確認した。本番には評価側が管理する未使用データを用いる。 [α版で決めた検証手順](../alpha/tech-note/decisions.tex) · [合成振り子の対照実験](../../experiments/kalman_sensitivity/CONTROLLED_VALIDATION.md) · [運動学的フィットの再現資料](../papers/DIY_AutoML_Physical_AI_20261129/README.md)

## 採点対象

| 試験 | 解析側が得る入力 | 評価側が保持する参照 | 共通の比較基準 |
| --- | --- | --- | --- |
| 力学モデルによる状態推定 | 時刻、観測、利用可能時刻、制御入力、欠測の印、観測の単位 | 位置・速度の真値。実機では独立した参照計測とその不確かさ | 直近の観測を使う基準と、事前に固定した力学モデルを同じ採点時刻で比較 |
| 運動学的フィットによる変位推定 | 2時点の位置、速度、時刻間隔、計器の分解能、校正データから定めた観測共分散 | 真の変位。実機では推定に使う観測と独立した参照変位とその不確かさ | 拘束なし、厳密拘束、校正時に強さを決めた近似拘束を同じ観測の組で比較 |

前時刻までの予測と、現在の観測を使った推定は別の出力とする。直近値の基準に渡せる観測も、各起点の利用可能時刻で決める。物理パラメーターを推定する試験では、状態の誤差とは別に単位つきのパラメーター誤差を採点する。

力学係数は、参照となる物理量とその求め方、採点する時点、区間の定義を開示前に固定する。振幅や入力の違う軌道を含め、状態推定に使ったモデルの近似を係数が吸収していないかを調べる。既知の真値を使った振り子の対照試験で、状態と係数を別々に採点する手順を確認した。 [係数復元の対照試験](../../experiments/kalman_sensitivity/parameter_recovery.py)

## 開示前に保存するもの

1. 評価担当はデータの出典・独立した参照の作り方、試行単位の識別子、採点対象表を保存する。解析担当へは観測・制御入力と列の定義を渡す。時系列は独立した軌跡、変位は測定の組を単位とする。
2. 解析担当は校正用と採点用の区画、使う版、コードのコミット、対象区間、許す欠測、除外理由、座標・単位の変換、遅着の扱い、初期状態、過程・観測共分散、拘束の強さを記録する。合否に使う誤差・被覆・区間幅の閾値と、最小評価件数も、用途と校正側の記録を根拠に数値で記入する。
3. 各方式の出力を `trial_id`、`sample_id`、時刻、対象量、単位、推定値、区間下限・上限で識別できる表にし、入力、条件表、出力のSHA-256を評価担当に渡す。利用できなかった時点は理由とともに記録する。

### 評価担当との受け渡し

力学モデルと変位推定は、それぞれの方式を比較できるように試験フォルダーを分ける。試行IDを単位に校正用と採点用を分ける。力学モデルでは軌跡全体、変位推定では測定の組全体を同じ区画に割り当てる。

| 時点 | 解析担当が受け取るもの | 評価担当が保管するもの |
| --- | --- | --- |
| 評価の準備 | 観測原本、校正・採点の試行ID、列の定義、条件別の採点対象表 `index.csv` | 採点用の参照値、必要な座標・時刻の対応、参照の測定精度。観測と参照で共用したセンサーや処理があれば、その範囲も記録する。 |
| 条件の確定 | 用途と校正結果を基に合意した `protocol.json`。解析に使う候補版・ソースのコミット、拘束の強さ、時刻と単位の表記を記録する。 | `reference.csv` のSHA-256と確定時刻、合意した `protocol.json`・`index.csv` の控え。 |
| 予測の提出 | 提出した `predictions.csv` と `receipt.json` の控え | 提出一式と受領時刻。`receipt.json` の条件表・対象表のSHA-256を、確定時の控えと照合する。 |
| 参照の開示 | `reference.csv`、参照の由来と不確かさの説明、採点結果 | 開示したファイルと開示時刻。`results.json` の `reference_sha256` を確定時のSHA-256と照合する。 |

変位推定の条件表は、次の形を使える。`null` は本番用の値を決めてから置き換える。`condition` の名前を `index.csv` の各行と合わせ、RMSEと区間幅の上限は `unit` の単位で記入する。出力率と被覆率の下限は0から1の割合で指定する。

```json
{
  "methods": ["unconstrained", "exact", "soft"],
  "nominal_coverage": 0.95,
  "uc_automail_version": "<導入した版>",
  "displacement_models": {
    "displacement_trial": {"observation_covariance": null, "constraint_sd_m": null}
  },
  "targets": [{
    "condition": "displacement_trial",
    "quantity": "displacement",
    "unit": "m",
    "min_scored": null,
    "min_trials": null,
    "min_availability": null,
    "max_rmse": null,
    "min_coverage": null,
    "max_mean_width": null
  }]
}
```

予測の実行前に、合意した条件表と採点対象表だけで件数、試行数、キーの重複を点検する。出力のSHA-256は双方が同じ2ファイルを受け取ったことの照合に使い、評価担当は確定時刻を別途記録する。

```sh
python -I experiments/blind_validation/score.py check-index --protocol protocol.json --index index.csv
```

### 観測から変位推定を実行する

`observations.csv` は `index.csv` と同じ識別列に `x0_m,x1_m,v_m_per_s,dt_s` を加える。位置は同じ軸の始点と終点、速度はその軸の観測値、`dt_s` は2時点の間隔。採点時刻の表記は `index.csv` とそろえる。対象ごとに1行を書き、欠測した測定欄は空にする。元の測定ファイルを変換した場合は、元ファイルのSHA-256と変換方法を条件表に残す。参照列を含む表は予測コマンドで受け付けない。

条件表に導入したパッケージの版を `uc_automail_version` に記入する。`displacement_models` には条件名ごとに、校正から求めた `observation_covariance` と `constraint_sd_m` を記入する。共分散は `(x0_m, x1_m, v_m_per_s)` 順の3×3行列で、単位は該当する2観測の積。近似等速拘束の標準偏差は、`x1 - x0 - dt × v` のモデル誤差をメートルで指定する。しきい値と共分散の根拠を同じ条件表に記録できる。

```sh
python -m experiments.blind_validation.predict_displacement --protocol protocol.json --index index.csv --observations observations.csv --output predictions.csv --receipt receipt.json
```

位置がそろっていれば拘束なしで変位を計算する。速度や間隔が欠けた行では、厳密等速と近似等速の2方式に推定を出せなかった理由を記録する。区間には登録した公称被覆率と、各方式の推定で伝播した共分散を使う。`--receipt` を指定すると、予測時に読み取ったファイルから同時に控えを作る。

## 開示後の採点

- 試行ID・観測IDで同じ行を照合し、採点対象と除外件数を先に確認する。軸と条件ごとに符号付き平均誤差、RMSE、被覆の分子・分母、区間幅を保存する。
- 観測の遅れ、測定誤差、力学の違い、拘束の強さによる影響を、固定した基準と比較する。実測で参照にも不確かさがあるときは、参照の精度と時刻・座標の対応を併記する。
- 初回の集計と、開示後に変更した設定での追試を別の記録にする。追試の妥当性は新しい未使用区間で調べる。

### ファイルの固定と採点

採点ツールは、観測と次の3ファイルのSHA-256を `receipt.json` に保存する。予測ツールが控えを作成した場合は、その控えを使う。別の予測手順で出力したときは `freeze` で作る。評価担当は参照値を開示する前に受領した控えを保管する。採点時は控えとの照合を済ませてから参照を読み込む。受領時点は評価担当側の記録で確認する。 [採点コード](../../experiments/blind_validation/score.py)

| ファイル | 内容 |
| --- | --- |
| `protocol.json` | `methods` に方式名、`nominal_coverage` に公称被覆、`targets` に条件・対象量・単位ごとの判定閾値を入れる。使った版や除外理由などの事前登録情報もここに残せる。 |
| `index.csv` | `condition,trial_id,sample_id,quantity,time,unit`。試行内の採点時点と対象量を行で固定する。 |
| `predictions.csv` | 対象表の列に `method,estimate,lower,upper,unavailable_reason` を追加する。各方式で対象表の全行をそろえる。出せなかった行は3つの数値欄を空欄にして理由を記入する。 |
| `reference.csv` | 開示後に対象表の列と `truth` を受け取る。条件・試行ID・観測ID・対象量で照合し、時刻と単位の表記も一致させる。 |

CSVはUTF-8で保存する。観測原本が複数ファイルの場合は、渡したアーカイブをそのまま `--observations` に指定する。

```sh
python -I experiments/blind_validation/score.py freeze --protocol protocol.json --observations observations.csv --index index.csv --predictions predictions.csv --receipt receipt.json
python -I experiments/blind_validation/score.py score --protocol protocol.json --observations observations.csv --index index.csv --predictions predictions.csv --receipt receipt.json --reference reference.csv --reference-sha256 "<評価担当が確定したSHA-256>" --output results.json
```

`--reference-sha256` には、評価担当が予測提出前に独立して記録していた値を渡す。開示ファイルのSHA-256が一致した場合に、参照値を採点に使う。

各対象に `condition`、`quantity`、`unit`、最小採点行数 `min_scored`、最小試行数 `min_trials`、最小出力率 `min_availability`、RMSEの上限 `max_rmse`、区間被覆率の下限 `min_coverage`、平均区間幅の上限 `max_mean_width` を指定する。出力率の分母には推定できなかった行も含める。RMSEや被覆は各方式が推定を出せた行で算出し、全方式が推定を出せた共通行だけの比較も別欄に保存する。値は時点を同じ重みで集計する。時点間の相関がある試験では、独立な試行数も併せて確認する。

### 既知の真値での採点リハーサル

振り子は保存済みの32軌道を使った。大振幅の各軌道で最初の40時点を除き、非線形の復元力を使ったEKFと線形化したEKFを同じ8,960時点で採点した。変位は1.5秒間の測定1,000組を生成し、等速からのずれの標準偏差を60 mmとして、拘束なし・厳密等速・近似拘束を同じ組で比較した。 [振り子の保存結果と配列の定義](../../experiments/kalman_sensitivity/PARAMETER_RECOVERY.md) · [リハーサルコード](../../experiments/blind_validation/rehearse.py)

| 対象 | 方式 | RMSE | 公称95%区間の被覆数 | 平均区間幅 |
| --- | --- | ---: | ---: | ---: |
| 振り子の角度 | 非線形の復元力 | 7.36 mrad | 8,480 / 8,960 | 28.20 mrad |
| 振り子の角度 | 線形化した復元力 | 47.33 mrad | 2,697 / 8,960 | 26.88 mrad |
| 変位 | 拘束なし | 43.55 mm | 945 / 1,000 | 168.60 mm |
| 変位 | 厳密等速 | 55.89 mm | 420 / 1,000 | 65.09 mm |
| 変位 | 近似拘束 | 36.12 mm | 955 / 1,000 | 138.99 mm |

線形化した復元力と厳密等速では、区間が狭くても参照値を外した割合が増えた。リハーサル用に設定したRMSEと被覆率の両条件を外れたことを、採点結果にも記録した。各方式の数値と閾値は、再実行で書き出す `results.json` と `protocol.json` に残る。

```sh
python -I experiments/kalman_sensitivity/parameter_recovery.py --output runs/parameter-recovery
python -B -m experiments.blind_validation.rehearse --pendulum-source runs/parameter-recovery --output runs/blind-rehearsal
```

本検証では、評価担当が管理する未使用の軌跡・変位データを選び、利用条件と参照の由来を確認する。判定閾値は用途と校正データを根拠に本検証用として確定する。

2026年12月13日の公開前確認では、採点ツールのテスト11件が通過した。既知データの振り子・変位の両方で `check-index` も通過し、予測や参照値のファイルを渡さずに試行数と採点対象を点検できた。本番の初回受け取りは、未使用の観測原本、校正・採点の試行ID、列と単位の定義、`index.csv`。参照値とそのSHA-256は評価担当が予測の受領まで保管する。

変位の既知データ1,000組を新しい観測形式にそろえ、`0.4.1b1` と `0.4.1b2.dev1` を導入した環境で再実行した。予測CSVのSHA-256は両版で一致し、3方式のRMSEと被覆数は上表の結果を再現した。観測表に参照列が混入した場合の拒否、速度欠測時の記録、評価担当が記録したSHA-256と異なる参照の拒否を含む13件のテストが通過した。

### 変位推定の拘束条件を見直す順序

初回のブラインド検証は、拘束なし・厳密等速・近似拘束の3条件で行う。近似拘束の強さは校正用データから定め、参照値を開示する前に固定する。初回の結果を確定した後、追加や変更を行った拘束条件は別の未使用データで現行の3条件と比較する。その際も、RMSE・被覆率・区間幅をまとめて確認する。
