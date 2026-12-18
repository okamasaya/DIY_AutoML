# UC_AutoMaiL用ロボット制御・測定ずれサンプル

卓上ロボットの単関節と、直線軸・リンクの測定を模擬した合成データです。7本のCSVにそれぞれ1,000行を収録しています。温度は°C、変位はmm、関節角度はradで、列名にも単位を付けています。

## 学習用の3セット

| データ | 行×列 | 用途 |
| --- | ---: | --- |
| [模倣学習](robot_imitation.csv) | 1,000×8 | 25本のデモ軌道を各40ステップ記録。現在の角度・角速度と目標角度から、次に適用するトルクを回帰するか、逆転・保持・正転を分類する。 |
| [センサー観測](robot_sensor_observations.csv) | 1,000×10 | 内部・外部角度、角速度、電流、温度、振動で特徴抽出、クラスタリング、異常検知を試す。 |
| [強化学習の遷移表](robot_rl_environment.csv) | 1,000×10 | 200状態×5行動の決定論的な環境。角度をゼロ付近に戻し、角速度も小さくする。 |

### 教師あり学習

1行は制御入力を適用する直前の状態です。デモの制御器が決めた連続トルクを `action_torque_nm`、±0.16 N·mを境に3区分へ変換したラベルを `action_class` に保存しています。特徴量には `angle_rad`、`velocity_rad_s`、`target_angle_rad`、`angle_error_rad` を使い、軌道単位で学習と評価を分けます。

このフォルダーから、UC_AutoMaiLの分類評価を次のように実行できます。

```sh
uc-automail extract-data --source robot_imitation.csv --columns episode_id angle_rad velocity_rad_s target_angle_rad angle_error_rad action_class --output imitation-input
uc-automail select --csv imitation-input/data.csv --target action_class --group-column episode_id --output imitation-result
```

トルク回帰では同じ4特徴量を使い、`action_torque_nm` を数値の目的変数にします。例えばscikit-learnの回帰器と `GroupShuffleSplit` を使い、`episode_id` をグループに指定します。

### 教師なし学習

`reference_mode` は、クラスタリング後に照合するためのシミュレーション条件です。通常600行、高摩擦160行、エンコーダ偏り160行、振動異常80行を収録しています。特徴量からは `reference_mode`、`episode_id`、`step` を外します。異常検知を試す場合は、通常運転の軌道でモデルを合わせ、別の軌道で異常スコアを比較できます。

```sh
uc-automail extract-data --source robot_sensor_observations.csv --columns encoder_angle_rad external_angle_rad sensor_angle_difference_rad velocity_rad_s motor_current_a temperature_c vibration_rms_m_s2 reference_mode --output sensor-input
uc-automail run --csv sensor-input/data.csv --target reference_mode --methods ul --output sensor-result
```

### 強化学習

GUI版の強化学習に `robot_rl_environment.csv` を読み込めます。環境に使う列は `state,action,next_state,reward` です。各状態・行動の組は1行で、同じ組を入力すると同じ遷移になります。前後の角度・角速度、トルク、終端フラグも記録しています。

角度25点と角速度8点の格子で状態を表します。1ステップは0.2秒で、5段階のトルクから選びます。物理モデルを積分し、通常の遷移は最も近い格子点へ写します。目標を満たしたときは `goal`、角度限界を越えたときは `joint_limit` で終了します。報酬は目標達成を加点し、角度誤差、角速度、トルクの大きさを減点します。

[Python環境](joint_environment.py)は標準ライブラリだけで実行できます。このフォルダーで次を試せます。

```python
from joint_environment import RobotJointEnv

env = RobotJointEnv(seed=42)
state, info = env.reset(state="q16_v03")
next_state, reward, terminated, truncated, info = env.step("reverse_soft")
print(state, next_state, reward, terminated, truncated)
```

`env.actions` から行動を選べます。Python環境は終端到達か30ステップで1エピソードを終えます。

## 時系列の4セット

GUIで `timestamp` を時間列に、`residual_mm` または `residual_rad` を値列に指定すると、測定値と理論値の差を追えます。残差はすべて **測定値 − 理論値** です。時刻は同じ仮想開始時刻から等間隔に記録しています。 [4つの残差グラフ](drift_overview.png)

| データ | 間隔 | 観察できる違い | 試せる分析 |
| --- | ---: | --- | --- |
| [① 熱膨張](drift_01_thermal.csv) | 20秒 | 稼働中にゆっくり正方向へずれ、停止中の冷却でゼロ付近へ戻る。 | `machine_running` の切り替わりを基準に暖機時間を調べ、`temperature_c` から熱変位を推定する。 |
| [② バックラッシ・パルス抜け](drift_02_backlash.csv) | 2秒 | 往復の方向で誤差が変わり、パルス抜けによる残差が累積する。ホーム復帰は2回。 | `direction` と `reversal_event` で方向差を比較し、`homing_event` の前後で残差を測る。 |
| [③ 外部計測で見えるたわみ](drift_03_external_sensor.csv) | 4秒 | `encoder_mm` は理論値に近い。外部測定 `measured_mm` では負荷と伸びに応じてリンクがたわむ。 | `external_minus_encoder_mm` を `force_n` と `reach_m` に対応づけて補正を試す。外部測定を融合する場合はEKF・UKFの観測として扱う。 |
| [④ Sim-to-Realのモデル差](drift_04_sim2real.csv) | 0.25秒 | 同じトルクを入力しても、模擬実機の慣性と摩擦が変わると応答の振幅・位相がずれる。 | `motor_torque_nm` と実機相当の `measured_rad` から同定し、条件の異なる区間で残差を比較する。 |

④の `plant_*` は生成時に設定したシミュレーションの真値です。同定の答え合わせに使います。予測・補正を学習する際は、残差の計算に使った同時刻の測定値や生成時の真値を特徴量から外し、後半を時系列順に保留します。

時系列のCLI実行例です。残差200点を後半に保留し、カルマンとトレンドを候補にします。

```sh
uc-automail forecast-series --csv drift_01_thermal.csv --time-column timestamp --value-column residual_mm --models kalman trend --holdout-rows 200 --output thermal-result
```

## 確認結果

UC_AutoMaiL 0.4.1b2.dev1で模倣分類、クラスタリング、Q-learning・SARSA、4本の時系列予測を実行しました。①の残差の中央値は、最初の停止直前の約0.156 mmから、冷却終盤の0.002 mmへ戻りました。②の原点復帰では残差が約0.60 mm変化しました。③の理論値に対するRMSEは内部エンコーダで0.009 mm、外部測定で1.53 mmでした。④の残差RMSEは初期180点で0.137 rad、末尾250点で0.385 radでした。

## データの再生成

固定シードは `20261214`。次のコマンドで、別フォルダーに同じ7本のCSVを再生成できます。CSVはUTF-8 BOM付きです。

```sh
python generate_samples.py --output regenerated
```

単関節には慣性、粘性摩擦、クーロン摩擦の近似、重力トルクを入れています。熱変位は温度の一次応答と線膨張、リンクのたわみは片持ち梁の先端荷重で計算しました。各係数とノイズの大きさは練習用に設定しています。 [単関節の運動方程式](https://underactuated.mit.edu/pend.html) [線膨張](https://openstax.org/books/college-physics-2e/pages/13-2-thermal-expansion-of-solids-and-liquids) [片持ち梁のたわみ](https://stuff.mit.edu/afs/athena/course/other/emech/dontindex-build/full-text/emechbk_8.pdf)
