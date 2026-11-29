# Microsoft Fabric 株価予測デモ 基本設計書

版 0.1・設計案。 [要件定義書](requirements.md)

## 構成

```mermaid
flowchart LR
    A["公開用価格・取引日カレンダー"] --> B["OneLake / Lakehouse"]
    C["Data Factory パイプライン"] --> D["Fabric Notebook"]
    B --> D
    D --> E["UC_AutoMaiL"]
    E --> F["予測・評価・実行記録のDeltaテーブル"]
    F --> G["Notebook または Power BI"]
    F --> H["Fabric Data Agent（利用できる環境）"]
```

Spark Runtime 2.0のPython 3.13を最初の実機検証対象にする。UC_AutoMaiLのwheelをFabric環境へ追加して公開し、Notebookに関連付ける。1銘柄の入力はNotebookから小さな配列として渡し、Deltaテーブルの読み書きと実行管理をFabric側に置く。依存の解決と出力の再現を確認してからRuntimeを固定する。 [Fabricランタイム](https://learn.microsoft.com/en-us/fabric/data-engineering/runtime) · [環境へのライブラリ追加](https://learn.microsoft.com/en-us/fabric/data-engineering/environment-manage-library) · [Notebookアクティビティ](https://learn.microsoft.com/en-us/fabric/data-factory/notebook-activity)

## 入出力

| データ | 粒度と主な項目 |
| --- | --- |
| `price_history` | 入力版・銘柄ID・取引日ごとに1行。市場、終値、通貨、終値が利用可能になったUTC時刻、価格調整方式、出典を持つ。 |
| `trading_calendar` | カレンダー版・市場・現地日付ごとに1行。取引日かどうかを持つ。 |
| `forecast_runs` | 実行IDごとに入力ハッシュ、入力版、取引日カレンダー版、予測起点、実行時のUC_AutoMaiL版、wheelハッシュ、処理設定、実行状態を保存する。 |
| `next_forecasts` | 実行ID・候補モデルごとに1行。銘柄ID、起点の日時と取引日、対象取引日、通貨、採用フラグ、予測値、区間上下端、区間水準を持つ。 |
| `backtest_metrics` | 実行ID・候補モデルごとに1行。選定RMSE、保留MAE・RMSE、評価日範囲、評価件数、被覆数、平均区間幅、直近値比のRMSE差を持つ。 |
| `backtest_forecasts` | 実行ID・候補モデル・対象取引日ごとに1行。日別の起点、実値、予測、上下端を可視化に使う。 |

取引日には市場の現地日付を使い、データ利用可能日時と実行時刻はUTCで保存する。実行設定には予測起点、銘柄、市場、入力版、カレンダー版、選定の改善率閾値、モデル候補、変換、保留行数を含める。

## Notebook処理

1. **取り込みと検査。** 指定された入力版を読み、対象銘柄の行を予測起点で切る。起点時点で利用可能な確定終値だけを時系列順に並べる。取引日に照らして必要行の欠測、重複、終値、通貨、調整方式を点検し、版と出典を記録する。
2. **予測。** 終値配列を `uc_al.forecast_series()` へ渡す。既定候補案は直近値、1状態カルマン、水準・傾きカルマン、自己回帰。初回デモでは正の価格に対数変換を使い、改善率の閾値を5%とする。選定と区間校正は保留前に行い、誤差と区間は元の価格単位で出力する。 [現在のAPIと評価手順](../../docs/SERIES_FORECAST.md)
3. **日付を付与。** 配列の最後にある予測・上下端を取り出す。同じ市場カレンダーから起点取引日の次に開く日を求め、その日を対象取引日とする。対象日が決まらない場合は実行状態に理由を残す。
4. **保存。** APIが返す `selected`、`forecasts`、`scores` と分割位置を各テーブルに変換する。学習・選定・校正の日付を作成し、予測値と区間の有限性、モデルごとの件数・必須項目を検査する。

UC_AutoMaiL側の連携実装は、この計算結果からテーブルの行を作る薄いアダプターとする。OneLakeアクセス、日時の付与、データ品質判定、実行状態管理はNotebook側に置く。モデル候補や統計計算はUC_AutoMaiLの時系列AutoML開発で更新する。

## 実行記録と再試行

実行IDは、正規化された入力スナップショットと起点、モデル設定、カレンダー版、wheelのSHA-256、取り込み・結果スキーマの版から安定して計算する。入力版が訂正された場合は、従来の結果を追跡できる別の実行IDを使う。

パイプラインの同時実行を初版では1件とし、対象テーブルは実行IDとモデル等のキーで更新する。開始時に`running`、全テーブル書き込みと検査が完了した時点で`completed`を記録する。失敗時は`failed`と原因を保存し、公開用ビューは対応する実行が`completed`の行を返す。同じ実行IDに検証済みの成功結果があればそれを返し、失敗後の再試行では対象行を同じキーで更新する。実機では、成功済みの再実行と途中書き込み後の失敗を試す。 [Lakehouseでのテーブル読み書き](https://learn.microsoft.com/en-us/fabric/data-engineering/lakehouse-notebook-load-data)

## 表示とエージェント

公開用ビューは、指定銘柄・起点における採用モデルの予測と、同一実行IDの直近値・候補別の評価を参照できるように設計する。回答には起点、対象取引日、予測と区間、評価日範囲、件数、実行IDを含める。例えば「どのモデルを採用したか」「なぜ直近値だったか」「何日で評価したか」を保存済みの値で説明する。対象の成功した実行がなければ、その状態を表示する。

Data Agentにはこのビューの読み取りを許可する。試用版向けのNotebookまたはPower BIも同じビューを使う。将来のオンデマンド再計算は、認証済みの別の操作からNotebookの実行を要求し、処理状態を照会してから結果を示す方式を想定する。 [Data Agentの用途と制約](https://learn.microsoft.com/en-us/fabric/data-science/concept-data-agent) · [Notebook実行API](https://learn.microsoft.com/en-us/fabric/data-engineering/notebook-public-api)

## 実装順

| 段階 | 作業と完了確認 | 要件 |
| --- | --- | --- |
| 1 | 公開用模擬価格・カレンダー、wheel、テーブル変換を用意し、ローカルで期待結果を固定する。 | F01〜F04、A02〜A04 |
| 2 | Fabric環境を固定してNotebookから読み込み・予測・保存を行い、パイプライン再試行とローカル照合を確認する。 | F01〜F05、A01〜A05 |
| 3 | NotebookまたはPower BIで表示し、構成図、再現コード、入力条件と結果を新規の応募記事にまとめる。 | F06、A06 |
| 4 | 利用可能な環境で、同じ結果をData Agentが根拠付きで説明できることを確認する。 | F07、A06 |
