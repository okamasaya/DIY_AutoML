"""Single-series analysis and Excel output for both BP time-series tabs."""

import json
from dataclasses import dataclass, replace
from math import ceil
from unicodedata import normalize

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.data_source import AxDataSource, StrRef

from .bp_csv import CSV_ENCODING_ERROR, bp_csv_encoding
from .bp_evaluation import BP_REPORT, append_rows
from .bp_profile import desktop_profile
from .bp_trading_days import jpx_daily_forecast_dates, jpx_daily_schedule
from .reporting import file_sha256
from .series_calendar import align_time_grid, expected_grid
from .series_forecast import fitting_boundary
from .series_forecast_workflow import read_series_csv
from .series_horizons import forecast_horizons
from .series_imputation import IMPUTATION_METHODS, bounded_gaps, compare_series_imputation, impute_as_available, missing_runs
from .series_imputation_workflow import gap_table


MODEL_LABELS = {
    "last": "直近値", "seasonal": "季節ナイーブ", "moving_average": "単純移動平均",
    "ar": "AR", "ma": "MA", "arma": "ARMA", "arima": "ARIMA", "sarima": "SARIMA",
    "kalman": "1次元カルマン", "ses": "単純指数平滑", "ets": "ETS（指数平滑）", "theta": "Theta",
    "croston": "Croston", "lag_gbr": "ラグ勾配ブースティング",
}
CHART_FIELDS = ("実績", "移動平均", "前期", "前年同期", "予測", "予測下限", "予測上限", "補完値")
CHART_COLORS = ("234D85", "448E85", "9BACBF", "8573A9", "BE642B", "D2A483", "D2A483", "922650")
IMPUTATION_LABELS = {"none": "未補完", "linear": "線形補完", "pchip": "PCHIP補完", "regression": "回帰補完"}
MAX_BP_GAP = 2
GAP_HEADERS = ("欠損開始", "欠損終了", "連続欠損数", "行の欠落", "補完数", "状態・未補完の理由")
GAP_LABELS = {"imputed": "補完済み", "all values missing": "全件が欠損", "leading gap": "先頭の欠損",
              "trailing gap": "末尾の欠損", "exceeds maximum gap": f"連続{MAX_BP_GAP}件を超えています",
              "method could not estimate": "補完方式を選定できませんでした"}


@dataclass(frozen=True)
class SeriesOptions:
    time_column: str
    value_column: str
    unit: str = ""
    detailed: bool = False
    predict: bool = False
    horizon: int = 1
    model: str = "all"
    season: int = 0
    average_window: int = 3
    evaluation_start: str = ""
    evaluation_end: str = ""
    standard_session: bool = False
    trading_days: bool = False

    @property
    def value_axis(self):
        return f"{self.value_column}（{self.unit}）" if self.unit else self.value_column


@dataclass
class SeriesResult:
    options: SeriesOptions
    chart: pd.DataFrame
    notices: list
    forecast: dict | None
    scores: list
    unavailable: list
    season: int | None
    evaluation: tuple | None
    interval_policy: str = ""
    imputation: "SeriesImputation | None" = None


@dataclass(frozen=True)
class SeriesImputation:
    digest: str
    options: SeriesOptions
    labels: np.ndarray
    observed: np.ndarray
    inserted: np.ndarray
    filled: np.ndarray
    frequency: str | None
    method: str | None = None
    scores: tuple = ()
    selection: tuple = ()
    gap_length: int = 0
    message: str = ""

    @property
    def can_predict(self):
        return self.method is not None and bool(np.isfinite(self.filled).all())

    def gap_rows(self):
        imputed = np.isnan(self.observed) & np.isfinite(self.filled)
        table = gap_table(self.labels, self.observed, self.inserted, imputed, MAX_BP_GAP)
        for start, end, length, inserted, count, disposition in table.itertuples(index=False, name=None):
            yield (start, end, length, inserted, count, GAP_LABELS[disposition])

    def cells(self):
        for start, stop in missing_runs(np.isnan(self.observed)):
            for position in range(start, stop):
                value = self.filled[position]
                if np.isfinite(value):
                    yield (str(self.labels[position]), float(value), stop - start,
                           "日時の行が欠落" if self.inserted[position] else "値が欠落")


class MissingSchedule(ValueError):
    """The expected interval must be supplied before missing dates can be checked."""


def time_index(labels):
    numeric = pd.to_numeric(labels, errors="coerce")
    if np.isfinite(numeric).all():
        differences = np.diff(numeric.astype(float))
        spacing = differences[0] if len(differences) and np.allclose(differences, differences[0], atol=0) else None
        return numeric, spacing, None
    zone = pd.Timestamp(str(labels[-1])).tzinfo
    index = pd.DatetimeIndex(pd.to_datetime(labels, format="ISO8601", utc=True)).tz_convert(zone)
    if len(index) < 3:
        return index, None, None
    frequency = pd.infer_freq(index)
    if frequency is None:
        return index, None, None
    offset = pd.tseries.frequencies.to_offset(frequency)
    for kind, cycle in ((pd.offsets.MonthBegin, 12), (pd.offsets.MonthEnd, 12),
                        (pd.offsets.BusinessMonthBegin, 12), (pd.offsets.BusinessMonthEnd, 12),
                        (pd.offsets.QuarterBegin, 4), (pd.offsets.QuarterEnd, 4),
                        (pd.offsets.Week, 52), (pd.offsets.Day, 7), (pd.offsets.BusinessDay, 5), (pd.offsets.Hour, 24),
                        (pd.offsets.Minute, 60)):
        if isinstance(offset, kind) and cycle % offset.n == 0 and cycle // offset.n >= 2:
            return index, offset, cycle // offset.n
    return index, offset, None


def compare_year(index, values, spacing):
    if not isinstance(index, pd.DatetimeIndex):
        return np.full(len(values), np.nan)
    if isinstance(spacing, (pd.offsets.MonthBegin, pd.offsets.MonthEnd, pd.offsets.BusinessMonthBegin,
                            pd.offsets.BusinessMonthEnd, pd.offsets.QuarterBegin, pd.offsets.QuarterEnd)):
        months = index.tz_localize(None).to_period("M")
        return pd.Series(values, index=months).reindex(months - 12).to_numpy()
    return pd.Series(values, index=index).reindex(index - pd.DateOffset(years=1)).to_numpy()


def forecast_dates(index, labels, spacing, horizon):
    if isinstance(index, pd.DatetimeIndex):
        dates = pd.date_range(start=index[-1] + spacing, periods=horizon, freq=spacing)
        if dates.tz is not None:
            return [date.isoformat(timespec="seconds") for date in dates]
        return dates.strftime("%Y-%m-%d" if len(labels[-1]) == 10 else "%Y-%m-%d %H:%M:%S")
    return [np.format_float_positional(float(index[-1]) + step * spacing, unique=True, trim="-")
            for step in range(1, horizon + 1)]


def row_number(labels, value, caption):
    matches = np.flatnonzero(labels == value.strip())
    if not len(matches):
        raise ValueError(f"{caption}に CSV の日時をそのまま指定してください（{labels[0]} ～ {labels[-1]}）。")
    return int(matches[0])


def requested_models(options, values, season, fit_rows):
    if options.detailed:
        requested = tuple(MODEL_LABELS) if options.model == "all" else (options.model,)
    else:
        requested = ("seasonal", "ses") if season else ("ses",)
    unavailable = {}
    if "seasonal" in requested and (season is None or season > fit_rows):
        unavailable["seasonal"] = "季節周期が未指定、または学習データが1周期分ありません。"
    if "croston" in requested and np.any(values < 0):
        unavailable["croston"] = "Croston には 0 以上の値が必要です。"
    return tuple(model for model in requested if model not in unavailable), unavailable


def uses_conservative_policy(options):
    name = normalize("NFKC", options.value_column).strip().casefold().replace(" ", "_")
    profile = desktop_profile()
    return not options.standard_session and (name in profile.get("exact_columns", ()) or
                                             any(word in name for word in profile.get("column_fragments", ())))


def read_bp_series(source, options, *, allow_missing=False):
    if options.time_column == options.value_column:
        raise ValueError("日時列と数値列は別々に選んでください。")
    encoding = bp_csv_encoding(source)
    try:
        return read_series_csv(source, options.time_column, options.value_column, encoding=encoding,
                               allow_missing=allow_missing)
    except UnicodeError as error:
        raise ValueError(CSV_ENCODING_ERROR) from error
    except ValueError as error:
        raise ValueError("日時の空欄・重複・並び順と、数値列に数値以外がないかを確認してください。\n"
                         f"{error}") from error


def evaluation_bounds(labels, options):
    horizon = options.horizon
    end = row_number(labels, options.evaluation_end, "評価終了") + 1 if options.detailed and options.evaluation_end else len(labels)
    if options.detailed and options.evaluation_start:
        test_start = row_number(labels, options.evaluation_start, "評価開始")
        if test_start >= end:
            raise ValueError("評価終了には評価開始と同じか、それより後の日時を指定してください。")
    else:
        test_start = end - max(horizon, ceil(end * .2))
    if test_start < 8 or end - test_start < horizon or min(3 * test_start // 4 - test_start // 2,
                                                          test_start - 3 * test_start // 4) <= horizon:
        raise ValueError("この予測の長さに対し、学習・選定・評価の行が足りません。"
                         "予測を短くするか、観測行を増やしてから実行してください。")
    return test_start, end


def prepare_series_imputation(source, options, *, frequency=None):
    digest = file_sha256(source)
    labels, observed = read_bp_series(source, options, allow_missing=True)
    if np.isinf(observed).any():
        raise ValueError("数値列に無限大があります。元の CSV を確認してください。")
    index, spacing, _ = time_index(labels)
    if options.trading_days:
        dates, grid, _ = jpx_daily_schedule(index, 0)
        closed = dates.difference(grid)
        if len(closed):
            raise ValueError("取引のない日にデータがあります。" + "、".join(closed[:5].strftime("%Y-%m-%d")))
        labels, observed, inserted = align_time_grid(labels, observed, dates, grid)
    elif frequency:
        try:
            labels, observed, inserted = expected_grid(labels, observed, frequency)
        except (TypeError, ValueError) as error:
            raise ValueError("指定した観測間隔と日時列を確認してください。\n" + str(error)) from error
    elif spacing is None:
        if not isinstance(index, pd.DatetimeIndex):
            raise ValueError("数値の日時列は等間隔にし、欠けている時点を空欄の行として追加してください。")
        raise MissingSchedule("欠損した日時を見つけるため、観測間隔を指定してください。")
    else:
        inserted = np.zeros(len(observed), dtype=bool)
    plan = SeriesImputation(digest, options, labels, observed, inserted, observed.copy(), frequency)
    missing = np.isnan(observed)
    eligible = bounded_gaps(missing, MAX_BP_GAP)
    if eligible.any():
        plan = choose_series_imputation(plan, missing, eligible)
    elif missing.any():
        plan = replace(plan, message=f"前後に実測がある連続{MAX_BP_GAP}件までを補完できます。")
    else:
        plan = replace(plan, message="選んだ数値列は、観測値がすべてそろっています。")
    if file_sha256(source) != digest:
        raise ValueError("処理中に CSV が更新されました。ファイルを選び直してください。")
    return plan


def choose_series_imputation(plan, missing, eligible):
    labels, observed, options = plan.labels, plan.observed, plan.options
    _, _, inferred_season = time_index(labels)
    season = options.season or (None if options.trading_days else inferred_season)
    if season == 1:
        return replace(plan, message="季節周期には「自動」または 2 以上の観測数を指定してください。")
    try:
        test_start, _ = evaluation_bounds(labels, options)
    except ValueError as error:
        return replace(plan, message=str(error))
    cutoff = 3 * test_start // 4
    gap_length = max(stop - start for start, stop in missing_runs(missing) if eligible[start])
    comparison = compare_series_imputation(observed[:cutoff], evaluation_rows=min(30, cutoff), gap_length=gap_length,
                                          max_gap=MAX_BP_GAP, season_length=season, horizon=options.horizon,
                                          as_available=True)
    candidates = [row for row in comparison["scores"] if row["method"] in IMPUTATION_METHODS and row["origins"] > 0
                  and row["reconstructed"] == row["origins"] * gap_length]
    for candidate in sorted(candidates, key=lambda row: row["forecast_rmse"]):
        method = candidate["method"]
        filled = impute_as_available(observed, method=method, max_gap=MAX_BP_GAP, season_length=season)
        if not np.isfinite(filled[eligible]).all():
            continue
        targets = [row["target"] for row in comparison["traces"] if row["method"] == method]
        return replace(plan, filled=filled, method=method, scores=tuple(comparison["scores"]),
                       selection=(str(labels[targets[0]]), str(labels[targets[-1]])), gap_length=gap_length)
    return replace(plan, message="補完方式を比較するための過去の実測が足りません。"
                                 "予測を短くするか、観測行を増やしてください。")


def analyze_series(source, options, *, imputation=None):
    if imputation is None:
        labels, values = read_bp_series(source, options, allow_missing=True)
        if np.isinf(values).any():
            raise ValueError("数値列に無限大があります。元の CSV を確認してください。")
        if np.isnan(values).any():
            raise ValueError("数値列に欠損があります。「欠損値処理…」で確認してください。")
        actual, measured = values, None
    else:
        if options != imputation.options or not options.predict:
            raise ValueError("予測設定が変わりました。欠損値処理をやり直してください。")
        if not imputation.can_predict:
            raise ValueError(imputation.message or "未補完の欠損があります。欠損区間を確認してください。")
        labels, values, actual = imputation.labels, imputation.filled, imputation.observed
        measured = np.isfinite(actual)

    index, spacing, inferred_season = time_index(labels)
    notices = []
    forecast_labels = None
    if options.trading_days:
        try:
            forecast_labels = jpx_daily_forecast_dates(index, options.horizon if options.predict else 0)
        except ValueError as error:
            if options.predict:
                if str(error).startswith("データがない東証の取引日"):
                    raise ValueError(str(error) + "\n「欠損値処理…」で確認できます。") from error
                raise
            notices.append(str(error))
    elif spacing is None:
        notices.append("一定の観測間隔を確認できません。日時の抜けや集計間隔を確認してください。")
    period = options.season or (None if options.trading_days else inferred_season)
    chart = pd.DataFrame({
        "日時": labels, "実績": actual,
        "移動平均": pd.Series(values).rolling(options.average_window).mean(),
        "前期": pd.Series(values).shift(1) if not notices else np.full(len(values), np.nan),
        "前年同期": compare_year(index, values, spacing),
    })
    if imputation is not None:
        chart["補完値"] = np.where(measured, np.nan, values)
        notices.append(f"{IMPUTATION_LABELS[imputation.method]}で{int((~measured).sum())}件を補完しました。")
    if not options.predict:
        return SeriesResult(options, chart, notices, None, [], [], period, None)
    if not options.trading_days and spacing is None:
        hint = " 東証の日足なら、日付の扱いで「東証の取引日（日足）」を選んでください。" if isinstance(index, pd.DatetimeIndex) else ""
        raise ValueError(notices[0] + " 予測には同じ間隔で並んだ系列が必要です。" + hint +
                         " 日時の欠損は「欠損値処理…」で確認できます。")
    if period == 1:
        raise ValueError("季節周期には「自動」または 2 以上の観測数を指定してください。")

    horizon = options.horizon
    test_start, end = evaluation_bounds(labels, options)
    fit_rows = fitting_boundary(test_start, measured)
    models, unavailable = requested_models(options, values, period, fit_rows)
    conservative = uses_conservative_policy(options)
    forecast = forecast_horizons(values, horizons=range(1, horizon + 1), holdout_rows=len(values) - test_start,
                                 evaluation_stop=end, season_length=period, models=models, measured=measured,
                                 min_rmse_gain=desktop_profile()["minimum_gain"] if conservative else 0.,
                                 interval_method="asymmetric_stress" if conservative else "asymmetric",
                                 moving_average_window=options.average_window if options.detailed else None)
    scores = [row.copy() for row in forecast["scores"]]
    for method, reason in unavailable.items():
        forecast.setdefault("model_trials", []).append({"Model": method, "Status": "unavailable", "Reason": reason})
    unavailable = [model for model in (*models, *unavailable) if model not in forecast["models"]]
    if unavailable:
        notices.append("評価できなかった方式があります。" + "、".join(MODEL_LABELS[method] for method in unavailable))
    paths = int(forecast["interval_evidence"]["completed_paths"][-1])
    if paths < 40:
        notices.append(f"予測区間の根拠が不足しています（区間の算定に使えた重複しない予測経路は {paths} 件）。")
    future = {field: [] for field in ("予測", "予測下限", "予測上限")}
    for step, model in forecast["selected"].items():
        for label, field in zip(future, ("forecast", "lower", "upper"), strict=True):
            future[label].append(float(forecast["forecasts"][model][field][-1, step - 1]))
    if forecast_labels is None:
        forecast_labels = forecast_dates(index, labels, spacing, horizon)
    next_rows = pd.DataFrame({"日時": forecast_labels, **future})
    chart = pd.concat([chart, next_rows], ignore_index=True)
    return SeriesResult(options, chart, notices, forecast, scores, unavailable, period,
                        (str(labels[test_start]), str(labels[end - 1])), "保守" if conservative else "標準", imputation)


def score_row(row):
    return [row["Step"], MODEL_LABELS[row["Model"]], row["Selection RMSE"], row["MAE"], row["RMSE"],
            row["Rows"], row["Covered"], row["Mean interval width"], row["Coverage"], row["Below"], row["Above"],
            row["Stress rows"], row["Stress below"], row["Stress above"]]


SCORE_HEADERS = ("予測先", "方式", "選定RMSE", "評価MAE", "評価RMSE", "起点数", "区間内の件数", "平均区間幅",
                 "区間内の割合", "下限を下回る件数", "上限を上回る件数", "変動上位の件数", "変動上位の下限外", "変動上位の上限外")
SCORE_WIDTHS = (13, 25, 16, 16, 16, 12, 16, 16, 16, 20, 20, 18, 20, 20)


def write_series_report(path, source, digest, result):
    book = Workbook()
    summary = book.active
    summary.title = "まず読む"
    options, forecast = result.options, result.forecast
    meta = [["項目", "内容"], ["入力CSV", source.name], ["入力SHA-256", digest],
            ["日時列", options.time_column], ["対象", options.value_axis], ["移動平均の窓幅", options.average_window],
            ["日付の扱い", "東証の取引日（日足）" if options.trading_days else "暦日・週次など"],
            ["季節周期（観測数）", result.season], ["実行", "詳細" if options.detailed else "Lite"]]
    if result.evaluation:
        meta += [["予測開始", result.chart["日時"].iat[-options.horizon]], ["予測終了", result.chart["日時"].iat[-1]],
                 ["予測先の期数", options.horizon], ["過去の評価開始", result.evaluation[0]], ["過去の評価終了", result.evaluation[1]],
                 ["評価条件", result.interval_policy],
                 ["平均誤差", "評価MAEは過去の評価期間で実績と予測が平均でどれだけ離れたかを示します。"],
                 ["予測区間", "各予測起点までに結果が確定した誤差から、上下の幅を別々に算定します。目標の区間内割合は95%です。"],
                 ["変動上位", "評価期間で、予測起点から実績までの絶対変動が75パーセンタイル以上の起点です。"]]
    plan = result.imputation
    if plan is not None:
        method = IMPUTATION_LABELS[plan.method]
        chosen = next(row for row in plan.scores if row["method"] == plan.method)
        cells = list(plan.cells())
        meta += [["補完方式", method], ["補完した観測数", len(cells)], ["補完方式の選定期間", " ～ ".join(plan.selection)],
                 ["補完方式の選定起点数", chosen["origins"]], ["選定に使った予測先", options.horizon],
                 ["補完方式の選定モデル", "全方式共通のローカルレベルモデル"],
                 ["選定で想定した連続欠損数", plan.gap_length],
                 ["補完時の観測間隔", plan.frequency or ("東証の取引日" if options.trading_days else "CSVの間隔")]]
        append_rows(book.create_sheet("補完記録"), [["日時", "補完値", "連続欠損数", "種類", "方式"],
                    *[(*row, method) for row in cells]], (25, 18, 16, 22, 18))
        append_rows(book.create_sheet("欠損区間"), [GAP_HEADERS, *plan.gap_rows()], (25, 25, 16, 15, 15, 33))
        comparisons = [["方式", "選定起点数", "補完できた観測数", "補完MAE", "予測RMSE", "採用"]]
        comparisons += [[IMPUTATION_LABELS[row["method"]], row["origins"], row["reconstructed"],
                         row["reconstruction_mae"], row["forecast_rmse"], row["method"] == plan.method] for row in plan.scores]
        append_rows(book.create_sheet("補完方式比較"), comparisons, (18, 16, 23, 17, 17, 12))
    meta += [["確認事項", notice] for notice in result.notices]
    append_rows(summary, meta, (25, 78))

    history = book.create_sheet("時系列")
    fields = [name for name in CHART_FIELDS if name in result.chart and result.chart[name].notna().any()]
    records = result.chart[["日時", *fields]]
    append_rows(history, [records.columns, *records.itertuples(index=False, name=None)], [24] + [17] * len(fields))
    chart = LineChart()
    chart.title = "実績の推移と予測" if forecast else "実績の推移"
    chart.x_axis.title, chart.y_axis.title = "日時", options.value_axis
    chart.x_axis.tickLblSkip = max(1, ceil(len(records) / 8))
    chart.height, chart.width = 13, 28
    chart.add_data(Reference(history, min_col=2, max_col=1 + len(fields), min_row=1, max_row=history.max_row),
                   titles_from_data=True)
    dates = str(Reference(history, min_col=1, min_row=2, max_row=history.max_row))
    for name, series in zip(fields, chart.series, strict=True):
        series.cat = AxDataSource(strRef=StrRef(f=dates))
        series.graphicalProperties.line.solidFill = CHART_COLORS[CHART_FIELDS.index(name)]
        if name == "補完値":
            series.graphicalProperties.line.noFill = True
            series.marker.symbol = "diamond"
            series.marker.size = 5
            series.marker.graphicalProperties.solidFill = CHART_COLORS[CHART_FIELDS.index(name)]
        if name.startswith("予測"):
            series.graphicalProperties.line.prstDash = "dash"
            series.marker.symbol = "circle"
            series.marker.size = 4
    history.add_chart(chart, f"{chr(ord('C') + len(fields))}2")
    if forecast:
        selected = forecast["selected"]
        adopted = [score_row(row) for row in result.scores if selected[row["Step"]] == row["Model"]]
        append_rows(book.create_sheet("採用結果"), [SCORE_HEADERS, *sorted(adopted)], SCORE_WIDTHS)
        if options.detailed:
            append_rows(book.create_sheet("方式別結果"), [SCORE_HEADERS, *map(score_row, result.scores)],
                        SCORE_WIDTHS)
        for name in ("採用結果", "方式別結果"):
            if name in book:
                for cell in book[name]["I"][1:]:
                    cell.number_format = "0.0%"
        if options.detailed:
            rows = [["方式", "状態", "設定", "選定RMSE", "採用設定", "理由"]]
            for method, settings in forecast["settings"].items():
                rows.append([MODEL_LABELS[method], "評価済み", json.dumps(settings, ensure_ascii=False), None, True, None])
            statuses = {"ok": "評価済み", "failed": "推定失敗", "unavailable": "対象外"}
            for trial in forecast.get("model_trials", ()):
                rows.append([MODEL_LABELS[trial["Model"]], statuses[trial["Status"]], trial.get("Settings"),
                             trial.get("Selection RMSE"), trial.get("Selected settings"), trial.get("Reason")])
            append_rows(book.create_sheet("候補設定"), rows, (28, 14, 58, 16, 14, 70))
    book.save(path)


def run_series(source, output, options, progress, *, imputation=None):
    digest = file_sha256(source)
    if imputation is not None and imputation.digest != digest:
        raise ValueError("入力 CSV が変更されました。欠損値処理をやり直してください。")
    progress("時系列のデータを点検し、結果を計算しています…")
    result = analyze_series(source, options, imputation=imputation)
    if file_sha256(source) != digest:
        raise ValueError("実行中に CSV が更新されました。ファイルを選び直してください。")
    progress("グラフ付き Excel を作成しています…")
    output.mkdir(parents=True, exist_ok=False)
    write_series_report(output / BP_REPORT, source, digest, result)
    return output, result
