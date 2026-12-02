"""Single-series analysis and Excel output for both BP time-series tabs."""

import json
from dataclasses import dataclass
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
from .bp_trading_days import jpx_daily_forecast_dates
from .reporting import file_sha256
from .series_forecast_workflow import read_series_csv
from .series_horizons import forecast_horizons


MODEL_LABELS = {
    "last": "直近値", "seasonal": "季節ナイーブ", "moving_average": "単純移動平均",
    "ar": "AR", "ma": "MA", "arma": "ARMA", "arima": "ARIMA", "sarima": "SARIMA",
    "kalman": "1次元カルマン", "ses": "単純指数平滑", "ets": "ETS（指数平滑）", "theta": "Theta",
    "croston": "Croston", "lag_gbr": "ラグ勾配ブースティング",
}
CHART_FIELDS = ("実績", "移動平均", "前期", "前年同期", "予測", "予測下限", "予測上限")
CHART_COLORS = ("234D85", "448E85", "9BACBF", "8573A9", "BE642B", "D2A483", "D2A483")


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


def analyze_series(source, options):
    if options.time_column == options.value_column:
        raise ValueError("日時列と数値列は別々に選んでください。")
    encoding = bp_csv_encoding(source)
    try:
        labels, values = read_series_csv(source, options.time_column, options.value_column, encoding=encoding)
    except UnicodeError as error:
        raise ValueError(CSV_ENCODING_ERROR) from error
    except ValueError as error:
        raise ValueError("日時の空欄・重複・並び順と、数値列に数値以外がないかを確認してください。\n"
                         f"{error}") from error
    if not np.isfinite(values).all():
        raise ValueError("数値列に空欄または無限大があります。元の CSV を確認してください。")

    index, spacing, inferred_season = time_index(labels)
    notices = []
    forecast_labels = None
    if options.trading_days:
        try:
            forecast_labels = jpx_daily_forecast_dates(index, options.horizon if options.predict else 0)
        except ValueError as error:
            if options.predict:
                raise
            notices.append(str(error))
    elif spacing is None:
        notices.append("一定の観測間隔を確認できません。日時の抜けや集計間隔を確認してください。")
    period = options.season or (None if options.trading_days else inferred_season)
    chart = pd.DataFrame({
        "日時": labels, "実績": values,
        "移動平均": pd.Series(values).rolling(options.average_window).mean(),
        "前期": pd.Series(values).shift(1) if not notices else np.full(len(values), np.nan),
        "前年同期": compare_year(index, values, spacing),
    })
    if not options.predict:
        return SeriesResult(options, chart, notices, None, [], [], period, None)
    if not options.trading_days and spacing is None:
        hint = " 東証の日足なら、日付の扱いで「東証の取引日（日足）」を選んでください。" if isinstance(index, pd.DatetimeIndex) else ""
        raise ValueError(notices[0] + " 予測には同じ間隔で並んだ系列が必要です。" + hint)
    if period == 1:
        raise ValueError("季節周期には「自動」または 2 以上の観測数を指定してください。")

    horizon = options.horizon
    end = row_number(labels, options.evaluation_end, "評価終了") + 1 if options.detailed and options.evaluation_end else len(values)
    if options.detailed and options.evaluation_start:
        test_start = row_number(labels, options.evaluation_start, "評価開始")
        if test_start >= end:
            raise ValueError("評価終了には評価開始と同じか、それより後の日時を指定してください。")
    else:
        test_start = end - max(horizon, ceil(end * .2))
    fit_rows = test_start // 2
    selection_end = 3 * test_start // 4
    if test_start < 8 or end - test_start < horizon or min(selection_end - fit_rows, test_start - selection_end) <= horizon:
        raise ValueError("この予測の長さに対し、学習・選定・評価の行が足りません。"
                         "予測を短くするか、観測行を増やしてから実行してください。")
    models, unavailable = requested_models(options, values, period, fit_rows)
    conservative = uses_conservative_policy(options)
    forecast = forecast_horizons(values, horizons=range(1, horizon + 1), holdout_rows=len(values) - test_start,
                                 evaluation_stop=end, season_length=period, models=models,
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
                        (str(labels[test_start]), str(labels[end - 1])), "保守" if conservative else "標準")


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


def run_series(source, output, options, progress):
    digest = file_sha256(source)
    progress("時系列のデータを点検し、結果を計算しています…")
    result = analyze_series(source, options)
    if file_sha256(source) != digest:
        raise ValueError("実行中に CSV が更新されました。ファイルを選び直してください。")
    progress("グラフ付き Excel を作成しています…")
    output.mkdir(parents=True, exist_ok=False)
    write_series_report(output / BP_REPORT, source, digest, result)
    return output, result
