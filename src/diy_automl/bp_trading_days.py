"""Recognize Japanese equity exports and validate daily exchange sessions."""

import re

import pandas as pd


def is_jpx_daily_export(source, columns):
    names = {column.strip().casefold() for column in columns}
    ohlc = {"open", "high", "low", "close"} <= names or {"始値", "高値", "安値", "終値"} <= names
    return ohlc and re.match(r"^[0-9]{3}[0-9A-Z](?:\.T)?(?:[_-]|$)", source.stem, re.IGNORECASE) is not None


def jpx_daily_forecast_dates(index, horizon):
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("東証の取引日を使うには、日付が入った日時列を指定してください。")
    dates = index.tz_convert("Asia/Tokyo").tz_localize(None) if index.tz is not None else index
    dates = dates.normalize()
    if not dates.is_unique:
        raise ValueError("東証の日足に同じ取引日の行が複数あります。1取引日につき1行にしてください。")
    try:
        from exchange_calendars import get_calendar
    except ModuleNotFoundError as error:
        if error.name != "exchange_calendars":
            raise
        raise ValueError("東証カレンダーを使うには、BP版の依存パッケージをインストールしてください。") from error
    end = dates[-1] + pd.Timedelta(days=max(14, horizon * 3))
    try:
        sessions = get_calendar("XTKS", start=dates[0], end=end).sessions
    except ValueError as error:
        raise ValueError("入力日または予測日が東証カレンダーの対応範囲外です。") from error
    expected = sessions[sessions <= dates[-1]]
    missing = expected.difference(dates)
    unexpected = dates.difference(expected)
    issues = []
    for description, days in (("データがない東証の取引日", missing), ("取引のない日にデータがあります", unexpected)):
        if len(days):
            examples = "、".join(days[:5].strftime("%Y-%m-%d"))
            issues.append(f"{description}（{len(days)}件）　{examples}")
    if issues:
        raise ValueError("\n".join(issues))
    future = sessions[sessions > dates[-1]][:horizon]
    if len(future) != horizon:
        raise ValueError("東証カレンダーで指定した期数の予測日を取得できませんでした。")
    return future.strftime("%Y-%m-%d")
