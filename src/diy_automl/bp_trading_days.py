"""Recognize Japanese equity exports and validate daily exchange sessions."""

import re

from .series_calendar import jpx_daily_schedule as jpx_daily_schedule


def is_jpx_daily_export(source, columns):
    names = {column.strip().casefold() for column in columns}
    ohlc = {"open", "high", "low", "close"} <= names or {"始値", "高値", "安値", "終値"} <= names
    return ohlc and re.match(r"^[0-9]{3}[0-9A-Z](?:\.T)?(?:[_-]|$)", source.stem, re.IGNORECASE) is not None


def jpx_daily_forecast_dates(index, horizon):
    dates, expected, future = jpx_daily_schedule(index, horizon)
    missing = expected.difference(dates)
    unexpected = dates.difference(expected)
    issues = []
    for description, days in (("データがない東証の取引日", missing), ("取引のない日にデータがあります", unexpected)):
        if len(days):
            examples = "、".join(days[:5].strftime("%Y-%m-%d"))
            issues.append(f"{description}（{len(days)}件）　{examples}")
    if issues:
        raise ValueError("\n".join(issues))
    return future
