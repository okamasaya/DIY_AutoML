"""Observation schedules and alignment shared by DS and BP."""

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Tick


MAX_EXCEL_ROWS = 1_048_575


def jpx_daily_schedule(index, horizon):
    if not isinstance(index, pd.DatetimeIndex) or not len(index):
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
        raise ValueError('東証カレンダーを使うには、uc-automail[trading-calendar] をインストールしてください。') from error
    end = dates[-1] + pd.Timedelta(days=max(14, horizon * 3))
    try:
        sessions = get_calendar("XTKS", start=dates[0], end=end).sessions
    except ValueError as error:
        raise ValueError("入力日または予測日が東証カレンダーの対応範囲外です。") from error
    expected = sessions[sessions <= dates[-1]]
    future = sessions[sessions > dates[-1]][:horizon]
    if len(future) != horizon:
        raise ValueError("東証カレンダーで指定した期数の予測日を取得できませんでした。")
    return dates, expected, future.strftime("%Y-%m-%d")


def expected_grid(time, observed, frequency, *, calendar=None, missing=np.nan):
    if calendar not in (None, "XTKS"):
        raise ValueError("Choose XTKS as the exchange calendar")
    if calendar is not None and frequency is not None:
        raise ValueError("Choose either --calendar or --frequency")
    if frequency is None and calendar is None:
        return time, observed, np.zeros(len(time), dtype=bool)
    if not np.isnan(pd.to_numeric(time, errors="coerce")).all():
        raise ValueError("Use ISO 8601 timestamps with --frequency or --calendar, or include numeric slots explicitly")
    try:
        dates = pd.DatetimeIndex([pd.Timestamp(str(label)) for label in time])
    except (TypeError, ValueError) as error:
        raise ValueError("Use timestamps with a consistent timezone offset for --frequency or --calendar") from error
    if calendar == "XTKS":
        dates, grid, _ = jpx_daily_schedule(dates, 0)
        closed = dates.difference(grid)
        if len(closed):
            examples = ", ".join(closed[:5].strftime("%Y-%m-%d"))
            raise ValueError(f"Observations on XTKS market holidays or weekends ({len(closed)}): {examples}")
        time = dates.strftime("%Y-%m-%d").to_numpy(dtype=str)
    else:
        offset = to_offset(frequency)
        if offset.n <= 0:
            raise ValueError("Use a positive observation frequency")
        if isinstance(offset, Tick) and (dates[-1] - dates[0]) // offset >= MAX_EXCEL_ROWS:
            raise ValueError("The expected date grid would exceed the Excel row limit")
        grid = pd.date_range(dates[0], dates[-1], freq=offset)
        if len(grid) > MAX_EXCEL_ROWS:
            raise ValueError("The expected date grid would exceed the Excel row limit")
    return align_time_grid(time, observed, dates, grid, missing=missing)


def align_time_grid(time, observed, dates, grid, *, missing=np.nan):
    locations = dates.get_indexer(grid)
    inserted = locations < 0
    if (~inserted).sum() != len(dates):
        raise ValueError("Some observed timestamps fall outside the declared grid")
    values = np.full(len(grid), missing, dtype=observed.dtype)
    values[~inserted] = observed[locations[~inserted]]
    if all(len(label) == 10 for label in time) and (grid == grid.normalize()).all():
        labels = grid.strftime("%Y-%m-%d").tolist()
    else:
        labels = [stamp.isoformat() for stamp in grid]
    for row in np.flatnonzero(~inserted):
        labels[row] = time[locations[row]]
    return np.asarray(labels, dtype=str), values, inserted
