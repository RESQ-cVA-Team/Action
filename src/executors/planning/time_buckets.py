"""A time window is one date range, cut into buckets of the chart's grain."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import List, Optional, Tuple, Union

from src.domain.langchain import schema as S

Bucket = Tuple[date, date]

_MONTHS = {"MONTH": 1, "QUARTER": 3, "YEAR": 12}
_DAYS = {"DAY": 1, "WEEK": 7, "BIWEEK": 14}


def iso_date(value: str) -> date:
    return datetime.fromisoformat(value.strip()).date()


def _shift_months(day: date, months: int) -> date:
    total = day.year * 12 + day.month - 1 + months
    year, month = divmod(total, 12)
    return date(year, month + 1, 1)


def _bucket_start(day: date, grain: str) -> date:
    if grain in _MONTHS:
        size = _MONTHS[grain]
        return date(day.year, (day.month - 1) // size * size + 1, 1)
    if grain == "DAY":
        return day
    return day - timedelta(days=day.weekday())


def _next_bucket(start: date, grain: str) -> date:
    if grain in _MONTHS:
        return _shift_months(start, _MONTHS[grain])
    return start + timedelta(days=_DAYS[grain])


def window_dates(window: Union[S.TimeWindow, S.TimeRange], grain: Optional[str] = None, today: Optional[date] = None) -> Tuple[date, date]:
    """The dates a window covers, up to today. The last N units are whole
    calendar buckets ending with the current one, counted in the unit or the
    grain, whichever is finer: the last 2 years per month are 24 months, the
    last 4 months per quarter start on a month. Weeks or days against months,
    quarters or years run from the same day N units back. Without a grain, a
    window is counted in months, or in days for days and weeks."""
    if isinstance(window, S.TimeRange):
        return iso_date(window.start_date), iso_date(window.end_date)
    today = today or date.today()
    unit = window.unit
    grain = grain or ("MONTH" if unit in _MONTHS else "DAY")
    unit_size = _MONTHS.get(unit) or _DAYS[unit]
    grain_size = _MONTHS.get(grain) or _DAYS[grain]
    if (unit in _MONTHS) == (grain in _MONTHS):
        fine, fine_size = (unit, unit_size) if unit_size < grain_size else (grain, grain_size)
        back = (window.last_n * unit_size // fine_size - 1) * fine_size
        current = _bucket_start(today, fine)
        if fine == "BIWEEK":
            current -= timedelta(days=7)
        if fine in _MONTHS:
            return _shift_months(current, -back), today
        return current - timedelta(days=back), today
    if unit in _MONTHS:
        back = _shift_months(today, -window.last_n * unit_size)
        day = min(today.day, (_shift_months(back, 1) - timedelta(days=1)).day)
        return back.replace(day=day) + timedelta(days=1), today
    return today - timedelta(days=window.last_n * unit_size - 1), today


def grain_buckets(start: date, end: date, grain: str, today: Optional[date] = None) -> List[Bucket]:
    """Buckets of the grain from start to end: the first starts on start, the
    last ends on end. A range that runs to today keeps the current bucket
    whole, with its name: no data lies after today."""
    if start > end:
        raise ValueError(f"Time range starts after it ends: {start} > {end}")
    buckets: List[Bucket] = []
    bucket = _bucket_start(start, grain)
    while bucket <= end:
        following = _next_bucket(bucket, grain)
        buckets.append((max(bucket, start), following - timedelta(days=1)))
        bucket = following
    if end < (today or date.today()):
        buckets[-1] = (buckets[-1][0], min(buckets[-1][1], end))
    return buckets
