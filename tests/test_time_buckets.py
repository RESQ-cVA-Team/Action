from datetime import date

import pytest
from pydantic import ValidationError

from src.domain.langchain.schema import TimeRange, TimeWindow
from src.executors.planning.time_buckets import grain_buckets, window_dates

TODAY = date(2026, 12, 7)  # a Monday


def _buckets(last_n: int, unit: str, grain: str, today: date = TODAY) -> list:
    return grain_buckets(*window_dates(TimeWindow(last_n=last_n, unit=unit), grain, today), grain, today)


def test_a_window_in_the_grain_or_coarser_is_whole_buckets_ending_with_the_current_one() -> None:
    months = _buckets(6, "MONTH", "MONTH")
    assert [start.month for start, _ in months] == [7, 8, 9, 10, 11, 12]
    assert months[-1] == (date(2026, 12, 1), date(2026, 12, 31))
    assert len(_buckets(1, "YEAR", "MONTH")) == 12
    quarters = _buckets(2, "YEAR", "QUARTER")
    assert (len(quarters), quarters[0][0]) == (8, date(2025, 1, 1))
    assert [start.year for start, _ in _buckets(8, "QUARTER", "YEAR")] == [2025, 2026]


def test_a_window_finer_than_the_grain_starts_on_its_own_unit() -> None:
    assert _buckets(4, "MONTH", "QUARTER") == [(date(2026, 9, 1), date(2026, 9, 30)), (date(2026, 10, 1), date(2026, 12, 31))]
    assert _buckets(18, "MONTH", "YEAR") == [(date(2025, 7, 1), date(2025, 12, 31)), (date(2026, 1, 1), date(2026, 12, 31))]
    assert _buckets(12, "MONTH", "YEAR", today=date(2026, 3, 7)) == [(date(2025, 4, 1), date(2025, 12, 31)), (date(2026, 1, 1), date(2026, 12, 31))]


def test_weeks_or_days_against_months_run_from_the_same_day_back() -> None:
    weeks = _buckets(1, "MONTH", "WEEK")
    assert (weeks[0], weeks[1][0], len(weeks)) == ((date(2026, 11, 8), date(2026, 11, 8)), date(2026, 11, 9), 6)
    days = _buckets(1, "MONTH", "DAY")
    assert (len(days), days[0], days[-1]) == (30, (date(2026, 11, 8), date(2026, 11, 8)), (TODAY, TODAY))
    assert _buckets(2, "WEEK", "MONTH") == [(date(2026, 11, 24), date(2026, 11, 30)), (date(2026, 12, 1), date(2026, 12, 31))]


def test_biweeks_end_with_this_week_and_a_range_clips_them() -> None:
    assert _buckets(2, "BIWEEK", "BIWEEK") == [(date(2026, 11, 16), date(2026, 11, 29)), (date(2026, 11, 30), date(2026, 12, 13))]
    assert grain_buckets(date(2026, 11, 3), date(2026, 11, 20), "BIWEEK", TODAY) == [(date(2026, 11, 3), date(2026, 11, 15)), (date(2026, 11, 16), date(2026, 11, 20))]


def test_without_a_grain_a_window_counts_months_or_days() -> None:
    assert window_dates(TimeWindow(last_n=1, unit="YEAR"), None, TODAY) == (date(2026, 1, 1), TODAY)
    assert window_dates(TimeWindow(last_n=2, unit="WEEK"), None, TODAY) == (date(2026, 11, 24), TODAY)
    assert window_dates(TimeRange(start_date="2023-01-01", end_date="2023-12-31")) == (date(2023, 1, 1), date(2023, 12, 31))


def test_a_range_that_ends_before_it_starts_is_rejected() -> None:
    with pytest.raises(ValidationError, match="starts after it ends"):
        TimeRange(start_date="2025-12-31", end_date="2025-01-01")
