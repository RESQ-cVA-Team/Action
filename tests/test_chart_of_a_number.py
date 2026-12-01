import unittest
from datetime import date

from src.domain.langchain import schema as S
from src.executors.planning.query_compiler import Dimension
from src.executors.planning.value_plan import value_period, value_trend_chart, with_value_periods


def _buckets(grain: str, start: str, end: str) -> list:
    return list(Dimension(S.GroupByTime(grain=grain, window=S.TimeRange(start_date=start, end_date=end))).categories())


class ChartOfANumberTests(unittest.TestCase):
    def test_a_stated_range_is_not_widened_to_whole_quarters_or_months(self) -> None:
        quarters = _buckets("QUARTER", "2025-12-01", "2026-11-30")
        self.assertEqual((quarters[0], quarters[-1]), ((date(2025, 12, 1), date(2025, 12, 31)), (date(2026, 10, 1), date(2026, 11, 30))))
        self.assertEqual(quarters[1], (date(2026, 1, 1), date(2026, 3, 31)))
        months = _buckets("MONTH", "2025-02-15", "2025-04-10")
        self.assertEqual(months, [(date(2025, 2, 15), date(2025, 2, 28)), (date(2025, 3, 1), date(2025, 3, 31)), (date(2025, 4, 1), date(2025, 4, 10))])

    def test_the_chart_of_a_number_covers_the_numbers_dates(self) -> None:
        value = S.ValueSpec.model_validate({"metric": "DTN", "measure": {"type": "MEAN"}, "period": {"last_n": 1, "unit": "YEAR"}})
        start, end = value_period(value)
        (fixed,) = with_value_periods(S.AnalysisPlan(values=[value])).values or []
        self.assertEqual(fixed.period, S.TimeRange(start_date=start, end_date=end))
        chart = value_trend_chart(fixed)
        buckets = list(Dimension(S.GroupByTime(grain=chart.semantics.time.grain, window=chart.semantics.time.window)).categories())  # type: ignore[union-attr]
        self.assertEqual(buckets[0][0].isoformat(), start)
        # The current period, which holds today, stays whole and keeps its name.
        self.assertTrue(buckets[-1][0].isoformat() <= end <= buckets[-1][1].isoformat())


if __name__ == "__main__":
    unittest.main()
