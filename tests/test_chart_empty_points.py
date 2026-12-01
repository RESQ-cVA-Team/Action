import unittest
from typing import Any, List, Optional

from src.domain.dto.charts.types import ChartPoint, ChartSeries
from src.domain.langchain.schema import AnalysisPlan
from src.executors.mapping.chart_builder import build_chart_dto


def _chart(chart_type: str, measure: str, points: List[tuple[Any, Optional[float]]], metric: str = "DTN") -> Any:
    plan = AnalysisPlan.model_validate({"charts": [{"chart_type": chart_type, "metrics": [{"metric": metric}], "semantics": {"intent": "COMPARISON", "measure": {"type": measure}}}]})
    series = [ChartSeries(name="My Hospital", data=[ChartPoint(x=x, y=y) for x, y in points])]
    return build_chart_dto(plan_chart=plan.charts[0], dimensions=[], series=series, derived_axes=None)


class EmptyPointTests(unittest.TestCase):
    # A period or group without cases has no value (a gap on a line); the
    # other charts leave it out instead of failing.
    def test_a_box_plot_leaves_out_an_empty_quarter(self) -> None:
        box = _chart("BOX", "MEDIAN", [("2025-Q3", 40.0), ("2025-Q4", 60.0), ("2026-Q1", None)])
        self.assertEqual((box.data[0].min, box.data[0].max), (40.0, 60.0))

    def test_a_pie_leaves_out_an_empty_group(self) -> None:
        pie = _chart("PIE", "RATE", [("male", 55.0), ("female", 45.0), ("unknown", None)], metric="SEX")
        self.assertEqual([(s.label, s.value) for s in pie.data], [("male", 55.0), ("female", 45.0)])

    def test_a_waterfall_leaves_out_an_empty_step(self) -> None:
        waterfall = _chart("WATERFALL", "MEDIAN", [("2025-Q4", 50.0), ("2026-Q1", None), ("2026-Q2", 45.0)])
        self.assertEqual([step.label for step in waterfall.data], ["2025-Q4", "2026-Q2"])

    def test_a_histogram_leaves_out_an_empty_bin(self) -> None:
        histogram = _chart("HISTOGRAM", "RATE", [(0, 10.0), (30, None), (60, 5.0)])
        self.assertEqual([b.frequency for b in histogram.data], [10.0, 5.0])


if __name__ == "__main__":
    unittest.main()
