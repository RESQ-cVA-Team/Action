import asyncio
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

from src.domain.dto.charts.box import BoxPlot
from src.domain.dto.response import Notice, VisualizationResponse
from src.domain.graphql.response import MetricsQueryResponse
from src.domain.langchain.schema import AnalysisPlan, ChartSpec
from src.executors.orchestration import plan_executor


def _chart(**semantics: Any) -> ChartSpec:
    return ChartSpec.model_validate(
        {
            "chart_type": "BOX",
            "semantics": {"intent": "DISTRIBUTION", "measure": {"type": "DISTRIBUTION"}, **semantics},
            "metrics": [{"metric": "DTN", "dataOrigin": {"providerId": [279]}}],
        }
    )


def _response(rows: List[Dict[str, Any]]) -> MetricsQueryResponse:
    return MetricsQueryResponse.model_validate({"data": {"getMetrics": {"metric_DTN": {"kpiGroup": rows}}}})


_QUARTERS = {"Q1": ("2025-01-01", "2025-03-31"), "Q2": ("2025-04-01", "2025-06-30")}
_PER_QUARTER = {"time": {"grain": "QUARTER", "window": {"start_date": "2025-01-01", "end_date": "2025-06-30"}}}


def _row(median: Any, q1: float, q3: float, quarter: str = "") -> Dict[str, Any]:
    distribution = {"edges": [0, 10, 20], "caseCount": [5, 95], "percents": [5, 95], "normalizedPercents": [5, 95]}
    row: Dict[str, Any] = {"kpi1": {"caseCount": [100], "median": median, "quartiles": [q1, q3], "d1": distribution}}
    if median is None:
        row["kpi1"] = {"caseCount": [0], "median": None, "quartiles": None}
    if quarter:
        start, end = _QUARTERS[quarter]
        row["timePeriod"] = {"startDate": start, "endDate": end}
    return row


def _execute(chart: ChartSpec, response: MetricsQueryResponse) -> VisualizationResponse:
    with (
        patch.object(plan_executor, "resolve_plan_metric_origins", side_effect=lambda plan, **_: plan),
        patch.object(plan_executor.client, "query", return_value=response),
    ):
        return asyncio.run(plan_executor.execute_plan_async(AnalysisPlan(charts=[chart]), user_sub="user", trace_id="trace", language="en"))


class BoxPlotTests(unittest.TestCase):
    def test_a_box_is_the_quartiles_and_median_of_the_data(self) -> None:
        result = _execute(_chart(), _response([_row(64.0, 46.5, 79.5)]))
        (box_plot,) = result.charts
        assert isinstance(box_plot, BoxPlot)
        self.assertEqual([(box.q1, box.median, box.q3) for box in box_plot.data], [(46.5, 64.0, 79.5)])
        self.assertEqual(box_plot.metadata.y_axis.label if box_plot.metadata.y_axis else None, "door to needle (minutes)")
        self.assertIn(Notice(key="action.notes.box_without_whiskers"), result.warnings)

    def test_a_grain_gets_a_box_per_period(self) -> None:
        result = _execute(_chart(**_PER_QUARTER), _response([_row(60.0, 40.0, 80.0, "Q1"), _row(70.0, 50.0, 95.0, "Q2")]))
        (box_plot,) = result.charts
        assert isinstance(box_plot, BoxPlot)
        self.assertEqual([(box.q1, box.median, box.q3) for box in box_plot.data], [(40.0, 60.0, 80.0), (50.0, 70.0, 95.0)])
        self.assertEqual(len({box.name for box in box_plot.data}), 2)

    def test_a_period_without_cases_has_no_box(self) -> None:
        result = _execute(_chart(**_PER_QUARTER), _response([_row(60.0, 40.0, 80.0, "Q1"), _row(None, 0, 0, "Q2")]))
        (box_plot,) = result.charts
        assert isinstance(box_plot, BoxPlot)
        self.assertEqual([(box.q1, box.median, box.q3) for box in box_plot.data], [(40.0, 60.0, 80.0)])

    def test_a_box_plot_is_of_a_numeric_metric(self) -> None:
        with self.assertRaisesRegex(ValueError, "box plot"):
            ChartSpec.model_validate({"chart_type": "BOX", "metrics": [{"metric": "SEX"}]})


if __name__ == "__main__":
    unittest.main()
