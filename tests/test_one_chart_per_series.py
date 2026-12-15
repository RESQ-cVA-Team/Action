import asyncio
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

from src.domain.dto.charts.pie import PieChart
from src.domain.dto.response import VisualizationResponse
from src.domain.graphql.response import MetricsQueryResponse
from src.domain.langchain.schema import AnalysisPlan, ChartSpec
from src.executors.orchestration import plan_executor
from src.executors.planning.ssot_metric_defaults import get_enum_labels

_SCOPES = [
    {"dataOrigin": {"providerId": [279]}, "originScope": {"scopeType": "mine", "label": "My hospital"}},
    {"dataOrigin": {"providerId": [300]}, "originScope": {"scopeType": "provider_name", "value": "Hospital B", "label": "Hospital B"}},
]


def _chart(chart_type: str, metric: str, measure: str, **semantics: Any) -> ChartSpec:
    return ChartSpec.model_validate(
        {
            "chart_type": chart_type,
            "semantics": {"intent": "DISTRIBUTION", "measure": {"type": measure}, **semantics},
            "metrics": [{"metric": metric, **scope} for scope in _SCOPES],
        }
    )


def _execute(chart: ChartSpec, responses: List[Dict[str, Any]]) -> VisualizationResponse:
    replies = [MetricsQueryResponse.model_validate({"data": {"getMetrics": payload}}) for payload in responses]
    with (
        patch.object(plan_executor, "resolve_plan_metric_origins", side_effect=lambda plan, **_: plan),
        patch.object(plan_executor.client, "query", side_effect=replies),
    ):
        return asyncio.run(plan_executor.execute_plan_async(AnalysisPlan(charts=[chart]), user_sub="user", trace_id="trace", language="en"))


class OneChartPerSeriesTests(unittest.TestCase):
    def test_a_pie_of_two_hospitals_is_two_pies(self) -> None:
        labels = get_enum_labels("STROKE_TYPE") or []
        counts = [[60, 20] + [5] * (len(labels) - 2), [30, 40] + [10] * (len(labels) - 2)]
        responses = [{"metric_STROKE_TYPE": {"labels": labels, "kpiGroup": [{"kpi1": {"caseCount": c}}]}} for c in counts]
        result = _execute(_chart("PIE", "STROKE_TYPE", "COUNT"), responses)
        self.assertEqual(len(result.charts), 2)
        pies = [chart for chart in result.charts if isinstance(chart, PieChart)]
        self.assertEqual(sorted(sum(s.value for s in pie.data) for pie in pies), sorted(float(sum(c)) for c in counts))
        self.assertEqual(sorted(pie.metadata.title.rsplit(" — ", 1)[-1] for pie in pies), ["Hospital B", "My Hospital"])

    def test_a_pie_of_one_hospital_is_titled_with_it(self) -> None:
        labels = get_enum_labels("STROKE_TYPE") or []
        chart = _chart("PIE", "STROKE_TYPE", "COUNT")
        chart = chart.model_copy(update={"metrics": chart.metrics[1:]})
        response = {"metric_STROKE_TYPE": {"labels": labels, "kpiGroup": [{"kpi1": {"caseCount": [10] * len(labels)}}]}}
        (pie,) = _execute(chart, [response]).charts
        self.assertTrue(pie.metadata.title.endswith(" — Hospital B"), pie.metadata.title)

    def test_a_pie_or_histogram_of_groups_or_periods_is_rejected(self) -> None:
        for chart_type, metric in (("PIE", "STROKE_TYPE"), ("HISTOGRAM", "DTN")):
            with self.assertRaisesRegex(ValueError, "one whole"):
                _chart(chart_type, metric, "COUNT", splits=[{"kind": "SEX"}])
            with self.assertRaisesRegex(ValueError, "one whole"):
                _chart(chart_type, metric, "COUNT", time={"grain": "QUARTER"})


if __name__ == "__main__":
    unittest.main()
