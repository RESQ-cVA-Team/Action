import asyncio
import unittest
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from src.domain.dto.response import VisualizationResponse
from src.domain.graphql.request import DataOrigin, GraphQLQueryRequest
from src.domain.graphql.response import MetricsQueryResponse
from src.domain.langchain.schema import AnalysisPlan, ChartSpec
from src.executors.orchestration import plan_executor
from src.executors.planning.metric_request_factory import build_metric_requests

_QUARTERS = {"time": {"grain": "QUARTER", "window": {"start_date": "2025-01-01", "end_date": "2025-06-30"}}}


def _chart(chart_type: str, value_domain: Optional[Dict[str, int]] = None, **semantics: Any) -> ChartSpec:
    spec: Dict[str, Any] = {
        "chart_type": chart_type,
        "semantics": {"intent": "DISTRIBUTION", "measure": {"type": "DISTRIBUTION"}, **semantics},
        "metrics": [{"metric": "DTN", "dataOrigin": {"providerId": [279]}}],
    }
    if value_domain:
        spec["numericResolution"] = {"valueDomain": value_domain}
    return ChartSpec.model_validate(spec)


def _queries(chart: ChartSpec, rows: List[Dict[str, Any]]) -> tuple[VisualizationResponse, List[str]]:
    """The chart, and the queries sent for it."""
    sent: List[str] = []

    def query(query_str: str, **_: Any) -> MetricsQueryResponse:
        sent.append(" ".join(query_str.split()))
        return MetricsQueryResponse.model_validate({"data": {"getMetrics": {"metric_DTN": {"kpiGroup": rows}}}})

    with (
        patch.object(plan_executor, "resolve_plan_metric_origins", side_effect=lambda plan, **_: plan),
        patch.object(plan_executor.client, "query", side_effect=query),
    ):
        result = asyncio.run(plan_executor.execute_plan_async(AnalysisPlan(charts=[chart]), user_sub="user", trace_id="trace", language="en"))
    return result, sent


def _histogram_row(cases: int, bins: List[int]) -> Dict[str, Any]:
    edges = [float(10 * i) for i in range(len(bins))]
    return {
        "kpi1": {"caseCount": [cases], "cohortSize": cases, "normalizedCohortSize": [cases], "median": 59.0},
        "kpi2": {"d1": {"edges": edges, "caseCount": bins, "percents": [0.0] * len(bins), "normalizedPercents": [0.0] * len(bins)}},
    }


class StatisticsOverEveryValueTests(unittest.TestCase):
    def test_the_default_range_bounds_only_the_histogram(self) -> None:
        (request,) = build_metric_requests(_chart("HISTOGRAM"), language="en")[0]
        query = " ".join(GraphQLQueryRequest(metrics=[request], dataOrigin=DataOrigin(providerId=[279])).to_graphql_string().split())
        self.assertIn("kpi1: kpi {", query)
        self.assertIn("kpi2: kpi(kpiOptions: { lowerBoundary: 0, upperBoundary: 520 } ) { d1: distribution(", query)

    def test_a_range_the_user_asks_for_bounds_the_statistics_as_asked(self) -> None:
        (request,) = build_metric_requests(_chart("LINE", {"upperBound": 60}), language="en")[0]
        query = " ".join(GraphQLQueryRequest(metrics=[request], dataOrigin=DataOrigin(providerId=[279])).to_graphql_string().split())
        self.assertIn("kpi1: kpi(kpiOptions: { upperBoundary: 60 } )", query)

    def test_a_chart_of_rows_asks_for_no_histogram(self) -> None:
        rows = [{"kpi1": {"caseCount": [5], "median": 50.0}, "timePeriod": {"startDate": "2025-01-01", "endDate": "2025-03-31"}}]
        _, sent = _queries(_chart("LINE", intent="TREND", measure={"type": "MEDIAN"}, **_QUARTERS), rows)
        self.assertTrue(sent)
        self.assertTrue(all("kpi2" not in query and "distribution(" not in query for query in sent))

    def test_cases_outside_the_histogram_are_counted_in_a_note(self) -> None:
        result, _ = _queries(_chart("HISTOGRAM"), [_histogram_row(338, [100, 80, 0])])
        notice = next(warning for warning in result.warnings if warning.key == "action.notes.outside_range")
        self.assertEqual({key: notice.params[key] for key in ("outside", "total", "range")}, {"outside": "158", "total": "338", "range": "0 to 520 minutes"})

    def test_a_histogram_of_every_case_has_no_note(self) -> None:
        result, _ = _queries(_chart("HISTOGRAM"), [_histogram_row(180, [100, 80, 0])])
        self.assertNotIn("action.notes.outside_range", [warning.key for warning in result.warnings])

    def test_a_chart_of_rows_names_the_range_the_user_asked_for(self) -> None:
        rows = [{"kpi1": {"caseCount": [5], "median": 50.0}, "timePeriod": {"startDate": "2025-01-01", "endDate": "2025-03-31"}}]
        result, _ = _queries(_chart("LINE", {"upperBound": 60}, intent="TREND", measure={"type": "MEDIAN"}, **_QUARTERS), rows)
        self.assertIn("values up to 60 minutes", result.charts[0].metadata.title)


if __name__ == "__main__":
    unittest.main()
