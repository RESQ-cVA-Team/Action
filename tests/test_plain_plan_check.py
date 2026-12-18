from typing import Any, Dict, List
from unittest.mock import patch

from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain import pipeline
from src.planners.langchain.pipeline import _is_plain_request, _plain_plan_mismatch


def _plan(charts: List[Dict[str, Any]], tests: List[Dict[str, Any]] | None = None) -> AnalysisPlan:
    return AnalysisPlan.model_validate(
        {
            "charts": [
                {
                    "chart_type": chart["chart_type"],
                    "metrics": [{"metric": m} for m in chart["metrics"]],
                    "semantics": {"intent": "TREND", "measure": {"type": "MEDIAN"}, "time": {"grain": "QUARTER"}},
                }
                for chart in charts
            ],
            "statistical_tests": tests,
        }
    )


def test_plain_requests() -> None:
    assert _is_plain_request("Show me a line graph of door to needle time", {"metric": "DTN", "chart_type": "LINE"})
    assert _is_plain_request("DTN per quarter", {"metric": ["DTN"], "group_by": "QUARTER"})
    assert _is_plain_request("can u plott door to needle time in a bar chart??", {"metric": "DTN", "chart_type": "BAR", "limit": None})


def test_requests_that_are_not_plain() -> None:
    entities = {"metric": "DTN", "chart_type": "LINE"}
    assert not _is_plain_request("DTN in 2025", entities)
    assert not _is_plain_request("DTN for the last 6 months", entities)
    assert not _is_plain_request("three line charts of DTN", entities)
    assert not _is_plain_request("Previous chart plan: {...}. Now as a bar chart", entities)
    assert not _is_plain_request("DTN for women", {**entities, "sex": "FEMALE"})
    assert not _is_plain_request("DTN as a bar chart, not a line chart", {"metric": "DTN", "chart_type": ["BAR", "LINE"]})
    assert not _is_plain_request("DTN by hospital", {**entities, "group_by": "HOSPITAL"})
    assert not _is_plain_request("a line graph", {"chart_type": "LINE"})


def test_plain_plan_check() -> None:
    entities = {"metric": "DTN", "chart_type": "LINE"}
    assert _plain_plan_mismatch(entities, _plan([{"chart_type": "LINE", "metrics": ["DTN"]}])) is None
    assert "leaves out" in (_plain_plan_mismatch(entities, _plan([{"chart_type": "LINE", "metrics": ["DIDO"]}])) or "")
    assert "adds metric" in (_plain_plan_mismatch(entities, _plan([{"chart_type": "LINE", "metrics": ["DTN", "DIDO"]}])) or "")
    assert "chart type" in (_plain_plan_mismatch(entities, _plan([{"chart_type": "BAR", "metrics": ["DTN"]}])) or "")
    grouped = AnalysisPlan.model_validate(
        {"charts": [{"chart_type": "LINE", "metrics": [{"metric": "DTN"}], "semantics": {"intent": "COMPARISON", "measure": {"type": "MEDIAN"}, "splits": [{"kind": "CANONICAL", "field": "INR_MODE"}]}}]}
    )
    assert _plain_plan_mismatch({"metric": ["INR_MODE", "DTN"], "chart_type": "LINE"}, grouped) is None
    with_test = _plan([{"chart_type": "LINE", "metrics": ["DTN"]}], [{"test_type": "MANN_WHITNEY_U_TEST", "metrics": [{"metric": "DTN"}]}])
    assert "statistical test" in (_plain_plan_mismatch(entities, with_test) or "")


def _plan_json(chart_type: str, metric: str) -> str:
    return _plan([{"chart_type": chart_type, "metrics": [metric]}]).model_dump_json()


def _planner_calls(responses: List[str], question: str, entities: Dict[str, Any]) -> tuple[AnalysisPlan, List[str]]:
    replies = iter(responses)
    labels: List[str] = []

    def fake_invoke(_chain: Any, _inputs: Any, label: str = "") -> str:
        labels.append(label)
        return next(replies)

    with patch.object(pipeline, "_invoke_with_timeout", side_effect=fake_invoke):
        plan = pipeline.generate_analysis_plan(question, entities, "en", max_retries=2)
    return plan, labels


def test_a_plain_request_retries_a_mismatch() -> None:
    plan, labels = _planner_calls([_plan_json("BAR", "DTN"), _plan_json("LINE", "DTN")], "Show me a line graph of DTN", {"metric": "DTN", "chart_type": "LINE"})
    assert plan.charts is not None and plan.charts[0].chart_type == "LINE"
    assert labels == ["plan_chain_attempt_1", "plan_chain_attempt_2"]


def test_a_request_that_is_not_plain_is_planned_in_one_call() -> None:
    plan, labels = _planner_calls([_plan_json("LINE", "DTN")], "Show DTN per quarter for my hospital since 2024", {"metric": "DTN", "hospital_scope_reference": "MY", "date": "2024"})
    assert plan.charts is not None and plan.charts[0].metrics[0].metric == "DTN"
    assert labels == ["plan_chain_attempt_1"]


def test_a_metric_filtered_on_or_split_by_counts_as_planned() -> None:
    # "DTN for patients who had a thrombectomy" names THROMBECTOMY as a metric; the plan filters on it.
    semantics = {"intent": "TREND", "measure": {"type": "MEDIAN"}, "time": {"grain": "QUARTER"}}
    on_thrombectomy = {"type": "BooleanFilter", "boolean_type": "THROMBECTOMY", "value": True}
    chart = AnalysisPlan.model_validate({"charts": [{"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": semantics, "filters": on_thrombectomy}]})
    assert _plain_plan_mismatch({"metric": ["DTN", "THROMBECTOMY"], "chart_type": "BAR"}, chart) is None
    value = AnalysisPlan.model_validate({"values": [{"metric": "DTN", "measure": {"type": "MEDIAN"}, "filters": {"type": "AndFilter", "and_": [on_thrombectomy]}}]})
    assert _plain_plan_mismatch({"metric": ["DTN", "THROMBECTOMY"]}, value) is None
    by_nihss = {"intent": "DISTRIBUTION", "measure": {"type": "DISTRIBUTION"}, "splits": [{"kind": "NIHSS", "buckets": [{"min": 0, "max": 10}, {"min": 10, "max": 42}]}]}
    grouped = AnalysisPlan.model_validate({"charts": [{"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": by_nihss}]})
    assert _plain_plan_mismatch({"metric": ["DTN", "ADMISSION_NIHSS"]}, grouped) is None
    # Still left out when neither charted, grouped by nor filtered on.
    plain = AnalysisPlan.model_validate({"charts": [{"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": semantics}]})
    assert "leaves out the requested metric(s) THROMBECTOMY" in (_plain_plan_mismatch({"metric": ["DTN", "THROMBECTOMY"], "chart_type": "BAR"}, plain) or "")
