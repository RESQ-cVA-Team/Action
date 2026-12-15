import json

import pytest

from src.actions.actions import visualization_action as va
from src.domain.langchain.schema import AnalysisPlan, MetricSpec
from src.executors.orchestration.plan_executor import _overlapping_options_notices
from src.planners.langchain.metric_data_types import metric_data_types_json, multiple_choice_json
from src.planners.langchain.request_orchestrator import _validate_options_added_up
from src.shared.ssot_loader import is_multiple_choice

_DIABETES, _AF = "risk_diabetes", "risk_atrial_fibrillation"


def _chart(*metrics: dict) -> dict:
    return {"chart_type": "BAR", "metrics": list(metrics), "semantics": {"intent": "DISTRIBUTION", "measure": {"type": "RATE"}}}


def test_options_of_a_multiple_choice_metric_are_never_counted_together() -> None:
    with pytest.raises(ValueError, match="can't be counted together"):
        MetricSpec(metric="RISK_FACTORS_TYPE", categories=[_DIABETES, _AF])
    assert MetricSpec(metric="RISK_FACTORS_TYPE", categories=[_DIABETES]).categories == [_DIABETES]
    # A case has one stroke type, so its options still add up.
    assert MetricSpec(metric="STROKE_TYPE", categories=["ischemic", "transient_ischemic"]).categories == ["ischemic", "transient_ischemic"]


def test_the_planner_reads_which_metrics_are_multiple_choice() -> None:
    question = "RISK_FACTORS_TYPE and STROKE_TYPE"
    assert json.loads(metric_data_types_json(question, {})) == {"RISK_FACTORS_TYPE": "Enum", "STROKE_TYPE": "Enum"}
    assert json.loads(multiple_choice_json(question, {})) == ["RISK_FACTORS_TYPE"]
    assert is_multiple_choice("OCCLUSION_SITE") and not is_multiple_choice("ARRIVAL_MODE")


def test_a_chart_or_values_showing_several_overlapping_options_say_why_they_dont_add_up() -> None:
    def notes(plan: dict) -> list:
        return [notice.params["metric"] for notice in _overlapping_options_notices(AnalysisPlan.model_validate(plan), language="en")]

    whole = {"metric": "RISK_FACTORS_TYPE"}
    diabetes = {"metric": "RISK_FACTORS_TYPE", "categories": [_DIABETES]}
    af = {"metric": "RISK_FACTORS_TYPE", "categories": [_AF]}
    assert len(notes({"charts": [_chart(whole)]})) == 1
    assert len(notes({"charts": [_chart(diabetes, af)]})) == 1
    assert notes({"charts": [_chart(diabetes)], "values": None}) == []
    elsewhere = {**diabetes, "originScope": {"scopeType": "country_average"}}
    assert notes({"charts": [_chart(diabetes, elsewhere)]}) == []
    assert notes({"charts": [_chart({"metric": "STROKE_TYPE"})]}) == []
    value = {"measure": {"type": "RATE"}}
    assert len(notes({"values": [{**diabetes, **value}, {**af, **value}]})) == 1


def test_a_pie_or_waterfall_of_overlapping_options_says_why_and_offers_bars() -> None:
    def outcome(chart_type: str, *metrics: dict, language: str = "en"):
        return _validate_options_added_up(AnalysisPlan.model_validate({"charts": [{**_chart(*metrics), "chart_type": chart_type}]}), language)

    whole = {"metric": "RISK_FACTORS_TYPE"}
    diabetes = {"metric": "RISK_FACTORS_TYPE", "categories": [_DIABETES]}
    af = {"metric": "RISK_FACTORS_TYPE", "categories": [_AF]}
    pie = outcome("PIE", whole)
    assert (pie.decision, pie.clarification_type, pie.clarification_options) == ("clarify", "chart_type", ["BAR"])
    assert pie.notice.key == "action.visualization.pie_of_overlapping_options"
    assert outcome("PIE", diabetes, af).notice == pie.notice
    assert outcome("WATERFALL", whole).notice.key == "action.visualization.waterfall_of_overlapping_options"
    assert outcome("PIE", diabetes) is None
    assert outcome("PIE", {"metric": "STROKE_TYPE"}) is None
    assert outcome("BAR", whole) is None
    for language, chart, name in (("en", "A pie chart", "risk factors type"), ("cs", "Koláčový graf", "typ rizikových faktorů"), ("el", "γράφημα πίτας", "τύπος παραγόντων κινδύνου")):
        notice = outcome("PIE", whole, language=language).notice
        assert notice.params["metric"] == name
        message, buttons = va._clarification_prompt(pie.clarification_type, pie.clarification_options, language, None, notice)
        assert message.startswith(name + ":") and chart in message
        assert [button["payload"] for button in buttons] == ['/generate_visualization{"chart_type":"BAR"}']
