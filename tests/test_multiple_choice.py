import json

import pytest

from src.domain.langchain.schema import AnalysisPlan, MetricSpec
from src.executors.orchestration.plan_executor import _overlapping_options_notices
from src.planners.langchain.metric_data_types import metric_data_types_json, multiple_choice_json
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
        return [notice.params["metric"] for notice in _overlapping_options_notices(AnalysisPlan.model_validate(plan))]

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
