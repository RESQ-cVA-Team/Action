"""A filter the planner writes is applied or sent back, never ignored."""

import json

import pytest

from src.planners.langchain.pipeline import _coerce_analysis_plan

OVER_60 = {"type": "AgeFilter", "operator": "GE", "value": 60}
UP_TO_70 = {"type": "AgeFilter", "operator": "LE", "value": 70}
VALUE = {"metric": "DTN", "measure": {"type": "MEDIAN"}}


def _chart(**fields: object) -> dict:
    semantics = {"intent": "COMPARISON", "measure": {"type": "MEDIAN"}}
    return {"chart_type": "BAR", "semantics": semantics, "metrics": [{"metric": "DTN"}], **fields}


def test_filters_given_twice_are_sent_back() -> None:
    text = json.dumps({"values": [{**VALUE, "filters": OVER_60, "more": UP_TO_70}]}).replace('"more"', '"filters"')
    with pytest.raises(ValueError, match="filters is given more than once .* one AndFilter"):
        _coerce_analysis_plan(text)


def test_filters_inside_semantics_are_sent_back() -> None:
    chart = _chart()
    chart["semantics"]["filters"] = OVER_60
    with pytest.raises(ValueError, match="Give them as the chart's own filters"):
        _coerce_analysis_plan(json.dumps({"charts": [chart]}))


def test_a_field_the_plan_does_not_have_is_sent_back() -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _coerce_analysis_plan(json.dumps({"charts": [_chart(filters={"type": "SexFilter", "value": "FEMALE", "operator": "NE"})]}))


def test_one_and_filter_passes() -> None:
    plan = _coerce_analysis_plan(json.dumps({"values": [{**VALUE, "filters": {"type": "AndFilter", "and_": [OVER_60, UP_TO_70]}}]}))
    assert plan.values is not None
    assert [f.value for f in plan.values[0].filters.and_] == [60, 70]
