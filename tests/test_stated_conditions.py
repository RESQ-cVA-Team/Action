"""A sex, stroke type, age or NIHSS limit the user states is somewhere in the plan."""

from typing import Any, Dict, Optional

import pytest

from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain.option_names import NEWEST_INSTRUCTION
from src.planners.langchain.stated_conditions import conditions_left_out

WOMEN = {"type": "SexFilter", "value": "FEMALE"}
OVER_70 = {"type": "AgeFilter", "operator": "GT", "value": 70}


def _value(filters: Optional[Dict[str, Any]] = None, metric: str = "DTN") -> AnalysisPlan:
    return AnalysisPlan.model_validate({"values": [{"metric": metric, "measure": {"type": "MEDIAN"}, "filters": filters}]})


def _chart(*splits: Dict[str, Any]) -> AnalysisPlan:
    semantics = {"intent": "COMPARISON", "measure": {"type": "MEDIAN"}, "splits": list(splits)}
    return AnalysisPlan.model_validate({"charts": [{"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": semantics}]})


WOMEN_OVER_70 = ("Medián DTN žen nad 70 let", {"metric": "DTN", "sex": "FEMALE", "age": "70", "age_lower": "70"})


@pytest.mark.parametrize(
    "filters, expected",
    [
        (OVER_70, ["sex FEMALE (SexFilter)"]),
        (WOMEN, ["the age limit 70 (AgeFilter)"]),
        ({"type": "AndFilter", "and_": [WOMEN, OVER_70]}, []),
        ({"type": "AndFilter", "and_": [WOMEN, {**OVER_70, "operator": "GE", "value": 71}]}, []),
    ],
)
def test_each_condition_is_looked_for(filters: Dict[str, Any], expected: list) -> None:
    assert conditions_left_out(_value(filters), *WOMEN_OVER_70) == expected


def test_a_grouping_uses_the_condition() -> None:
    assert conditions_left_out(_chart({"kind": "SEX"}), "DTN of women against the rest", {"sex": "FEMALE"}) == []
    over_80 = {"kind": "AGE", "buckets": [{"min": 0, "max": 80}, {"min": 80, "max": 120}]}
    assert conditions_left_out(_chart(over_80), "DTN for patients over 80 against the rest", {"age": "80"}) == []


def test_a_number_of_bins_or_months_is_no_limit() -> None:
    bins = AnalysisPlan.model_validate({"charts": [{"chart_type": "HISTOGRAM", "metrics": [{"metric": "AGE"}], "numeric_resolution": {"bucketing": {"bucket_size": 10}}}]})
    assert conditions_left_out(bins, "Histogram of age in bins of 10", {"age": "10"}) == []
    months = AnalysisPlan.model_validate({"values": [{"metric": "DTN", "measure": {"type": "MEDIAN"}, "period": {"last_n": 6, "unit": "MONTH"}}]})
    assert conditions_left_out(months, "Median DTN of the last 6 months", {"age": "6"}) == []


def test_both_sexes_are_everyone() -> None:
    assert conditions_left_out(_chart(), "DTN for men and women", {"sex": ["MALE", "FEMALE"]}) == []


def test_a_stroke_type_in_the_metric_name_is_no_condition() -> None:
    assert conditions_left_out(_value(metric="ICH_SCORE"), "Median ICH score", {"stroke_type": "INTRACEREBRAL_HEMORRHAGE"}) == []
    assert conditions_left_out(_value(), "Median DTN for ICH", {"stroke_type": "INTRACEREBRAL_HEMORRHAGE"}) == ["stroke type INTRACEREBRAL_HEMORRHAGE (StrokeFilter)"]


def test_an_edit_may_remove_a_condition() -> None:
    question = f'Previous chart plan: {{"filters": {{"type": "SexFilter", "value": "FEMALE"}}}}\n{NEWEST_INSTRUCTION} not only women'
    assert conditions_left_out(_chart(), question, {"sex": "FEMALE"}) == []
    assert conditions_left_out(_chart(), f"Previous chart plan: {{}}\n{NEWEST_INSTRUCTION} only women", {"sex": "FEMALE"}) == ["sex FEMALE (SexFilter)"]


def test_a_number_the_user_did_not_write_is_no_limit() -> None:
    assert conditions_left_out(_value(), "Median DTN", {"age": "70"}) == []
