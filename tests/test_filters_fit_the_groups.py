"""No patient is both a man and a woman, and a comparison shows them apart."""

from typing import Any

import pytest

from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain.pipeline import _assert_filters_fit_the_groups

MALE, FEMALE = ({"type": "SexFilter", "value": value} for value in ("MALE", "FEMALE"))
ISCHEMIC = {"type": "StrokeFilter", "value": "ISCHEMIC"}
HEMORRHAGE = {"type": "StrokeFilter", "value": "INTRACEREBRAL_HEMORRHAGE"}

EITHER_SEX = {"type": "OrFilter", "or_": [MALE, FEMALE]}


def _chart(filters: object, intent: str = "COMPARISON") -> dict[str, Any]:
    return {"charts": [{"chart_type": "LINE", "metrics": [{"metric": "DTN"}], "filters": filters, "semantics": {"intent": intent, "measure": {"type": "MEDIAN"}}}]}


def _value(filters: object) -> dict[str, object]:
    return {"values": [{"metric": "DTN", "measure": {"type": "MEDIAN"}, "filters": filters}]}


def _test(shared: object, first: object, second: object) -> dict[str, object]:
    return {"statistical_tests": [{"test_type": "MANN_WHITNEY_U_TEST", "filters": shared, "metrics": [{"metric": "DTN", "filters": first}, {"metric": "DTN", "filters": second}]}]}


def _and(*members: object) -> dict[str, object]:
    return {"type": "AndFilter", "and_": list(members)}


@pytest.mark.parametrize(
    "plan",
    [
        _chart(_and(MALE, FEMALE)),
        _chart([ISCHEMIC, HEMORRHAGE]),
        _chart(_and(ISCHEMIC, _and(MALE, FEMALE))),
        _value(_and(MALE, FEMALE)),
        _test(_and(MALE, FEMALE), None, None),
        _test(MALE, MALE, FEMALE),
    ],
)
def test_two_values_of_one_attribute_are_sent_back(plan: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="no patient is both"):
        _assert_filters_fit_the_groups(AnalysisPlan.model_validate(plan))


def _or(*members: object) -> dict[str, object]:
    return {"type": "OrFilter", "or_": list(members)}


def _age(operator: str, value: int, type_: str = "AgeFilter") -> dict[str, object]:
    return {"type": type_, "operator": operator, "value": value}


@pytest.mark.parametrize(
    "plan",
    [
        _value(_and(_age("GE", 70), _age("LT", 70))),
        _value(_and(_age("GT", 70), _age("LE", 70))),
        _chart(_and(ISCHEMIC, _and(_age("GE", 60), _age("LE", 40)))),
        _chart(_and(_age("GT", 15, "NIHSSFilter"), _age("LT", 15, "NIHSSFilter"))),
        _test(_age("GE", 65), _age("LT", 65), None),
        _value(_or(_age("GE", 6, "NIHSSFilter"), _age("LE", 15, "NIHSSFilter"))),
        _chart(_and(ISCHEMIC, _or(_age("LE", 5), _age("GE", 6), _age("GE", 16)))),
    ],
)
def test_a_range_of_nobody_or_everybody_is_sent_back(plan: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="(no|every) patient has (AGE|NIHSS)"):
        _assert_filters_fit_the_groups(AnalysisPlan.model_validate(plan))


@pytest.mark.parametrize(
    "plan",
    [
        _value(_and(_age("GE", 40), _age("LE", 60))),
        _value(_and(_age("GE", 40), _age("LE", 40))),
        _value(_and(_age("GE", 60), _age("LT", 10, "NIHSSFilter"))),
        _value(_or(_age("LT", 40), _age("GE", 60))),
        _test(None, _age("GE", 65), _age("LT", 65)),
    ],
)
def test_a_range_of_some_patients_passes(plan: dict[str, object]) -> None:
    _assert_filters_fit_the_groups(AnalysisPlan.model_validate(plan))


@pytest.mark.parametrize(
    "plan",
    [
        _chart(None),
        _chart(_and(MALE, ISCHEMIC)),
        _chart(EITHER_SEX, intent="TREND"),
        _chart({"type": "OrFilter", "or_": [MALE, ISCHEMIC]}),
        _chart(_and(MALE, {"type": "NotFilter", "not_": FEMALE})),
        _test(ISCHEMIC, MALE, FEMALE),
    ],
)
def test_other_filters_pass(plan: dict[str, object]) -> None:
    _assert_filters_fit_the_groups(AnalysisPlan.model_validate(plan))


@pytest.mark.parametrize("filters", [EITHER_SEX, _and(ISCHEMIC, EITHER_SEX)])
def test_a_comparison_of_merged_groups_is_sent_back(filters: object) -> None:
    with pytest.raises(ValueError, match="as one series"):
        _assert_filters_fit_the_groups(AnalysisPlan.model_validate(_chart(filters)))


def test_a_chart_metric_entry_takes_no_filters() -> None:
    plan = _chart(None)
    plan["charts"][0]["metrics"] = [{"metric": "DTN", "filters": MALE}, {"metric": "DTN", "filters": FEMALE}]
    with pytest.raises(ValueError, match="takes no filters"):
        AnalysisPlan.model_validate(plan)
