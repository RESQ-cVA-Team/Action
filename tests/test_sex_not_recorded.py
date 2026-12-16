"""The data API can't select patients whose sex isn't recorded: they are never asked for, and the user is told."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.actions.actions.guided_visualization_action import ValidateGuidedVisualizationForm
from src.domain.langchain.schema import AnalysisPlan, SplitSpec, selects_unrecorded_sex
from src.domain.dto.response import Notice
from src.executors.orchestration.plan_executor import _sex_not_recorded_notices
from src.executors.planning.query_compiler import compile_chart_grouping
from src.planners.langchain.request_orchestrator import VisualizationRequestOutcome, orchestrate_visualization_request

UNKNOWN = {"type": "SexFilter", "value": "UNKNOWN"}


def _plan(split: dict | None = None, filters: dict | None = None) -> AnalysisPlan:
    semantics = {"intent": "COMPARISON", "measure": {"type": "MEDIAN"}, "splits": [split] if split else None}
    return AnalysisPlan.model_validate({"charts": [{"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": semantics, "filters": filters}]})


def test_by_sex_is_men_and_women_with_a_note() -> None:
    plan = _plan({"kind": "SEX"})
    (sex,) = compile_chart_grouping((plan.charts or [])[0]).dimensions
    assert [category.value for category in sex.categories()] == ["MALE", "FEMALE"]
    assert _sex_not_recorded_notices(plan, "cs") == [Notice(key="action.notes.sex_not_recorded", params={"metric": "biologické pohlaví"})]


def test_sexes_the_user_named_get_no_note() -> None:
    assert _sex_not_recorded_notices(_plan({"kind": "SEX", "categories": ["MALE", "FEMALE"]}), "en") == []


@pytest.mark.parametrize("categories", [["MALE", "FEMALE", "OTHER", "UNKNOWN"], ["MUŽ", "ŽENA"]])
def test_a_split_names_only_sexes_the_data_can_select(categories: list[str]) -> None:
    with pytest.raises(ValidationError, match="FEMALE, MALE, OTHER"):
        SplitSpec(kind="SEX", categories=categories)


@pytest.mark.parametrize("filters", [UNKNOWN, {"type": "NotFilter", "not_": UNKNOWN}, {"type": "OrFilter", "or_": [{"type": "SexFilter", "value": "OTHER"}, UNKNOWN]}])
def test_a_filter_on_a_sex_not_recorded_is_found(filters: dict) -> None:
    assert selects_unrecorded_sex(_plan(filters=filters))
    assert not selects_unrecorded_sex(_plan(filters={"type": "SexFilter", "value": "OTHER"}))


def test_the_user_is_told_that_the_sex_cannot_be_selected() -> None:
    with (
        patch("src.planners.langchain.request_orchestrator._decision_stage", return_value=VisualizationRequestOutcome(decision="proceed", reason="ok")),
        patch("src.planners.langchain.request_orchestrator.generate_analysis_plan", return_value=_plan(filters=UNKNOWN)),
    ):
        outcome = orchestrate_visualization_request(question="DTN of patients of unknown sex", entities={"metric": "DTN"}, include_plan=True, language="en")
    assert (outcome.decision, outcome.notice) == ("clarify", Notice(key="action.visualization.sex_not_selectable", params={"metric": "biological sex"}))


def test_the_guided_flow_refuses_the_sex_at_its_step() -> None:
    messages: list[str] = []
    dispatcher = SimpleNamespace(utter_message=lambda text=None, **_: messages.append(text))
    tracker = SimpleNamespace(latest_message={"text": "unknown", "metadata": {"language": "en"}}, slots={}, sender_id="u", get_slot=lambda _: None)
    result = ValidateGuidedVisualizationForm().validate_sex("UNKNOWN", dispatcher, tracker, {})
    assert result == {"sex": None}
    assert messages == ["The data service can't select patients whose sex isn't recorded. Choose another sex or skip."]
