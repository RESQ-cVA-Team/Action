"""A split names a field of its kind; a grouping no split offers is said to be unavailable."""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.actions.actions.visualization_action import _clarification_prompt
from src.domain.langchain.schema import AnalysisPlan, SplitSpec, unavailable_groupings
from src.planners.langchain.request_orchestrator import VisualizationRequestOutcome, orchestrate_visualization_request


def _plan(*splits: dict) -> AnalysisPlan:
    chart = {"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": {"intent": "COMPARISON", "measure": {"type": "MEDIAN"}, "splits": list(splits)}}
    return AnalysisPlan.model_validate({"charts": [chart]})


def test_a_field_is_read_in_any_case() -> None:
    assert SplitSpec(kind="CANONICAL", field="ems_prenotification").field == "EMS_PRENOTIFICATION"
    assert SplitSpec(kind="BOOLEAN", field="THROMBECTOMY").field == "THROMBECTOMY"


@pytest.mark.parametrize(
    ("kind", "field", "reason"),
    [
        ("BOOLEAN", "EMS_PRENOTIFICATION", "has kind CANONICAL, not BOOLEAN"),
        ("CANONICAL", "THROMBECTOMY", "has kind BOOLEAN, not CANONICAL"),
        ("CANONICAL", "SEX_TYPE", "has kind SEX, not CANONICAL"),
        ("CANONICAL", "QUARTER", "set semantics.time.grain to QUARTER"),
        ("CANONICAL", "HOSPITAL", "its own metric entry"),
    ],
)
def test_a_grouping_under_the_wrong_kind_is_rejected_with_the_right_one(kind: str, field: str, reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        SplitSpec(kind=kind, field=field)


def test_only_groupings_no_split_offers_are_unavailable() -> None:
    plan = _plan({"kind": "CANONICAL", "field": "INR_MODE"}, {"kind": "SEX"}, {"kind": "CANONICAL", "field": "weekday"}, {"kind": "BOOLEAN", "field": "weekend"})
    assert unavailable_groupings(plan) == ["weekday", "weekend"]


def test_the_user_is_told_that_a_grouping_is_unavailable() -> None:
    with (
        patch("src.planners.langchain.request_orchestrator._decision_stage", return_value=VisualizationRequestOutcome(decision="proceed", reason="ok")),
        patch("src.planners.langchain.request_orchestrator.generate_analysis_plan", return_value=_plan({"kind": "CANONICAL", "field": "ARRIVAL_MODE"})),
    ):
        outcome = orchestrate_visualization_request(question="Median DTN by arrival mode", entities={"metric": "DTN"}, include_plan=True)
    assert (outcome.decision, outcome.reason) == ("clarify", "unsupported_group_by_dimension")
    assert outcome.notice is not None
    for language, start in (("en", 'I can\'t group a chart by "arrival mode". Available groupings:'), ("cs", "Graf nejde seskupit podle „arrival mode“."), ("el", "Δεν μπορώ να ομαδοποιήσω ένα γράφημα ανά «arrival mode».")):
        message, buttons = _clarification_prompt(outcome.clarification_type, outcome.clarification_options, language, outcome.message, outcome.notice)
        assert message.startswith(start) and buttons == []
