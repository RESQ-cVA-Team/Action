from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from src.actions.actions.visualization_action import _decision_text
from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain import pipeline, request_orchestrator
from src.planners.langchain.pipeline import PlannerTimeoutError, PlanUnresolvedError
from src.planners.langchain.request_orchestrator import ORCHESTRATOR_FAILED, PLAN_UNRESOLVED, PLANNING_TIMED_OUT, VisualizationRequestOutcome

_LINE_REQUEST = ("Show me a line graph of DTN", {"metric": "DTN", "chart_type": "LINE"})


def _bar_plan() -> str:
    chart = {"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": {"intent": "TREND", "measure": {"type": "MEDIAN"}, "time": {"grain": "QUARTER"}}}
    return AnalysisPlan.model_validate({"charts": [chart]}).model_dump_json()


def _plan_with(reply: Any, labels: List[str]) -> None:
    def invoke(_chain: Any, _inputs: Any, label: str = "") -> Any:
        labels.append(label)
        return reply(label)

    with patch.object(pipeline, "_invoke_with_timeout", side_effect=invoke):
        pipeline.generate_analysis_plan(*_LINE_REQUEST, "en", max_retries=2)


def test_a_plan_that_fails_a_check_on_every_attempt_is_not_returned() -> None:
    labels: List[str] = []
    with pytest.raises(PlanUnresolvedError, match="chart type"):
        _plan_with(lambda _label: _bar_plan(), labels)
    assert labels == ["plan_chain_attempt_1", "plan_chain_attempt_2", "plan_chain_attempt_3"]


def test_a_timed_out_call_is_not_retried() -> None:
    def timed_out(label: str) -> Any:
        raise PlannerTimeoutError(f"{label} timed out after 45.0s")

    labels: List[str] = []
    with pytest.raises(PlannerTimeoutError):
        _plan_with(timed_out, labels)
    assert labels == ["plan_chain_attempt_1"]


def test_an_error_that_is_not_a_plan_failure_is_not_retried() -> None:
    # Live: a prompt missing a variable was retried three times and reported as no matching plan.
    def broken(_label: str) -> Any:
        raise KeyError("missing prompt variable")

    labels: List[str] = []
    with pytest.raises(KeyError):
        _plan_with(broken, labels)
    assert labels == ["plan_chain_attempt_1"]


def _orchestrate(failure: Exception, question: str) -> tuple[VisualizationRequestOutcome, int]:
    calls: List[Dict[str, Any]] = []

    def failing(**kwargs: Any) -> Any:
        calls.append(kwargs)
        raise failure

    with patch.object(request_orchestrator, "generate_analysis_plan", side_effect=failing):
        outcome = request_orchestrator.orchestrate_visualization_request(question, {"metric": "DTN"}, decided=VisualizationRequestOutcome(decision="proceed", reason="all_required_fields_present"))
    return outcome, len(calls)


@pytest.mark.parametrize(
    ("failure", "reason"),
    [(PlannerTimeoutError("plan_chain_attempt_1 timed out after 45.0s"), PLANNING_TIMED_OUT), (PlanUnresolvedError("no plan passed"), PLAN_UNRESOLVED)],
)
def test_a_planning_failure_is_its_own_reject(failure: Exception, reason: str) -> None:
    outcome, calls = _orchestrate(failure, "Run a Mann-Whitney U test for DTN between provider group 289 and provider group 290")
    assert (outcome.decision, outcome.reason, outcome.plan) == ("reject", reason, None)
    assert calls == 1


def test_an_error_that_is_not_about_the_request_is_a_failure_not_a_question() -> None:
    # A bug used to come back as "I need a bit more detail", and the next message was read as the answer.
    for question in ("Show me a line graph of DTN", "Run a Mann-Whitney U test for DTN between provider group 289 and provider group 290"):
        outcome, _calls = _orchestrate(KeyError("missing prompt variable"), question)
        assert (outcome.decision, outcome.reason, outcome.plan) == ("reject", ORCHESTRATOR_FAILED, None), question
    text = {lang: _decision_text(outcome, lang, "action.visualization.reject_default") for lang in ("en", "cs", "el")}
    assert "try again" in text["en"] and len(set(text.values())) == 3


def test_each_planning_failure_tells_the_user_what_happened() -> None:
    timed_out = _decision_text(VisualizationRequestOutcome(decision="reject", reason=PLANNING_TIMED_OUT), "en", "action.visualization.reject_default")
    unresolved = _decision_text(VisualizationRequestOutcome(decision="reject", reason=PLAN_UNRESOLVED), "cs", "action.visualization.reject_default")
    assert "fewer charts" in timed_out
    assert unresolved.startswith("Nepodařilo se mi sestavit plán")


def test_a_retry_shows_the_rejected_plan_and_why() -> None:
    corrections: List[Any] = []

    def invoke(_chain: Any, inputs: Any, label: str = "") -> str:
        corrections.append(inputs.get("correction"))
        return _bar_plan()

    with patch.object(pipeline, "_invoke_with_timeout", side_effect=invoke), pytest.raises(PlanUnresolvedError):
        pipeline.generate_analysis_plan(*_LINE_REQUEST, "en", max_retries=1)
    assert corrections[0] is None
    rejected, why = corrections[1]
    assert (rejected.type, rejected.content) == ("ai", _bar_plan())
    assert why.type == "human" and "chart type" in why.content
    messages = pipeline.plan_prompt.format_messages(**{name: "" for name in pipeline.plan_prompt.input_variables}, correction=corrections[1])
    assert messages[-2:] == corrections[1]
