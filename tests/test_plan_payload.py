import json

from src.actions.actions.visualization_action import _collect_latest_visualization_plan_summary
from src.actions.helpers.visualization import plan_payload
from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain.examples import get_few_shot_examples
from src.planners.langchain.option_names import NEWEST_INSTRUCTION


def _utterance(example: dict) -> str:
    return example["user"].split("USER_UTTERANCE:\n", 1)[1].split("\n\nANSWER:\n", 1)[0]


def _plan_event(payload: dict) -> dict:
    return {"event": "bot", "data": {"custom": {"type": "visualization_plan", "plan": payload}}}


def test_the_payload_is_the_whole_plan() -> None:
    for example in get_few_shot_examples():
        plan = AnalysisPlan.model_validate_json(example["assistant"])
        assert AnalysisPlan.model_validate(plan_payload(plan)) == plan


def test_an_edit_is_planned_from_the_whole_previous_plan() -> None:
    plan = AnalysisPlan.model_validate(
        {"charts": [{"chart_type": "HISTOGRAM", "metrics": [{"metric": "GLUCOSE"}], "semantics": {"intent": "DISTRIBUTION", "measure": {"type": "DISTRIBUTION"}, "time": {"window": {"start_date": "2025-01-01", "end_date": "2025-12-31"}}}, "numericResolution": {"bucketing": {"bucketCount": 12}}}]}
    )
    summary = _collect_latest_visualization_plan_summary([_plan_event(plan_payload(plan))]) or ""
    assert AnalysisPlan.model_validate(json.loads(summary.split("\n", 1)[1])) == plan


def test_edit_examples_show_the_previous_plan_as_the_action_does() -> None:
    edits = [example for example in get_few_shot_examples() if _utterance(example).startswith("Previous chart plan")]
    assert edits
    for example in edits:
        head, instruction = _utterance(example).split(f"\n\n{NEWEST_INSTRUCTION}\n", 1)
        previous = AnalysisPlan.model_validate(json.loads(head.split("\n", 1)[1]))
        assert head == _collect_latest_visualization_plan_summary([_plan_event(plan_payload(previous))])
