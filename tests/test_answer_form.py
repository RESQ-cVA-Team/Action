from typing import Any, List
from unittest.mock import patch

from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain import pipeline
from src.planners.langchain.examples import get_few_shot_examples
from src.planners.langchain.pipeline import _select_few_shot_examples
from src.planners.langchain.request_orchestrator import _decision_stage

_CHART = {"charts": [{"chart_type": "LINE", "metrics": [{"metric": "DTN"}], "semantics": {"intent": "TREND", "measure": {"type": "MEDIAN"}, "time": {"grain": "QUARTER"}}}]}
_VALUE = {"values": [{"metric": "DTN", "measure": {"type": "MEDIAN"}}]}


def _planned(replies: List[dict], answer: Any, question: str = "What is my median DTN?", entities: Any = None) -> tuple[AnalysisPlan, List[str]]:
    sent = iter(replies)
    feedback: List[str] = []

    def invoke(_chain: Any, inputs: Any, label: str = "") -> str:
        assert inputs["answer"] == answer
        feedback.append("\n".join(str(message.content) for message in inputs.get("correction", [])))
        return AnalysisPlan.model_validate(next(sent)).model_dump_json()

    with patch.object(pipeline, "_invoke_with_timeout", side_effect=invoke):
        plan = pipeline.generate_analysis_plan(question, entities or {"metric": "DTN", "hospital_scope_reference": "MY"}, "en", answer=answer)
    return plan, feedback


def test_values_come_only_when_the_answer_is_a_number() -> None:
    plan, feedback = _planned([_CHART, _VALUE], "number")
    assert plan.answer == "number" and "give values, not charts" in feedback[1]
    plan, feedback = _planned([_VALUE, _CHART], "chart")
    assert plan.answer == "chart" and "give no values" in feedback[1]
    # A test that is not supported falls back to charts.
    plan, feedback = _planned([_CHART], "test")
    assert plan.answer == "chart" and feedback == [""]


def test_a_test_asked_for_without_its_name_is_kept() -> None:
    cohorts = [{"metric": "DTN", "filters": {"type": "SexFilter", "value": value}} for value in ("MALE", "FEMALE")]
    test = {"statistical_tests": [{"test_type": "MANN_WHITNEY_U_TEST", "metrics": cohorts}]}
    question = "Je rozdíl v DTN mezi muži a ženami statisticky významný?"
    plan, feedback = _planned([test], "test", question, {"metric": "DTN"})
    assert plan.answer == "test" and feedback == [""]
    plan, feedback = _planned([test, _CHART], "chart", "Porovnej DTN mužů a žen", {"metric": "DTN"})
    assert plan.answer == "chart" and "a statistical test that was not requested" in feedback[1]


def test_the_decision_names_the_answer_form_whatever_it_decides() -> None:
    for decision, answer in [("proceed", "number"), ("clarify", "chart"), ("proceed", "test"), ("proceed", "graph")]:
        reply = {"decision": decision, "reason": "all_required_fields_present" if decision == "proceed" else "ambiguous_request", "answer_form": answer}
        with patch("src.planners.langchain.request_orchestrator._invoke_chain", return_value=reply):
            outcome = _decision_stage(question="What is my median DTN?", entities={"metric": "DTN"}, language="en")
        assert outcome.answer == (answer if answer != "graph" else None)


def test_a_chart_type_named_asks_for_a_chart() -> None:
    # The planner's checks would otherwise want values for the number and reject them for the chart type.
    reply = {"decision": "proceed", "reason": "all_required_fields_present", "answer_form": "number"}
    with patch("src.planners.langchain.request_orchestrator._invoke_chain", return_value=reply):
        outcome = _decision_stage(question="What is my median DTN as a bar chart?", entities={"metric": "DTN", "chart_type": "BAR"}, language="en")
    assert outcome.answer == "chart"


def test_a_metric_of_several_options_named_without_one_asks_for_a_chart() -> None:
    # One number per option, which values cannot give.
    reply = {"decision": "proceed", "reason": "all_required_fields_present", "answer_form": "number"}
    for question, metric, language, answer in [
        ("How many patients by ARRIVAL_MODE?", "ARRIVAL_MODE", "en", "chart"),
        ("How many patients per stroke type?", "STROKE_TYPE", "en", "chart"),
        ("Πόσοι ασθενείς ανά ARRIVAL_MODE;", "ARRIVAL_MODE", "el", "chart"),
        ("How many patients arrived by ambulance?", "ARRIVAL_MODE", "en", "number"),
        ("How many ischemic strokes did we have in 2025?", "STROKE_TYPE", "en", "number"),
        ("How many patients received THROMBOLYSIS?", "THROMBOLYSIS", "en", "number"),
        # An option the words name but the names miss is not the whole metric.
        ("Kolik pacientů přijelo sanitkou?", "ARRIVAL_MODE", "cs", "number"),
    ]:
        with patch("src.planners.langchain.request_orchestrator._invoke_chain", return_value=reply):
            outcome = _decision_stage(question=question, entities={"metric": metric}, language=language)
        assert outcome.answer == answer, question


def test_examples_show_the_answer_form_asked() -> None:
    for example in get_few_shot_examples():
        assert f"ANSWER:\n{example['answer']}\n" in example["user"], example["name"]
    question, entities = "How many patients arrived by ambulance?", {"metric": "ARRIVAL_MODE"}
    charts = _select_few_shot_examples(question, entities, pipeline._MAX_FEW_SHOTS)
    numbers = _select_few_shot_examples(question, entities, pipeline._MAX_FEW_SHOTS, answer="number")
    assert {ex["answer"] for ex in charts} == {"chart"}
    assert numbers[:-1] == charts and numbers[-1]["answer"] == "number"


def test_the_examples_preview_selects_as_the_planner_does() -> None:
    question, entities = "How many patients arrived by ambulance?", {"metric": "ARRIVAL_MODE"}
    for answer in ("chart", "number"):
        previewed = {item["name"] for item in pipeline.score_few_shot_examples(question, entities, answer) if item["selected"]}
        assert previewed == {example["name"] for example in _select_few_shot_examples(question, entities, pipeline._MAX_FEW_SHOTS, answer)}, answer


def test_only_a_test_ranks_the_test_examples_higher() -> None:
    question, entities = "Compare DTN for my hospital against the national average", {"metric": "DTN"}
    scores = {answer: {item["name"]: item["total"] for item in pipeline.score_few_shot_examples(question, entities, answer)} for answer in ("chart", "test")}
    for example in get_few_shot_examples():
        gain = scores["test"][example["name"]] - scores["chart"][example["name"]]
        assert gain == (pipeline._FEWSHOT_INTENT_WEIGHT if example["answer"] == "test" else 0), example["name"]
