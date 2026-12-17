import json
from typing import Any, Dict, List
from unittest.mock import patch

from src.planners.langchain import pipeline
from src.planners.langchain.examples import get_few_shot_examples
from src.planners.langchain.option_names import NEWEST_INSTRUCTION
from src.planners.langchain.scope_names import scopes_named_json

_CHART = {"charts": [{"chart_type": "LINE", "metrics": [{"metric": "DTN"}], "semantics": {"intent": "TREND", "measure": {"type": "MEDIAN"}, "time": {"grain": "QUARTER"}}}]}


def test_all_hospitals_is_named_in_every_language() -> None:
    for question in (
        "Show the median DTN per quarter in 2025 for all hospitals",
        "Zobraz medián DTN pro všechny nemocnice",
        "Δείξε τον διάμεσο DTN για όλα τα νοσοκομεία",
        "Ukaž DTN všech nemocnic",
        "Vývoj DTN ve všech nemocnicích",
        "Διάμεσος DTN όλων των νοσοκομείων",
    ):
        assert json.loads(scopes_named_json(question)) == ["all_accessible"], question


def test_other_words_name_no_scope() -> None:
    for question in ("DTN for all patients", "Show my DTN per quarter", "DTN in all quarters of 2025"):
        assert json.loads(scopes_named_json(question)) == [], question


def test_an_edit_reads_only_the_newest_instruction() -> None:
    # The previous plan carries its own scope; its words are not the user's.
    question = f"Previous chart plan (JSON):\n{{\"note\": \"for all hospitals\"}}\n\n{NEWEST_INSTRUCTION}\nShow it per month"
    assert json.loads(scopes_named_json(question)) == []


def test_the_planner_is_told_the_scopes_named() -> None:
    seen: List[Dict[str, Any]] = []

    def invoke(_chain: Any, inputs: Any, label: str = "") -> str:
        seen.append(inputs)
        return json.dumps(_CHART)

    with patch.object(pipeline, "_invoke_with_timeout", side_effect=invoke):
        pipeline.generate_analysis_plan("Show the median DTN per quarter in 2025 for all hospitals", {"metric": "DTN"}, "en", answer="chart")
    assert json.loads(seen[0]["scopes_named"]) == ["all_accessible"]


def test_every_example_scopes_its_entries_as_its_words_name() -> None:
    for example in get_few_shot_examples():
        named = json.loads(example["user"].split("SCOPES_NAMED(JSON):\n", 1)[1])
        plan = json.loads(example["assistant"])
        entries = [m for chart in plan.get("charts") or [] for m in chart.get("metrics", [])]
        entries += [m for test in plan.get("statistical_tests") or [] for m in test.get("metrics", [])] + list(plan.get("values") or [])
        scopes = [entry.get("origin_scope") or entry.get("originScope") or {} for entry in entries]
        scoped = any((scope.get("scope_type") or scope.get("scopeType")) == "all_accessible" for scope in scopes)
        assert scoped == ("all_accessible" in named), example["name"]
