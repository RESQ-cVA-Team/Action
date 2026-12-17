import json
import unittest
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

from src.planners.langchain.request_orchestrator import NEWEST_INSTRUCTION, VisualizationRequestOutcome, _triage


def _follow_up(metric: str, instruction: str, scope: Optional[list] = None) -> str:
    chart: Dict[str, Any] = {"chartType": "LINE", "metrics": [{"metric": metric}]}
    if scope:
        chart["originScopes"] = scope
    plan = json.dumps({"charts": [chart]}, indent=2)
    return f"Previous chart plan (carry over everything except what the user explicitly changes):\n{plan}\n\n{NEWEST_INSTRUCTION}\n{instruction}"


_TWO_HOSPITALS = {"metric": "DTN", "mine": True, "hospital_name": "Hospital Alpha"}


class TriageEditTests(unittest.TestCase):
    def _triage(self, question: str, entities: Dict[str, Any], edit_entities: Optional[Dict[str, Any]], **model: Any) -> tuple[VisualizationRequestOutcome, MagicMock]:
        reply = {"decision": "proceed", "reason": "all_required_fields_present", "missing_fields": [], **model}
        with patch("src.planners.langchain.request_orchestrator._invoke_chain", return_value=reply) as invoke:
            outcome = _triage(question, entities, "en", [], None, edit_entities)
        return outcome, invoke

    def test_an_edit_of_a_vte_chart_is_not_a_risk_factor_filter(self) -> None:
        question = _follow_up("VTE_INTERVENTION_AIS", "as a bar chart")
        outcome, _ = self._triage(question, {"chart_type": "BAR"}, {"metric": "VTE_INTERVENTION_AIS", "chart_type": "BAR"}, edits_previous_plan=True)
        self.assertEqual((outcome.decision, outcome.edits_previous_plan), ("proceed", True))

    def test_an_edit_grouping_by_hospital_has_the_hospitals_it_inherits(self) -> None:
        question = _follow_up("DTN", "show it per hospital", scope=[{"scopeType": "mine"}, {"scopeType": "provider", "label": "Hospital Alpha"}])
        outcome, _ = self._triage(question, {"group_by": "HOSPITAL"}, {**_TWO_HOSPITALS, "group_by": "HOSPITAL"}, edits_previous_plan=True)
        self.assertEqual((outcome.decision, outcome.edits_previous_plan), ("proceed", True))

    def test_a_test_on_an_edit_has_the_cohorts_it_inherits(self) -> None:
        question = _follow_up("DTN", "Is the difference significant? Use a Mann-Whitney test")
        message = {"statistical_test_type": "MANN_WHITNEY"}
        outcome, _ = self._triage(question, message, {**_TWO_HOSPITALS, **message}, edits_previous_plan=True, answer_form="test")
        self.assertEqual((outcome.decision, outcome.edits_previous_plan, outcome.answer), ("proceed", True, "test"))

    def test_a_validator_clarifying_an_edit_keeps_it_an_edit(self) -> None:
        question = _follow_up("DTN", "show it per hospital")
        outcome, _ = self._triage(question, {"group_by": "HOSPITAL"}, {"metric": "DTN", "group_by": "HOSPITAL"}, edits_previous_plan=True)
        self.assertEqual((outcome.decision, outcome.reason, outcome.edits_previous_plan), ("clarify", "missing_scope_grouping_cohorts", True))

    def test_a_new_request_is_validated_on_its_own_entities(self) -> None:
        question = _follow_up("DTN", "Show MRI per hospital")
        message = {"metric": "IMAGING_TYPE", "group_by": "HOSPITAL"}
        outcome, _ = self._triage(question, message, {**_TWO_HOSPITALS, **message}, edits_previous_plan=False)
        self.assertEqual((outcome.decision, outcome.reason, outcome.edits_previous_plan), ("clarify", "missing_scope_grouping_cohorts", False))

    def test_without_a_previous_plan_a_validator_spares_the_model_call(self) -> None:
        outcome, invoke = self._triage("Run a t-test on DTN", {"metric": "DTN"}, None)
        self.assertEqual(outcome.reason, "unsupported_statistical_test")
        invoke.assert_not_called()

    def test_a_comparison_is_a_test_only_when_the_model_says_so(self) -> None:
        for question, form, reason in [
            ("Compare DTN for my hospital against the national average", "chart", "all_required_fields_present"),
            ("Show the difference between DTN and DIDO per quarter", "chart", "all_required_fields_present"),
            ("Je rozdíl v DTN významný?", "test", "all_required_fields_present"),
            ("Show DTN per hospital", "chart", "missing_scope_grouping_cohorts"),
            ("Run a Mann-Whitney test on DTN per hospital", "test", "all_required_fields_present"),
        ]:
            with self.subTest(question=question):
                outcome, _ = self._triage(question, {"metric": "DTN"}, None, answer_form=form)
                self.assertEqual(outcome.reason, reason)

    def test_a_test_named_in_the_question_is_not_asked_for(self) -> None:
        for question, missing, decision in [
            ("Proveď Mann-Whitneyho test pro DTN", ["statistical_test_type"], "proceed"),
            ("Proveď Mann-Whitneyho test pro DTN", ["statistical_cohorts"], "clarify"),
            ("Proveď ANOVU pro DTN", ["statistical_test_type"], "clarify"),
        ]:
            with self.subTest(question=question, missing=missing):
                outcome, _ = self._triage(question, {"metric": "DTN"}, None, decision="clarify", reason="missing_required_fields", missing_fields=missing, answer_form="test")
                self.assertEqual(outcome.decision, decision)

    def test_the_validators_skip_what_the_assistant_asked(self) -> None:
        question = (
            "Show DTN per hospital\n"
            "The assistant asked: Grouping by hospital needs the hospitals to compare. Name them, for example 'my hospital vs <hospital name>'.\n"
            "The user answered: Hospital Alpha"
        )
        outcome, invoke = self._triage(question, {"metric": "DTN", "group_by": "HOSPITAL", "hospital_name": "Hospital Alpha"}, None)
        self.assertEqual(outcome.decision, "proceed")
        invoke.assert_called_once()


if __name__ == "__main__":
    unittest.main()
