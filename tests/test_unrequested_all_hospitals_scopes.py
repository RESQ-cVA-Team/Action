import unittest

from src.actions.actions.visualization_action import _collect_latest_visualization_plan_summary
from src.actions.helpers.visualization import plan_payload
from src.domain.langchain.schema import AnalysisPlan, ChartSpec, CohortSpec, MetricSpec, OriginScopeSpec, StatisticalTestSpec, StrokeFilter
from src.planners.langchain.request_orchestrator import NEWEST_INSTRUCTION, _drop_unrequested_all_hospitals_scopes

_ALL = OriginScopeSpec(scopeType="all_accessible")


def _test_plan() -> AnalysisPlan:
    cohorts = [CohortSpec(metric="ADMISSION_NIHSS", origin_scope=_ALL, filters=StrokeFilter(value=value)) for value in ("ISCHEMIC", "INTRACEREBRAL_HEMORRHAGE")]
    return AnalysisPlan(statistical_tests=[StatisticalTestSpec(test_type="MANN_WHITNEY_U_TEST", metrics=cohorts)])


def _edit_of(previous: AnalysisPlan, instruction: str) -> str:
    """The planner question of an edit, as the action builds it from the stored plan."""
    event = {"event": "bot", "data": {"custom": {"type": "visualization_plan", "plan": plan_payload(previous)}}}
    return f"{_collect_latest_visualization_plan_summary([event])}\n\n{NEWEST_INSTRUCTION}\n{instruction}"


def _scopes(plan: AnalysisPlan) -> list:
    entries = [m for t in plan.statistical_tests or [] for m in t.metrics] + [m for c in plan.charts or [] for m in c.metrics]
    return [m.origin_scope.scope_type if m.origin_scope else None for m in entries]


class UnrequestedAllHospitalsScopeTests(unittest.TestCase):
    def test_a_scope_no_one_asked_for_takes_the_default(self) -> None:
        question = "Is admission NIHSS different between ischemic strokes and intracerebral hemorrhages? Use a Mann-Whitney test"
        self.assertEqual(_scopes(_drop_unrequested_all_hospitals_scopes(_test_plan(), question, {})), [None, None])
        chart = AnalysisPlan(charts=[ChartSpec(chart_type="LINE", metrics=[MetricSpec(metric="DTN", origin_scope=_ALL)])])
        self.assertEqual(_scopes(_drop_unrequested_all_hospitals_scopes(chart, "Show DTN per quarter", {})), [None])

    def test_all_hospitals_named_or_carried_over_stays(self) -> None:
        for question, entities in (
            ("Compare admission NIHSS of ischemic strokes and intracerebral hemorrhages for all hospitals", {}),
            ("Porovnej NIHSS pro všechny nemocnice", {}),
            ("Compare admission NIHSS by stroke type", {"hospital_scope_reference": ["all hospitals"]}),
            (_edit_of(_test_plan(), "Is the difference significant?"), {}),
            # A plan stored before the payload was the whole plan.
            ('Previous chart plan:\n{"origin_scope": {"scope_type": "ALL_ACCESSIBLE"}}\n\n' + NEWEST_INSTRUCTION + "\nIs the difference significant?", {}),
        ):
            self.assertEqual(_scopes(_drop_unrequested_all_hospitals_scopes(_test_plan(), question, entities)), ["all_accessible", "all_accessible"], question)

    def test_a_country_the_nlu_passed_on_as_typed_does_not_fail_the_plan(self) -> None:
        country = AnalysisPlan(charts=[ChartSpec(chart_type="LINE", metrics=[MetricSpec(metric="DTN", origin_scope=OriginScopeSpec(scopeType="country_code", value="CZ"))])])
        for typed in ("Česku", "Grece"):
            self.assertEqual(_scopes(_drop_unrequested_all_hospitals_scopes(country, f"DTN {typed}", {"country_code": [typed]})), ["country_code"])

    def test_a_previous_plan_of_my_hospital_does_not_carry_all_hospitals_over(self) -> None:
        mine = OriginScopeSpec(scopeType="mine")
        previous = AnalysisPlan(charts=[ChartSpec(chart_type="LINE", metrics=[MetricSpec(metric="ADMISSION_NIHSS", origin_scope=mine)])])
        question = _edit_of(previous, "Is the difference between Q4 2025 and Q1 2026 significant?")
        self.assertEqual(_scopes(_drop_unrequested_all_hospitals_scopes(_test_plan(), question, {})), [None, None])


if __name__ == "__main__":
    unittest.main()
