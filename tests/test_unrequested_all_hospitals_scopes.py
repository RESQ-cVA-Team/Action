import unittest

from src.domain.langchain.schema import AnalysisPlan, ChartSpec, CohortSpec, MetricSpec, OriginScopeSpec, StatisticalTestSpec, StrokeFilter
from src.planners.langchain.request_orchestrator import NEWEST_INSTRUCTION, _drop_unrequested_all_hospitals_scopes

_ALL = OriginScopeSpec(scopeType="all_accessible")


def _test_plan() -> AnalysisPlan:
    cohorts = [CohortSpec(metric="ADMISSION_NIHSS", origin_scope=_ALL, filters=StrokeFilter(value=value)) for value in ("ISCHEMIC", "INTRACEREBRAL_HEMORRHAGE")]
    return AnalysisPlan(statistical_tests=[StatisticalTestSpec(test_type="MANN_WHITNEY_U_TEST", metrics=cohorts)])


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
            ('Previous chart plan:\n{"origin_scope": {"scope_type": "ALL_ACCESSIBLE"}}\n\n' + NEWEST_INSTRUCTION + "\nIs the difference significant?", {}),
        ):
            self.assertEqual(_scopes(_drop_unrequested_all_hospitals_scopes(_test_plan(), question, entities)), ["all_accessible", "all_accessible"], question)

    def test_a_previous_plan_of_my_hospital_does_not_carry_all_hospitals_over(self) -> None:
        question = 'Previous chart plan:\n{"origin_scope": {"scope_type": "MINE"}}\n\n' + NEWEST_INSTRUCTION + "\nIs the difference between Q4 2025 and Q1 2026 significant?"
        self.assertEqual(_scopes(_drop_unrequested_all_hospitals_scopes(_test_plan(), question, {})), [None, None])


if __name__ == "__main__":
    unittest.main()
