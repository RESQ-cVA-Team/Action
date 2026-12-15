import unittest

from src.actions import guided_visualization_validation as gv
from src.actions.guided_visualization_validation import build_guided_plan
from src.domain.langchain.schema import AnalysisPlan, AnalysisSemanticsSpec, ChartSpec, MeasureSemanticsSpec, MetricSpec, SplitSpec
from src.executors.planning.query_compiler import compile_chart_grouping
from src.planners.langchain.request_orchestrator import _normalize_plan_semantic_splits
from src.shared.ssot_loader import get_canonical_values


class _Dispatcher:
    def __init__(self) -> None:
        self.messages = []

    def utter_message(self, text=None, **kwargs):
        self.messages.append(text)


class _Tracker:
    sender_id = "user-1"
    slots = {}
    latest_message = {"text": "", "entities": [], "metadata": {}}

    def get_slot(self, name):
        return None


def _guided_chart(group_by: str) -> ChartSpec:
    plan = build_guided_plan(slots={"metric": "DTN", "chart_type": "BAR", "group_by": group_by}, user_sub="user-1", trace_id="trace-1")
    return plan.charts[0]


class GuidedVisualizationSemanticsTests(unittest.TestCase):
    def test_build_guided_plan_translates_canonical_grouping_to_semantic_split(self) -> None:
        plan = build_guided_plan(
            slots={"metric": "DTN", "chart_type": "BAR", "group_by": "FIRST_CONTACT_PLACE", "stroke_type": "ISCHEMIC"},
            user_sub="user-1",
            trace_id="trace-1",
        )
        semantics = plan.charts[0].semantics
        self.assertEqual(semantics.intent, "COMPARISON")
        self.assertEqual(semantics.measure.type, "DISTRIBUTION")
        self.assertEqual((semantics.splits[0].kind, semantics.splits[0].field), ("CANONICAL", "FIRST_CONTACT_PLACE"))
        self.assertIsNone(semantics.time)

    def test_build_guided_plan_translates_time_grain_to_semantic_time(self) -> None:
        plan = build_guided_plan(slots={"metric": "DTN", "chart_type": "LINE", "group_by": "month"}, user_sub="user-1", trace_id="trace-2")
        semantics = plan.charts[0].semantics
        self.assertEqual(semantics.intent, "TREND")
        self.assertEqual(semantics.measure.type, "MEAN")
        self.assertEqual(semantics.time.grain, "MONTH")
        self.assertIsNone(semantics.splits)

    def test_every_grouping_but_hospital_compiles(self) -> None:
        for code in get_canonical_values("GroupByType.yml"):
            if code == "HOSPITAL":
                continue
            with self.subTest(code=code):
                self.assertTrue(compile_chart_grouping(_guided_chart(code)).batches)

    def test_groupings_use_their_own_split_kinds(self) -> None:
        self.assertEqual(_guided_chart("SEX_TYPE").semantics.splits[0].kind, "SEX")
        self.assertEqual(_guided_chart("BIWEEK").semantics.time.grain, "BIWEEK")
        boolean = _guided_chart("BEFORE_ONSET_WARFARIN").semantics.splits[0]
        self.assertEqual((boolean.kind, boolean.field), ("BOOLEAN", "BEFORE_ONSET_WARFARIN"))
        nihss = _guided_chart("NIHSS").semantics.splits[0]
        self.assertEqual([(b.min, b.max) for b in nihss.buckets], gv.GUIDED_BUCKETS["NIHSS"])

    def test_grouping_by_hospital_is_refused(self) -> None:
        dispatcher = _Dispatcher()
        self.assertEqual(gv.validate_group_by_slot("hospital", dispatcher, _Tracker()), {"group_by": None})
        self.assertIn("can't be grouped by hospital", dispatcher.messages[0])

    def test_planned_canonical_yes_no_split_becomes_boolean(self) -> None:
        plan = AnalysisPlan(
            charts=[
                ChartSpec(
                    chart_type="BAR",
                    metrics=[MetricSpec(metric="DTN")],
                    semantics=AnalysisSemanticsSpec(
                        intent="COMPARISON",
                        measure=MeasureSemanticsSpec(type="MEDIAN"),
                        splits=[SplitSpec(kind="CANONICAL", field="THROMBECTOMY")],
                    ),
                )
            ]
        )
        split = _normalize_plan_semantic_splits(plan).charts[0].semantics.splits[0]
        self.assertEqual((split.kind, split.field), ("BOOLEAN", "THROMBECTOMY"))


if __name__ == "__main__":
    unittest.main()
