import unittest
from unittest.mock import patch

from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain.request_orchestrator import VisualizationRequestOutcome, orchestrate_visualization_request


class RequestOrchestratorMetricEntityTests(unittest.TestCase):
    def test_does_not_override_metric_entity_from_question_text(self) -> None:
        entities = {
            "chart_type": ["LINE"],
            "metric": ["ICH_TREATMENT_TYPE"],
        }

        with (
            patch(
                "src.planners.langchain.request_orchestrator._decision_stage",
                return_value=VisualizationRequestOutcome(decision="proceed", reason="all_required_fields_present"),
            ),
            patch(
                "src.planners.langchain.request_orchestrator.generate_analysis_plan",
                return_value=AnalysisPlan(charts=[]),
            ) as llm_plan,
        ):
            outcome = orchestrate_visualization_request(
                question="Show me a line graph of decompressive craniectomy performed",
                entities=entities,
                include_plan=True,
            )

        self.assertEqual(outcome.decision, "proceed")
        self.assertIsNotNone(llm_plan.call_args)
        assert llm_plan.call_args is not None
        self.assertEqual(llm_plan.call_args.kwargs["entities"]["metric"], ["ICH_TREATMENT_TYPE"])
        self.assertEqual(entities["metric"], ["ICH_TREATMENT_TYPE"])
