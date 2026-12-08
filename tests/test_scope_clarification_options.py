import asyncio
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

from src.actions.actions import visualization_action as va
from src.actions.long_action.long_action_context import LongActionContext
from src.domain.langchain.schema import AnalysisPlan
from src.executors.orchestration.plan_executor import VisualizationExecutionError

_PLAN = AnalysisPlan.model_validate({"charts": [{"chart_type": "LINE", "metrics": [{"metric": "DTN"}], "semantics": {"intent": "TREND", "measure": {"type": "MEDIAN"}, "time": {"grain": "QUARTER"}}}]})


class _Dispatcher:
    def __init__(self) -> None:
        self.messages: List[Dict[str, Any]] = []

    def utter_message(self, **kwargs: Any) -> None:
        self.messages.append(kwargs)


def _sent_after(error: VisualizationExecutionError) -> List[Dict[str, Any]]:
    """The text messages the action sends when execution ends in `error`."""
    dispatcher = _Dispatcher()
    snapshot = {"events": [], "latest_message": {"text": "Compare my DTN per quarter with Alhama"}, "slots": {}, va._INTERNAL_PREPARED_PLAN_KEY: _PLAN}
    ctx = LongActionContext(sender_id="user:thread:1", tracker_snapshot=snapshot, dispatcher=dispatcher)

    async def _fail(*_: Any, **__: Any) -> Any:
        raise error

    with patch.object(va, "execute_plan_async", _fail):
        asyncio.run(va.ActionOneShotGenerateVisualization().work(ctx))
    return [message for message in dispatcher.messages if "text" in message]


class ScopeClarificationOptionsTests(unittest.TestCase):
    def test_the_hospitals_a_clarification_offers_are_buttons_that_answer_with_the_name(self) -> None:
        error = VisualizationExecutionError(
            "I found no hospital named 'Alhama'. Did you mean one of these?",
            reason="origin_scope_resolution",
            clarification_type="provider_name",
            clarification_options=["Army Alhama de Murcia Hospital"],
        )
        [message] = _sent_after(error)
        self.assertEqual(message["text"], "I found no hospital named 'Alhama'. Did you mean one of these?")
        self.assertEqual(message["buttons"], [{"title": "Army Alhama de Murcia Hospital", "payload": "Army Alhama de Murcia Hospital"}])

    def test_other_clarifications_offer_no_buttons(self) -> None:
        error = VisualizationExecutionError("Which country?", reason="origin_scope_resolution", clarification_type="country_code")
        [message] = _sent_after(error)
        self.assertEqual(message["buttons"], [])


if __name__ == "__main__":
    unittest.main()
