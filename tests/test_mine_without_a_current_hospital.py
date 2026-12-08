import asyncio
import json
import os
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

from src.actions import guided_visualization_validation as gv
from src.actions.actions import visualization_action as va
from src.actions.i18n import translate
from src.actions.long_action.long_action_context import LongActionContext
from src.domain.langchain import schema as S
from src.executors.planning import origin_scope_resolver
from src.executors.planning.origin_scope_resolver import OriginScopeResolutionError, resolve_mine_scope

_BRNO = {"id": 1, "nameEnglish": "University Hospital Brno"}
_PRAGUE = {"id": 3, "nameEnglish": "General University Hospital Prague"}


class _Client:
    def __init__(self, current: Dict[str, Any] | None, providers: List[Dict[str, Any]]) -> None:
        self.current = current
        self.providers = providers

    def resolve_my_default_scope(self, **_: Any) -> Dict[str, Any] | None:
        return self.current

    def list_providers(self, **_: Any) -> Dict[str, Any]:
        return {"results": self.providers, "count": len(self.providers)}


def _mine(client: _Client) -> S.DataOriginSpec:
    with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=client):
        return resolve_mine_scope(user_sub="user", job_id="job", trace_id="t")


class _Dispatcher:
    def __init__(self) -> None:
        self.messages: List[Dict[str, Any]] = []

    def utter_message(self, **kwargs: Any) -> None:
        self.messages.append(kwargs)


class MineWithoutACurrentHospitalTests(unittest.TestCase):
    def setUp(self) -> None:
        origin_scope_resolver._PROVIDER_LIST_CACHE.clear()

    def test_the_hospital_selected_as_the_users_own_is_mine(self) -> None:
        self.assertEqual(_mine(_Client({"provider_id": 279}, [_BRNO])).provider_id, [279])
        self.assertEqual(_mine(_Client({"provider_group_id": 42}, [_BRNO])).provider_group_id, [42])

    def test_without_one_the_user_is_asked_which_hospital_with_those_they_can_see(self) -> None:
        with self.assertRaises(OriginScopeResolutionError) as err:
            _mine(_Client(None, [_PRAGUE, _BRNO]))
        self.assertEqual(err.exception.notice and err.exception.notice.key, "action.scope.no_hospital_selected")
        self.assertEqual(err.exception.clarification_type, "provider_name")
        self.assertEqual(err.exception.clarification_options, ["General University Hospital Prague", "University Hospital Brno"])

    def test_one_hospital_in_sight_is_offered_not_assumed(self) -> None:
        with self.assertRaises(OriginScopeResolutionError) as err:
            _mine(_Client(None, [_BRNO]))
        self.assertEqual(err.exception.clarification_options, ["University Hospital Brno"])

    def test_too_many_hospitals_to_offer_are_left_to_name(self) -> None:
        many = [{"id": i, "nameEnglish": f"Hospital {i:02d}"} for i in range(11)]
        with self.assertRaises(OriginScopeResolutionError) as err:
            _mine(_Client(None, many))
        self.assertEqual(err.exception.clarification_options, [])

    def test_an_account_that_can_see_no_hospital_is_told_so(self) -> None:
        with self.assertRaises(OriginScopeResolutionError) as err:
            _mine(_Client(None, []))
        self.assertEqual(err.exception.notice and err.exception.notice.key, "action.scope.no_hospital_access")
        self.assertIsNone(err.exception.clarification_type)

    def test_a_chart_of_my_hospital_asks_in_the_users_language_with_a_button_per_hospital(self) -> None:
        plan = S.AnalysisPlan.model_validate({"charts": [{"chart_type": "LINE", "metrics": [{"metric": "DTN", "originScope": {"scopeType": "mine"}}]}]})
        dispatcher = _Dispatcher()
        snapshot = {"events": [], "latest_message": {"text": "Ukaž můj DTN", "metadata": {"language": "cs"}}, "slots": {}, va._INTERNAL_PREPARED_PLAN_KEY: plan}
        ctx = LongActionContext(sender_id="user:thread:1", tracker_snapshot=snapshot, dispatcher=dispatcher)
        with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=_Client(None, [_BRNO])):
            asyncio.run(va.ActionOneShotGenerateVisualization().work(ctx))

        [message] = [message for message in dispatcher.messages if "text" in message]
        self.assertEqual(message["text"], translate("action.scope.no_hospital_selected", language="cs"))
        self.assertEqual(message["buttons"], [{"title": "University Hospital Brno", "payload": "University Hospital Brno"}])


class GuidedMineTests(unittest.TestCase):
    def setUp(self) -> None:
        origin_scope_resolver._PROVIDER_LIST_CACHE.clear()
        env = patch.dict(os.environ, {"CALLBACK_BASE_URL": "http://webapp:3000"})
        env.start()
        self.addCleanup(env.stop)

    def test_the_guided_flow_asks_the_same_with_buttons_that_fill_the_hospital(self) -> None:
        class _Tracker:
            sender_id = "user:thread:1"
            slots: Dict[str, Any] = {}
            latest_message = {
                "text": "my hospital",
                "entities": [{"entity": "hospital_scope_reference", "value": "my hospital"}],
                "metadata": {"callback_url": "http://webapp:3000/api/rasa/long-task-callback?jobId=job-1&traceId=t", "trace_id": "t"},
            }

            def get_slot(self, name: str) -> Any:
                return None

        dispatcher = _Dispatcher()
        with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=_Client(None, [_BRNO])):
            result = gv.validate_guided_hospital_scope(slot_value="my hospital", dispatcher=dispatcher, tracker=_Tracker())

        self.assertEqual(result, {"guided_hospital_scope": None})
        [message] = dispatcher.messages
        self.assertEqual(message["text"], translate("action.scope.no_hospital_selected", language="en"))
        self.assertEqual(message["buttons"], [{"title": "University Hospital Brno", "payload": "/provide_guided_hospital_scope" + json.dumps({"hospital_name": "University Hospital Brno"})}])


if __name__ == "__main__":
    unittest.main()
