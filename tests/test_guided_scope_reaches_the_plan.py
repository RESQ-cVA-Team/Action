import unittest
from unittest.mock import patch

from pydantic import ValidationError

from src.actions import guided_visualization_validation as gv
from src.domain.langchain.schema import DataOriginSpec


class _Dispatcher:
    def utter_message(self, **kwargs):
        pass


class _Tracker:
    sender_id = "user-1"
    slots = {}

    def __init__(self, entities):
        self.latest_message = {"text": "", "entities": entities, "metadata": {}}

    def get_slot(self, name):
        return None


def _plan_scope(entity: str, value: str):
    result = gv.validate_guided_hospital_scope(slot_value=value, dispatcher=_Dispatcher(), tracker=_Tracker([{"entity": entity, "value": value}]))
    plan = gv.build_guided_plan({"metric": "DTN", "guided_hospital_scope": result["guided_hospital_scope"]}, user_sub="user-1")
    return plan.charts[0].metrics[0].origin_scope


class GuidedScopeReachesThePlanTests(unittest.TestCase):
    def test_all_hospitals_reach_the_plan(self) -> None:
        scope = _plan_scope("hospital_scope_reference", "all hospitals")
        self.assertEqual((scope.scope_type, scope.value, scope.label), ("all_accessible", None, "All hospitals"))

    def test_mine_reaches_the_plan_as_mine(self) -> None:
        with patch.object(gv, "resolve_mine_scope", return_value=DataOriginSpec(providerId=[279])):
            scope = _plan_scope("hospital_scope_reference", "my hospital")
        self.assertEqual(scope.scope_type, "mine")

    def test_a_scope_that_does_not_validate_fails_the_plan(self) -> None:
        with self.assertRaises(ValidationError):
            gv.build_guided_plan({"metric": "DTN", "guided_hospital_scope": '{"scope_type": "all", "value": "all"}'}, user_sub="user-1")


if __name__ == "__main__":
    unittest.main()
