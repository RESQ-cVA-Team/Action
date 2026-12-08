import unittest
from typing import Any, Dict, List
from unittest.mock import patch

from src.domain.langchain import schema as S
from src.executors.planning import origin_scope_resolver
from src.executors.planning.origin_scope_resolver import OriginScopeResolutionError

_PROVIDERS = [
    {"id": 1, "nameEnglish": "University Hospital Brno", "nameNative": "Fakultní nemocnice Brno", "shortName": "FN Brno"},
    {"id": 2, "nameEnglish": "St. Anne's University Hospital Brno", "shortName": "FNUSA"},
    {"id": 3, "nameEnglish": "General University Hospital Prague"},
]
_GROUPS = [{"id": 42, "name": "Czech Stroke Network"}, {"id": 43, "name": "Czech Stroke Centres"}]


class _Client:
    def list_providers(self, **_: Any) -> Dict[str, Any]:
        return {"results": _PROVIDERS, "count": len(_PROVIDERS)}

    def list_provider_groups(self, **_: Any) -> Dict[str, Any]:
        return {"results": _GROUPS, "count": len(_GROUPS)}


def _resolve(scope_type: str, value: str) -> origin_scope_resolver.ResolvedScope:
    with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=_Client()):
        return origin_scope_resolver._resolve_scope(S.OriginScopeSpec(scopeType=scope_type, value=value), user_sub="user", job_id=None, trace_id="t")


def _options(scope_type: str, value: str) -> List[str]:
    """The candidates a clarification offers for a name that matches none exactly."""
    try:
        _resolve(scope_type, value)
    except OriginScopeResolutionError as exc:
        return list(exc.clarification_options or [])
    raise AssertionError(f"{value!r} resolved without asking")


class HospitalNameTests(unittest.TestCase):
    def setUp(self) -> None:
        origin_scope_resolver._PROVIDER_LIST_CACHE.clear()

    def test_a_name_matches_by_any_of_its_names(self) -> None:
        for name in ("University Hospital Brno", "fakultní nemocnice brno", "FNUSA"):
            resolved = _resolve("provider_name", name)
            self.assertIsNotNone(resolved.data_origin, name)
        self.assertEqual(_resolve("provider_name", "FN Brno").official_name, "University Hospital Brno")

    def test_part_of_a_name_asks_which_hospital_is_meant(self) -> None:
        self.assertEqual(_options("provider_name", "Brno"), ["University Hospital Brno", "St. Anne's University Hospital Brno"])
        self.assertEqual(_options("provider_name", "Prague"), ["General University Hospital Prague"])

    def test_part_of_a_group_name_asks_which_group_is_meant(self) -> None:
        self.assertEqual(_options("provider_group_name", "Czech Stroke"), ["Czech Stroke Network", "Czech Stroke Centres"])
        self.assertEqual(_resolve("provider_group_name", "czech stroke network").official_name, "Czech Stroke Network")

    def test_a_chart_is_labelled_with_the_official_name(self) -> None:
        metric = S.MetricSpec(metric="DTN", originScope=S.OriginScopeSpec(scopeType="provider_name", value="FNUSA", label="FNUSA"))
        with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=_Client()):
            resolved = origin_scope_resolver._resolve_metric_origin(
                metric, default_scope=None, user_sub="user", job_id=None, trace_id="t", fail_open_for_default_scope=False, inferred_country_code=None
            )
        self.assertEqual(resolved.data_origin.provider_id if resolved.data_origin else None, [2])
        self.assertEqual(resolved.origin_scope.label if resolved.origin_scope else None, "St. Anne's University Hospital Brno")


if __name__ == "__main__":
    unittest.main()
