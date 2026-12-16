import unittest
from typing import Any, Dict, List, Sequence
from unittest.mock import patch

from src.actions import guided_visualization_validation as gv
from src.domain.langchain import schema as S
from src.executors.planning import origin_scope_resolver


def _provider(provider_id: int) -> Dict[str, Any]:
    return {"id": provider_id, "nameEnglish": f"Hospital {provider_id:04d}", "country": "CZ", "email": "stroke@example.org", "summary": "..."}


_PROVIDERS = [_provider(i) for i in range(1, 2051)]


class _Client:
    """Serves pages of at most `page_cap` records, like an API that caps the page size."""

    def __init__(self, providers: Sequence[Dict[str, Any]] = (), groups: Sequence[Dict[str, Any]] = (), page_cap: int = 500) -> None:
        self.providers = list(providers)
        self.groups = list(groups)
        self.page_cap = page_cap
        self.offsets: List[int] = []

    def _page(self, records: List[Dict[str, Any]], limit: int, offset: int) -> Dict[str, Any]:
        self.offsets.append(offset)
        return {"results": records[offset : offset + min(limit, self.page_cap)], "count": len(records)}

    def list_providers(self, *, limit: int, offset: int, **_: Any) -> Dict[str, Any]:
        return self._page(self.providers, limit, offset)

    def list_provider_groups(self, *, limit: int, offset: int, **_: Any) -> Dict[str, Any]:
        return self._page(self.groups, limit, offset)


def _resolve(client: _Client, scope_type: str, value: Any = None) -> origin_scope_resolver.ResolvedScope:
    with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=client):
        return origin_scope_resolver._resolve_scope(S.OriginScopeSpec(scopeType=scope_type, value=value), user_sub="user", job_id="job", trace_id="t")


class EveryProviderListedTests(unittest.TestCase):
    def setUp(self) -> None:
        origin_scope_resolver._PROVIDER_LIST_CACHE.clear()

    def test_all_hospitals_are_every_provider(self) -> None:
        client = _Client(_PROVIDERS)
        origin = _resolve(client, "all_accessible").data_origin
        self.assertEqual(len(origin.provider_id if origin else []), 2050)
        self.assertEqual(sorted(client.offsets), [0, 500, 1000, 1500, 2000])

    def test_a_hospital_on_a_later_page_is_found_by_name(self) -> None:
        resolved = _resolve(_Client(_PROVIDERS), "provider_name", "Hospital 2001")
        self.assertEqual(resolved.data_origin.provider_id if resolved.data_origin else None, [2001])

    def test_a_smaller_page_than_asked_for_still_lists_every_provider(self) -> None:
        client = _Client(_PROVIDERS[:1200], page_cap=200)
        origin = _resolve(client, "all_accessible").data_origin
        self.assertEqual(len(origin.provider_id if origin else []), 1200)

    def test_every_group_is_listed_once(self) -> None:
        client = _Client(groups=[{"id": i, "name": f"Region {i}"} for i in range(1, 4104)])
        resolved = _resolve(client, "provider_group_id", 4103)
        self.assertEqual(resolved.data_origin.provider_group_id if resolved.data_origin else None, [4103])
        self.assertEqual(_resolve(client, "provider_group_name", "Region 4000").official_name, "Region 4000")
        self.assertEqual(len(client.offsets), 9)

    def test_only_the_fields_read_are_kept(self) -> None:
        with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=_Client(_PROVIDERS[:1])):
            providers = origin_scope_resolver.list_accessible_providers(user_sub="user", job_id="job", trace_id="t")
        self.assertEqual(providers, [{"id": 1, "nameEnglish": "Hospital 0001", "country": "CZ"}])

    def test_a_list_older_than_the_cache_ttl_is_fetched_again(self) -> None:
        client = _Client(_PROVIDERS[:1])
        _resolve(client, "all_accessible")
        ((key, (cached_at, records)),) = origin_scope_resolver._PROVIDER_LIST_CACHE.items()
        origin_scope_resolver._PROVIDER_LIST_CACHE[key] = (cached_at - origin_scope_resolver._PROVIDER_CACHE_TTL_SECONDS - 1, records)
        _resolve(client, "all_accessible")
        self.assertEqual(client.offsets, [0, 0])


class _Dispatcher:
    def __init__(self) -> None:
        self.messages: List[Dict[str, Any]] = []

    def utter_message(self, **kwargs: Any) -> None:
        self.messages.append(kwargs)


class _Tracker:
    sender_id = "user"
    slots: Dict[str, Any] = {}

    def __init__(self, hospital_name: str) -> None:
        self.latest_message = {"text": hospital_name, "entities": [{"entity": "hospital_name", "value": hospital_name}], "metadata": {}}

    def get_slot(self, name: str) -> Any:
        return None


class GuidedFlowFindsEveryHospitalTests(unittest.TestCase):
    def setUp(self) -> None:
        origin_scope_resolver._PROVIDER_LIST_CACHE.clear()

    def test_a_hospital_on_a_later_page_is_found(self) -> None:
        with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=_Client(_PROVIDERS)):
            result = gv.validate_guided_hospital_scope(slot_value="Hospital 2001", dispatcher=_Dispatcher(), tracker=_Tracker("Hospital 2001"))
        scope = gv.parse_guided_scope(result["guided_hospital_scope"])
        self.assertEqual((scope.scope_type, scope.value, scope.label), ("provider_id", 2001, "Hospital 2001"))


if __name__ == "__main__":
    unittest.main()
