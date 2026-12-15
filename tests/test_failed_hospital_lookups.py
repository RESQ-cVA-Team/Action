import asyncio
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

from src.actions.error_messages import friendly_hospital_error, visualization_error_payload
from src.shared.i18n import translate
from src.domain.langchain import schema as S
from src.executors.analytics_center.client import AnalyticsCenterError, lookup_failure_notice
from src.executors.orchestration import plan_executor
from src.executors.planning import origin_scope_resolver
from src.executors.planning.origin_scope_resolver import OriginScopeResolutionError

_TIMEOUT = AnalyticsCenterError(kind="timeout", message="get_myself request timed out", transient=True)
_UNAVAILABLE = AnalyticsCenterError(kind="http_error", message="Proxy request failed with upstream status 503", status_code=503, transient=True)


def _proxy_error(status: int, message: str, **proxy: Any) -> AnalyticsCenterError:
    return AnalyticsCenterError(kind="http_error", message=message, status_code=status, details={"proxy": proxy})


class _Client:
    """Fails each call listed in `failures`, in order, then answers."""

    def __init__(self, *failures: AnalyticsCenterError, providers: List[Dict[str, Any]] | None = None) -> None:
        self.failures = list(failures)
        self.providers = providers if providers is not None else [{"id": 1, "nameEnglish": "University Hospital Brno"}]

    def _maybe_fail(self) -> None:
        if self.failures:
            raise self.failures.pop(0)

    def resolve_my_default_scope(self, **_: Any) -> Dict[str, Any]:
        self._maybe_fail()
        return {"provider_id": 1}

    def list_providers(self, **_: Any) -> Dict[str, Any]:
        self._maybe_fail()
        return {"results": self.providers, "count": len(self.providers)}


def _resolve(client: _Client, scope_type: str, value: Any = None) -> origin_scope_resolver.ResolvedScope:
    with patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=client):
        return origin_scope_resolver._resolve_scope(S.OriginScopeSpec(scopeType=scope_type, value=value), user_sub="user", job_id="job", trace_id="t")


class FailedHospitalLookupTests(unittest.TestCase):
    def setUp(self) -> None:
        origin_scope_resolver._PROVIDER_LIST_CACHE.clear()

    def test_a_failed_lookup_of_my_hospital_says_so(self) -> None:
        with self.assertRaises(OriginScopeResolutionError) as err:
            _resolve(_Client(_TIMEOUT), "mine")
        self.assertEqual(err.exception.notice and err.exception.notice.key, "action.errors.hospital_timeout")
        self.assertIsNone(err.exception.clarification_type)

    def test_a_failed_hospital_list_is_not_kept(self) -> None:
        client = _Client(_UNAVAILABLE)
        with self.assertRaises(OriginScopeResolutionError) as err:
            _resolve(client, "provider_name", "University Hospital Brno")
        self.assertEqual(err.exception.notice and err.exception.notice.key, "action.errors.hospital_service_unavailable")
        self.assertIsNotNone(_resolve(client, "provider_name", "University Hospital Brno").data_origin)

    def test_a_failure_on_a_later_page_is_not_a_shorter_list(self) -> None:
        class _Paged(_Client):
            def list_providers(self, **kwargs: Any) -> Dict[str, Any]:
                if kwargs["offset"] > 0:
                    raise _UNAVAILABLE
                return {"results": self.providers, "count": 2}

        with self.assertRaises(OriginScopeResolutionError):
            _resolve(_Paged(), "all_accessible")
        self.assertEqual(origin_scope_resolver._PROVIDER_LIST_CACHE, {})

    def test_a_name_that_matches_nothing_says_so(self) -> None:
        with self.assertRaisesRegex(OriginScopeResolutionError, 'no hospital named "Atlantis General"'):
            _resolve(_Client(), "provider_name", "Atlantis General")

    def test_only_the_users_own_session_asks_to_sign_in_again(self) -> None:
        own_session = [
            _proxy_error(401, "User token unavailable: No cached user access token was found for principal userSub", reason="No cached user access token was found for principal userSub"),
            _proxy_error(401, "Proxy request failed with upstream status 401", upstreamStatus=401),
        ]
        for exc in own_session:
            self.assertEqual(lookup_failure_notice(exc).key, "action.errors.hospital_auth_unavailable", exc.message)

        service_credentials = _proxy_error(401, "Unauthorized: Missing or invalid service credentials", reason="Missing or invalid service credentials")
        notice = lookup_failure_notice(service_credentials)
        self.assertEqual(notice.key, "action.errors.hospital_generic")
        self.assertIn("Missing or invalid service credentials", friendly_hospital_error(service_credentials, language="en"))

    def test_the_failure_reaches_the_chat_in_the_users_language(self) -> None:
        plan = S.AnalysisPlan(charts=[S.ChartSpec(chart_type="LINE", metrics=[S.MetricSpec(metric="DTN")])])
        with (
            patch.object(origin_scope_resolver, "_DEFAULT_SCOPE_TYPE", "mine"),
            patch.object(origin_scope_resolver, "get_analytics_center_client", return_value=_Client(_TIMEOUT)),
            self.assertRaises(plan_executor.VisualizationExecutionError) as err,
        ):
            asyncio.run(plan_executor.execute_plan_async(plan=plan, user_sub="user", job_id="job", trace_id="t", language="en"))

        payload = visualization_error_payload(err.exception, trace_id="t", language="cs")
        self.assertEqual(payload["message"], translate("action.errors.hospital_timeout", language="cs"))
        self.assertEqual(payload["reason"], "hospital_lookup_failed")


if __name__ == "__main__":
    unittest.main()
