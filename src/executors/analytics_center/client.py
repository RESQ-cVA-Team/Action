import json
import logging
import os
import socket
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict, cast
from urllib.parse import urlsplit

import requests

from src.domain.dto.response import Notice
from src.shared import ssot_loader
from src.util import env as env_util
from src.util.keycloak_service_account import get_service_account_token_or_raise
from src.util.logging_utils import log_context

logger = logging.getLogger(__name__)

_LOG_ANALYTICS_QUERY = env_util.env_flag("ANALYTICS_CENTER_LOG_QUERY", default=False)
_LOG_ANALYTICS_UPSTREAM_PREVIEW = env_util.env_flag("ANALYTICS_CENTER_LOG_UPSTREAM_PREVIEW", default=False)


def _proxy_endpoint_label(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    if parsed.netloc:
        return parsed.netloc
    return url


def _runtime_instance_fields() -> tuple[int, str]:
    return os.getpid(), socket.gethostname()


def _elapsed_ms(started_at: float) -> int:
    return max(0, int((time.monotonic() - started_at) * 1000))


def _summarize_query(query: Dict[str, Any]) -> Dict[str, Any]:
    keys = sorted(str(key) for key in query.keys())
    return {
        "query_key_count": len(keys),
        "query_keys": keys,
    }


@dataclass
class AnalyticsCenterError(Exception):
    kind: str
    message: str
    status_code: Optional[int] = None
    transient: bool = False
    details: Optional[Dict[str, Any]] = None

    def __str__(self) -> str:
        return self.message


def lookup_failure_notice(exc: AnalyticsCenterError) -> Notice:
    """What the user is told when a hospital lookup fails."""
    details = exc.details if isinstance(exc.details, dict) else {}
    proxy_any = details.get("proxy")
    proxy = cast(Dict[str, Any], proxy_any) if isinstance(proxy_any, dict) else {}
    proxy_reason_any = proxy.get("reason")
    proxy_reason = proxy_reason_any.lower() if isinstance(proxy_reason_any, str) else ""
    # The user's own session: no token cached for them, or the analytics
    # centre refused it. The proxy's other 401s (service credentials, expired
    # job) are not something the user can fix, so they keep their cause.
    if "no cached user access token" in proxy_reason or proxy.get("upstreamStatus") == 401:
        return Notice(key="action.errors.hospital_auth_unavailable")
    if exc.kind == "timeout":
        return Notice(key="action.errors.hospital_timeout")
    if exc.transient:
        return Notice(key="action.errors.hospital_service_unavailable")
    return Notice(key="action.errors.hospital_generic", params={"cause": exc.message})


class ProxyHttpRequestPayload(TypedDict):
    path: str
    method: str
    query: Dict[str, Any]


class ProxyRequestPayload(TypedDict):
    jobId: str
    target: str
    request: ProxyHttpRequestPayload


class ProviderCollectionResult(TypedDict):
    results: List[Dict[str, Any]]
    count: int
    limit: int
    offset: int


class ProviderGroupCollectionResult(TypedDict):
    results: List[Dict[str, Any]]
    count: int
    limit: int
    offset: int


class CountryCollectionResult(TypedDict):
    results: List[Dict[str, Any]]


class MineScopeResult(TypedDict, total=False):
    provider_id: int
    provider_group_id: int


class AnalyticsCenterClient:
    def __init__(
        self,
        proxy_url: str,
        target: str = "analytics",
        timeout_seconds: int = 30,
        retry_attempts: int = 2,
        retry_backoff_seconds: float = 0.6,
    ):
        self.proxy_url = proxy_url
        self.target = target
        self.timeout_seconds = timeout_seconds
        self.retry_attempts = max(0, int(retry_attempts))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))

    @staticmethod
    def _is_transient_status(status_code: int) -> bool:
        return status_code in {408, 429, 500, 502, 503, 504}

    def _sleep_before_retry(self, attempt: int) -> None:
        delay = self.retry_backoff_seconds * (2**attempt)
        if delay > 0:
            time.sleep(delay)

    @staticmethod
    def _require_trace_id(trace_id: str, request_name: str) -> str:
        token = (trace_id or "").strip()
        if not token:
            raise ValueError(f"trace_id is required for {request_name}")
        return token

    @staticmethod
    def _transport_log_extra(
        *,
        attempt: int,
        attempts_total: int,
        retry: bool,
        error_category: str,
        exc: Exception,
        started_at: float,
    ) -> Dict[str, Dict[str, Any]]:
        return {
            "log_context": {
                "attempt": attempt + 1,
                "attempts_total": attempts_total,
                "retry": retry,
                "error_category": error_category,
                "error_type": type(exc).__name__,
                "elapsed_ms": _elapsed_ms(started_at),
            }
        }

    def _log_transport_failure(
        self,
        *,
        request_name: str,
        label: str,
        error_category: str,
        exc: Exception,
        attempt: int,
        attempts_total: int,
        started_at: float,
        retry: bool,
    ) -> None:
        extra = self._transport_log_extra(
            attempt=attempt,
            attempts_total=attempts_total,
            retry=retry,
            error_category=error_category,
            exc=exc,
            started_at=started_at,
        )
        if retry:
            logger.warning(
                "[AnalyticsCenterClient] %s during %s (attempt=%s/%s): %s",
                label,
                request_name,
                attempt + 1,
                attempts_total,
                exc,
                extra=extra,
            )
            return
        logger.error(
            "[AnalyticsCenterClient] %s during %s after %s attempt(s): %s",
            label,
            request_name,
            attempt + 1,
            exc,
            extra=extra,
        )

    def _request_via_proxy(
        self,
        user_sub: str,
        job_id: Optional[str],
        path: str,
        query: Dict[str, Any],
        request_name: str,
        trace_id: str,
        raise_on_error: bool = False,
    ) -> Optional[Dict[str, Any]]:
        trace_label = self._require_trace_id(trace_id, request_name)
        if not job_id:
            raise AnalyticsCenterError(
                kind="missing_job_id",
                message="A jobId is required to identify this request; none is available "
                "in synchronous/shell execution mode.",
            )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {get_service_account_token_or_raise()}",
            "x-trace-id": trace_label,
        }

        request_payload: ProxyRequestPayload = {
            "jobId": job_id,
            "target": self.target,
            "request": {
                "path": path,
                "method": "GET",
                "query": query,
            },
        }

        attempts_total = self.retry_attempts + 1
        last_error: Optional[AnalyticsCenterError] = None
        started_at = time.monotonic()

        def parse_error_payload() -> Dict[str, Any]:
            try:
                payload_any: Any = response.json()
            except ValueError:
                logger.debug(
                    "[AnalyticsCenterClient] Failed to parse proxy error payload as JSON",
                    extra={
                        "log_context": {
                            "event": "analytics_center.error_payload_parse_failed",
                            "operation": request_name,
                            "outcome": "degraded",
                            "status_code": response.status_code,
                            "body_len": len(response.text or ""),
                            "elapsed_ms": _elapsed_ms(started_at),
                        }
                    },
                    exc_info=True,
                )
                return {}
            if isinstance(payload_any, dict):
                return cast(Dict[str, Any], payload_any)
            return {}

        with log_context(
            trace_id=trace_label,
            user_sub=user_sub,
            analytics_request=request_name,
            analytics_target=self.target,
            analytics_path=path,
            proxy_endpoint=_proxy_endpoint_label(self.proxy_url),
        ):
            for attempt in range(attempts_total):
                try:
                    process_id, hostname = _runtime_instance_fields()
                    logger.debug(
                        "[AnalyticsCenterClient] Proxy dispatch (attempt=%s/%s)",
                        attempt + 1,
                        attempts_total,
                        extra={
                            "log_context": {
                                "pid": process_id,
                                "host": hostname,
                                **(_summarize_query(query) if not _LOG_ANALYTICS_QUERY else {"query": query}),
                            }
                        },
                    )
                    response = requests.post(
                        self.proxy_url,
                        headers=headers,
                        json=request_payload,
                        timeout=self.timeout_seconds,
                    )
                    logger.debug(
                        "[AnalyticsCenterClient] Outbound response (attempt=%s/%s, status=%s)",
                        attempt + 1,
                        attempts_total,
                        response.status_code,
                        extra={"log_context": {"elapsed_ms": _elapsed_ms(started_at)}},
                    )
                except requests.Timeout as exc:
                    last_error = AnalyticsCenterError(
                        kind="timeout",
                        message=f"{request_name} request timed out",
                        transient=True,
                    )
                    should_retry = attempt < self.retry_attempts
                    self._log_transport_failure(
                        request_name=request_name,
                        label="Timeout",
                        error_category="timeout",
                        exc=exc,
                        attempt=attempt,
                        attempts_total=attempts_total,
                        started_at=started_at,
                        retry=should_retry,
                    )
                    if should_retry:
                        self._sleep_before_retry(attempt)
                        continue
                    break
                except requests.ConnectionError as exc:
                    last_error = AnalyticsCenterError(
                        kind="request_error",
                        message=f"{request_name} request failed",
                        transient=True,
                    )
                    should_retry = attempt < self.retry_attempts
                    self._log_transport_failure(
                        request_name=request_name,
                        label="Connection failure",
                        error_category="connection_error",
                        exc=exc,
                        attempt=attempt,
                        attempts_total=attempts_total,
                        started_at=started_at,
                        retry=should_retry,
                    )
                    if should_retry:
                        self._sleep_before_retry(attempt)
                        continue
                    break
                except requests.RequestException as exc:
                    last_error = AnalyticsCenterError(
                        kind="request_error",
                        message=f"{request_name} request failed",
                        transient=True,
                    )
                    should_retry = attempt < self.retry_attempts
                    self._log_transport_failure(
                        request_name=request_name,
                        label="Request exception",
                        error_category="request_error",
                        exc=exc,
                        attempt=attempt,
                        attempts_total=attempts_total,
                        started_at=started_at,
                        retry=should_retry,
                    )
                    if should_retry:
                        self._sleep_before_retry(attempt)
                        continue
                    break

                if response.status_code != 200:
                    error_payload = parse_error_payload()
                    proxy_any = error_payload.get("proxy")
                    proxy_info = cast(Dict[str, Any], proxy_any) if isinstance(proxy_any, dict) else {}
                    proxy_reason_any = proxy_info.get("reason")
                    proxy_reason = proxy_reason_any.strip() if isinstance(proxy_reason_any, str) and proxy_reason_any.strip() else None

                    upstream_any = error_payload.get("upstream")
                    upstream_info = cast(Dict[str, Any], upstream_any) if isinstance(upstream_any, dict) else {}
                    upstream_body = upstream_info.get("body")
                    upstream_preview = ""
                    if upstream_body is not None:
                        try:
                            upstream_preview = json.dumps(upstream_body, ensure_ascii=False, default=str)[:400]
                        except Exception:
                            upstream_preview = str(upstream_body)[:400]

                    message_any = error_payload.get("message")
                    error_message = message_any.strip() if isinstance(message_any, str) and message_any.strip() else f"Proxy returned HTTP {response.status_code} during {request_name}"
                    if proxy_reason:
                        error_message = f"{error_message}: {proxy_reason}"

                    log_context_fields: Dict[str, Any] = {
                        "status_code": response.status_code,
                        "attempt": attempt + 1,
                        "attempts_total": attempts_total,
                        "body_len": len(response.text or ""),
                        "proxy_reason": proxy_reason or "-",
                        "elapsed_ms": _elapsed_ms(started_at),
                        "has_upstream_body": upstream_body is not None,
                    }
                    if _LOG_ANALYTICS_UPSTREAM_PREVIEW and upstream_preview:
                        log_context_fields["upstream_preview"] = upstream_preview

                    logger.error(
                        "[AnalyticsCenterClient] Proxy error %s during %s (attempt=%s/%s, body_len=%s, proxy_reason=%s)",
                        response.status_code,
                        request_name,
                        attempt + 1,
                        attempts_total,
                        len(response.text or ""),
                        proxy_reason or "-",
                        extra={"log_context": log_context_fields},
                    )
                    transient = self._is_transient_status(response.status_code)
                    last_error = AnalyticsCenterError(
                        kind="http_error",
                        message=error_message,
                        status_code=response.status_code,
                        transient=transient,
                        details=error_payload or None,
                    )
                    if transient and attempt < self.retry_attempts:
                        self._sleep_before_retry(attempt)
                        continue
                    break

                response_payload_any: Any = response.json()
                if isinstance(response_payload_any, dict):
                    return cast(Dict[str, Any], response_payload_any)

                last_error = AnalyticsCenterError(
                    kind="invalid_response",
                    message=f"Unexpected response format during {request_name}",
                    transient=False,
                )
                logger.error(
                    "[AnalyticsCenterClient] Unexpected response shape during %s",
                    request_name,
                    extra={
                        "log_context": {
                            "event": "analytics_center.invalid_response_shape",
                            "operation": request_name,
                            "outcome": "failure",
                            "elapsed_ms": _elapsed_ms(started_at),
                        }
                    },
                )
                break

        if raise_on_error and last_error is not None:
            raise last_error
        return None

    def list_providers(
        self,
        user_sub: str,
        job_id: Optional[str],
        trace_id: str,
        limit: int = 50,
        offset: int = 0,
        country_code: Optional[str] = None,
        sort: Optional[str] = None,
        user: Optional[str] = None,
        group: Optional[int] = None,
        raise_on_error: bool = False,
    ) -> Optional[ProviderCollectionResult]:
        query: Dict[str, Any] = {
            "limit": limit,
            "offset": offset,
        }
        if isinstance(country_code, str) and country_code.strip():
            query["country-code"] = country_code.strip()
        if isinstance(sort, str) and sort.strip():
            query["sort"] = sort.strip()
        if isinstance(user, str) and user.strip():
            query["user"] = user.strip()
        if isinstance(group, int) and group > 0:
            query["group"] = group

        payload_dict = self._request_via_proxy(
            user_sub=user_sub,
            job_id=job_id,
            path="/api/rest/analytics-center/providers",
            query=query,
            request_name="list_providers",
            trace_id=trace_id,
            raise_on_error=raise_on_error,
        )
        if payload_dict is None:
            return None

        results_any = payload_dict.get("results")
        if isinstance(results_any, list):
            results_list = cast(List[Any], results_any)
            provider_results: List[Dict[str, Any]] = [cast(Dict[str, Any], r) for r in results_list if isinstance(r, dict)]

            pagination_any = payload_dict.get("pagination")
            count = len(provider_results)
            out_limit = limit
            out_offset = offset
            if isinstance(pagination_any, dict):
                pagination_dict = cast(Dict[str, Any], pagination_any)
                c_any = pagination_dict.get("count")
                l_any = pagination_dict.get("limit")
                o_any = pagination_dict.get("offset")
                if isinstance(c_any, int) and c_any >= 0:
                    count = c_any
                if isinstance(l_any, int) and l_any >= 0:
                    out_limit = l_any
                if isinstance(o_any, int) and o_any >= 0:
                    out_offset = o_any

            return {
                "results": provider_results,
                "count": count,
                "limit": out_limit,
                "offset": out_offset,
            }

        logger.error(
            "[AnalyticsCenterClient] Unexpected response format from providers list",
            extra={
                "log_context": {
                    "trace_id": trace_id,
                    "event": "analytics_center.providers.invalid_response",
                    "operation": "list_providers",
                    "outcome": "failure",
                }
            },
        )
        if raise_on_error:
            raise AnalyticsCenterError(
                kind="invalid_response",
                message="Unexpected providers response format",
                transient=False,
            )
            return None

    def list_provider_groups(
        self,
        user_sub: str,
        job_id: Optional[str],
        trace_id: str,
        limit: int = 50,
        offset: int = 0,
        country: Optional[str] = None,
        raise_on_error: bool = False,
    ) -> Optional[ProviderGroupCollectionResult]:
        query: Dict[str, Any] = {
            "limit": limit,
            "offset": offset,
        }
        if isinstance(country, str) and country.strip():
            query["country"] = country.strip().upper()

        payload_dict = self._request_via_proxy(
            user_sub=user_sub,
            job_id=job_id,
            path="/api/rest/analytics-center/provider-groups",
            query=query,
            request_name="list_provider_groups",
            trace_id=trace_id,
            raise_on_error=raise_on_error,
        )
        if payload_dict is None:
            return None

        results_any = payload_dict.get("results")
        if isinstance(results_any, list):
            results_list = cast(List[Any], results_any)
            groups: List[Dict[str, Any]] = [cast(Dict[str, Any], r) for r in results_list if isinstance(r, dict)]

            pagination_any = payload_dict.get("pagination")
            count = len(groups)
            out_limit = limit
            out_offset = offset
            if isinstance(pagination_any, dict):
                pagination_dict = cast(Dict[str, Any], pagination_any)
                c_any = pagination_dict.get("count")
                l_any = pagination_dict.get("limit")
                o_any = pagination_dict.get("offset")
                if isinstance(c_any, int) and c_any >= 0:
                    count = c_any
                if isinstance(l_any, int) and l_any >= 0:
                    out_limit = l_any
                if isinstance(o_any, int) and o_any >= 0:
                    out_offset = o_any

            return {
                "results": groups,
                "count": count,
                "limit": out_limit,
                "offset": out_offset,
            }

        logger.error(
            "[AnalyticsCenterClient] Unexpected response format from provider-groups list",
            extra={
                "log_context": {
                    "trace_id": trace_id,
                    "event": "analytics_center.provider_groups.invalid_response",
                    "operation": "list_provider_groups",
                    "outcome": "failure",
                }
            },
        )
        if raise_on_error:
            raise AnalyticsCenterError(
                kind="invalid_response",
                message="Unexpected provider-groups response format",
                transient=False,
            )
            return None

    def get_myself(self, user_sub: str, job_id: Optional[str], trace_id: str, raise_on_error: bool = False) -> Optional[Dict[str, Any]]:
        """Retrieve details for the current authenticated user.

        Mirrors analytics-center GET /myself.
        """

        return self._request_via_proxy(
            user_sub=user_sub,
            job_id=job_id,
            path="/api/rest/analytics-center/myself",
            query={},
            request_name="get_myself",
            trace_id=trace_id,
            raise_on_error=raise_on_error,
        )

    @staticmethod
    def _as_int(value: Any) -> Optional[int]:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            token = value.strip()
            if token.isdigit():
                return int(token)
        return None

    def resolve_my_default_scope(
        self,
        user_sub: str,
        job_id: Optional[str],
        trace_id: str,
        raise_on_error: bool = False,
    ) -> Optional[MineScopeResult]:
        """Resolve default scope for "mine" using analytics-center user settings.

        Priority:
        - settings.currentProvider.id
        - settings.currentProviderGroup.id
        """

        myself = self.get_myself(user_sub=user_sub, job_id=job_id, trace_id=trace_id, raise_on_error=raise_on_error)
        if not isinstance(myself, dict):
            return None

        settings_any = myself.get("settings")
        settings = cast(Dict[str, Any], settings_any) if isinstance(settings_any, dict) else {}

        provider_any = settings.get("currentProvider")
        provider = cast(Dict[str, Any], provider_any) if isinstance(provider_any, dict) else {}
        provider_id = self._as_int(provider.get("id"))
        if provider_id is not None:
            return {"provider_id": provider_id}

        group_any = settings.get("currentProviderGroup")
        group = cast(Dict[str, Any], group_any) if isinstance(group_any, dict) else {}
        group_id = self._as_int(group.get("id"))
        if group_id is not None:
            return {"provider_group_id": group_id}

        return None

    def list_countries(
        self,
        user_sub: str,
        job_id: Optional[str],
        trace_id: str,
        limit: int = 300,
        offset: int = 0,
        code: Optional[str] = None,
        raise_on_error: bool = False,
    ) -> Optional[CountryCollectionResult]:
        query: Dict[str, Any] = {
            "limit": limit,
            "offset": offset,
        }
        if isinstance(code, str) and code.strip():
            query["code"] = code.strip().upper()

        payload_dict = self._request_via_proxy(
            user_sub=user_sub,
            job_id=job_id,
            path="/api/rest/analytics-center/countries",
            query=query,
            request_name="list_countries",
            trace_id=trace_id,
            raise_on_error=raise_on_error,
        )
        if payload_dict is None:
            return None

        results_any = payload_dict.get("results")
        if isinstance(results_any, list):
            results_list = cast(List[Any], results_any)
            country_results: List[Dict[str, Any]] = [cast(Dict[str, Any], r) for r in results_list if isinstance(r, dict)]
            return {"results": country_results}

        logger.error(
            "[AnalyticsCenterClient] Unexpected response format from countries list",
            extra={
                "log_context": {
                    "trace_id": trace_id,
                    "event": "analytics_center.countries.invalid_response",
                    "operation": "list_countries",
                    "outcome": "failure",
                }
            },
        )
        if raise_on_error:
            raise AnalyticsCenterError(
                kind="invalid_response",
                message="Unexpected countries response format",
                transient=False,
            )
            return None

    def resolve_country_code(
        self,
        user_sub: str,
        job_id: Optional[str],
        country_input: str,
        trace_id: str,
        raise_on_error: bool = False,
    ) -> Optional[str]:
        trace_id = self._require_trace_id(trace_id, "resolve_country_code")
        raw = (country_input or "").strip()
        if not raw:
            return None

        ssot_canonical = ssot_loader.resolve_country_code(raw)
        if ssot_canonical:
            return ssot_canonical

        # SSOT/CountryType.yml doesn't recognize it -- fall back to an exact
        # match against whatever this deployment's Analytics Center backend
        # actually has data for.
        normalized = raw.lower()
        countries_page = self.list_countries(
            user_sub=user_sub,
            job_id=job_id,
            limit=300,
            offset=0,
            trace_id=trace_id,
            raise_on_error=raise_on_error,
        )
        if not countries_page:
            return None

        for country in countries_page["results"]:
            code_any = country.get("countryCode")
            name_any = country.get("name")
            if not isinstance(code_any, str) or not code_any.strip():
                continue
            code = code_any.strip().upper()
            if normalized == code.lower():
                return code
            if isinstance(name_any, str) and name_any.strip() and normalized == name_any.strip().lower():
                return code

        return None


def get_analytics_center_client() -> AnalyticsCenterClient:
    proxy_url = env_util.require_any_env("RASA_PROXY_URL")
    target = env_util.require_any_env("RASA_PROXY_ANALYTICS_TARGET")
    target_val = target if isinstance(target, str) and target.strip() else "analytics"
    return AnalyticsCenterClient(
        proxy_url=proxy_url,
        target=target_val,
    )
