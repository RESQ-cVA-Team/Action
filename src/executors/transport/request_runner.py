from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Set, cast

from src.domain.dto.charts.types import ChartSeries
from src.domain.dto.response import Notice
from src.domain.graphql.request import SCOPE_GROUP_NAME, GraphQLQueryRequest
from src.domain.graphql.response import Metric, MetricsQueryResponse
from src.executors.graphql.client import GraphQLProxyClient, GraphQLProxyError
from src.executors.mapping.series_mapper import map_metrics_payload_to_series
from src.executors.planning.request_plan import CategoryView
from src.util.logging_utils import log_context

logger = logging.getLogger(__name__)

GraphQLQueryCallback = Callable[[Dict[str, Any]], None]
MetricsPayload = Dict[str, Metric]


def _is_stats_only_request(
    req: GraphQLQueryRequest,
    group_by_field: Optional[str],
    add_time_period_labels: bool,
    is_filter_grouped: bool,
) -> bool:
    metrics = getattr(req, "metrics", None)
    if not isinstance(metrics, list) or not metrics:
        return False
    if group_by_field is not None or add_time_period_labels or is_filter_grouped:
        return False
    typed_metrics = cast(List[Any], metrics)
    return all(not bool(getattr(metric, "include_distribution", False)) and not bool(getattr(metric, "include_labels", False)) for metric in typed_metrics)


# "Custom groups contain providers without permission (no data sharing). Invalid groups: scope (25, 26, ...)"
_NOT_SHARING = re.compile(r"no data sharing.*?\b" + re.escape(SCOPE_GROUP_NAME) + r" \(([\d,\s]+)\)", re.IGNORECASE | re.DOTALL)


def _providers_not_sharing(resp: MetricsQueryResponse, req: GraphQLQueryRequest) -> Set[int]:
    """The request's providers the API refused because they don't share their data."""
    named: Set[int] = set()
    for error in resp.errors or []:
        match = _NOT_SHARING.search(str(error.get("message") or ""))
        if match:
            named.update(int(token) for token in re.findall(r"\d+", match.group(1)))
    return named & set(req.data_origin.provider_id or []) if named else set()


def _runner_log_context(
    *,
    event: str,
    outcome: str,
    request_label: str,
    query_hash: str,
    group_by_field: Optional[str],
    **fields: Any,
) -> Dict[str, Dict[str, Any]]:
    context: Dict[str, Any] = {
        "event": event,
        "operation": "run_graphql_request",
        "outcome": outcome,
        "request_label": request_label,
        "graphql_hash": query_hash,
        "graphql_group_by": group_by_field or "-",
    }
    for key, value in fields.items():
        if value is None:
            continue
        context[key] = value
    return {"log_context": context}


async def run_graphql_request(
    req: GraphQLQueryRequest,
    label_parts: List[str],
    include_metric_alias: bool,
    group_by_field: Optional[str],
    add_time_period_labels: bool,
    request_failures: List[str],
    client: GraphQLProxyClient,
    user_sub: str,
    trace_id: str,
    semaphore: asyncio.Semaphore,
    job_id: Optional[str] = None,
    scope_label: Optional[str] = None,
    request_warnings: Optional[List[Notice]] = None,
    log_graphql_query: bool = False,
    batched_time_periods: Optional[List[Any]] = None,
    query_cb: Optional[GraphQLQueryCallback] = None,
    is_filter_grouped: bool = False,
    value_mode: str = "median",
    category_views: Optional[Dict[str, CategoryView]] = None,
    one_point_per_row: bool = False,
    *,
    language: str,
) -> tuple[List[ChartSeries], Optional[MetricsPayload]]:
    request_label = scope_label or " | ".join([part for part in label_parts if part]) or "(none)"

    def _append_warning(key: str, **params: Any) -> None:
        notice = Notice(key=key, params={name: str(value) for name, value in params.items()})
        if request_warnings is not None and notice not in request_warnings:
            request_warnings.append(notice)

    async def _send(request: GraphQLQueryRequest) -> tuple[Optional[MetricsQueryResponse], str]:
        query_str = request.to_graphql_string()
        q_hash = hashlib.sha256(query_str.encode("utf-8")).hexdigest()[:12]
        with log_context(
            trace_id=trace_id,
            graphql_group_by=group_by_field or "-",
            graphql_hash=q_hash,
            request_label=request_label,
        ):
            if query_cb is not None:
                try:
                    query_cb(
                        {
                            "trace_id": trace_id,
                            "request_label": request_label,
                            "group_by_field": group_by_field,
                            "query_hash": q_hash,
                            "query": query_str,
                        }
                    )
                except Exception:
                    logger.debug(
                        "[plan_executor] Failed to emit GraphQL query callback",
                        exc_info=True,
                        extra=_runner_log_context(
                            event="request_runner.graphql_query_callback_failed",
                            outcome="degraded",
                            request_label=request_label,
                            query_hash=q_hash,
                            group_by_field=group_by_field,
                        ),
                    )

            if log_graphql_query:
                logger.info("[plan_executor] GraphQL query for chart:\n%s", query_str)
            else:
                logger.debug(
                    "[plan_executor] GraphQL query prepared",
                    extra={"log_context": {"query_length": len(query_str)}},
                )
            try:
                resp = await asyncio.to_thread(
                    client.query,
                    query_str=query_str,
                    user_sub=user_sub,
                    trace_id=trace_id,
                    variables=None,
                    raise_on_error=True,
                    job_id=job_id,
                )
            except GraphQLProxyError as exc:
                if exc.kind == "timeout":
                    request_failures.append("timeout")
                elif exc.kind == "http_error" and exc.status_code in {
                    429,
                    500,
                    502,
                    503,
                    504,
                }:
                    request_failures.append("service_unavailable")
                else:
                    request_failures.append("upstream_error")
                logger.error(
                    "[plan_executor] GraphQL request failed (kind=%s, status=%s)",
                    exc.kind,
                    exc.status_code,
                    extra=_runner_log_context(
                        event="request_runner.graphql_request_failed",
                        outcome="failure",
                        request_label=request_label,
                        query_hash=q_hash,
                        group_by_field=group_by_field,
                        error_kind=exc.kind,
                        status_code=exc.status_code,
                        failure_reason=request_failures[-1],
                    ),
                )
                return None, q_hash

        if resp is None:
            request_failures.append("upstream_error")
            logger.error(
                "[plan_executor] GraphQL returned empty response",
                extra=_runner_log_context(
                    event="request_runner.graphql_response_empty",
                    outcome="failure",
                    request_label=request_label,
                    query_hash=q_hash,
                    group_by_field=group_by_field,
                    failure_reason="upstream_error",
                ),
            )
        return resp, q_hash

    async with semaphore:
        resp, q_hash = await _send(req)
        refused = _providers_not_sharing(resp, req) if resp is not None else set()
        if refused:
            providers = req.data_origin.provider_id or []
            kept = [provider for provider in providers if provider not in refused]
            logger.warning(
                "[plan_executor] Providers not sharing their data left out (%s of %s)",
                len(refused),
                len(providers),
                extra=_runner_log_context(
                    event="request_runner.providers_not_sharing",
                    outcome="degraded" if kept or req.data_origin.provider_group_id else "failure",
                    request_label=request_label,
                    query_hash=q_hash,
                    group_by_field=group_by_field,
                    left_out=len(refused),
                    total=len(providers),
                ),
            )
            if not kept and not req.data_origin.provider_group_id:
                request_failures.append("not_shared")
                return [], None
            req = req.model_copy(update={"data_origin": req.data_origin.model_copy(update={"provider_id": kept or None})})
            resp, q_hash = await _send(req)
            if resp is not None:
                _append_warning("action.notes.hospitals_not_sharing", left_out=len(refused), total=len(providers))
    if resp is None:
        return [], None

    metrics_payload = None
    if (x := resp) and (x := x.data) and (x := x.get_metrics) and (x := x.metrics):
        metrics_payload = x

    if getattr(resp, "errors", None):
        request_failures.append("graphql_error")
        error_count = len(resp.errors or [])
        logger.error(
            "[plan_executor] GraphQL errors returned (count=%s)",
            error_count,
            extra=_runner_log_context(
                event="request_runner.graphql_errors_returned",
                outcome="failure",
                request_label=request_label,
                query_hash=q_hash,
                group_by_field=group_by_field,
                error_count=error_count,
            ),
        )

    if not metrics_payload:
        has_errors = bool(getattr(resp, "errors", None))
        logger.warning(
            "[plan_executor] GraphQL response had no metrics payload (groupBy=%s, labels=%s, hash=%s, has_errors=%s)",
            group_by_field,
            request_label,
            q_hash,
            has_errors,
            extra=_runner_log_context(
                event="request_runner.metrics_payload_missing",
                outcome="degraded",
                request_label=request_label,
                query_hash=q_hash,
                group_by_field=group_by_field,
                has_errors=has_errors,
            ),
        )
        if has_errors:
            _append_warning("action.notes.request_rejected", label=request_label)
        return [], None

    metric_count = len(metrics_payload)
    kpi_group_count = 0
    for metric_alias, metric in metrics_payload.items():
        kpi_groups = getattr(metric, "kpi_group", None)
        if kpi_groups is None:
            continue
        if not isinstance(kpi_groups, list):
            raise ValueError(f"Invalid GraphQL metrics payload: metric {metric_alias!r} has non-list kpi_group")
        typed_kpi_groups = cast(List[Any], kpi_groups)
        kpi_group_count += len(typed_kpi_groups)

    if _is_stats_only_request(
        req=req,
        group_by_field=group_by_field,
        add_time_period_labels=add_time_period_labels,
        is_filter_grouped=is_filter_grouped,
    ):
        logger.debug(
            "[plan_executor] Stats-only GraphQL request completed without series mapping",
            extra=_runner_log_context(
                event="request_runner.stats_only_request_completed",
                outcome="success",
                request_label=request_label,
                query_hash=q_hash,
                group_by_field=group_by_field,
                metric_count=metric_count,
                kpi_group_count=kpi_group_count,
            ),
        )
        return [], metrics_payload

    series = map_metrics_payload_to_series(
        metrics_payload=metrics_payload,
        label_parts=label_parts,
        include_metric_alias=include_metric_alias,
        group_by_field=group_by_field,
        add_time_period_labels=add_time_period_labels,
        scope_label=scope_label,
        batched_time_periods=batched_time_periods,
        is_filter_grouped=is_filter_grouped,
        value_mode=value_mode,
        category_views=category_views,
        one_point_per_row=one_point_per_row,
        language=language,
    )

    skipped_rows = 0
    for metric_alias, metric in metrics_payload.items():
        kpi_groups = getattr(metric, "kpi_group", None)
        if kpi_groups is None:
            continue
        if not isinstance(kpi_groups, list):
            raise ValueError(f"Invalid GraphQL metrics payload: metric {metric_alias!r} has non-list kpi_group")
        typed_kpi_groups = cast(List[Any], kpi_groups)
        for kpi in typed_kpi_groups:
            if getattr(kpi, "kpi1", None) is None:
                skipped_rows += 1

    total_rows = kpi_group_count

    if not series:
        if total_rows > 0:
            if skipped_rows > 0:
                _append_warning("action.notes.parts_left_out", label=request_label, omitted=skipped_rows, total=total_rows)
            if getattr(resp, "errors", None):
                _append_warning("action.notes.service_errors", label=request_label)
            if not skipped_rows and not getattr(resp, "errors", None):
                _append_warning("action.notes.no_usable_data", label=request_label)

        logger.warning(
            "[plan_executor] Metrics payload mapped to zero series (groupBy=%s, labels=%s, hash=%s, metrics=%s, kpi_groups=%s)",
            group_by_field,
            request_label,
            q_hash,
            metric_count,
            kpi_group_count,
            extra=_runner_log_context(
                event="request_runner.zero_series_generated",
                outcome="degraded",
                request_label=request_label,
                query_hash=q_hash,
                group_by_field=group_by_field,
                metric_count=metric_count,
                kpi_group_count=kpi_group_count,
                skipped_rows=skipped_rows,
                has_graphql_errors=bool(getattr(resp, "errors", None)),
            ),
        )
        return series, metrics_payload

    has_graphql_errors = bool(getattr(resp, "errors", None))
    if skipped_rows > 0:
        _append_warning("action.notes.parts_left_out", label=request_label, omitted=skipped_rows, total=total_rows)
    if has_graphql_errors:
        _append_warning("action.notes.service_errors", label=request_label)

    return series, metrics_payload
