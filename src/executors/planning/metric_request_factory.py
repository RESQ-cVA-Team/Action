from __future__ import annotations

import math
from typing import List, Optional, cast

from src.domain.dto.charts.types import ChartAxis
from src.domain.graphql.request import DataOrigin, MetricRequest
from src.domain.graphql.ssot_enums import MetricType
from src.domain.langchain import schema as S
from src.executors.chart_text import chart_text
from src.executors.planning.ssot_metric_defaults import (
    get_distribution_defaults,
    get_histogram_axes,
    is_enum_metric,
    is_minutes_metric,
    is_score_metric,
    resolve_implicit_distribution_layout,
    resolve_minutes_distribution_layout,
    resolve_score_distribution_layout,
)


def origin_scope_label(scope: Optional[S.OriginScopeSpec], language: str) -> Optional[str]:
    """A scope's name in the user's language: our own for the scopes we name,
    the hospital or group name, else the plan's label."""
    if scope is None:
        return None
    scope_type = (scope.scope_type or "").strip().lower()
    value = scope.value.strip() if isinstance(scope.value, str) and scope.value.strip() else None
    country_code = scope.country_code.strip().upper() if isinstance(scope.country_code, str) and scope.country_code.strip() else None
    if scope_type == "mine":
        return chart_text("scope.mine", language)
    if scope_type == "country_average":
        country = value or country_code
        name = chart_text("scope.country_average", language)
        return f"{name} ({country})" if country else name
    if scope_type == "country_code":
        country = country_code or (value.upper() if value else None)
        name = chart_text("scope.country", language)
        return f"{name} ({country})" if country else name
    if scope_type in ("provider_name", "provider_group_name") and value:
        return value
    return scope.label.strip() if isinstance(scope.label, str) and scope.label.strip() else None


def numeric_request_bounds(plan_chart: S.ChartSpec, metric_code: str) -> tuple[int, int]:
    """The value range a Numeric metric is fetched over (kpiOptions lower and
    upper boundary), after valueDomain overrides and bin-width snapping."""
    _, lower, upper = _resolve_numeric_request_options(plan_chart, metric_code)
    return lower, upper


def user_value_range(plan_chart: S.ChartSpec) -> tuple[Optional[int], Optional[int]]:
    """The value range the user asked for, either side open; (None, None) without one."""
    resolution = plan_chart.numeric_resolution
    domain = resolution.value_domain if resolution is not None else None
    return (domain.lower_bound, domain.upper_bound) if domain is not None else (None, None)


def _resolve_numeric_request_options(
    plan_chart: S.ChartSpec,
    metric_code: str,
) -> tuple[int, int, int]:
    default_bins, default_min, default_max = get_distribution_defaults(metric_code)

    resolved_bins = default_bins
    resolved_lower = default_min
    resolved_upper = default_max

    numeric_resolution = cast(Optional[S.NumericResolutionSpec], getattr(plan_chart, "numeric_resolution", None))
    if numeric_resolution is None:
        if is_score_metric(metric_code):
            implicit_layout = resolve_score_distribution_layout(
                lower_bound=resolved_lower,
                upper_bound=resolved_upper,
            )
        elif is_minutes_metric(metric_code):
            implicit_layout = resolve_minutes_distribution_layout(
                lower_bound=resolved_lower,
                upper_bound=resolved_upper,
            )
        else:
            implicit_layout = resolve_implicit_distribution_layout(
                lower_bound=resolved_lower,
                upper_bound=resolved_upper,
            )
        return implicit_layout.bin_count, int(implicit_layout.lower_bound), int(implicit_layout.upper_bound)

    value_domain = numeric_resolution.value_domain
    if value_domain is not None:
        if value_domain.lower_bound is not None:
            resolved_lower = int(value_domain.lower_bound)
        if value_domain.upper_bound is not None:
            resolved_upper = int(value_domain.upper_bound)

    bucketing = numeric_resolution.bucketing
    explicit_bucket_override = False
    if bucketing is not None:
        if bucketing.bucket_count is not None:
            resolved_bins = int(bucketing.bucket_count)
            explicit_bucket_override = True
        elif bucketing.bucket_size is not None:
            span = max(1, int(resolved_upper) - int(resolved_lower))
            resolved_bins = max(1, int(math.ceil(span / int(bucketing.bucket_size))))
            explicit_bucket_override = True

    if not explicit_bucket_override:
        if is_score_metric(metric_code):
            implicit_layout = resolve_score_distribution_layout(
                lower_bound=int(resolved_lower),
                upper_bound=int(resolved_upper),
            )
        elif is_minutes_metric(metric_code):
            implicit_layout = resolve_minutes_distribution_layout(
                lower_bound=int(resolved_lower),
                upper_bound=int(resolved_upper),
            )
        else:
            implicit_layout = resolve_implicit_distribution_layout(
                lower_bound=int(resolved_lower),
                upper_bound=int(resolved_upper),
            )
        return implicit_layout.bin_count, int(implicit_layout.lower_bound), int(implicit_layout.upper_bound)

    return resolved_bins, int(resolved_lower), int(resolved_upper)


def build_metric_requests(
    plan_chart: S.ChartSpec,
    language: str,
) -> tuple[List[MetricRequest], Optional[tuple[ChartAxis, ChartAxis]], List[Optional[DataOrigin]], List[Optional[str]]]:
    metric_requests: List[MetricRequest] = []
    metric_data_origins: List[Optional[DataOrigin]] = []
    metric_scope_labels: List[Optional[str]] = []
    derived_axes: Optional[tuple[ChartAxis, ChartAxis]] = None
    chart_type_upper = (plan_chart.chart_type or "").upper()

    for metric in plan_chart.metrics:
        metric_data_origin: Optional[DataOrigin] = None
        if metric.data_origin is not None:
            metric_data_origin = DataOrigin.model_validate(metric.data_origin.model_dump(by_alias=True, exclude_none=True))
        metric_scope_label = origin_scope_label(cast(Optional[S.OriginScopeSpec], getattr(metric, "origin_scope", None)), language)

        metric_request = MetricRequest(metricType=MetricType(metric.metric)).with_stats()

        if is_enum_metric(metric.metric):
            metric_request = metric_request.with_categorical()
        else:
            resolved_bins, resolved_min, resolved_max = _resolve_numeric_request_options(
                plan_chart=plan_chart,
                metric_code=metric.metric,
            )

            metric_request = metric_request.with_distribution(
                bin_count=resolved_bins,
                lower=resolved_min,
                upper=resolved_max,
            ).with_value_range(*user_value_range(plan_chart))

            if len(plan_chart.metrics) == 1 and chart_type_upper == "HISTOGRAM":
                derived_axes = get_histogram_axes(metric.metric, resolved_min, resolved_max, language)

        metric_requests.append(metric_request)
        metric_data_origins.append(metric_data_origin)
        metric_scope_labels.append(metric_scope_label)

    return metric_requests, derived_axes, metric_data_origins, metric_scope_labels
