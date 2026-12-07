from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from itertools import product
from typing import Any, List, Optional, Sequence, Tuple

from src.domain.graphql.request import (
    BooleanFilter,
    DateFilter,
    IntegerFilter,
    LogicalFilter,
    SexFilter,
    StrokeFilter,
    TimePeriod,
    default_time_bounds,
)
from src.domain.graphql.ssot_enums import Operator, SexType, StrokeType
from src.domain.langchain import schema as S
from src.domain.langchain.schema import (
    GroupByAge,
    GroupByBoolean,
    GroupByCanonicalField,
    GroupByNIHSS,
    GroupBySex,
    GroupBySpec,
    GroupByStrokeType,
    GroupByTime,
)
from src.executors.planning.time_buckets import grain_buckets, iso_date, window_dates
from src.shared.ssot_loader import get_boolean_label, get_sex_label, get_ssot_items, get_stroke_label
from src.util.coalesce import coalesce

logger = logging.getLogger(__name__)


def _bool_values_from_categories(categories: Optional[List[str]]) -> Optional[List[bool]]:
    if not categories:
        return None

    out: List[bool] = []
    for raw in categories:
        token = (raw or "").strip().lower()
        if token in {"true", "1", "yes", "y"}:
            out.append(True)
        elif token in {"false", "0", "no", "n"}:
            out.append(False)
        else:
            raise ValueError(f"Invalid BOOLEAN split category '{raw}'. Expected one of true/false, yes/no, 1/0")
    return out


def _infer_time_grain(periods: List[S.TimeRange]) -> str:
    """Grain for explicit periods that came without one, from the longest span."""
    from datetime import date

    longest = 0
    for period in periods:
        try:
            span = (date.fromisoformat(period.end_date[:10]) - date.fromisoformat(period.start_date[:10])).days + 1
        except ValueError:
            continue
        longest = max(longest, span)
    if longest <= 1:
        return "DAY"
    if longest <= 7:
        return "WEEK"
    if longest <= 14:
        return "BIWEEK"
    if longest <= 31:
        return "MONTH"
    if longest <= 92:
        return "QUARTER"
    return "YEAR"


def _group_by_from_semantics(chart: S.ChartSpec) -> Optional[List[GroupBySpec]]:
    semantics = chart.semantics
    if semantics is None:
        return None

    groups: List[GroupBySpec] = []

    if semantics.time is not None and (semantics.time.grain is not None or semantics.time.periods):
        periods = list(semantics.time.periods or [])
        groups.append(
            GroupByTime(
                grain=semantics.time.grain or _infer_time_grain(periods),
                window=semantics.time.window,
                include_partial=semantics.time.include_partial,
                periods=periods or None,
            )
        )

    for split in semantics.splits or []:
        kind = split.kind

        if kind == "SEX":
            groups.append(GroupBySex(categories=split.categories))
            continue

        if kind == "STROKE_TYPE":
            groups.append(GroupByStrokeType(categories=split.categories))
            continue

        if kind == "CANONICAL":
            if not split.field:
                raise ValueError("Semantic split kind CANONICAL requires split.field")
            groups.append(GroupByCanonicalField(field=split.field, values=split.categories))
            continue

        if kind == "BOOLEAN":
            if not split.field:
                raise ValueError("Semantic split kind BOOLEAN requires split.field")
            groups.append(
                GroupByBoolean(
                    boolean_type=split.field,
                    values=_bool_values_from_categories(split.categories),
                )
            )
            continue

        if kind == "AGE":
            if not split.buckets:
                raise ValueError("Semantic split kind AGE requires split.buckets")
            groups.append(GroupByAge(buckets=split.buckets))
            continue

        if kind == "NIHSS":
            if not split.buckets:
                raise ValueError("Semantic split kind NIHSS requires split.buckets")
            groups.append(GroupByNIHSS(buckets=split.buckets))
            continue


        raise ValueError(f"Unsupported semantic split kind: {kind}")

    return groups


def _collect_lc_date_bounds(node: Any) -> tuple[Optional[str], Optional[str]]:
    from src.domain.langchain.schema import AndFilter as LCAndFilter
    from src.domain.langchain.schema import DateFilter as LCDateFilter

    min_start: Optional[str] = None
    max_end: Optional[str] = None
    if node is None:
        return None, None
    if isinstance(node, LCAndFilter):
        for child in node.and_ or []:
            s, e = _collect_lc_date_bounds(child)
            if s and (min_start is None or s < min_start):
                min_start = s
            if e and (max_end is None or e > max_end):
                max_end = e
    elif isinstance(node, LCDateFilter):
        op = str(node.operator).upper()
        if op in ("GE", "GT"):
            min_start = node.value
        elif op in ("LE", "LT"):
            max_end = node.value
    return min_start, max_end


def _parse_iso_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except Exception:
        try:
            return datetime.fromisoformat(text).date()
        except Exception:
            return None


def _build_month_periods_from_bounds(start_iso: Optional[str], end_iso: Optional[str]) -> List[TimePeriod]:
    from calendar import monthrange

    start = _parse_iso_date(start_iso)
    end = _parse_iso_date(end_iso)
    if start is None or end is None:
        return []
    if start > end:
        start, end = end, start

    y, m = start.year, start.month
    end_key = (end.year, end.month)
    periods: List[TimePeriod] = []
    while (y, m) <= end_key:
        month_start = date(y, m, 1)
        month_end = date(y, m, monthrange(y, m)[1])
        periods.append(
            TimePeriod(
                startDate=month_start.isoformat(),
                endDate=month_end.isoformat(),
            )
        )
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1

    return periods


def _compiler_log_context(event: str, operation: str, **fields: Any) -> dict[str, dict[str, Any]]:
    context: dict[str, Any] = {
        "event": event,
        "operation": operation,
        "outcome": "failure",
    }
    for key, value in fields.items():
        if value is None:
            continue
        context[key] = value
    return {"log_context": context}


def _groupby_type_values() -> set[str]:
    # GroupByType.yml also catalogs group-by dimensions Action only supports
    # via client-side synthesis (supported_by: internal, e.g. SEX_TYPE,
    # STROKE_TYPE, time grains) alongside the handful the server actually
    # accepts as a native groupBy parameter (supported_by: api). Only the
    # latter belong in the server-side-supported set this function name
    # promises -- otherwise a synthetic dimension gets mistaken for native and
    # skips the per-category filter fan-out entirely.
    try:
        items = get_ssot_items("GroupByType.yml")
        return {str(item.get("canonical")).upper() for item in items if item.get("supported_by") == "api" and item.get("canonical")}
    except Exception:
        logger.debug(
            "Failed to enumerate server-supported group-by fields; using empty supported-field set",
            exc_info=True,
            extra=_compiler_log_context(
                event="query_compiler.groupby_type_values.fallback",
                operation="_groupby_type_values",
            ),
        )
        return set()


_SUPPORTED_GROUPBY_FIELDS = _groupby_type_values()


def is_server_groupby_supported(field: str) -> bool:
    return (field or "").upper() in _SUPPORTED_GROUPBY_FIELDS


def _resolve_server_groupby_field(spec: GroupBySpec) -> Optional[str]:
    if isinstance(spec, GroupByCanonicalField):
        field = (spec.field or "").upper()
        return field if field in _SUPPORTED_GROUPBY_FIELDS else None

    candidates: List[str] = []
    if isinstance(spec, GroupBySex):
        candidates = ["SEX", "SEX_TYPE"]
    elif isinstance(spec, GroupByStrokeType):
        candidates = ["STROKE_TYPE"]

    for candidate in candidates:
        if candidate in _SUPPORTED_GROUPBY_FIELDS:
            return candidate
    return None


class Dimension:
    """Represents one grouping dimension and how to enumerate categories/filters."""

    def __init__(self, spec: GroupBySpec):
        self.spec = spec
        self.kind = type(spec)

    def canonical_field(self) -> Optional[str]:
        return _resolve_server_groupby_field(self.spec)

    def is_canonical(self) -> bool:
        return self.canonical_field() is not None

    def categories(self) -> Sequence[Any]:
        if isinstance(self.spec, GroupBySex):
            return list(self.spec.categories or list(SexType))
        if isinstance(self.spec, GroupByStrokeType):
            return list(self.spec.categories or list(StrokeType))
        if isinstance(self.spec, GroupByTime):
            if self.spec.periods:
                return [(iso_date(period.start_date), iso_date(period.end_date)) for period in self.spec.periods]
            if self.spec.window is None:
                return []
            grain = str(self.spec.grain).upper()
            return grain_buckets(*window_dates(self.spec.window, grain), grain)
        if isinstance(self.spec, GroupByAge):
            return list(self.spec.buckets)
        if isinstance(self.spec, GroupByNIHSS):
            return list(self.spec.buckets)
        if isinstance(self.spec, GroupByBoolean):
            return list(self.spec.values) if self.spec.values else [True, False]
        return []

    def label_for(self, cat: Any) -> str:
        if isinstance(self.spec, GroupBySex):
            val = cat if isinstance(cat, SexType) else SexType(cat)
            raw = getattr(val, "value", str(val))
            return get_sex_label(str(raw).upper())
        if isinstance(self.spec, GroupByStrokeType):
            val = cat if isinstance(cat, StrokeType) else StrokeType(cat)
            raw = getattr(val, "value", str(val))
            return get_stroke_label(str(raw).upper())
        if isinstance(self.spec, (GroupByAge, GroupByNIHSS)):
            return f"{cat.min}-{cat.max}"
        if isinstance(self.spec, GroupByBoolean):
            return f"{get_boolean_label(self.spec.boolean_type)}: {'Yes' if cat else 'No'}"
        if isinstance(self.spec, GroupByCanonicalField):
            return self.spec.field
        if isinstance(self.spec, GroupByTime):
            try:
                start, end = cat
                return f"{start.isoformat()} to {end.isoformat()}"
            except Exception:
                raise ValueError("Semantic time grouping produced an invalid time bucket label")
        return str(cat)

    def filter_for(self, cat: Any) -> Optional[Any]:
        if isinstance(self.spec, GroupBySex):
            val = cat if isinstance(cat, SexType) else SexType(cat)
            return SexFilter(sexType=val)
        if isinstance(self.spec, GroupByStrokeType):
            val = cat if isinstance(cat, StrokeType) else StrokeType(cat)
            return StrokeFilter(strokeType=val)
        if isinstance(self.spec, GroupByAge):
            return LogicalFilter(
                operator="AND",
                children=[
                    IntegerFilter(property="AGE", operator=Operator("GE"), value=cat.min),
                    IntegerFilter(property="AGE", operator=Operator("LT"), value=cat.max),
                ],
            )
        if isinstance(self.spec, GroupByNIHSS):
            return LogicalFilter(
                operator="AND",
                children=[
                    IntegerFilter(
                        property="ADMISSION_NIHSS",
                        operator=Operator("GE"),
                        value=cat.min,
                    ),
                    IntegerFilter(
                        property="ADMISSION_NIHSS",
                        operator=Operator("LT"),
                        value=cat.max,
                    ),
                ],
            )
        if isinstance(self.spec, GroupByBoolean):
            return BooleanFilter(property=self.spec.boolean_type, value=bool(cat))
        if isinstance(self.spec, GroupByTime):
            try:
                start, end = cat
            except Exception:
                raise ValueError("Semantic time grouping produced an invalid time bucket filter")
            return LogicalFilter(
                operator="AND",
                children=[
                    DateFilter(
                        property="DISCHARGE_DATE",
                        operator=Operator("GE"),
                        value=start.isoformat(),
                    ),
                    DateFilter(
                        property="DISCHARGE_DATE",
                        operator=Operator("LE"),
                        value=end.isoformat(),
                    ),
                ],
            )
        return None


@dataclass
class CompiledBatch:
    server_groupby: Optional[str]
    filter_dims: List[Dimension]
    combos_list: List[Tuple[Any, ...]]
    batched_time_enabled: bool
    batched_time_periods: List[TimePeriod]

    @property
    def request_count(self) -> int:
        return len(self.combos_list)


@dataclass
class CompiledChartGrouping:
    dimensions: List[Dimension]
    batches: List[CompiledBatch]

    @property
    def total_requests(self) -> int:
        return sum(b.request_count for b in self.batches)


def compile_chart_grouping(chart: S.ChartSpec) -> CompiledChartGrouping:
    semantics = chart.semantics
    if semantics is None:
        raise ValueError("Chart semantics are required for retrieval compilation")
    if semantics.measure is None:
        raise ValueError("Chart semantics.measure is required for retrieval compilation")

    semantic_groups = _group_by_from_semantics(chart)
    collected_groups: List[GroupBySpec] = list(semantic_groups or [])

    seen: set[GroupBySpec] = set()
    uniq_groups: List[GroupBySpec] = []
    for g in collected_groups:
        if g not in seen:
            seen.add(g)
            uniq_groups.append(g)
    dims: List[Dimension] = [Dimension(g) for g in uniq_groups]

    canonical_dims: List[Dimension] = [d for d in dims if d.is_canonical()]
    server_dim: Optional[Dimension] = canonical_dims[0] if canonical_dims else None

    filter_dims_all: List[Dimension] = [d for d in dims if d is not server_dim]

    time_dims: List[Dimension] = [d for d in filter_dims_all if isinstance(d.spec, GroupByTime)]
    batched_time_periods: List[TimePeriod] = []
    batched_time_enabled = len(time_dims) == 1
    batched_time_dim: Optional[Dimension] = time_dims[0] if batched_time_enabled else None
    if batched_time_enabled and batched_time_dim is not None:
        batched_time_spec = batched_time_dim.spec
        if not isinstance(batched_time_spec, GroupByTime):
            batched_time_enabled = False
            batched_time_dim = None
        else:
            for cat in batched_time_dim.categories():
                try:
                    start, end = cat
                    batched_time_periods.append(TimePeriod(startDate=start.isoformat(), endDate=end.isoformat()))
                except Exception:
                    raise ValueError("Semantic time grouping produced an invalid batched time period")
    if batched_time_enabled and not batched_time_periods and batched_time_dim is not None:
        batched_time_spec = batched_time_dim.spec
        if isinstance(batched_time_spec, GroupByTime):
            grain = str(batched_time_spec.grain).upper()
            if grain == "MONTH":
                bound_start, bound_end = _collect_lc_date_bounds(chart.filters)
                batched_time_periods = _build_month_periods_from_bounds(bound_start, bound_end)

    # Charts and statistical tests must behave the same when no explicit time
    # window/range was given: fall back to the same default bounds
    # (default_time_bounds) rather than hard-failing and asking the user to
    # restate an explicit range.
    if batched_time_enabled and not batched_time_periods and batched_time_dim is not None:
        batched_time_spec = batched_time_dim.spec
        if isinstance(batched_time_spec, GroupByTime):
            grain = str(batched_time_spec.grain).upper()
            if grain in ("DAY", "WEEK", "BIWEEK", "MONTH", "QUARTER", "YEAR"):
                default_start, default_end = default_time_bounds()
                fallback_dim = Dimension(
                    GroupByTime(
                        grain=grain,
                        window=S.TimeRange(start_date=default_start, end_date=default_end),
                        include_partial=batched_time_spec.include_partial,
                    )
                )
                for cat in fallback_dim.categories():
                    try:
                        start, end = cat
                        batched_time_periods.append(TimePeriod(startDate=start.isoformat(), endDate=end.isoformat()))
                    except Exception:
                        raise ValueError("Semantic time grouping produced an invalid batched time period")

    if batched_time_enabled and not batched_time_periods and batched_time_dim is not None:
        batched_time_spec = batched_time_dim.spec
        if isinstance(batched_time_spec, GroupByTime):
            raise ValueError("Semantic time grouping requires explicit time window/range or date-filter bounds for retrieval compilation")

    # After batched_time_periods is built, constrain to DateFilter bounds if present
    if batched_time_enabled and batched_time_periods:
        bound_start, bound_end = _collect_lc_date_bounds(chart.filters)
        if bound_start or bound_end:
            filtered_periods: List[TimePeriod] = []
            for tp in batched_time_periods:
                tp_start = tp.start_date
                tp_end = tp.end_date
                if bound_start and tp_end and tp_end < bound_start:
                    continue
                if bound_end and tp_start and tp_start > bound_end:
                    continue
                filtered_periods.append(tp)
            if filtered_periods:
                batched_time_periods = filtered_periods
            elif batched_time_dim is not None and isinstance(batched_time_dim.spec, GroupByTime):
                grain = str(batched_time_dim.spec.grain).upper()
                if grain == "MONTH":
                    rebuilt = _build_month_periods_from_bounds(bound_start, bound_end)
                    if rebuilt:
                        batched_time_periods = rebuilt

    filter_dims: List[Dimension]
    if batched_time_enabled and batched_time_dim is not None:
        filter_dims = [d for d in filter_dims_all if d is not batched_time_dim]
    else:
        filter_dims = filter_dims_all

    effective_filter_dims: List[Dimension] = []
    filter_categories: List[Sequence[Any]] = []
    for d in filter_dims:
        cats = d.categories()
        if not cats:
            raise ValueError(f"Semantic split '{type(d.spec).__name__}' produced no categories for retrieval compilation")
        sample_filter = d.filter_for(cats[0])
        if sample_filter is None:
            raise ValueError(f"Semantic split '{type(d.spec).__name__}' produced an invalid filter for retrieval compilation")
        effective_filter_dims.append(d)
        filter_categories.append(cats)

    if not filter_categories:
        combos_list: List[Tuple[Any, ...]] = [tuple()]
    else:
        combos_list = list(product(*filter_categories))

    batches: List[CompiledBatch] = [
        CompiledBatch(
            server_groupby=server_dim.canonical_field() if server_dim is not None else None,
            filter_dims=effective_filter_dims,
            combos_list=combos_list,
            batched_time_enabled=batched_time_enabled,
            batched_time_periods=batched_time_periods,
        )
    ]

    return CompiledChartGrouping(dimensions=dims, batches=batches)


def estimate_query_count_for_chart(chart: S.ChartSpec) -> int:
    compiled = compile_chart_grouping(chart)
    return max(compiled.total_requests, 1)


def estimate_query_count_for_plan(plan: S.AnalysisPlan) -> int:
    """One request per value, each chart's own count."""
    return sum(estimate_query_count_for_chart(c) for c in coalesce(plan.charts, [])) + len(plan.values or [])
