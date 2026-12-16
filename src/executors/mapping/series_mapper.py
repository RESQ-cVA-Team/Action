from __future__ import annotations

import calendar
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, cast

from src.domain.dto.charts.types import ChartPoint, ChartSeries
from src.executors.planning.request_plan import CategoryView, drawn_as_rows
from src.executors.planning.ssot_metric_defaults import (
    build_distribution_bin_ranges,
    format_distribution_point_label,
    get_enum_labels,
    get_enum_option_key,
    is_angels_awards_metric,
    is_enum_metric,
)
from src.executors.chart_text import chart_text, range_text
from src.shared.ssot_loader import get_enum_option_label, get_enum_options, get_field_name, get_metric_name

# The x of a row that has no group or period.
UNGROUPED_X = "value"


def _metric_code_from_alias(metric_alias: str) -> str:
    code = metric_alias
    if code.lower().startswith("metric_"):
        code = code[len("metric_") :]
    return code.upper()


def metric_label_from_alias(metric_alias: str, language: str) -> str:
    return get_metric_name(_metric_code_from_alias(metric_alias), language)


def _option_name(metric_code: str, label: str, language: str) -> str:
    """A data API category as SSOT names its option in the user's language."""
    key = get_enum_option_key(metric_code, label)
    return (get_enum_option_label(metric_code, key, language) if key else None) or label


# The metric whose options name a data API grouping's groups, where the two names differ.
_GROUPING_OPTIONS = {"IVT_APPLICATION_DEPARTMENT": "THROMBOLYSIS_APPLICATION_DEPARTMENT"}
_YES_NO_GROUPS = {"true": "label_yes", "false": "label_no"}


def _group_name(field: Optional[str], label: str, language: str) -> str:
    """A group of a data API grouping in the user's language. A yes/no field's
    groups arrive as "True" and "False", cases without an answer as "unknown"."""
    code = (field or "").upper()
    word = label.strip().casefold()
    if word in _YES_NO_GROUPS:
        return f"{get_field_name(code, language)}: {chart_text(_YES_NO_GROUPS[word], language)}"
    if word == "unknown":
        return chart_text("label_unknown", language)
    return _option_name(_GROUPING_OPTIONS.get(code, code), label, language)


def _is_calendar_month(start_dt: datetime, end_dt: datetime) -> bool:
    if start_dt.year != end_dt.year or start_dt.month != end_dt.month or start_dt.day != 1:
        return False
    return end_dt.day == calendar.monthrange(start_dt.year, start_dt.month)[1]


def _is_calendar_quarter(start_dt: datetime, end_dt: datetime) -> bool:
    if start_dt.day != 1 or start_dt.month not in (1, 4, 7, 10):
        return False
    last_month = start_dt.month + 2
    if end_dt.year != start_dt.year or end_dt.month != last_month:
        return False
    return end_dt.day == calendar.monthrange(end_dt.year, last_month)[1]


def _is_calendar_year(start_dt: datetime, end_dt: datetime) -> bool:
    return (start_dt.month, start_dt.day) == (1, 1) and (end_dt.year, end_dt.month, end_dt.day) == (start_dt.year, 12, 31)


def _grouped_time_period_label(tp_start: str, tp_end: Optional[str]) -> str:
    """Label for one bucket of a grouped/time-series chart.

    Previously hardcoded to "%Y-%m" for every bucket regardless of its real
    span, which collapsed e.g. 30 distinct single-day buckets onto 1-2 month
    labels -- a "last 30 days, daily" line chart rendered as if it had ~2
    data points instead of 30. A bucket that's a genuine, calendar-aligned
    month/quarter/year (start/end fall exactly on that period's boundaries)
    still gets the clean "%Y-%m" / "%Y-Qn" / "%Y" label those grains are
    meant to show; anything else (a single day, a week, or any other
    non-calendar-aligned span) gets full date precision so distinct buckets
    can never share a label.
    """
    try:
        start_dt = datetime.fromisoformat(tp_start)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date in grouped time period label: {tp_start!r}") from exc

    end_dt: Optional[datetime] = None
    if tp_end:
        try:
            end_dt = datetime.fromisoformat(tp_end)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO date in grouped time period label: {tp_end!r}") from exc

    if end_dt is not None:
        if _is_calendar_year(start_dt, end_dt):
            return start_dt.strftime("%Y")
        if _is_calendar_quarter(start_dt, end_dt):
            quarter = (start_dt.month - 1) // 3 + 1
            return f"{start_dt.year}-Q{quarter}"
        if _is_calendar_month(start_dt, end_dt):
            return start_dt.strftime("%Y-%m")

    return start_dt.strftime("%Y-%m-%d")


def merge_series_by_name(series: List[ChartSeries]) -> List[ChartSeries]:
    merged: Dict[str, ChartSeries] = {}
    ordered_names: List[str] = []

    for item in series:
        existing = merged.get(item.name)
        if existing is None:
            merged[item.name] = ChartSeries(name=item.name, data=list(item.data), color=item.color, style=item.style)
            ordered_names.append(item.name)
        else:
            existing.data.extend(item.data)

    return [merged[name] for name in ordered_names]


def _origin_label_from_kpi_group(kpi_group: Any) -> Optional[str]:
    origin = getattr(kpi_group, "data_origin", None)
    if origin is None:
        return None

    provider_id = getattr(origin, "provider_id", None)
    if isinstance(provider_id, int):
        return f"Provider {provider_id}"

    provider_group_id = getattr(origin, "provider_group_id", None)
    if isinstance(provider_group_id, int):
        return f"Group {provider_group_id}"

    custom_group_name = getattr(origin, "custom_group_name", None)
    if isinstance(custom_group_name, str) and custom_group_name.strip():
        return custom_group_name.strip()

    return None


def _distribution_points_from_backend(metric_code: str, edges: List[Any], case_counts: List[Any]) -> List[ChartPoint]:
    ranges = build_distribution_bin_ranges(edges)
    points: List[ChartPoint] = []
    for (start, end), frequency in zip(ranges, case_counts):
        points.append(
            ChartPoint(
                x=start,
                y=float(frequency),
                label=format_distribution_point_label(metric_code, start, end),
            )
        )
    return points


def _percent_values(percents: Optional[List[Any]], counts: List[Any]) -> List[float]:
    """Backend percents when they line up with the counts, else each count as a share of their total."""
    if isinstance(percents, list) and len(percents) == len(counts) and any(p is not None for p in percents):
        return [float(p) if isinstance(p, (int, float)) else 0.0 for p in percents]
    total = sum(float(c) for c in counts if isinstance(c, (int, float)))
    if total <= 0:
        return [0.0 for _ in counts]
    return [float(c) / total * 100.0 if isinstance(c, (int, float)) else 0.0 for c in counts]


def _has_no_answers(kpi1: Any) -> bool:
    """A row without cases, or without a case with a recorded answer, has no share."""
    cohort = getattr(kpi1, "cohort_size", None)
    return (isinstance(cohort, (int, float)) and cohort == 0) or _known_cases(kpi1) == 0


def _known_cases(kpi1: Any, index: int = 0) -> Optional[int]:
    """Cases with a recorded answer: one figure for the metric, or one per
    option where a case can have several options."""
    known = getattr(kpi1, "normalized_cohort_size", None) or []
    if not known:
        return None
    return known[index] if len(known) > 1 and index < len(known) else known[0]


def _share_of_known(count: float, known: Optional[int]) -> Optional[float]:
    """A share out of the cases with a recorded answer; none without any."""
    return count / float(known) * 100.0 if known else None


def _first_percent(kpi1: Any) -> Optional[float]:
    """Share for one grouped row: its first category (e.g. the yes of an
    Angels Awards metric) out of the cases with a recorded answer."""
    counts = getattr(kpi1, "case_count", None) or []
    if not counts or not isinstance(counts[0], (int, float)):
        return None
    return _share_of_known(float(counts[0]), _known_cases(kpi1))


def _is_yes_no_metric(metric_code: str) -> bool:
    return {"yes", "no"} <= set(get_enum_options(metric_code))


def _category_indices(
    metric_code: str,
    labels: List[str],
    include_no: bool,
) -> List[tuple[int, str]]:
    """Categories a grouped row of an Enum metric plots: the yes of a yes/no
    metric (and its no when asked for), every category of any other."""
    if not _is_yes_no_metric(metric_code):
        return [(index, str(label)) for index, label in enumerate(labels)]
    desired_keys = {"yes", "no"} if include_no else {"yes"}
    found: List[tuple[int, str, Optional[str]]] = [(index, str(label), get_enum_option_key(metric_code, str(label))) for index, label in enumerate(labels)]
    missing_keys = desired_keys - {key for _, _, key in found}
    if missing_keys:
        raise ValueError(f"Enum metric {metric_code} is missing recognized category labels: {sorted(missing_keys)}")
    return [(index, label) for index, label, key in found if key in desired_keys]


def _combine_options(
    metric_code: str,
    labels: List[str],
    case_counts: List[Any],
    known: Optional[int],
    combined: Sequence[str],
    language: str,
) -> tuple[List[str], List[Any]]:
    """The combined options as one category and every other option as a
    second: the first counts their cases together, the second the rest of the
    cases with a recorded answer."""
    keys = [get_enum_option_key(metric_code, label) for label in labels]
    missing = [key for key in combined if key not in keys]
    if missing:
        raise ValueError(f"Enum KPI payload for {metric_code} is missing the options {missing}.")
    if known is None:
        raise ValueError(f"Enum KPI payload for {metric_code} has no count of cases with a recorded answer.")
    chosen = sum(float(count) for key, count in zip(keys, case_counts) if key in combined and isinstance(count, (int, float)))
    name = ", ".join(get_enum_option_label(metric_code, key, language) or key for key in combined)
    return [name, chart_text("other", language)], [chosen, max(0.0, known - chosen)]


def _category_value(
    kpi1: Any,
    case_counts: List[Any],
    index: int,
    value_mode: str,
    derived_complement: bool,
) -> Optional[float]:
    if index >= len(case_counts) or not isinstance(case_counts[index], (int, float)):
        return None
    count = float(case_counts[index])
    if value_mode != "percent":
        return count
    # A derived category (a yes/no metric's no, combined options) is out of all answers.
    return _share_of_known(count, _known_cases(kpi1, 0 if derived_complement else index))


def _first_case_count(kpi1: Any) -> Optional[float]:
    counts = getattr(kpi1, "case_count", None) or []
    if not counts:
        return None
    try:
        return float(counts[0])
    except (TypeError, ValueError) as exc:
        raise ValueError("Grouped KPI case_count must provide a numeric first value") from exc


def _numeric_row_value(kpi1: Any, value_mode: str) -> Optional[float]:
    """One numeric row's y-value: the case count for "count", the share of
    cases for "percent", the first or third quartile for "q1" and "q3", else
    the mean or median asked for. A statistic the data API leaves out is
    missing, never another one in its place."""
    if value_mode == "count":
        return _first_case_count(kpi1)
    if value_mode == "percent":
        return _first_percent(kpi1)
    if value_mode in ("q1", "q3"):
        quartiles = getattr(kpi1, "quartiles", None) or []
        statistic = (quartiles[0] if value_mode == "q1" else quartiles[-1]) if quartiles else None
    else:
        statistic = kpi1.mean if value_mode == "mean" else kpi1.median
    return float(statistic) if isinstance(statistic, (int, float)) else None


def map_metrics_payload_to_series(
    metrics_payload: Dict[str, Any],
    label_parts: List[str],
    include_metric_alias: bool,
    group_by_field: Optional[str],
    add_time_period_labels: bool,
    scope_label: Optional[str] = None,
    batched_time_periods: Optional[List[Any]] = None,
    is_filter_grouped: bool = False,
    value_mode: str = "median",
    category_views: Optional[Dict[str, CategoryView]] = None,
    one_point_per_row: bool = False,
    *,
    language: str,
) -> List[ChartSeries]:
    series: List[ChartSeries] = []
    views = {code.strip().upper(): view for code, view in (category_views or {}).items()}

    for metric_name, metric in metrics_payload.items():
        for kpi_index, kpi in enumerate(metric.kpi_group):
            if getattr(kpi, "kpi1", None) is None:
                continue

            metric_code = _metric_code_from_alias(metric_name)
            is_enum = is_enum_metric(metric_code)
            view = views.get(metric_code) or CategoryView()
            metric_labels = getattr(metric, "labels", None)
            case_counts = kpi.kpi1.case_count or []
            derived_complement = False

            if is_enum and not metric_labels:
                metric_labels = get_enum_labels(metric_code)
                known = _known_cases(kpi.kpi1)
                if metric_labels and len(case_counts) == 1 and known is not None:
                    case_counts = [case_counts[0], known - case_counts[0]]
                    derived_complement = True

            if is_enum and metric_labels and view.combined:
                metric_labels, case_counts = _combine_options(metric_code, cast(List[str], metric_labels), case_counts, _known_cases(kpi.kpi1), view.combined, language)
                derived_complement = True
                categories = [(0, metric_labels[0])]
            elif is_enum and metric_labels:
                categories = _category_indices(metric_code, cast(List[str], metric_labels), view.include_no)
            else:
                categories = []

            def shown(label: str) -> str:
                # Combined options are already named.
                return label if view.combined else _option_name(metric_code, label, language)

            server_label = kpi.grouped_by.group_item_name if kpi.grouped_by else None
            origin_label = _origin_label_from_kpi_group(kpi)

            kpi2 = getattr(kpi, "kpi2", None)
            histogram = kpi2.d1 if kpi2 is not None else None
            if drawn_as_rows(group_by_field, add_time_period_labels, is_filter_grouped, one_point_per_row):
                x_value: str
                tp_start: Optional[str] = None
                tp_end: Optional[str] = None
                if kpi.time_period is not None:
                    tp_start = kpi.time_period.start_date
                    tp_end = kpi.time_period.end_date
                elif add_time_period_labels and batched_time_periods:
                    # kpi_index = list(metric.kpi_group).index(kpi)
                    if kpi_index < len(batched_time_periods):
                        tp = batched_time_periods[kpi_index]
                        tp_start = getattr(tp, "startDate", None) or getattr(tp, "start_date", None)
                        tp_end = getattr(tp, "endDate", None) or getattr(tp, "end_date", None)

                if add_time_period_labels and tp_start:
                    x_value = _grouped_time_period_label(str(tp_start), str(tp_end) if tp_end else None)
                elif server_label:
                    x_value = _group_name(group_by_field, server_label, language)
                else:
                    x_value = UNGROUPED_X

                if categories:
                    if len(case_counts) != len(metric_labels or []) and not (
                        not case_counts and add_time_period_labels and tp_start
                    ):
                        raise ValueError("Enum KPI payload has mismatched labels/caseCount lengths.")
                    for category_index, category_label in categories:
                        y_value = _category_value(
                            kpi.kpi1,
                            case_counts,
                            category_index,
                            value_mode,
                            derived_complement,
                        )
                        if y_value is None and not _has_no_answers(kpi.kpi1) and not (add_time_period_labels and tp_start):
                            raise ValueError("Grouped Enum KPI row is missing the requested category value.")

                        name_parts: List[str] = []
                        if include_metric_alias:
                            name_parts.append(metric_label_from_alias(metric_name, language))
                        name_parts.extend([part for part in label_parts if part])
                        if origin_label:
                            name_parts.append(origin_label)
                        if scope_label and scope_label not in name_parts:
                            name_parts.append(scope_label)
                        if not name_parts:
                            name_parts.append(metric_label_from_alias(metric_name, language))
                        if len(categories) > 1 or view.combined:
                            name_parts.append(shown(category_label))
                        series.append(
                            ChartSeries(
                                name=" — ".join(name_parts),
                                data=[ChartPoint(x=x_value, y=y_value, label=x_value)],
                            )
                        )
                    continue

                y_value = _numeric_row_value(kpi.kpi1, value_mode)

                # A row without cases has no mean or median: a gap, not a zero.
                # Explicit time buckets are kept as missing points too.
                if y_value is None and _first_case_count(kpi.kpi1) != 0 and not (add_time_period_labels and tp_start):
                    raise ValueError("Grouped KPI row is missing numeric y-value (median/mean/case_count[0]).")

                name_parts: List[str] = []
                if include_metric_alias:
                    name_parts.append(metric_label_from_alias(metric_name, language))
                name_parts.extend([part for part in label_parts if part])
                if origin_label:
                    name_parts.append(origin_label)
                if scope_label and scope_label not in name_parts:
                    name_parts.append(scope_label)
                if not name_parts:
                    name_parts.append(metric_label_from_alias(metric_name, language))
                series_name = " — ".join(name_parts)
                series.append(
                    ChartSeries(
                        name=series_name,
                        data=[ChartPoint(x=x_value, y=y_value, label=x_value)],
                    )
                )
                continue

            if not metric_labels and not histogram and len(case_counts) == 1 and _known_cases(kpi.kpi1) is not None:
                # Boolean-shaped Enum metric (e.g. WAKEUP_STROKE): backend returns a single
                # caseCount (the "true"/first-category count) with no labels array. Fall back
                # to the SSOT's own category labels and derive the complement count.
                ssot_labels = get_enum_labels(metric_code)
                if ssot_labels and len(ssot_labels) >= 2:
                    metric_labels = ssot_labels[:2]
                    case_counts = [case_counts[0], cast(int, _known_cases(kpi.kpi1)) - case_counts[0]]
                    derived_complement = True

            if not histogram and not metric_labels:
                raise ValueError("Distribution KPI payload is missing d1 histogram/series data.")

            parts: List[str] = []
            if include_metric_alias:
                parts.append(metric_label_from_alias(metric_name, language))
            parts.extend([part for part in label_parts if part])
            if origin_label:
                parts.append(origin_label)
            if server_label:
                parts.append(_group_name(group_by_field, server_label, language))
            if scope_label and scope_label not in parts:
                parts.append(scope_label)

            if add_time_period_labels and kpi.time_period is not None:
                start = kpi.time_period.start_date
                end = kpi.time_period.end_date
                if isinstance(start, str) and isinstance(end, str):
                    parts.append(range_text(start, end, language))
                elif isinstance(start, str):
                    parts.append(start)
                elif isinstance(end, str):
                    parts.append(end)

            series_name = " — ".join(parts) if parts else metric_label_from_alias(metric_name, language)

            if histogram:
                bin_values: List[Any] = list(histogram.case_count)
                if value_mode == "percent":
                    bin_values = _percent_values(getattr(histogram, "percents", None), bin_values)
                points = _distribution_points_from_backend(metric_code, histogram.edges, bin_values)
            else:
                # Categorical (Enum) metric: labels and caseCount are parallel arrays,
                # one entry per category (e.g. male/female/unknown), not a numeric histogram.
                if len(case_counts) != len(metric_labels or []):
                    raise ValueError("Categorical KPI payload has mismatched labels/caseCount lengths.")
                category_values: List[Any] = list(case_counts)
                if is_angels_awards_metric(metric_code):
                    points = [
                        ChartPoint(
                            x=shown(category_label),
                            y=_category_value(
                                kpi.kpi1,
                                case_counts,
                                category_index,
                                value_mode,
                                derived_complement,
                            ),
                        )
                        for category_index, category_label in categories
                    ]
                elif value_mode == "percent":
                    points = [
                        ChartPoint(x=shown(label), y=_category_value(kpi.kpi1, case_counts, index, value_mode, derived_complement))
                        for index, label in enumerate(cast(List[str], metric_labels))
                    ]
                else:
                    points = [ChartPoint(x=shown(label), y=float(count)) for label, count in zip(cast(List[str], metric_labels), category_values)]

            series.append(
                ChartSeries(
                    name=series_name,
                    data=points,
                )
            )

    return series
