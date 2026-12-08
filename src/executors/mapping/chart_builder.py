from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, List, Optional, cast

from src.domain.dto.charts import BarChart, ChartDTO, LineChart, union
from src.domain.dto.charts.box import BoxEntry, BoxPlot
from src.domain.dto.charts.histogram import Histogram, HistogramBin
from src.domain.dto.charts.pie import PieChart, PieSlice
from src.domain.dto.charts.radar import RadarChart
from src.domain.dto.charts.scatter import ScatterPlot
from src.domain.dto.charts.types import ChartAxis, ChartMetadata, ChartMetric, ChartPoint, ChartSeries, ChartType
from src.domain.dto.charts.waterfall import WaterfallChart, WaterfallStep
from src.domain.langchain import schema as S
from src.domain.langchain.schema import (
    GroupByAge,
    GroupByCanonicalField,
    GroupByNIHSS,
    GroupBySex,
    GroupByStrokeType,
    GroupByTime,
)
from src.executors.mapping.series_mapper import UNGROUPED_X, _grouped_time_period_label
from src.executors.planning.metric_request_factory import numeric_request_bounds
from src.executors.planning.query_compiler import Dimension
from src.executors.planning.ssot_metric_defaults import (
    build_distribution_bin_ranges,
    is_angels_awards_metric,
    is_enum_metric,
)
from src.shared.ssot_loader import (
    get_canonical_display_name,
    get_enum_option_label,
    get_metric_display_name,
    get_metric_metadata,
    get_operator_symbol,
)

logger = logging.getLogger(__name__)
_METRIC_METADATA = get_metric_metadata()


@dataclass(frozen=True)
class NumericTailTrimResult:
    series: List[ChartSeries]
    dropped_series_names: List[str]
    histogram_original_bin_count: Optional[int]
    histogram_original_bin_width: Optional[float]


def _coerce_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected numeric chart value, got {value!r}") from exc


def _histogram_bin_width_from_points(points: List[Any]) -> float:
    ranges = build_distribution_bin_ranges([point.x for point in points])
    if not ranges:
        return 0.0
    start, end = ranges[-1]
    return max(0.0, end - start)


def _trim_zero_edge_points(points: List[ChartPoint]) -> List[ChartPoint]:
    start_index = 0
    end_index = len(points) - 1

    # A point without a value (no cases) is an empty edge like a zero.
    while start_index <= end_index:
        y_value = points[start_index].y
        if y_value is not None and _coerce_float(y_value) != 0.0:
            break
        start_index += 1

    while end_index >= start_index:
        y_value = points[end_index].y
        if y_value is not None and _coerce_float(y_value) != 0.0:
            break
        end_index -= 1

    return points[start_index : end_index + 1]


def trim_numeric_chart_zero_tails(
    plan_chart: S.ChartSpec,
    dimensions: List[Dimension],
    series: List[ChartSeries],
) -> NumericTailTrimResult:
    chart_type_upper = (plan_chart.chart_type or "").upper()
    should_trim = chart_type_upper == ChartType.HISTOGRAM.value or _uses_distribution_axes(
        chart_type_upper=chart_type_upper,
        dimensions=dimensions,
        series=series,
    )
    if not should_trim:
        return NumericTailTrimResult(
            series=series,
            dropped_series_names=[],
            histogram_original_bin_count=None,
            histogram_original_bin_width=None,
        )

    histogram_original_bin_count = len(series[0].data) if chart_type_upper == ChartType.HISTOGRAM.value and series else None
    histogram_original_bin_width = _histogram_bin_width_from_points(series[0].data) if chart_type_upper == ChartType.HISTOGRAM.value and series else None
    trimmed_series: List[ChartSeries] = []
    dropped_series_names: List[str] = []

    for chart_series in series:
        trimmed_points = _trim_zero_edge_points(chart_series.data)
        if not trimmed_points:
            dropped_series_names.append(chart_series.name)
            continue
        trimmed_series.append(
            ChartSeries(
                name=chart_series.name,
                data=trimmed_points,
                color=chart_series.color,
                style=chart_series.style,
            )
        )

    return NumericTailTrimResult(
        series=trimmed_series,
        dropped_series_names=dropped_series_names,
        histogram_original_bin_count=histogram_original_bin_count,
        histogram_original_bin_width=histogram_original_bin_width,
    )


def _dimension_label(dimension: Dimension) -> Optional[str]:
    if isinstance(dimension.spec, GroupByTime):
        grain = getattr(dimension.spec, "grain", None)
        return str(grain or "time").lower()
    if isinstance(dimension.spec, GroupBySex):
        return get_canonical_display_name("SEX_TYPE")
    if isinstance(dimension.spec, GroupByStrokeType):
        return get_canonical_display_name("STROKE_TYPE")
    if isinstance(dimension.spec, GroupByNIHSS):
        return get_canonical_display_name("ADMISSION_NIHSS")
    if isinstance(dimension.spec, GroupByAge):
        return get_canonical_display_name("AGE")
    if isinstance(dimension.spec, GroupByCanonicalField):
        field = getattr(dimension.spec, "field", "")
        return get_canonical_display_name(str(field))
    return None


def _normalize_title_token(value: str) -> str:
    return (value or "").strip().replace("_", " ").lower()


def _metric_codes(plan_chart: S.ChartSpec) -> List[str]:
    out: List[str] = []
    for metric in plan_chart.metrics:
        code = (metric.metric or "").strip().upper()
        if code and code not in out:
            out.append(code)
    return out


def _chart_metrics(plan_chart: S.ChartSpec) -> List[ChartMetric]:
    out: List[ChartMetric] = []
    for metric in plan_chart.metrics:
        entry = ChartMetric(metric=(metric.metric or "").strip().upper(), categories=list(metric.categories or []))
        if entry.metric and entry not in out:
            out.append(entry)
    return out


def _angels_awards_for_chart(plan_chart: S.ChartSpec) -> Optional[dict[str, dict[str, Any]]]:
    """Per AA metric, each award level's requirement: {"min_percent": n} or {"required": True}."""
    awards_by_metric: dict[str, dict[str, Any]] = {}
    for metric_code in _metric_codes(plan_chart):
        if not is_angels_awards_metric(metric_code):
            continue
        metric_metadata = _METRIC_METADATA.get(metric_code)
        if not isinstance(metric_metadata, dict):
            continue
        awards_any = metric_metadata.get("angels_awards")
        if not isinstance(awards_any, dict):
            continue
        awards = cast(dict[str, Any], awards_any)
        thresholds: dict[str, Any] = {}
        for tier in ("gold", "platinum", "diamond"):
            requirement = awards.get(tier)
            if not isinstance(requirement, dict):
                continue
            min_percent = cast(dict[str, Any], requirement).get("min_percent")
            if isinstance(min_percent, (int, float)) and not isinstance(min_percent, bool):
                thresholds[tier] = {"min_percent": min_percent}
            elif cast(dict[str, Any], requirement).get("required") is True:
                thresholds[tier] = {"required": True}
        if thresholds:
            awards_by_metric[metric_code] = thresholds
    return awards_by_metric or None


def _format_operator(value: str) -> str:
    return get_operator_symbol(value)


def format_filter_text(filter_node: Optional[Any], include_date: bool = True) -> str:
    if filter_node is None:
        return "all patients"

    def render(node: Any) -> str:
        if isinstance(node, S.AndFilter):
            children = getattr(node, "and_", []) or []
            parts = [render(child) for child in children]
            parts = [part for part in parts if part]
            return " and ".join(parts)
        if isinstance(node, S.OrFilter):
            children = getattr(node, "or_", []) or []
            parts = [render(child) for child in children]
            parts = [part for part in parts if part]
            return " or ".join(parts)
        if isinstance(node, S.NotFilter):
            inner = render(getattr(node, "not_", None))
            return f"not ({inner})" if inner else ""
        if isinstance(node, S.DateFilter):
            if not include_date:
                return ""
            operator = get_operator_symbol(str(getattr(node, "operator", "")))
            value = str(getattr(node, "value", ""))
            return f"discharge date {operator} {value}"
        if isinstance(node, S.AgeFilter):
            operator = get_operator_symbol(str(getattr(node, "operator", "")))
            value = getattr(node, "value", "")
            return f"age {operator} {value:g}" if isinstance(value, (int, float)) else f"age {operator} {value}"
        if isinstance(node, S.NIHSSFilter):
            operator = get_operator_symbol(str(getattr(node, "operator", "")))
            value = getattr(node, "value", "")
            return f"nihss {operator} {value:g}" if isinstance(value, (int, float)) else f"nihss {operator} {value}"
        if isinstance(node, S.SexFilter):
            return f"sex = {_normalize_title_token(str(getattr(node, 'value', '')))}"
        if isinstance(node, S.StrokeFilter):
            return f"stroke type = {_normalize_title_token(str(getattr(node, 'value', '')))}"
        if isinstance(node, S.BooleanFilter):
            boolean_type = str(getattr(node, "boolean_type", ""))
            field_label = _normalize_title_token(get_canonical_display_name(boolean_type))
            return f"{field_label} = {'yes' if bool(getattr(node, 'value', False)) else 'no'}"
        return ""

    rendered = render(filter_node).strip()
    return rendered or "all patients"


def _format_iso_date(value: str) -> str:
    token = (value or "").strip()
    if not token:
        return ""
    candidate = token.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(candidate)
        return parsed.date().isoformat()
    except ValueError:
        return token.split("T", 1)[0]


def _parse_iso_date(value: str) -> Optional[datetime]:
    token = (value or "").strip()
    if not token:
        return None
    try:
        return datetime.fromisoformat(token.replace("Z", "+00:00"))
    except ValueError:
        return None


def _sample_period(filter_node: Optional[Any]) -> Optional[str]:
    if filter_node is None:
        return None

    date_constraints: List[tuple[str, str]] = []
    ambiguous = False

    def walk(node: Any, inside_or: bool = False) -> None:
        nonlocal ambiguous
        if node is None or ambiguous:
            return
        if isinstance(node, S.DateFilter):
            if inside_or:
                ambiguous = True
                return
            op = str(getattr(node, "operator", "")).upper()
            value = str(getattr(node, "value", "")).strip()
            if op and value:
                date_constraints.append((op, value))
            return
        if isinstance(node, S.AndFilter):
            for child in getattr(node, "and_", []) or []:
                walk(child, inside_or)
            return
        if isinstance(node, S.OrFilter):
            for child in getattr(node, "or_", []) or []:
                walk(child, True)
            return
        if isinstance(node, S.NotFilter):
            ambiguous = True

    walk(filter_node)
    if ambiguous or not date_constraints:
        return None

    start: Optional[datetime] = None
    end: Optional[datetime] = None
    start_text: Optional[str] = None
    end_text: Optional[str] = None

    for op, raw in date_constraints:
        parsed = _parse_iso_date(raw)
        shown = _format_iso_date(raw)
        if parsed is None:
            continue

        if op in {"GE", "GT"}:
            if start is None or parsed > start:
                start = parsed
                start_text = shown
        elif op in {"LE", "LT"}:
            if end is None or parsed < end:
                end = parsed
                end_text = shown
        elif op == "EQ":
            start = parsed
            end = parsed
            start_text = shown
            end_text = shown

    if start_text and end_text:
        if start_text == end_text:
            return start_text
        return f"{start_text} to {end_text}"
    if start_text:
        return f"{start_text} onward"
    if end_text:
        return f"up to {end_text}"
    return None


def _metric_unit(metric_code: str) -> Optional[str]:
    metadata = _METRIC_METADATA.get((metric_code or "").upper()) or {}
    unit_any = metadata.get("unit")
    if isinstance(unit_any, str) and unit_any.strip():
        return unit_any.strip()

    numeric_any = metadata.get("numeric")
    if isinstance(numeric_any, dict):
        numeric_dict = cast(dict[str, Any], numeric_any)
        nested_unit = numeric_dict.get("unit")
        if isinstance(nested_unit, str) and nested_unit.strip():
            return nested_unit.strip()

    return None


def _title_case_token(value: str) -> str:
    token = (value or "").strip()
    if not token:
        return ""
    if token.isupper() and len(token) <= 5:
        return token
    return token[:1].upper() + token[1:].lower()


def _axis_label_for_dimension(dimension: Dimension) -> str:
    if isinstance(dimension.spec, GroupByTime):
        grain = str(getattr(dimension.spec, "grain", "TIME") or "TIME").strip().upper()
        label_map = {
            "DAY": "Day",
            "WEEK": "Week",
            "BIWEEK": "Biweek",
            "MONTH": "Month",
            "QUARTER": "Quarter",
            "YEAR": "Year",
        }
        return label_map.get(grain, _title_case_token(grain))
    if isinstance(dimension.spec, GroupBySex):
        return get_canonical_display_name("SEX_TYPE")
    if isinstance(dimension.spec, GroupByStrokeType):
        return get_canonical_display_name("STROKE_TYPE")
    if isinstance(dimension.spec, GroupByNIHSS):
        return get_canonical_display_name("ADMISSION_NIHSS")
    if isinstance(dimension.spec, GroupByAge):
        return get_canonical_display_name("AGE")
    if isinstance(dimension.spec, GroupByCanonicalField):
        field = str(getattr(dimension.spec, "field", "") or "").strip().upper()
        return get_canonical_display_name(field) if field else "Category"
    return "Category"


def _axis_type_for_dimension(dimension: Dimension) -> ChartAxis.AxisType:
    if isinstance(dimension.spec, GroupByTime):
        return ChartAxis.AxisType.TIME
    return ChartAxis.AxisType.CATEGORY


def _primary_dimension_for_axes(dimensions: List[Dimension]) -> Optional[Dimension]:
    for dimension in dimensions:
        if isinstance(dimension.spec, GroupByTime):
            return dimension
    return dimensions[0] if dimensions else None


def _metric_value_axis_label(plan_chart: S.ChartSpec) -> str:
    metric_codes = _metric_codes(plan_chart)
    if len(metric_codes) != 1:
        return "Metric Value"

    metric_code = metric_codes[0]
    display = get_metric_display_name(metric_code)
    unit = _metric_unit(metric_code)
    return f"{display} ({unit})" if unit else display


def _is_percent_measure(plan_chart: S.ChartSpec) -> bool:
    return _plotted_measure(plan_chart) == "RATE"


def _plotted_measure(plan_chart: S.ChartSpec) -> Optional[str]:
    semantics = getattr(plan_chart, "semantics", None)
    measure = getattr(semantics, "measure", None) if semantics is not None else None
    measure_type = str(getattr(measure, "type", "") or "").upper()
    return measure_type or None


def _is_count_measure(plan_chart: S.ChartSpec) -> bool:
    return _plotted_measure(plan_chart) == "COUNT"


def _plotted_statistic(plan_chart: S.ChartSpec) -> str:
    """The statistic a grouped numeric chart plots: the mean for measure MEAN, else the median."""
    return "Mean" if _plotted_measure(plan_chart) == "MEAN" else "Median"


def _cases_axis_label(plan_chart: S.ChartSpec) -> str:
    return "Share of cases (%)" if _is_percent_measure(plan_chart) else "Cases"


def _uses_distribution_axes(
    chart_type_upper: str,
    dimensions: List[Dimension],
    series: List[ChartSeries],
) -> bool:
    if chart_type_upper == ChartType.HISTOGRAM.value:
        return True

    if chart_type_upper not in {ChartType.BAR.value, ChartType.LINE.value} or dimensions:
        return False

    has_points = False
    for item in series:
        for point in item.data:
            has_points = True
            if not isinstance(point.x, (int, float)) or not isinstance(point.y, (int, float)):
                return False

    return has_points


def _derive_axes_from_dimensions(
    plan_chart: S.ChartSpec,
    dimensions: List[Dimension],
    chart_type_upper: str,
    series: List[ChartSeries],
) -> tuple[Optional[ChartAxis], Optional[ChartAxis]]:
    if chart_type_upper in {ChartType.PIE.value, ChartType.RADAR.value}:
        return None, None

    if _uses_distribution_axes(chart_type_upper, dimensions, series):
        x_axis = ChartAxis(
            label=_metric_value_axis_label(plan_chart),
            type=ChartAxis.AxisType.LINEAR,
        )
        y_axis = ChartAxis(label=_cases_axis_label(plan_chart), type=ChartAxis.AxisType.LINEAR)
        return x_axis, y_axis

    primary = _primary_dimension_for_axes(dimensions)
    if primary is not None:
        x_axis = ChartAxis(
            label=_axis_label_for_dimension(primary),
            type=_axis_type_for_dimension(primary),
        )
    else:
        x_axis = ChartAxis(label="Category", type=ChartAxis.AxisType.CATEGORY)

    if chart_type_upper == ChartType.BOX.value:
        y_axis_label = _metric_value_axis_label(plan_chart)
    elif chart_type_upper == ChartType.HISTOGRAM.value:
        y_axis_label = _cases_axis_label(plan_chart)
    elif _is_percent_measure(plan_chart):
        y_axis_label = "Share of cases (%)"
    elif _is_count_measure(plan_chart) or any(is_enum_metric(code) for code in _metric_codes(plan_chart)):
        y_axis_label = "Cases"
    else:
        y_axis_label = f"{_plotted_statistic(plan_chart)} {_metric_value_axis_label(plan_chart)}"

    y_axis = ChartAxis(label=y_axis_label, type=ChartAxis.AxisType.LINEAR)
    return x_axis, y_axis


def _fetched_value_range(plan_chart: S.ChartSpec) -> Optional[str]:
    """The range the metric calculator was asked for, not the bins left after
    tail trimming: a chart whose first bin starts at 30 was still fetched
    over 0 to 520, and that is the fact the title should carry."""
    metric_codes = _metric_codes(plan_chart)
    if len(metric_codes) != 1 or is_enum_metric(metric_codes[0]):
        return None
    try:
        lower, upper = numeric_request_bounds(plan_chart, metric_codes[0])
    except Exception:
        return None
    unit = _metric_unit(metric_codes[0])
    text = f"{lower:g} to {upper:g}"
    return f"{text} {unit}" if unit else text


def _derive_title(
    plan_chart: S.ChartSpec,
    dimensions: List[Dimension],
    sampled_period_override: Optional[str] = None,
    value_range: Optional[str] = None,
    is_distribution: bool = False,
) -> str:
    """Title parts, in order: what is shown, the value range it covers (for
    distributions), the sampled period, and any filters, comma separated.
    Each part only appears when it carries information, so the plain case
    reads "Door to needle distribution, 30 to 290 minutes, 2024-10-02 to
    2026-10-02" and a filtered split reads "Door to needle by sex, 2024-10-02
    to 2026-10-02, filtered by stroke type = ischemic".
    """
    names: List[str] = []
    for metric in plan_chart.metrics:
        code = (metric.metric or "").strip().upper()
        name = _normalize_title_token(get_metric_display_name(code))
        if name and metric.categories:
            name += " (" + ", ".join(get_enum_option_label(code, key) or key for key in metric.categories) + ")"
        if name and name not in names:
            names.append(name)
    subject = " and ".join(names) if names else _normalize_title_token(get_metric_display_name(plan_chart.chart_type or "CHART"))

    time_dim: Optional[Dimension] = next((d for d in dimensions if isinstance(d.spec, GroupByTime)), None)
    split_labels: List[str] = []
    for dimension in dimensions:
        if dimension is time_dim:
            continue
        label = _dimension_label(dimension)
        token = _normalize_title_token(label) if label else ""
        if token and token not in split_labels:
            split_labels.append(token)

    explicit_periods = list(getattr(time_dim.spec, "periods", None) or []) if time_dim is not None else []
    if is_distribution and not dimensions:
        subject += " distribution"
    if explicit_periods:
        subject += " for " + ", ".join(_grouped_time_period_label(p.start_date, p.end_date) for p in explicit_periods)
    elif time_dim is not None:
        subject += f" per {_normalize_title_token(_dimension_label(time_dim) or 'period')}"
    if split_labels:
        subject += " by " + " and ".join(split_labels)

    parts: List[str] = [subject[:1].upper() + subject[1:]]
    if value_range:
        parts.append(value_range)

    filters_node = cast(Any, getattr(plan_chart, "filters", None))
    # Explicit periods are already spelled out in the subject; the sampled
    # span would only suggest a continuous range that was never requested.
    sampled_period = None if explicit_periods else (sampled_period_override or _sample_period(filters_node))
    if sampled_period:
        parts.append(sampled_period)
    filters_part = format_filter_text(filters_node, include_date=sampled_period is None and not explicit_periods)
    if filters_part and filters_part != "all patients":
        parts.append(f"filtered by {filters_part}")
    return ", ".join(parts)


def _boxes(medians: List[ChartSeries], quartiles: Optional[tuple[List[ChartSeries], List[ChartSeries]]]) -> List[BoxEntry]:
    """One box per row with cases: its median and the quartiles of the same
    row, named by its series when there are several, and by its group or
    period."""
    q1_series, q3_series = quartiles or ([], [])
    q1 = {(s.name, str(p.x)): p.y for s in q1_series for p in s.data}
    q3 = {(s.name, str(p.x)): p.y for s in q3_series for p in s.data}
    boxes: List[BoxEntry] = []
    for s in medians:
        for p in s.data:
            key = (s.name, str(p.x))
            low, high = q1.get(key), q3.get(key)
            if p.y is None or low is None or high is None:
                continue
            parts = [s.name] if len(medians) > 1 else []
            if p.x != UNGROUPED_X:
                parts.append(str(p.x))
            boxes.append(BoxEntry(name=" — ".join(parts) or s.name, q1=_coerce_float(low), median=_coerce_float(p.y), q3=_coerce_float(high)))
    return boxes


def build_chart_dto(
    plan_chart: S.ChartSpec,
    dimensions: List[Dimension],
    series: List[ChartSeries],
    derived_axes: Optional[tuple[ChartAxis, ChartAxis]],
    sampled_period_override: Optional[str] = None,
    histogram_original_bin_count: Optional[int] = None,
    histogram_original_bin_width: Optional[float] = None,
    apply_numeric_tail_trim: bool = True,
    box_quartiles: Optional[tuple[List[ChartSeries], List[ChartSeries]]] = None,
) -> ChartDTO:
    chart_type_upper = (plan_chart.chart_type or "").upper()

    series_to_render = series
    if apply_numeric_tail_trim:
        trim_result = trim_numeric_chart_zero_tails(plan_chart=plan_chart, dimensions=dimensions, series=series)
        series_to_render = trim_result.series
        if histogram_original_bin_count is None:
            histogram_original_bin_count = trim_result.histogram_original_bin_count
        if histogram_original_bin_width is None:
            histogram_original_bin_width = trim_result.histogram_original_bin_width

    x_axis: Optional[ChartAxis] = None
    y_axis: Optional[ChartAxis] = None
    if derived_axes is not None:
        x_axis, y_axis = derived_axes
    else:
        x_axis, y_axis = _derive_axes_from_dimensions(
            plan_chart=plan_chart,
            dimensions=dimensions,
            chart_type_upper=chart_type_upper,
            series=series_to_render,
        )

    value_range: Optional[str] = None
    if _uses_distribution_axes(chart_type_upper, dimensions, series_to_render):
        value_range = _fetched_value_range(plan_chart)
    title_text = _derive_title(
        plan_chart,
        dimensions,
        sampled_period_override=sampled_period_override,
        value_range=value_range,
        is_distribution=value_range is not None,
    )

    metadata = ChartMetadata(
        title=title_text,
        x_axis=x_axis,
        y_axis=y_axis,
        angels_awards=_angels_awards_for_chart(plan_chart),
        metrics=_chart_metrics(plan_chart),
        statistic=_plotted_measure(plan_chart),
    )

    if chart_type_upper == ChartType.LINE.value:
        has_time_grouping = any(isinstance(dimension.spec, GroupByTime) for dimension in dimensions)
        return LineChart(metadata=metadata, series=series_to_render, smooth=not has_time_grouping)
    if chart_type_upper == ChartType.BAR.value:
        return BarChart(metadata=metadata, series=series_to_render)
    if chart_type_upper == ChartType.SCATTER.value:
        return ScatterPlot(metadata=metadata, series=series_to_render)
    if chart_type_upper == ChartType.AREA.value:
        return union.AreaChart(metadata=metadata, series=series_to_render)
    if chart_type_upper == ChartType.RADAR.value:
        axis_labels: List[str] = []
        for s in series_to_render:
            for p in s.data:
                x_label = str(p.x)
                if x_label not in axis_labels:
                    axis_labels.append(x_label)
        return RadarChart(metadata=metadata, series=series_to_render, axes=axis_labels)
    if chart_type_upper in {ChartType.PIE.value, ChartType.WATERFALL.value, ChartType.HISTOGRAM.value} and len(series_to_render) > 1:
        raise ValueError(f"A {chart_type_upper} chart draws one series, not {len(series_to_render)}.")
    if chart_type_upper == ChartType.PIE.value:
        source = series_to_render[0].data if series_to_render else []
        return PieChart(metadata=metadata, data=[PieSlice(label=str(p.x), value=_coerce_float(p.y)) for p in source if p.y is not None])
    if chart_type_upper == ChartType.WATERFALL.value:
        steps: List[WaterfallStep] = []
        source = series_to_render[0].data if series_to_render else []
        for p in source:
            if p.y is None:
                continue
            y = _coerce_float(p.y)
            steps.append(WaterfallStep(label=str(p.x), value=y, is_positive=y >= 0))
        return WaterfallChart(metadata=metadata, data=steps)
    if chart_type_upper == ChartType.HISTOGRAM.value:
        bins: List[HistogramBin] = []
        source = series_to_render[0].data if series_to_render else []
        original_bin_count = histogram_original_bin_count if histogram_original_bin_count is not None else len(source)
        inferred_width: Optional[float] = None
        if source:
            inferred_width = histogram_original_bin_width
            if inferred_width is None:
                inferred_width = _histogram_bin_width_from_points(source)

            if len(source) == 1 and source[0].y is not None:
                point = source[0]
                range_start, range_end = build_distribution_bin_ranges([point.x])[0]
                if inferred_width > 0.0:
                    range_end = range_start + inferred_width
                bins.append(
                    HistogramBin(
                        range_start=range_start,
                        range_end=range_end,
                        frequency=_coerce_float(point.y),
                    )
                )
            else:
                ranges = build_distribution_bin_ranges([point.x for point in source])
                for point, (start, end) in zip(source, ranges):
                    if point.y is not None:
                        bins.append(HistogramBin(range_start=start, range_end=end, frequency=_coerce_float(point.y)))
        return Histogram(
            metadata=metadata,
            data=bins,
            bin_count=max(1, original_bin_count),
            bin_width=inferred_width if source else None,
        )
    if chart_type_upper == ChartType.BOX.value:
        return BoxPlot(metadata=metadata, data=_boxes(series_to_render, box_quartiles))

    raise ValueError(f"Unsupported chart type for DTO mapping: {plan_chart.chart_type}")
