from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Set, Union, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.domain.graphql.ssot_enums import (
    BooleanPropertyType as BooleanType,
)
from src.domain.graphql.ssot_enums import (
    GroupByType as CanonicalGroupByField,
)
from src.domain.graphql.ssot_enums import (
    MetricType,
    SexType,
    StrokeType,
)
from src.domain.graphql.ssot_enums import (
    Operator as OperatorType,
)
from src.shared.ssot_loader import get_enum_options, get_metric_data_type, get_ssot_items, is_multiple_choice, resolve_metric


def _deep_freeze(value: Any) -> Any:
    """Recursively convert dict/list/set structures into hashable tuples.

    Ensures a stable, order-independent representation for dictionaries by
    sorting keys, while preserving list order (which aligns with equality semantics).
    """
    if isinstance(value, dict):
        mapping: Dict[str, Any] = cast(Dict[str, Any], value)
        return tuple((k, _deep_freeze(v)) for k, v in sorted(mapping.items(), key=lambda kv: kv[0]))
    if isinstance(value, list):
        seq: List[Any] = cast(List[Any], value)
        return tuple(_deep_freeze(v) for v in seq)
    if isinstance(value, set):
        s: set[Any] = cast(set[Any], value)
        return tuple(sorted((_deep_freeze(v) for v in s), key=lambda x: str(x)))
    return value


class HashableBaseModel(BaseModel):
    """BaseModel with a content-derived hash compatible with Pydantic equality.

    - Does not freeze/lock instances (avoids breaking existing mutations).
    - Hash is computed from a normalized dump of the model (mode='json').
    """

    def __hash__(self) -> int:  # type: ignore[override]
        data = self.model_dump(mode="json")
        return hash(_deep_freeze(data))


def _enum_allowed_values(enum_cls: Any) -> Set[str]:
    """Return a set of canonical string values for a dynamic Enum.

    Works with str-subclass Enums created via SSOT loader; avoids EnumMeta __contains__ pitfalls.
    """
    try:
        members = list(enum_cls)
    except Exception:
        return set()

    allowed_values: Set[str] = set()
    for member in members:
        allowed_values.add(str(getattr(member, "value", member)))
    return allowed_values


def _allowed(values: Any, **kwargs: Any) -> Any:
    """A field whose validator accepts only `values`; the JSON schema lists them."""
    return Field(json_schema_extra={"enum": sorted(values)}, **kwargs)


def _metric_code(value: str) -> str:
    """The MetricType code for a metric given as its code or as an SSOT synonym."""
    allowed_values = _enum_allowed_values(MetricType)
    code = value.strip().upper()
    if code in allowed_values:
        return code
    resolved = resolve_metric(value)
    if resolved in allowed_values:
        return cast(str, resolved)
    raise ValueError(f"{value} is not a valid MetricType. Allowed: {sorted(allowed_values)}")


def _extract_canonical(entry: Any) -> Optional[str]:
    if isinstance(entry, dict):
        cast_entry: Dict[str, Any] = cast(Dict[str, Any], entry)
        val = cast_entry.get("canonical")
        if isinstance(val, str):
            return val
    return None


def _load_chart_or_test_enum(filename: str) -> List[str]:
    path = Path(__file__).resolve().parents[2] / "shared" / "SSOT" / filename
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        raw_any: Any = yaml.safe_load(f)
    if not isinstance(raw_any, list):
        return []
    out: List[str] = []
    for entry in cast(List[Any], raw_any):
        canonical = _extract_canonical(entry)
        if canonical:
            out.append(canonical)
    return out


ChartType = _load_chart_or_test_enum("ChartType.yml")
StatisticalTestType = _load_chart_or_test_enum("StatisticalTestType.yml")


class PlanModel(BaseModel):
    """A part of the plan. A field it doesn't have is an error: ignored, a
    filter written one level too deep would leave the chart of everyone."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class AgeFilter(PlanModel):
    """
    Filter for patient age using an operator and a numeric value.

    Attributes:
        operator: The comparison operator (e.g., 'GE', 'LE', etc.), must be in OperatorType.
        value: The age value to compare (float).
    """

    operator: str = _allowed(_enum_allowed_values(OperatorType))
    type: Literal["AgeFilter"] = "AgeFilter"
    value: float

    @field_validator("operator")
    def validate_operator_type(cls, v: str) -> str:
        v_norm = v.upper()
        allowed = _enum_allowed_values(OperatorType)
        if v_norm not in allowed:
            raise ValueError(f"{v} is not a valid OperatorType. Allowed: {sorted(allowed)}")
        return v_norm


class NIHSSFilter(PlanModel):
    """
    Filter for NIHSS score using an operator and a numeric value.

    Attributes:
        operator: The comparison operator (e.g., 'GE', 'LE', etc.), must be in OperatorType.
        value: The NIHSS score to compare (float).
    """

    operator: str = _allowed(_enum_allowed_values(OperatorType))
    type: Literal["NIHSSFilter"] = "NIHSSFilter"
    value: float = Field(json_schema_extra={"x-planner-type": "number, the NIHSS at admission"})

    @field_validator("operator")
    def validate_operator_type(cls, v: str) -> str:
        v_norm = v.upper()
        allowed = _enum_allowed_values(OperatorType)
        if v_norm not in allowed:
            raise ValueError(f"{v} is not a valid OperatorType. Allowed: {sorted(allowed)}")
        return v_norm


class AndFilter(PlanModel):
    """
    Logical AND of multiple filter nodes.

    Attributes:
        and_: List of filter nodes to combine with AND logic.
    """

    type: Literal["AndFilter"] = "AndFilter"
    and_: List["FilterNode"] = Field(min_length=1)


class OrFilter(PlanModel):
    """
    Logical OR of multiple filter nodes.

    Attributes:
        or_: List of filter nodes to combine with OR logic.
    """

    type: Literal["OrFilter"] = "OrFilter"
    or_: List["FilterNode"] = Field(min_length=1)


class NotFilter(PlanModel):
    """
    Logical NOT of a filter node.

    Attributes:
        not_: The filter node to negate.
    """

    type: Literal["NotFilter"] = "NotFilter"
    not_: "FilterNode"


class SexFilter(PlanModel):
    """
    Filter for patient sex.

    Attributes:
        value: The sex value to filter by (must be in SexType).
    """

    type: Literal["SexFilter"] = "SexFilter"
    value: str = _allowed(_enum_allowed_values(SexType))

    @field_validator("value")
    def validate_sex_type(cls, v: str) -> str:
        v_norm = v.upper()
        allowed = _enum_allowed_values(SexType)
        if v_norm not in allowed:
            raise ValueError(f"{v} is not a valid SexType. Allowed: {sorted(allowed)}")
        return v_norm


class StrokeFilter(PlanModel):
    """
    Filter for stroke type.

    Attributes:
        value: The stroke type to filter by (must be in StrokeType).
    """

    type: Literal["StrokeFilter"] = "StrokeFilter"
    value: str = _allowed(_enum_allowed_values(StrokeType))

    @field_validator("value")
    def validate_stroke_type(cls, v: str) -> str:
        v_norm = v.upper()
        allowed = _enum_allowed_values(StrokeType)
        if v_norm not in allowed:
            raise ValueError(f"{v} is not a valid StrokeType. Allowed: {sorted(allowed)}")
        return v_norm


class BooleanFilter(PlanModel):
    """
    Filter for boolean fields.

    Attributes:
        boolean_type: The boolean field to filter by (must be in BooleanType).
        value: The boolean value to match (True/False).
    """

    type: Literal["BooleanFilter"] = "BooleanFilter"
    boolean_type: str = _allowed(_enum_allowed_values(BooleanType))
    value: bool

    @field_validator("boolean_type")
    def validate_boolean_type(cls, v: str) -> str:
        v_norm = v.upper()
        allowed = _enum_allowed_values(BooleanType)
        if v_norm not in allowed:
            raise ValueError(f"{v} is not a valid BooleanType. Allowed: {sorted(allowed)}")
        return v_norm


class UnavailableFilter(PlanModel):
    """
    A condition on the patients that no other filter expresses. Its plan is not
    run: the user is told that it is not available (`unavailable_filters`).

    Attributes:
        name: The condition in the user's words ("arrived by ambulance").
    """

    type: Literal["UnavailableFilter"] = "UnavailableFilter"
    name: str = Field(min_length=1, json_schema_extra={"x-planner-type": "a condition no other filter expresses, in the user's words"})


FilterNode = Annotated[
    Union[
        AndFilter,
        OrFilter,
        NotFilter,
        AgeFilter,
        NIHSSFilter,
        SexFilter,
        StrokeFilter,
        BooleanFilter,
        UnavailableFilter,
    ],
    # An invalid filter is reported for its own type, not once for every type.
    Field(discriminator="type"),
]


def _normalize_filter_node(value: Any) -> Any:
    """A list of filters is their AndFilter; an empty list, object or AndFilter is no filter."""
    if value == {} or value == {"type": "AndFilter", "and_": []}:
        return None
    if not isinstance(value, list):
        return value
    items = cast(List[Any], value)
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    return {"type": "AndFilter", "and_": items}


class GroupBySex(HashableBaseModel):
    """
    Grouping by patient sex.

    Attributes:
        categories: List of sex categories to group by (must be in SexType). None = men and women.
    """

    categories: Optional[List[str]] = Field(default=None, description="List of sex categories to group by. None = men and women.")

    @field_validator("categories")
    def validate_categories(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is not None:
            allowed = _enum_allowed_values(SexType)
            out: List[str] = []
            for val in v:
                val_norm = val.upper()
                if val_norm not in allowed:
                    raise ValueError(f"{val} is not a valid SexType. Allowed: {sorted(allowed)}")
                out.append(val_norm)
            return out
        return v


class Bucket(PlanModel):
    """
    Represents a bucket for grouping (e.g., age or NIHSS score range).

    Attributes:
        min: Minimum value of the bucket (inclusive).
        max: Upper bound of the bucket (exclusive). None = everyone from min up.
    """

    min: int
    max: Optional[int] = None


# Age and NIHSS bands of a chart that names none, by lower bound. The last one is open.
STANDARD_BANDS = {"AGE": (0, 50, 65, 80), "NIHSS": (0, 1, 5, 16, 21)}
# Bands of one size start from 0 and below these; the last one is open.
_LAST_BAND_STARTS_BELOW = {"AGE": 100, "NIHSS": 43}


class GroupByAge(HashableBaseModel):
    """
    Grouping by age buckets.

    Attributes:
        buckets: List of age buckets (each a Bucket object).
    """

    buckets: List[Bucket] = Field(description="List of age buckets.")


class GroupByNIHSS(HashableBaseModel):
    """
    Grouping by NIHSS score buckets.

    Attributes:
        buckets: List of NIHSS score buckets (each a Bucket object).
    """

    buckets: List[Bucket] = Field(description="List of NIHSS score buckets.")


class GroupByStrokeType(HashableBaseModel):
    """
    Grouping by stroke type.

    Attributes:
        categories: List of stroke types to group by (must be in StrokeType). None = all.
    """

    categories: Optional[List[str]] = Field(default=None, description="List of stroke types to group by. None = all.")

    @field_validator("categories")
    def validate_categories(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is not None:
            allowed = _enum_allowed_values(StrokeType)
            out: List[str] = []
            for val in v:
                val_norm = val.upper()
                if val_norm not in allowed:
                    raise ValueError(f"{val} is not a valid StrokeType. Allowed: {sorted(allowed)}")
                out.append(val_norm)
            return out
        return v


TIME_INTERVALS: Set[str] = {"DAY", "WEEK", "BIWEEK", "MONTH", "QUARTER", "YEAR"}
TIME_ALIGNMENT: Set[str] = {"CALENDAR", "FISCAL"}


class TimeWindow(PlanModel):
    """
    Relative time window specification.

    Attributes:
        last_n: Positive integer count of units to include (e.g., 6 for last 6 months).
        unit: Unit for the window (DAY, WEEK, MONTH, YEAR).
    """

    last_n: int = Field(gt=0, description="Positive count for the relative window.")
    unit: str = _allowed(TIME_INTERVALS, description="Time unit for the window.")

    @field_validator("unit")
    def validate_unit(cls, v: str) -> str:
        v_norm = v.upper()
        if v_norm not in TIME_INTERVALS:
            raise ValueError(f"{v} is not a valid time unit. Allowed: {sorted(TIME_INTERVALS)}")
        return v_norm


class TimeRange(PlanModel):
    """
    Absolute time range specification.

    Attributes:
        start_date: ISO 8601 start date (inclusive).
        end_date: ISO 8601 end date (inclusive).
    """

    start_date: str = Field(description="Start date (inclusive), ISO 8601 format.")
    end_date: str = Field(description="End date (inclusive), ISO 8601 format.")

    @field_validator("start_date", "end_date")
    def validate_iso_date(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v)
        except ValueError:
            raise ValueError(f"{v} is not a valid ISO 8601 date or datetime string.")
        return v

    @model_validator(mode="after")
    def validate_order(self) -> "TimeRange":
        if datetime.fromisoformat(self.start_date).date() > datetime.fromisoformat(self.end_date).date():
            raise ValueError(f"TimeRange starts after it ends: {self.start_date} > {self.end_date}")
        return self


class GroupByTime(HashableBaseModel):
    """Grouping by time buckets.

    Simplified for now to just grain + window; timezone and
    fiscal-year alignment are commented out until we know how
    to drive them from configuration.

    Attributes:
        grain: Aggregation grain (DAY, WEEK, BIWEEK, MONTH, QUARTER, YEAR).
        window: Optional relative time window (e.g., last 6 months). If omitted, executor may use defaults or chart-level filters.
        include_partial: Whether to include the current, incomplete bucket.
    """

    grain: str = _allowed(TIME_INTERVALS, description="Time aggregation grain.")
    window: Optional[Union[TimeWindow, TimeRange]] = Field(default=None, description="Optional relative or absolute time window.")
    periods: Optional[List[TimeRange]] = Field(default=None, description="Explicit, possibly non-adjacent periods, one bucket each. Takes precedence over window.")
    include_partial: Optional[bool] = Field(default=None, description="Whether to include the current, incomplete bucket.")

    @field_validator("grain")
    def validate_grain(cls, v: str) -> str:
        v_norm = v.upper()
        if v_norm not in TIME_INTERVALS:
            raise ValueError(f"{v} is not a valid time grain. Allowed: {sorted(TIME_INTERVALS)}")
        return v_norm


class GroupByBoolean(HashableBaseModel):
    """
    Grouping by boolean field.

    Attributes:
        boolean_type: The boolean field to group by (must be in BooleanType).
        values: List of boolean values to group by. None = all.
    """

    boolean_type: str = _allowed(_enum_allowed_values(BooleanType), description="The boolean field to group by.")
    values: Optional[List[bool]] = Field(default=None, description="Boolean values to group by. None = all.")

    @field_validator("boolean_type")
    def validate_boolean_type(cls, v: str) -> str:
        v_norm = v.upper()
        allowed = _enum_allowed_values(BooleanType)
        if v_norm not in allowed:
            raise ValueError(f"{v} is not a valid BooleanType. Allowed: {sorted(allowed)}")
        return v_norm


class GroupByCanonicalField(HashableBaseModel):
    """
    Grouping by a canonical field from SSOT/GraphQL.

    Attributes:
        field: The canonical field name (must be in CanonicalGroupByField).
        values: List of values to group by. None = all.
    """

    field: str = _allowed(_enum_allowed_values(CanonicalGroupByField), description="Canonical field name.")
    values: Optional[List[str]] = Field(default=None, description="Values to group by. None = all.")

    @field_validator("field")
    def validate_field(cls, v: str) -> str:
        v_norm = v.upper()
        allowed = _enum_allowed_values(CanonicalGroupByField)
        if v_norm not in allowed:
            raise ValueError(f"{v} is not a valid CanonicalGroupByField. Allowed: {sorted(allowed)}")
        return v_norm


class CustomGroup(HashableBaseModel):
    """
    Custom group defined by filters.

    Attributes:
        label: Label for the custom group.
        filters: List of filters defining this group.
    """

    label: str = Field(description="Label for the custom group.")
    filters: List[FilterNode] = Field(description="Filters defining this group.")


GroupBySpec = Union[
    GroupBySex,
    GroupByAge,
    GroupByNIHSS,
    GroupByStrokeType,
    GroupByBoolean,
    GroupByCanonicalField,
    GroupByTime,
    CustomGroup,
]


AnalysisIntentType = [
    "DISTRIBUTION",
    "TREND",
    "COMPARISON",
    "RELATIONSHIP",
    "RANK",
]

# What the data API computes: case counts and shares, median, mean, distribution.
MeasureType = [
    "DISTRIBUTION",
    "COUNT",
    "MEAN",
    "MEDIAN",
    "RATE",
]

SplitKindType = [
    "SEX",
    "STROKE_TYPE",
    "AGE",
    "NIHSS",
    "BOOLEAN",
    "CANONICAL",
]

_SPLIT_KIND_BY_GROUP_BY = {
    "STROKE_TYPE": "STROKE_TYPE",
    "SEX_TYPE": "SEX",
    "SEX": "SEX",
    "AGE": "AGE",
    "NIHSS": "NIHSS",
}


# The fields a split of these kinds names: yes/no fields, and the groupings the data API takes.
SPLIT_FIELDS: Dict[str, Set[str]] = {
    "BOOLEAN": _enum_allowed_values(BooleanType),
    "CANONICAL": {str(item["canonical"]) for item in get_ssot_items("GroupByType.yml") if item.get("supported_by") == "api"},
}


def split_kind_for_group_by(field: str) -> str:
    """The split kind that groups by a GroupByType field."""
    token = field.strip().upper()
    if token in _SPLIT_KIND_BY_GROUP_BY:
        return _SPLIT_KIND_BY_GROUP_BY[token]
    if token in SPLIT_FIELDS["BOOLEAN"]:
        return "BOOLEAN"
    return "CANONICAL"


AxisRoleType = [
    "METRIC_VALUE",
    "TIME",
    "COUNT",
    "AGGREGATE_VALUE",
    "CATEGORY",
]


class MeasureSemanticsSpec(PlanModel):
    """Semantic description of what value should be computed for chart output."""

    type: str = _allowed(MeasureType)

    @field_validator("type")
    def validate_type(cls, v: str) -> str:
        v_norm = (v or "").strip().upper()
        if v_norm not in MeasureType:
            raise ValueError(f"{v} is not a valid measure type. Allowed: {MeasureType}")
        return v_norm


class TimeSemanticsSpec(PlanModel):
    """A chart's period and its grain. The window is the period, with or
    without a grain; the grain cuts it into a series over time."""

    grain: Optional[str] = _allowed(TIME_INTERVALS, default=None)
    window: Optional[Union[TimeWindow, TimeRange]] = None
    include_partial: Optional[bool] = None
    # Several specific, possibly non-adjacent periods ("Q1 2023, Q3 2025 and
    # Q2 2026"), one bucket each. A single date range stays a TimeRange window.
    periods: Optional[List[TimeRange]] = None

    @field_validator("periods")
    def validate_periods(cls, v: Optional[List[TimeRange]]) -> Optional[List[TimeRange]]:
        return v or None

    @field_validator("grain")
    def validate_grain(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v_norm = (v or "").strip().upper()
        if v_norm not in TIME_INTERVALS:
            raise ValueError(f"{v} is not a valid time grain. Allowed: {sorted(TIME_INTERVALS)}")
        return v_norm


# The data API has the sex UNKNOWN, but every query that selects it fails.
UNSELECTABLE_SEX = "UNKNOWN"


class SplitSpec(PlanModel):
    """Semantic split/cohort instruction for analysis.

    This is planner-facing semantics. Backend groupBy selection is handled by
    retrieval compilation and must not leak here.

    A field outside SPLIT_FIELDS is a grouping the user asked for that no chart
    can show (`unavailable_groupings`).
    """

    kind: str = _allowed(SplitKindType)
    field: Optional[str] = Field(
        default=None,
        json_schema_extra={"x-planner-type": ", ".join(f"for {kind} {'|'.join(sorted(fields))}" for kind, fields in sorted(SPLIT_FIELDS.items()))},
    )
    categories: Optional[List[str]] = None
    buckets: Optional[List[Bucket]] = Field(default=None, description="The AGE/NIHSS bands the user names.")
    bucket_size: Optional[int] = Field(default=None, gt=0, description="Size of same-size AGE/NIHSS bands.")

    @field_validator("kind")
    def validate_kind(cls, v: str) -> str:
        v_norm = (v or "").strip().upper()
        if v_norm not in SplitKindType:
            raise ValueError(f"{v} is not a valid split kind. Allowed: {SplitKindType}")
        return v_norm

    @model_validator(mode="after")
    def validate_field_requirements(self) -> "SplitSpec":
        if self.kind in SPLIT_FIELDS:
            if not isinstance(self.field, str) or not self.field.strip():
                raise ValueError(f"split.field is required when split.kind is {self.kind}")
            self.field = self.field.strip()
            if self.field.upper() in TIME_INTERVALS:
                raise ValueError(f"A period is not a split: set semantics.time.grain to {self.field.upper()}.")
            if self.field.upper() == "HOSPITAL":
                raise ValueError("Hospitals are not a split: give each its own metric entry with its originScope.")
            own_kind = split_kind_for_group_by(self.field)
            if own_kind not in SPLIT_FIELDS or self.field.upper() in SPLIT_FIELDS[own_kind]:
                self.field = self.field.upper()
                if own_kind != self.kind:
                    raise ValueError(f"A split by {self.field} has kind {own_kind}, not {self.kind}.")
        elif self.field is not None and not self.field.strip():
            self.field = None

        if self.kind in {"AGE", "NIHSS"}:
            if self.buckets and self.bucket_size:
                raise ValueError("Give split.buckets for bands the user names or split.bucket_size for bands of one size, not both.")
            for bucket in self.buckets or []:
                if bucket.max is not None and bucket.min >= bucket.max:
                    raise ValueError("Each split.buckets entry requires min < max.")
        if self.kind == "SEX" and self.categories:
            self.categories = [category.strip().upper() for category in self.categories]
            selectable = _enum_allowed_values(SexType) - {UNSELECTABLE_SEX}
            if not selectable.issuperset(self.categories):
                raise ValueError(f"A split by sex has the categories {', '.join(sorted(selectable))}: give the ones the user names, or leave categories out.")
        return self

    def bands(self) -> List[Bucket]:
        """The bands of an AGE or NIHSS split."""
        if self.buckets:
            return self.buckets
        starts = list(range(0, _LAST_BAND_STARTS_BELOW[self.kind], self.bucket_size)) if self.bucket_size else list(STANDARD_BANDS[self.kind])
        return [Bucket(min=start, max=end) for start, end in zip(starts, [*starts[1:], None])]


def unavailable_groupings(plan: "AnalysisPlan") -> List[str]:
    """The groupings a plan's charts name that no split offers, in the user's words."""
    splits = [split for chart in plan.charts or [] if chart.semantics for split in chart.semantics.splits or []]
    return list(dict.fromkeys(split.field for split in splits if split.field and split.kind in SPLIT_FIELDS and split.field not in SPLIT_FIELDS[split.kind]))


def _filter_leaves(node: Any) -> List[Any]:
    if isinstance(node, (AndFilter, OrFilter)):
        return [leaf for child in (node.and_ if isinstance(node, AndFilter) else node.or_) for leaf in _filter_leaves(child)]
    if isinstance(node, NotFilter):
        return _filter_leaves(node.not_)
    return [] if node is None else [node]


def plan_filters(plan: "AnalysisPlan") -> List[Any]:
    """Every single filter in a plan, those inside And, Or and Not included."""
    tests = plan.statistical_tests or []
    filtered = [*(plan.charts or []), *(plan.values or []), *tests, *(cohort for test in tests for cohort in test.metrics)]
    return [leaf for entry in filtered for leaf in _filter_leaves(entry.filters)]


def selects_unrecorded_sex(plan: "AnalysisPlan") -> bool:
    """Whether a plan filters on patients whose sex isn't recorded."""
    return any(isinstance(leaf, SexFilter) and leaf.value == UNSELECTABLE_SEX for leaf in plan_filters(plan))


def unavailable_filters(plan: "AnalysisPlan") -> List[str]:
    """The conditions a plan names that no filter expresses, in the user's words."""
    return list(dict.fromkeys(leaf.name for leaf in plan_filters(plan) if isinstance(leaf, UnavailableFilter)))


class AxisSemanticsSpec(PlanModel):
    """Optional advanced axis override for planner output semantics."""

    role: str = _allowed(AxisRoleType)
    metric: Optional[str] = None
    label: Optional[str] = None
    unit: Optional[str] = None
    aggregation: Optional[str] = _allowed(MeasureType, default=None)
    grain: Optional[str] = _allowed(TIME_INTERVALS, default=None)

    @field_validator("role")
    def validate_role(cls, v: str) -> str:
        v_norm = (v or "").strip().upper()
        if v_norm not in AxisRoleType:
            raise ValueError(f"{v} is not a valid axis role. Allowed: {AxisRoleType}")
        return v_norm

    @field_validator("aggregation")
    def validate_aggregation(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v_norm = (v or "").strip().upper()
        if v_norm not in MeasureType:
            raise ValueError(f"{v} is not a valid aggregation. Allowed: {MeasureType}")
        return v_norm

    @field_validator("grain")
    def validate_grain(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v_norm = (v or "").strip().upper()
        if v_norm not in TIME_INTERVALS:
            raise ValueError(f"{v} is not a valid axis grain. Allowed: {sorted(TIME_INTERVALS)}")
        return v_norm

    @field_validator("metric")
    def validate_metric(cls, v: Optional[str]) -> Optional[str]:
        return None if v is None else _metric_code(v)


class AnalysisSemanticsSpec(PlanModel):
    """Planner-facing semantic analysis contract for a chart request."""

    intent: str = _allowed(AnalysisIntentType)
    measure: Optional[MeasureSemanticsSpec] = None
    splits: Optional[List[SplitSpec]] = None
    time: Optional[TimeSemanticsSpec] = None
    x_axis: Optional[AxisSemanticsSpec] = Field(default=None, alias="xAxis")
    y_axis: Optional[AxisSemanticsSpec] = Field(default=None, alias="yAxis")

    @field_validator("intent")
    def validate_intent(cls, v: str) -> str:
        v_norm = (v or "").strip().upper()
        if v_norm not in AnalysisIntentType:
            raise ValueError(f"{v} is not a valid analysis intent. Allowed: {AnalysisIntentType}")
        return v_norm


class DataOriginSpec(PlanModel):
    """Data origin scope for a metric/chart query."""

    provider_id: Optional[List[int]] = Field(default=None, alias="providerId", description="Provider IDs to query.")
    provider_group_id: Optional[List[int]] = Field(
        default=None,
        alias="providerGroupId",
        description="Provider group IDs to query.",
    )

    @field_validator("provider_id", "provider_group_id")
    def validate_positive_ids(cls, v: Optional[List[int]]) -> Optional[List[int]]:
        if v is None:
            return v
        out: List[int] = []
        for item in v:
            value = int(item)
            if value <= 0:
                raise ValueError("Data origin IDs must be positive integers.")
            out.append(value)
        return out

    @model_validator(mode="after")
    def validate_origin(self) -> "DataOriginSpec":
        if not self.provider_id and not self.provider_group_id:
            raise ValueError("DataOriginSpec requires providerId or providerGroupId.")
        return self


_ORIGIN_SCOPE_TYPES = {
    "mine",
    "provider_id",
    "provider_name",
    "provider_group_id",
    "provider_group_name",
    "country_code",
    "country_average",
    "all_accessible",
}
# Scope types that name their hospitals by themselves; the resolver reads no value.
_SCOPES_WITHOUT_VALUE = {"mine", "all_accessible"}


class OriginScopeSpec(PlanModel):
    """Semantic data-origin reference resolved at execution time.

    This allows planner outputs to remain user-intent oriented (e.g., "mine",
    "country code", "hospital name") while execution resolves concrete IDs.
    """

    scope_type: str = _allowed(_ORIGIN_SCOPE_TYPES, alias="scopeType")
    value: Optional[Any] = None
    label: Optional[str] = None
    country_code: Optional[str] = Field(default=None, alias="countryCode")

    @field_validator("scope_type")
    def validate_scope_type(cls, v: str) -> str:
        raw = (v or "").strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "hospital_name": "provider_name",
            "provider": "provider_name",
            "group_id": "provider_group_id",
            "group_name": "provider_group_name",
            "country": "country_code",
            "all": "all_accessible",
        }
        normalized = aliases.get(raw, raw)
        if normalized not in _ORIGIN_SCOPE_TYPES:
            raise ValueError(f"{v} is not a valid OriginScopeSpec.scopeType. Allowed: {sorted(_ORIGIN_SCOPE_TYPES)}")
        return normalized

    @field_validator("country_code")
    def validate_country_code(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        token = v.strip().upper()
        if not token:
            return None
        if len(token) != 2 or not token.isalpha():
            raise ValueError("countryCode must be a 2-letter ISO country code")
        return token

    @model_validator(mode="after")
    def validate_value_names_hospitals(self) -> "OriginScopeSpec":
        if self.scope_type in _SCOPES_WITHOUT_VALUE and self.value is not None:
            raise ValueError(f"A {self.scope_type} scope takes no value: it is always the same hospitals. A group of patients (sex, stroke type, age) is a filter, not a scope.")
        return self


class MetricSpec(PlanModel):
    """
    Specification for a metric to be analyzed or visualized.

    Attributes:
        metric: The metric type (must be in MetricType).
    """

    metric: str  # Should be a value from MetricType
    data_origin: Optional[DataOriginSpec] = Field(default=None, alias="dataOrigin")
    origin_scope: Optional[OriginScopeSpec] = Field(default=None, alias="originScope")
    include_category_detail: bool = Field(
        default=False,
        alias="includeCategoryDetail",
        description="For a yes/no metric, set true only when the user explicitly asks to include or compare both Yes and No categories.",
    )
    categories: Optional[List[str]] = Field(
        default=None,
        json_schema_extra={"x-planner-type": "[METRIC_OPTIONS key]"},
        description="For an Enum metric, the option keys counted together when the user asks about some of its options "
        "(CT imaging: ct, ct_cta, ct_cta_perfusion). None shows every option on its own.",
    )

    @field_validator("metric")
    def validate_metric_type(cls, v: str) -> str:
        return _metric_code(v)

    @model_validator(mode="after")
    def validate_categories(self) -> "MetricSpec":
        if not self.categories:
            self.categories = None
            return self
        options = {key.lower(): key for key in get_enum_options(self.metric)}
        if not options:
            raise ValueError(f"categories apply to an Enum metric; {self.metric} has no options.")
        unknown = [category for category in self.categories if category.strip().lower() not in options]
        if unknown:
            raise ValueError(f"{self.metric} has no option {unknown}; its options are {sorted(options.values())}.")
        chosen = list(dict.fromkeys(options[category.strip().lower()] for category in self.categories))
        if len(chosen) == len(options):
            # Every option counted together is all cases; naming them all asks
            # for each one, as a yes/no metric's detail shows both.
            self.categories = None
            self.include_category_detail = self.include_category_detail or set(options) == {"yes", "no"}
            return self
        if self.include_category_detail:
            raise ValueError("Set either categories or includeCategoryDetail on a metric, not both.")
        if len(chosen) > 1 and is_multiple_choice(self.metric):
            raise ValueError(f"A case can have several {self.metric} options, so {chosen} can't be counted together: give each option its own metric entry with that one category.")
        self.categories = chosen
        return self


def overlapping_options(entries: List[MetricSpec]) -> List[str]:
    """The metrics whose cases can have several options that these entries
    show more than one option of, in one entry or across several."""
    shown: Dict[str, Set[str]] = {}
    for entry in entries:
        if is_multiple_choice(entry.metric):
            shown.setdefault(entry.metric, set()).update(entry.categories or get_enum_options(entry.metric))
    return sorted(code for code, options in shown.items() if len(options) > 1)


class NumericValueDomainSpec(PlanModel):
    """Optional numeric domain override for chart metric requests."""

    lower_bound: Optional[int] = Field(default=None, alias="lowerBound")
    upper_bound: Optional[int] = Field(default=None, alias="upperBound")

    @model_validator(mode="after")
    def validate_bounds(self) -> "NumericValueDomainSpec":
        if self.lower_bound is not None and self.upper_bound is not None and self.lower_bound >= self.upper_bound:
            raise ValueError("numericResolution.valueDomain requires lowerBound < upperBound.")
        return self


class NumericBucketingSpec(PlanModel):
    """Optional bucketing override for chart metric requests."""

    bucket_count: Optional[int] = Field(default=None, alias="bucketCount")
    bucket_size: Optional[int] = Field(default=None, alias="bucketSize")

    @model_validator(mode="after")
    def validate_bucketing(self) -> "NumericBucketingSpec":
        if self.bucket_count is None and self.bucket_size is None:
            raise ValueError("numericResolution.bucketing requires bucketCount or bucketSize.")
        if self.bucket_count is not None and self.bucket_count <= 0:
            raise ValueError("numericResolution.bucketing.bucketCount must be > 0.")
        if self.bucket_size is not None and self.bucket_size <= 0:
            raise ValueError("numericResolution.bucketing.bucketSize must be > 0.")
        return self


class NumericResolutionSpec(PlanModel):
    """Chart-level numeric request controls shared by all metrics in the chart."""

    value_domain: Optional[NumericValueDomainSpec] = Field(default=None, alias="valueDomain")
    bucketing: Optional[NumericBucketingSpec] = None


# How a chart compares groups of patients, for the planner whose plan filtered on them.
COMPARE_PATIENT_GROUPS = (
    "To compare groups of patients in a chart, list the metric once, without a filter on the groups, and set semantics.splits to one split of them, "
    'such as {"kind": "SEX", "categories": ["MALE", "FEMALE"]} or {"kind": "STROKE_TYPE", "categories": [...]}.'
)


class ChartSpec(PlanModel):
    """
    Specification for a chart to be generated.

    Attributes:
        chart_type: The chart type (must be in ChartType).
        filters: Optional chart-level filters applied to all metrics/series.
        semantics: Explicit semantic intent, splits, time, and measure metadata.
        metrics: List of metrics to include in the chart.
    """

    chart_type: str = _allowed(ChartType)
    semantics: Optional[AnalysisSemanticsSpec] = None
    filters: Optional[FilterNode] = None
    metrics: List[MetricSpec]
    numeric_resolution: Optional[NumericResolutionSpec] = Field(default=None, alias="numericResolution")

    @field_validator("filters", mode="before")
    def normalize_filters(cls, v: Any) -> Any:
        return _normalize_filter_node(v)

    @field_validator("semantics", mode="before")
    def validate_semantics_take_no_filters(cls, v: Any) -> Any:
        if isinstance(v, dict) and v.get("filters"):
            raise ValueError("semantics takes no filters. Give them as the chart's own filters, beside semantics and metrics.")
        return v

    @field_validator("metrics", mode="before")
    def validate_metrics_take_no_filters(cls, v: Any) -> Any:
        if isinstance(v, list) and any(isinstance(entry, dict) and entry.get("filters") for entry in v):
            raise ValueError(f"A chart's metric entry takes no filters. {COMPARE_PATIENT_GROUPS}")
        return v

    @field_validator("chart_type")
    def validate_chart_type(cls, v: str) -> str:
        v_norm = v.upper()
        if v_norm not in ChartType:
            raise ValueError(f"{v} is not a valid ChartType. Allowed: {ChartType}")
        return v_norm

    @model_validator(mode="after")
    def validate_chart_level_semantics(self) -> "ChartSpec":
        not_numeric = [entry.metric for entry in self.metrics if get_metric_data_type(entry.metric) != "Numeric"]
        if self.chart_type == "BOX" and not_numeric:
            raise ValueError(f"A box plot shows the quartiles of a Numeric metric; {', '.join(not_numeric)} is not Numeric: use a BAR or PIE chart of its options.")
        if self.semantics is None:
            return self
        if self.semantics.measure is None:
            raise ValueError("Chart semantics.measure is required when semantics is present.")
        time = self.semantics.time
        grouped = bool(self.semantics.splits) or (time is not None and bool(time.grain or time.periods))
        if grouped and self.chart_type in ("PIE", "HISTOGRAM"):
            raise ValueError(
                f"A {self.chart_type} chart shows one whole, so it has no splits, grain or periods: make one {self.chart_type} chart per group of patients or period, with that group's filters or that period as its window."
            )
        numeric = [entry.metric for entry in self.metrics if get_metric_data_type(entry.metric) == "Numeric"]
        if self.semantics.measure.type == "RATE" and grouped and numeric:
            raise ValueError(
                f"{', '.join(numeric)} is Numeric, so it has no share of cases per period or group: use its MEDIAN or MEAN, or a yes/no metric of the cases meeting a threshold."
            )
        return self


class CohortSpec(MetricSpec):
    """One cohort of a statistical test: the metric from its scope, for the
    patients its filters keep (a sex, a stroke type, an age range) and its own
    period (a quarter), which replaces the test's."""

    period: Optional[Union[TimeRange, TimeWindow]] = None
    filters: Optional[FilterNode] = None

    @field_validator("filters", mode="before")
    def normalize_filters(cls, v: Any) -> Any:
        return _normalize_filter_node(v)


class StatisticalTestSpec(PlanModel):
    """
    Specification for a statistical test to be performed.

    Attributes:
        test_type: The statistical test type (must be in StatisticalTestType).
        metrics: The two cohorts compared, one entry each; period and filters apply to both.
    """

    test_type: str = _allowed(StatisticalTestType)
    metrics: List[CohortSpec]
    period: Optional[Union[TimeRange, TimeWindow]] = None
    filters: Optional[FilterNode] = None

    @model_validator(mode="before")
    @classmethod
    def reject_group_by(cls, data: Any) -> Any:
        if isinstance(data, dict) and cast(Dict[str, Any], data).get("group_by"):
            raise ValueError("Statistical tests do not support group_by. Define explicit cohorts via metric-level origins/filters.")
        return data

    @field_validator("filters", mode="before")
    def normalize_filters(cls, v: Any) -> Any:
        return _normalize_filter_node(v)

    @field_validator("test_type")
    def validate_test_type(cls, v: str) -> str:
        v_norm = v.upper()
        if v_norm not in StatisticalTestType:
            raise ValueError(f"{v} is not a valid StatisticalTestType. Allowed: {StatisticalTestType}")
        return v_norm


_VALUE_MEASURES = {"Enum": ("COUNT", "RATE"), "Numeric": ("MEDIAN", "MEAN", "COUNT")}


class ValueSpec(MetricSpec):
    """One number that answers the question: a statistic of one metric (its
    options and scope as on a chart's metric entry) over one period, answered
    in a sentence instead of a chart."""

    measure: MeasureSemanticsSpec = Field(
        description="MEDIAN or MEAN of a Numeric metric, COUNT of its cases; COUNT or RATE (share of cases) of an Enum metric's options."
    )
    period: Optional[Union[TimeRange, TimeWindow]] = Field(
        default=None,
        description="The period the number covers: a TimeRange, or a TimeWindow such as the last 12 months. None means the default range.",
    )
    filters: Optional[FilterNode] = None

    @field_validator("filters", mode="before")
    def normalize_filters(cls, v: Any) -> Any:
        return _normalize_filter_node(v)

    @model_validator(mode="after")
    def validate_value(self) -> "ValueSpec":
        data_type = get_metric_data_type(self.metric)
        allowed = _VALUE_MEASURES.get(data_type or "", ())
        if self.measure.type not in allowed:
            raise ValueError(f"A value of {self.metric} ({data_type}) is measured as one of {list(allowed)}, not {self.measure.type}.")
        options = get_enum_options(self.metric)
        if data_type == "Enum" and not self.categories and not {"yes", "no"} <= set(options):
            raise ValueError(f"A value of {self.metric} counts chosen options: set categories to the option keys asked about.")
        if self.include_category_detail:
            raise ValueError("A value counts one group of options; includeCategoryDetail does not apply.")
        return self

    def metric_spec(self) -> MetricSpec:
        """The value's metric entry, as a chart lists it."""
        return MetricSpec.model_validate(self.model_dump(include=set(MetricSpec.model_fields)))


# How a request is answered: "number" with values, "chart" with charts, "test" with statistical tests.
AnswerForm = Literal["number", "chart", "test"]


class AnalysisPlan(PlanModel):
    """
    The top-level plan object returned by the planner.

    Attributes:
        charts: List of chart specifications to generate.
        statistical_tests: List of statistical test specifications to perform.
        values: Numbers answered in a sentence, for a question asking for one
            number; a plan has either values or charts and tests.
    """

    charts: Optional[List[ChartSpec]] = None
    statistical_tests: Optional[List[StatisticalTestSpec]] = None
    values: Optional[List[ValueSpec]] = None

    @model_validator(mode="after")
    def validate_values_stand_alone(self) -> "AnalysisPlan":
        if self.values and (self.charts or self.statistical_tests):
            raise ValueError("A plan answers either with values or with charts and statistical tests, not both.")
        if self.values is not None and not self.values:
            self.values = None
        return self

    @property
    def answer(self) -> AnswerForm:
        return "number" if self.values else "test" if self.statistical_tests else "chart"
