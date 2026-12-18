import json
import logging
import math
import re
import time
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Type,
    TypedDict,
    cast,
)

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.domain.langchain.schema import COMPARE_PATIENT_GROUPS, AgeFilter, AnalysisPlan, AndFilter, AnswerForm, FilterNode, NIHSSFilter, OrFilter, SexFilter, StrokeFilter, plan_filters, unavailable_filters, unavailable_groupings
from src.planners.langchain.examples import FewShotExample, get_few_shot_examples
from src.planners.langchain.llm_errors import is_llm_service_error
from src.planners.langchain.llm_factory import create_chat_llm, get_llm_provider
from src.planners.langchain.metric_data_types import metric_data_types_json, metric_options_json, multiple_choice_json, options_named, options_named_json
from src.planners.langchain.option_names import is_on_discharge_nihss, names_nihss, names_only_discharge_nihss
from src.planners.langchain.scope_names import scopes_named_json
from src.planners.langchain.prompt_loader import load_prompt_text
from src.planners.langchain.stated_conditions import conditions_left_out
from src.shared.ssot_loader import get_metric_data_type
from src.util import env
from src.util.llm_usage import record_llm_call
from src.util.logging_utils import log_context
from src.util.timeouts import call_with_timeout

logger = logging.getLogger(__name__)
_ENABLE_DYNAMIC_FEW_SHOTS = True

_FEWSHOT_TOKEN_WEIGHT = 1.0
_FEWSHOT_ENTITY_KEY_WEIGHT = 6.0
_FEWSHOT_ENTITY_VALUE_WEIGHT = 10.0
_FEWSHOT_INTENT_WEIGHT = 8.0
# An example of the same kind of metric (Enum or Numeric) shows how that kind is planned.
_FEWSHOT_DATA_TYPE_WEIGHT = 10.0

_INTENT_KEYWORDS: Dict[str, List[str]] = {
    "chart_line": ["line", "trend"],
    "chart_bar": ["bar", "column"],
    "chart_area": ["area"],
    "distribution": ["distribution", "histogram", "violin", "box"],
    "time": ["over time", "last ", "monthly", "weekly", "yearly", "time series"],
    "group_by": [" by ", "grouped by", "split by"],
}

_SUPPORTED_STAT_TESTS = ["MANN_WHITNEY_U_TEST"]

_PLANNER_REQUEST_TIMEOUT_RAW = env.get_env("ACTIONS_LLM_PLANNER_REQUEST_TIMEOUT_SECONDS", default="") or ""
try:
    _PLANNER_REQUEST_TIMEOUT_SECONDS = max(1.0, float(_PLANNER_REQUEST_TIMEOUT_RAW))
except Exception:
    _PLANNER_REQUEST_TIMEOUT_SECONDS = 45.0
_MAX_FEW_SHOTS = 3

LLM_PROVIDER = get_llm_provider()
_LLM_MODEL = (env.get_env("LLM_MODEL", default="") or "").strip()
llm: Any = create_chat_llm(temperature=0, timeout=_PLANNER_REQUEST_TIMEOUT_SECONDS)
logger.debug("[Planner] Initialized LLM provider=%s model=%s", LLM_PROVIDER, _LLM_MODEL or "-")


class PlannerTimeoutError(TimeoutError):
    pass


class PlanUnresolvedError(ValueError):
    """No attempt produced a plan that passed every check."""


def _extract_text(response: Any) -> str:
    if isinstance(response, str):
        return response

    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: List[str] = []
        content_items = cast(List[Any], content)
        for item in content_items:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                dict_item = cast(Dict[str, Any], item)
                text_any = dict_item.get("text")
                if text_any is not None:
                    chunks.append(str(text_any))
        if chunks:
            return "\n".join(chunks)

    return str(response)


def _extract_json_block(text: str) -> str:
    candidate = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", candidate, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()

    if candidate.startswith("{") and candidate.endswith("}"):
        return candidate

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model output does not contain a JSON object")
    return candidate[start : end + 1]


def _without_repeats(pairs: List[tuple[str, Any]]) -> Dict[str, Any]:
    """A JSON object, where a name given twice would count only the last time."""
    result = dict(pairs)
    repeated = sorted({name for name in result if sum(name == given for given, _ in pairs) > 1})
    if repeated:
        raise ValueError(f"{', '.join(repeated)} is given more than once in the same object. Give it once; filters that all apply go together in one AndFilter.")
    return result


def _coerce_analysis_plan(response: Any) -> AnalysisPlan:
    import json

    if isinstance(response, AnalysisPlan):
        return response

    if isinstance(response, dict):
        return AnalysisPlan.model_validate(response)

    text = _extract_text(response)
    json_block = _extract_json_block(text)
    parsed = json.loads(json_block, object_pairs_hook=_without_repeats)
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON must be an object")
    return AnalysisPlan.model_validate(parsed)


def _assert_categories_are_the_options_named(plan: AnalysisPlan, named: Dict[str, List[str]]) -> None:
    """A metric whose options the user's words name counts those options: the
    categories its entries give, together, include every one OPTIONS_NAMED
    lists. The names can miss an option the user wrote in other words, so
    the plan may count more. A metric charted as a whole is left to the plan."""
    counted: Dict[str, set[str]] = {}
    for entry in [m for chart in plan.charts or [] for m in chart.metrics] + list(plan.values or []):
        counted.setdefault(str(entry.metric).upper(), set()).update(entry.categories or [])
    for metric, keys in counted.items():
        expected = set(named.get(metric, []))
        if keys and not expected <= keys:
            raise ValueError(f"{metric} categories are {sorted(keys)}, but the user's words also name {sorted(expected - keys)} (OPTIONS_NAMED): count every option named.")


def _assert_required_semantics(plan: AnalysisPlan) -> None:
    charts = plan.charts or []
    for idx, chart in enumerate(charts):
        if chart.semantics is None:
            raise ValueError(
                f"Invalid AnalysisPlan: charts[{idx}] is missing required semantics"
            )
        if chart.semantics.measure is None:
            raise ValueError(
                f"Invalid AnalysisPlan: charts[{idx}].semantics.measure is required"
            )


def _assert_value_dates_are_stated(plan: AnalysisPlan, question: str) -> None:
    """A value's dates come from the question. The planner does not know
    today's date, so dates it works out for "last year" land in a year of its
    own (2022 for a question asked in 2026); that period is a TimeWindow."""
    from src.domain.langchain.schema import TimeRange

    stated = set(re.findall(r"\b(?:19|20)\d{2}\b", question or ""))
    for idx, value in enumerate(plan.values or []):
        period = value.period
        if not isinstance(period, TimeRange):
            continue
        years = {period.start_date[:4], period.end_date[:4]}
        if not years <= stated:
            raise ValueError(
                f"Invalid AnalysisPlan: values[{idx}].period uses {', '.join(sorted(years - stated))}, a year the question does not name. "
                "A relative period ('last year', 'the last 6 months') is a TimeWindow: 'last year' is last_n 1 unit YEAR."
            )


def _assert_value_range_is_stated(plan: AnalysisPlan, question: str) -> None:
    """A chart's value range and bins come from the question: each bound and
    bin number is one it states ("up to 180" is 0 to 180)."""
    stated = {float(number.replace(",", ".")) for number in re.findall(r"\d+(?:[.,]\d+)?", question or "")}
    for idx, chart in enumerate(plan.charts or []):
        resolution = chart.numeric_resolution
        if resolution is None:
            continue
        domain, bucketing = resolution.value_domain, resolution.bucketing
        numbers = [domain.upper_bound, None if domain.lower_bound == 0 else domain.lower_bound] if domain else []
        numbers += [bucketing.bucket_count, bucketing.bucket_size] if bucketing else []
        unstated = sorted({number for number in numbers if number is not None and float(number) not in stated})
        if unstated:
            raise ValueError(
                f"Invalid AnalysisPlan: charts[{idx}].numericResolution uses {', '.join(str(number) for number in unstated)}, which the question does not state. "
                "Set a valueDomain or bucketing only for a range or bins the user gives; leave numericResolution out otherwise."
            )


def _assert_filters_fit_the_groups(plan: AnalysisPlan) -> None:
    """A patient has one sex, one stroke type, one age and one NIHSS: filters
    that apply together and name two of them keep nobody. A comparison that
    accepts either of two draws them as one series."""
    applied = [[entry.filters] for entry in [*(plan.charts or []), *(plan.values or [])]]
    applied += [[test.filters, cohort.filters] for test in plan.statistical_tests or [] for cohort in test.metrics]
    for filters in applied:
        for named in _groups_named(_required_filters(filters)):
            raise ValueError(f"Invalid AnalysisPlan: no patient is both {' and '.join(named)}. {COMPARE_PATIENT_GROUPS} A test compares them as one metrics entry each.")
        _assert_range_selects(_required_filters(filters), as_number=bool(plan.values))
    for chart in plan.charts or []:
        if chart.semantics is None or chart.semantics.intent != "COMPARISON" or chart.semantics.splits:
            continue
        for node in _required_filters([chart.filters]):
            for named in _groups_named(node.or_ if isinstance(node, OrFilter) else []):
                raise ValueError(f"Invalid AnalysisPlan: the filter draws {' and '.join(named)} as one series. {COMPARE_PATIENT_GROUPS}")


def _range_bounds(filters: Sequence[FilterNode], filter_type: type[AgeFilter] | type[NIHSSFilter]) -> tuple[List[int], List[int]]:
    """The lowest and highest whole numbers the bounds among the filters let through."""
    bounds = [(node.operator, node.value) for node in filters if isinstance(node, filter_type)]
    lowest = [math.floor(value) + 1 if operator == "GT" else math.ceil(value) for operator, value in bounds if operator in ("GE", "GT")]
    highest = [math.ceil(value) - 1 if operator == "LT" else math.floor(value) for operator, value in bounds if operator in ("LE", "LT")]
    return lowest, highest


def _assert_bands_meet(plan: AnalysisPlan) -> None:
    """A band's max is not in it: "18-40, 41-60" written with max 40 leaves out
    the patients of exactly 40."""
    for split in (split for chart in plan.charts or [] if chart.semantics for split in chart.semantics.splits or []):
        bands = sorted(split.buckets or [], key=lambda band: band.min)
        for band, above in zip(bands, bands[1:]):
            if band.max is not None and above.min == band.max + 1:
                raise ValueError(
                    f"Invalid AnalysisPlan: patients with {split.kind} {band.max} are in no band, because max is the first value above a band. "
                    f'For {band.min}-{band.max} give {{"min": {band.min}, "max": {above.min}}}, and the same for every other band with an upper end.'
                )


def _assert_nihss_is_meant(plan: AnalysisPlan, question: str, language: Optional[str]) -> None:
    """The data service filters and groups by the NIHSS at admission only."""
    for leaf in plan_filters(plan):
        if not isinstance(leaf, NIHSSFilter):
            continue
        if not names_nihss(question, language):
            meant = "the user names no NIHSS"
        elif is_on_discharge_nihss(question, leaf.value, language):
            meant = "the user means the NIHSS at discharge"
        else:
            continue
        raise ValueError(
            f"Invalid AnalysisPlan: NIHSSFilter {leaf.value:g} is the NIHSS at admission, but {meant}. "
            "Give that condition as an UnavailableFilter with the user's words as its name."
        )
    for chart in plan.charts or []:
        by_nihss = any(split.kind == "NIHSS" for split in (chart.semantics.splits if chart.semantics else None) or [])
        if by_nihss and any(metric.metric != "DISCHARGE_NIHSS" for metric in chart.metrics) and names_only_discharge_nihss(question, language):
            raise ValueError(
                "Invalid AnalysisPlan: a split of kind NIHSS groups by the NIHSS at admission, but the user names the NIHSS at discharge. "
                "Give that split kind CANONICAL with the user's words for it as its field."
            )


def _assert_range_selects(required: Sequence[FilterNode], as_number: bool) -> None:
    """An age or NIHSS range lets some patients through and not all: "60 and
    over" with "under 60" is nobody, "6 and over" or "up to 15" is everyone."""
    for kind, filter_type in (("AGE", AgeFilter), ("NIHSS", NIHSSFilter)):
        lowest, highest = _range_bounds(required, filter_type)
        if lowest and highest and max(lowest) > min(highest):
            over, under = (f'{{"type": "{filter_type.__name__}", "operator": "{operator}", "value": {max(lowest)}}}' for operator in ("GE", "LT"))
            raise ValueError(
                f"Invalid AnalysisPlan: no patient has {kind} {max(lowest)} or more and {min(highest)} or less. The patients over and under a value are two groups: "
                + (
                    f"give two values entries that differ in their filters only, one with {over} and one with {under}."
                    if as_number
                    else f"list the metric once, without a filter on {kind}, and set semantics.splits to one split with kind {kind} and two buckets that meet at {max(lowest)}."
                )
            )
        for node in required:
            lowest, highest = _range_bounds(node.or_ if isinstance(node, OrFilter) else [], filter_type)
            if lowest and highest and min(lowest) <= max(highest) + 1:
                raise ValueError(
                    f"Invalid AnalysisPlan: every patient has {kind} {min(lowest)} or more, or {max(highest)} or less. A range between two values is an AndFilter of its bounds; "
                    "several ranges are several groups, each its own bucket in a chart or its own values entry."
                )


def _groups_named(filters: Sequence[FilterNode]) -> List[List[str]]:
    """The sexes, and the stroke types, where the filters name more than one."""
    named: Dict[str, set[str]] = {}
    for node in filters:
        if isinstance(node, (SexFilter, StrokeFilter)):
            named.setdefault(node.type, set()).add(node.value)
    return [sorted(values) for values in named.values() if len(values) > 1]


def _required_filters(filters: Sequence[Optional[FilterNode]]) -> List[FilterNode]:
    """The filters a patient must all match, those inside an AndFilter included."""
    required: List[FilterNode] = []
    for node in filters:
        if isinstance(node, AndFilter):
            required += _required_filters(node.and_)
        elif node is not None:
            required.append(node)
    return required


def planner_schema(model: Type[Any]) -> str:
    """The plan's JSON schema, one line per object: fields in nesting order,
    `?` on optional ones, allowed values as A|B, a field's x-planner-type in
    place of its type. The filter union is named Filter."""
    from typing import get_args

    schema = model.model_json_schema(by_alias=False)
    defs: Dict[str, Any] = schema.get("$defs", {})
    filter_refs = {cls.__name__ for cls in get_args(get_args(FilterNode)[0])}

    def ref_name(node: Dict[str, Any]) -> Optional[str]:
        ref = node.get("$ref")
        return ref.rsplit("/", 1)[-1] if isinstance(ref, str) else None

    def type_of(node: Dict[str, Any], seen: List[str]) -> str:
        if "x-planner-type" in node:
            return str(node["x-planner-type"])
        if "enum" in node:
            return "|".join(str(value) for value in node["enum"])
        if "const" in node:
            return json.dumps(node["const"])
        name = ref_name(node)
        if name:
            if name not in seen:
                seen.append(name)
            return name
        options = [option for option in node.get("anyOf", node.get("oneOf", [])) if option.get("type") != "null"]
        if options:
            if {ref_name(option) for option in options} == filter_refs:
                if "Filter" not in seen:
                    seen.append("Filter")
                return "Filter"
            return " | ".join(type_of(option, seen) for option in options)
        if node.get("type") == "array":
            return f"[{type_of(node.get('items', {}), seen)}]"
        return str(node.get("type", "any"))

    lines: List[str] = ["`?` marks an optional field; A|B lists the allowed values."]
    seen: List[str] = [model.__name__]
    for name in seen:
        if name == "Filter":
            members = sorted(filter_refs)
            lines.append(f"Filter: one of {' | '.join(members)}")
            seen.extend(member for member in members if member not in seen)
            continue
        node = schema if name == model.__name__ else defs[name]
        required = set(node.get("required", []))
        fields = []
        for field, spec in node.get("properties", {}).items():
            optional = field not in required and "const" not in spec
            fields.append(f"{field}{'?' if optional else ''}: {type_of(spec, seen)}")
        lines.append(f"{name} {{ {'; '.join(fields)} }}")
    return "\n".join(lines)


SCHEMA_DESCRIPTION: str = planner_schema(AnalysisPlan)

few_shot_examples = get_few_shot_examples()


def _invoke_with_timeout(chain: Any, inputs: Dict[str, Any], label: str) -> Any:
    started_at = time.monotonic()
    try:
        response = call_with_timeout(chain.invoke, inputs, timeout=_PLANNER_REQUEST_TIMEOUT_SECONDS)
    except FuturesTimeoutError as exc:
        record_llm_call("plan", started_at)
        raise PlannerTimeoutError(f"{label} timed out after {_PLANNER_REQUEST_TIMEOUT_SECONDS:.1f}s") from exc
    record_llm_call("plan", started_at, response)
    return response


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def entities_json(entities: Dict[str, Any]) -> str:
    """Entities as an LLM prompt shows them, every value a list, as in the few-shot examples."""
    return json.dumps({key: value if isinstance(value, list) else [value] for key, value in (entities or {}).items() if value is not None}, ensure_ascii=False)


def _entity_values(value: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(value, str):
        val = value.strip()
        if val:
            out.add(val.upper())
        return out
    if isinstance(value, bool):
        out.add(str(value).upper())
        return out
    if isinstance(value, (int, float)):
        out.add(str(value))
        return out
    if isinstance(value, list):
        for item in cast(List[Any], value):
            out.update(_entity_values(item))
    return out


def _normalize_entities(raw_entities: Dict[str, Any]) -> Dict[str, set[str]]:
    normalized: Dict[str, set[str]] = {}
    for key, value in raw_entities.items():
        key_norm = (key or "").strip().lower()
        if not key_norm:
            continue
        values = _entity_values(value)
        if values:
            normalized[key_norm] = values
    return normalized


def _intent_features(text: str) -> set[str]:
    lowered = (text or "").lower()
    features: set[str] = set()

    for feature_name, keywords in _INTENT_KEYWORDS.items():
        if any(token in lowered for token in keywords):
            features.add(feature_name)

    return features


class MatchScoreBreakdown(TypedDict):
    token_overlap: float
    entity_key_overlap: float
    entity_value_overlap: float
    intent_overlap: float
    data_type_overlap: float
    total: float


def _metric_data_types(entities: Dict[str, Any]) -> set[str]:
    return {data_type for metric in _entity_values((entities or {}).get("metric")) if (data_type := get_metric_data_type(metric))}


def _match_score(question: str, entities: Dict[str, Any], example: FewShotExample, answer: AnswerForm) -> MatchScoreBreakdown:
    query_text = f"{question}\n{json.dumps(entities, ensure_ascii=False, sort_keys=True)}"
    query_tokens = _tokenize(query_text)
    ex_text = example["user"]
    ex_tokens = _tokenize(ex_text)

    token_overlap_score = float(len(query_tokens & ex_tokens)) * _FEWSHOT_TOKEN_WEIGHT

    query_entities = _normalize_entities(entities)
    example_entities = _normalize_entities(example["entities"])
    query_keys = set(query_entities.keys())
    example_keys = set(example_entities.keys())
    key_overlap = query_keys & example_keys

    entity_key_score = float(len(key_overlap)) * _FEWSHOT_ENTITY_KEY_WEIGHT
    entity_value_score = 0.0
    for key in key_overlap:
        entity_value_score += float(len(query_entities[key] & example_entities[key])) * _FEWSHOT_ENTITY_VALUE_WEIGHT

    query_intent = _intent_features(query_text)
    example_intent = _intent_features(ex_text)
    both_tests = answer == "test" and example["answer"] == "test"
    intent_score = float(len(query_intent & example_intent) + both_tests) * _FEWSHOT_INTENT_WEIGHT

    data_type_score = float(len(_metric_data_types(entities) & _metric_data_types(example["entities"]))) * _FEWSHOT_DATA_TYPE_WEIGHT

    return {
        "token_overlap": token_overlap_score,
        "entity_key_overlap": entity_key_score,
        "entity_value_overlap": entity_value_score,
        "intent_overlap": intent_score,
        "data_type_overlap": data_type_score,
        "total": token_overlap_score + entity_key_score + entity_value_score + intent_score + data_type_score,
    }


def _select_few_shot_examples(question: str, entities: Dict[str, Any], max_items: int, answer: AnswerForm = "chart") -> List[FewShotExample]:
    if not few_shot_examples:
        return []

    capped = max(1, min(max_items, len(few_shot_examples)))
    scored = [(_match_score(question, entities, ex, answer)["total"], idx, ex) for idx, ex in enumerate(few_shot_examples)]
    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    # If all scores are zero, preserve deterministic default ordering from examples.py.
    ranked = few_shot_examples if scored[0][0] <= 0 else [item[2] for item in scored]

    selected = ranked[:capped]
    # At least one example answers in the form asked.
    if not any(ex["answer"] == answer for ex in selected):
        selected += [ex for ex in ranked if ex["answer"] == answer][:1]
    return selected


def score_few_shot_examples(question: str, entities: Dict[str, Any], answer: AnswerForm = "chart") -> List[Dict[str, Any]]:
    """Scores every loaded few-shot example against a candidate query, using
    the exact same _match_score/_select_few_shot_examples the live planner
    runs -- exposed via a debug HTTP route (see rasa_sdk_plugins) so "why
    wasn't my example picked" has a real answer instead of a guess at the
    scoring weights. Reuses _select_few_shot_examples itself for the
    "selected" flag rather than re-deriving the all-zero-scores tie-break
    rule here, so the preview can't drift out of sync with actual selection.
    """
    selected_names = {ex["name"] for ex in _select_few_shot_examples(question, entities, _MAX_FEW_SHOTS, answer)}
    scored = [
        {"name": ex["name"], "selected": ex["name"] in selected_names, **_match_score(question, entities, ex, answer)}
        for ex in few_shot_examples
    ]
    scored.sort(key=lambda item: item["total"], reverse=True)
    return scored


def _correction(rejected: str, error: Exception) -> List[BaseMessage]:
    """The rejected plan as the planner's own reply, then why it was rejected."""
    reply: List[BaseMessage] = [AIMessage(content=rejected)] if rejected.strip() else []
    return reply + [HumanMessage(content=f"That plan was rejected: {error}\nReturn the corrected AnalysisPlan JSON only.")]


def _build_few_shots_text(examples: List[FewShotExample]) -> str:
    parts: List[str] = []
    for idx, ex in enumerate(examples, start=1):
        parts.append(
            "\n".join(
                [
                    f"EXAMPLE {idx}:",
                    "User Message:",
                    ex["user"],
                    "Assistant Plan JSON:",
                    ex["assistant"],
                    "---",
                ]
            )
        )
    return "\n".join(parts)


plan_prompt: ChatPromptTemplate = ChatPromptTemplate.from_messages(  # type: ignore
    [
        ("system", load_prompt_text("plan_system", expected_variables=frozenset({"language"}))),
        ("system", "SCHEMA:\n{schema}"),
        ("system", "FEW_SHOT_EXAMPLES:\n{few_shots}"),
        ("system", "SUPPORTED_STAT_TESTS_JSON:\n{supported_stat_tests}"),
        ("user", "USER_UTTERANCE:\n{question}\n\nANSWER:\n{answer}\n\nENTITIES_DETECTED(JSON):\n{entities}\n\nMETRIC_DATA_TYPES(JSON):\n{metric_data_types}\n\nMETRIC_OPTIONS(JSON):\n{metric_options}\n\nMULTIPLE_CHOICE(JSON):\n{multiple_choice}\n\nOPTIONS_NAMED(JSON):\n{options_named}\n\nSCOPES_NAMED(JSON):\n{scopes_named}"),
        MessagesPlaceholder("correction", optional=True),
    ]
)

plan_prompt = plan_prompt.partial(schema=SCHEMA_DESCRIPTION)
plan_chain: Any = plan_prompt | llm


_TIME_GRAINS = {"DAY", "WEEK", "MONTH", "QUARTER", "YEAR"}
_PLAIN_REQUEST_ENTITY_KEYS = {"metric", "chart_type", "group_by"}
_COUNT_WORDS = re.compile(r"\b(two|three|four|five|six|seven|eight|nine|ten|several|multiple|separate|both)\b", re.IGNORECASE)


def _is_plain_request(question: str, entities: Dict[str, Any]) -> bool:
    """A request that names metrics, at most one chart type and at most a time
    grain, and nothing else: no dates, periods or counts (no digits or count
    words), no cohorts, filters or scopes, no edit of a previous plan."""
    text = question or ""
    if text.lstrip().startswith("Previous chart plan") or re.search(r"\d", text) or _COUNT_WORDS.search(text):
        return False
    entities = entities or {}
    present = {key for key, value in entities.items() if _entity_values(value)}
    if not present <= _PLAIN_REQUEST_ENTITY_KEYS or not _entity_values(entities.get("metric")):
        return False
    if len(_entity_values(entities.get("chart_type"))) > 1:
        return False
    return _entity_values(entities.get("group_by")) <= _TIME_GRAINS


# The metric a filter or a split kind stands for, where its name differs.
_FILTER_METRICS = {"AgeFilter": "AGE", "NIHSSFilter": "ADMISSION_NIHSS", "SexFilter": "SEX", "StrokeFilter": "STROKE_TYPE"}
_SPLIT_METRICS = {"NIHSS": "ADMISSION_NIHSS"}


def _filtered_metrics(node: Any) -> set[str]:
    """The metrics a filter tree filters on: a BooleanFilter's own metric, or the metric an age, NIHSS, sex or stroke filter stands for."""
    if node is None:
        return set()
    if isinstance(node, list):
        return set().union(*(_filtered_metrics(item) for item in cast(List[Any], node)))
    kind = getattr(node, "type", None)
    if kind == "AndFilter":
        return _filtered_metrics(node.and_)
    if kind == "OrFilter":
        return _filtered_metrics(node.or_)
    if kind == "NotFilter":
        return _filtered_metrics(node.not_)
    if kind == "BooleanFilter":
        return {str(node.boolean_type).strip().upper()}
    return {_FILTER_METRICS[kind]} if kind in _FILTER_METRICS else set()


def _plain_plan_mismatch(entities: Dict[str, Any], plan: AnalysisPlan) -> Optional[str]:
    """A plain request's plan has the requested metrics, charted, grouped by or
    filtered on ("DTN for patients who had a thrombectomy"), and the requested
    chart type, and nothing added that was not asked for."""
    requested = _entity_values((entities or {}).get("metric"))
    charts = plan.charts or []
    planned = {str(m.metric).strip().upper() for chart in charts for m in chart.metrics}
    planned |= {str(value.metric).strip().upper() for value in plan.values or []}
    grouped = {
        _SPLIT_METRICS.get(name.strip().upper(), name.strip().upper())
        for chart in charts
        for split in (chart.semantics.splits if chart.semantics else None) or []
        for name in (split.kind, split.field)
        if name
    }
    filtered = _filtered_metrics([chart.filters for chart in charts] + [value.filters for value in plan.values or []])
    left_out = requested - planned - grouped - filtered
    issues: List[str] = []
    if left_out:
        issues.append(f"the plan leaves out the requested metric(s) {', '.join(sorted(left_out))}")
    if planned - requested:
        issues.append(f"the plan adds metric(s) that were not requested: {', '.join(sorted(planned - requested))}")
    chart_types = _entity_values((entities or {}).get("chart_type"))
    if chart_types and any(str(chart.chart_type).strip().upper() not in chart_types for chart in charts):
        issues.append(f"the plan's chart type is not the requested {', '.join(sorted(chart_types))}")
    if plan.statistical_tests:
        issues.append("the plan adds a statistical test that was not requested")
    return "; ".join(issues) or None


ProgressCallback = Callable[[str], None]


def generate_analysis_plan(
    question: str,
    entities: Dict[str, Any],
    language: str | None = None,
    max_retries: int = 2,
    trace_id: Optional[str] = None,
    progress_cb: Optional[ProgressCallback] = None,
    answer: AnswerForm = "chart",
) -> AnalysisPlan:
    """A plan that passes every check and answers in the form asked, retrying
    with the failure fed back.
    Raises PlanUnresolvedError when no attempt passes, and PlannerTimeoutError
    when a planner call times out; any other error is not retried."""
    import json
    import logging

    logger = logging.getLogger(__name__)
    if not language:
        language = "auto"

    with log_context(trace_id=trace_id or "", planner_language=language):
        # High-level notification that planning has started.
        if progress_cb is not None:
            progress_cb("Thinking about a plan.")

        selected_examples = few_shot_examples
        if _ENABLE_DYNAMIC_FEW_SHOTS:
            selected_examples = _select_few_shot_examples(
                question=question,
                entities=entities,
                max_items=_MAX_FEW_SHOTS,
                answer=answer,
            )
        few_shots_text = _build_few_shots_text(selected_examples)

        logger.debug(
            "[Planner] generate_analysis_plan invoked",
            extra={
                "log_context": {
                    "question_length": len(question or ""),
                    "entity_count": len(entities or {}),
                }
            },
        )

        plan_inputs: Dict[str, Any] = {
            "question": question,
            "answer": answer,
            "entities": entities_json(entities),
            "metric_data_types": metric_data_types_json(question, entities),
            "multiple_choice": multiple_choice_json(question, entities),
            "metric_options": metric_options_json(question, entities),
            "options_named": options_named_json(question, entities, language),
            "scopes_named": scopes_named_json(question),
            "few_shots": few_shots_text,
            "language": language,
            "supported_stat_tests": json.dumps(_SUPPORTED_STAT_TESTS),
        }

        total_attempts = max(0, max_retries) + 1
        for attempt in range(1, total_attempts + 1):
            if progress_cb is not None:
                progress_cb(f"Thinking about a plan (attempt {attempt}/{total_attempts}).")

            raw_text = ""
            try:
                raw_result: Any = _invoke_with_timeout(plan_chain, plan_inputs, label=f"plan_chain_attempt_{attempt}")
                raw_text = _extract_text(raw_result)
                plan = _coerce_analysis_plan(raw_result)
                if (plan.answer == "number") != (answer == "number"):
                    raise ValueError(f"ANSWER is {answer}: " + ("give values, not charts." if answer == "number" else "give no values."))
                _assert_required_semantics(plan)
                _assert_value_dates_are_stated(plan, question)
                _assert_value_range_is_stated(plan, question)
                _assert_filters_fit_the_groups(plan)
                _assert_bands_meet(plan)
                _assert_nihss_is_meant(plan, question, language)
                # A plan that names something unavailable is not run: the user is told so.
                if not (unavailable_filters(plan) or unavailable_groupings(plan)):
                    left_out = conditions_left_out(plan, question, entities)
                    if left_out:
                        raise ValueError(f"The user asks about only some patients, but nothing in the plan uses {' or '.join(left_out)}. Filters that all apply go together in one AndFilter.")
                    _assert_categories_are_the_options_named(plan, options_named(question, entities, language))
                    if plan.values or (answer != "test" and _is_plain_request(question, entities)):
                        mismatch = _plain_plan_mismatch(entities, plan)
                        if mismatch:
                            raise ValueError(f"Plan does not match the request: {mismatch}")
            # A plan failure (bad JSON, the schema, a check) is a ValueError and is retried;
            # anything else (a timeout, a bug) is not. An LLM service error is not retried either.
            except ValueError as exc:
                if is_llm_service_error(exc):
                    raise
                if attempt >= total_attempts:
                    raise PlanUnresolvedError(f"No plan passed every check in {total_attempts} attempts; the last failed with: {exc}") from exc
                logger.info("[Planner] Attempt %d rejected: %s", attempt, exc)
                plan_inputs["correction"] = _correction(raw_text, exc)
                continue

            if progress_cb is not None:
                progress_cb("Finished thinking about a plan.")
            return plan

        raise AssertionError("unreachable: every attempt returns or raises")
