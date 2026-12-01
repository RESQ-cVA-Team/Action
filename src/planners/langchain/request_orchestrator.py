from __future__ import annotations

import json
import logging
import time
import re
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Lock
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Union, cast, get_args

from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from src.domain.langchain.schema import (
    TIME_INTERVALS,
    AnalysisPlan,
    AndFilter,
    AnswerForm,
    ChartSpec,
    ChartType,
    CohortSpec,
    DataOriginSpec,
    DateFilter,
    MetricSpec,
    OriginScopeSpec,
    SexFilter,
    SplitSpec,
    StatisticalTestSpec,
    StrokeFilter,
    TimeSemanticsSpec,
    ValueSpec,
)
from src.planners.langchain.llm_errors import LLM_UNAVAILABLE, LLMTimeoutError, is_llm_service_error
from src.planners.langchain.llm_factory import create_chat_llm
from src.planners.langchain.pipeline import (
    _PLANNER_REQUEST_TIMEOUT_SECONDS,
    _STAT_TEST_KEYWORDS,
    PlanUnresolvedError,
    entities_json,
    generate_analysis_plan,
)
from src.planners.langchain.prompt_loader import load_prompt_text
from src.shared import ssot_loader
from src.util import env as env_util
from src.util.llm_usage import record_llm_call
from src.util.logging_utils import log_context
from src.util.timeouts import call_with_timeout

logger = logging.getLogger(__name__)


OutcomeDecision = Literal["proceed", "clarify", "reject"]

# Reasons for a reject that is not about the request itself.
PLANNING_TIMED_OUT = "planning_timed_out"
PLAN_UNRESOLVED = "plan_unresolved"
# Anything else that failed while working on the request: not the request's fault.
ORCHESTRATOR_FAILED = "orchestrator_failed"


@dataclass
class VisualizationRequestOutcome:
    decision: OutcomeDecision
    reason: str
    message: Optional[str] = None
    clarification_type: Optional[str] = None
    clarification_options: List[str] = field(default_factory=lambda: cast(List[str], []))
    missing_fields: List[str] = field(default_factory=lambda: cast(List[str], []))
    plan: Optional[AnalysisPlan] = None
    # Whether the message edits the previous chart rather than asking for a
    # new one; None when there is no previous chart to edit.
    edits_previous_plan: Optional[bool] = None
    # How the request is answered: with values, charts or statistical tests.
    answer: Optional[AnswerForm] = None


_ORCHESTRATOR_ENABLED = env_util.env_flag("ACTIONS_LLM_REQUEST_ORCHESTRATOR_ENABLED", default=True)
# This call shares the same underlying model/latency profile as plan
# generation (see _PLANNER_REQUEST_TIMEOUT_SECONDS in pipeline.py), so a 10s
# cap was too tight for the same reason -- it just failed more quietly here,
# since a timeout falls through to the coarser fallback-to-plan path instead
# of a loud per-attempt error.
_ORCHESTRATOR_TIMEOUT_RAW = env_util.get_env("ACTIONS_LLM_REQUEST_ORCHESTRATOR_TIMEOUT_SECONDS", default="20") or "20"
_orchestrator_timeout_value = 20.0
try:
    _orchestrator_timeout_value = max(1.0, float(_ORCHESTRATOR_TIMEOUT_RAW))
except Exception:
    _orchestrator_timeout_value = 20.0
_ORCHESTRATOR_TIMEOUT_SECONDS = _orchestrator_timeout_value

# Single source of truth for plan-generation retry count. Previously duplicated
# as a separate constant in visualization_action.py, which is how the timeout
# below drifted out of sync with it: the retry count only lived where the
# retries actually got requested, not where the outer timeout that has to
# survive them lived.
_PLANNER_MAX_RETRIES = 2

# Covers every attempt of generate_analysis_plan (pipeline.py), one planner
# call each, so the outer timeout never cuts off a retry.
_PLAN_GENERATION_TIMEOUT_RAW = env_util.get_env("ACTIONS_LLM_PLAN_GENERATION_TIMEOUT_SECONDS", default="") or ""
try:
    _plan_generation_timeout_value = max(1.0, float(_PLAN_GENERATION_TIMEOUT_RAW))
except Exception:
    _plan_generation_timeout_value = max(
        _ORCHESTRATOR_TIMEOUT_SECONDS,
        _PLANNER_REQUEST_TIMEOUT_SECONDS * (_PLANNER_MAX_RETRIES + 1) + 10.0,
    )
_PLAN_GENERATION_TIMEOUT_SECONDS = _plan_generation_timeout_value
# Longest a request can spend on its decision and plan, both of which run
# before the action server answers Rasa's webhook call.
PLANNING_TIME_BUDGET_SECONDS = _ORCHESTRATOR_TIMEOUT_SECONDS + _PLAN_GENERATION_TIMEOUT_SECONDS

_ORCHESTRATOR_TEMPERATURE_RAW = env_util.get_env("ACTIONS_LLM_REQUEST_ORCHESTRATOR_TEMPERATURE", default="0") or "0"
_orchestrator_temperature_value = 0.0
try:
    _orchestrator_temperature_value = float(_ORCHESTRATOR_TEMPERATURE_RAW)
except Exception:
    _orchestrator_temperature_value = 0.0
_ORCHESTRATOR_TEMPERATURE = _orchestrator_temperature_value

_ORCHESTRATOR_FAIL_OPEN = env_util.env_flag("ACTIONS_LLM_REQUEST_ORCHESTRATOR_FAIL_OPEN", default=False)

_TEMPORAL_MISSING_FIELDS = {
    "time",
    "time_scope",
    "time_range",
    "time_window",
    "time_period",
    "date",
    "date_range",
    "date_window",
    "date_period",
    "period",
    "timeframe",
    "time_frame",
    "window",
    "range",
}

_STAT_TEST_ENTITY_KEYS = {
    "statistical_test_type",
    "statistical_tests",
    "test_type",
    "test_types",
}

_STATISTICAL_COHORT_ENTITY_KEYS = {
    "provider_id",
    "group_id",
    "provider_name",
    "provider_group_name",
    "hospital_name",
    "hospital_scope_reference",
    "scope",
    "country_code",
    "country_average",
    "sex",
    "stroke_type",
    "age",
    "mine",
}

_PROVIDER_GROUP_HINTS = (
    "provider group",
    "provider-group",
    "cohort a is group",
    "cohort b is group",
)

_PROVIDER_HINTS = (
    "provider ",
    "cohort a is provider",
    "cohort b is provider",
)

# "Grouped by hospital/country" means one series per cohort, which the plan
# can only express as one MetricSpec per *named* scope -- there is
# deliberately no HOSPITAL or COUNTRY split kind. Only explicit grouping
# cues count: a bare "hospital" is not enough, since many metric names
# contain the word (AA_IMAGING, HOSPITAL_STAY, INHOSPITAL_STROKE ...).
_HOSPITAL_GROUPING_HINTS = (
    "by hospital",
    "per hospital",
    "across hospital",
    "between hospital",
    "each hospital",
    "hospital by hospital",
    "podle nemocnic",
    "mezi nemocnicemi",
    "ανά νοσοκομεί",
    "κατά νοσοκομεί",
)
_COUNTRY_GROUPING_HINTS = (
    "by country",
    "per country",
    "across countr",
    "between countr",
    "each country",
    "country by country",
    "podle zem",
    "podle stát",
    "mezi zeměmi",
    "ανά χώρ",
    "κατά χώρ",
)
_MINE_SCOPE_TOKENS = {"mine", "my", "our", "ours", "my hospital", "our hospital"}
_SCOPE_GROUPING_MESSAGES = {
    "hospital": ("Grouping by hospital needs the hospitals to compare. Name them, for example 'my hospital vs <hospital name>', or ask for 'my hospital vs country average'."),
    "country": ("Grouping by country needs the countries to compare. Name them, for example 'Czech Republic vs Spain', or ask for 'my hospital vs country average'."),
}

_DECISION_PROMPT = ChatPromptTemplate.from_messages(  # type: ignore[attr-defined]
    [
        ("system", load_prompt_text("decision_system")),
        (
            "user",
            "USER_LANGUAGE: {language}\nUSER_QUESTION: {question}\nCONVERSATION_HISTORY_JSON: {conversation_history_json}\nENTITIES_JSON: {entities_json}\nVALID_CHART_TYPES_JSON: {chart_types_json}",
        ),
    ]
)

_llm: Optional[Any] = None
_llm_lock = Lock()


def _get_llm() -> Optional[Any]:
    global _llm
    if _llm is not None:
        return _llm
    with _llm_lock:
        if _llm is not None:
            return _llm
        try:
            _llm = create_chat_llm(temperature=_ORCHESTRATOR_TEMPERATURE, timeout=_ORCHESTRATOR_TIMEOUT_SECONDS)
        except Exception:
            logger.exception(
                "Failed to initialize LLM request orchestrator",
                extra={
                    "log_context": {
                        "event": "orchestrator.llm_init.failed",
                        "operation": "_get_llm",
                        "outcome": "failure",
                    }
                },
            )
            _llm = None
    return _llm


def _extract_text(response: Any) -> str:
    if isinstance(response, str):
        return response

    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: List[str] = []
        for item in cast(List[Any], content):
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                maybe_text = cast(Dict[str, Any], item).get("text")
                if maybe_text is not None:
                    chunks.append(str(maybe_text))
        if chunks:
            return "\n".join(chunks)

    return str(response)


def _extract_json_object(text: str) -> Dict[str, Any]:
    candidate = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", candidate, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()

    if not (candidate.startswith("{") and candidate.endswith("}")):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Model output does not contain JSON object")
        candidate = candidate[start : end + 1]

    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON must be an object")
    return cast(Dict[str, Any], parsed)


def _invoke_chain(chain: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    started_at = time.monotonic()
    try:
        response = call_with_timeout(chain.invoke, payload, timeout=_ORCHESTRATOR_TIMEOUT_SECONDS)
    except FuturesTimeoutError as exc:
        record_llm_call("decision", started_at)
        raise LLMTimeoutError(f"The decision stage got no answer within {_ORCHESTRATOR_TIMEOUT_SECONDS:.1f}s") from exc
    record_llm_call("decision", started_at, response)

    return _extract_json_object(_extract_text(response))


def _generate_plan_with_timeout(
    question: str,
    entities: Dict[str, Any],
    language: Optional[str] = None,
    max_retries: int = 2,
    trace_id: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    answer: AnswerForm = "chart",
) -> AnalysisPlan:
    """Wrap generate_analysis_plan with timeout protection to prevent indefinite hangs."""

    def _call_plan_gen() -> AnalysisPlan:
        return generate_analysis_plan(
            question=question,
            entities=entities,
            language=language,
            max_retries=max_retries,
            trace_id=trace_id,
            progress_cb=progress_cb,
            answer=answer,
        )

    try:
        return call_with_timeout(_call_plan_gen, timeout=_PLAN_GENERATION_TIMEOUT_SECONDS)
    except FuturesTimeoutError as exc:
        raise TimeoutError(f"Plan generation timed out after {_PLAN_GENERATION_TIMEOUT_SECONDS:.1f}s for question: {question[:50]}") from exc


def _chart_types() -> List[str]:
    try:
        return [str(member) for member in ChartType]
    except Exception:
        return ["LINE", "BAR", "AREA", "SCATTER", "HISTOGRAM", "BOX", "VIOLIN"]


def _coerce_missing_fields(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    for item in cast(List[Any], raw):
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out


def _coerce_options(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    for item in cast(List[Any], raw):
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out


def _normalized_metric_clarification_options(entities: Dict[str, Any]) -> List[str]:
    metric_meta = ssot_loader.get_metric_metadata()
    options: List[str] = []
    seen: set[str] = set()
    for raw_metric in _extract_string_list(entities.get("metric")):
        canonical = raw_metric.strip().upper()
        if not canonical or canonical in seen or canonical not in metric_meta:
            continue
        seen.add(canonical)
        options.append(canonical)
    return options


def _is_missing_chart_type_only(missing_fields: List[str]) -> bool:
    normalized = [field.strip().lower() for field in missing_fields if field and field.strip()]
    return bool(normalized) and all(field == "chart_type" for field in normalized)


# Required fields per decision_system.txt's own rules ("required fields are
# metric and chart_type" / "...metric and statistical_test_type") where
# "present in ENTITIES_JSON" is an unambiguous, objective presence check --
# unlike e.g. "two distinct statistical cohorts", which needs judgment beyond
# "some value exists" and is deliberately excluded here.
_SELF_VERIFIABLE_REQUIRED_FIELDS = {"metric", "chart_type", "statistical_test_type"}

# Any of these being present in ENTITIES_JSON is objective proof a request is
# in-scope, not just a present "metric": Rasa only ever extracts these within
# this domain's own SSOT-defined entity types, and this action only runs for
# intents Rasa already classified as visualization-related in the first
# place. Deliberately excludes generic/structural entities (limit, offset,
# sort) that aren't themselves clinical-domain signals. Observed live: "show
# only patients older than 60" (a bare age filter, no metric yet) got
# rejected as out_of_scope with the message "This request is not related to
# clinical stroke-care analytics" -- objectively false, it's a well-formed
# partial clinical request missing a metric, which is a clarify.
_SCOPE_PROVING_ENTITY_KEYS = {
    "metric",
    "chart_type",
    "statistical_test_type",
    "group_by",
    "stroke_type",
    "country_code",
    "sex",
    "age",
    "nihss",
    "hospital_name",
    "provider_group_name",
    "boolean_type",
    "date",
    "operator_type",
    "hospital_scope_reference",
    "group_id",
}

# decision_system.txt's own closed reason taxonomy: each value unambiguously
# implies exactly one decision. Observed live (CVaLab): the decision stage
# occasionally puts a reason value straight into the "decision" field (e.g.
# {"decision": "ambiguous_request", ...} -- reproducible twice in a row for
# the same input, not one-off noise, so a same-prompt retry alone doesn't
# reliably recover it). Since each reason already tells us the decision the
# model meant, this recovers losslessly rather than failing outright.
_REASON_IMPLIES_DECISION: Dict[str, str] = {
    "all_required_fields_present": "proceed",
    "missing_required_fields": "clarify",
    "ambiguous_request": "clarify",
    "out_of_scope": "reject",
    "invalid_date_format": "reject",
    "insufficient_information": "reject",
}


def _entity_present(entities: Dict[str, Any], key: str) -> bool:
    value = entities.get(key)
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(isinstance(item, str) and item.strip() for item in cast(List[Any], value))
    return value is not None and value is not False


_RANGE_ENTITY_FIELDS = {"age", "nihss", "date"}
_PERIOD_REFERENCE_PATTERNS = (
    re.compile(r"^\d{4}$"),
    re.compile(r"^\d{4}-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?$"),
    re.compile(r"^q[1-4]\s*\d{4}$", re.IGNORECASE),
    re.compile(r"^\d{4}\s*q[1-4]$", re.IGNORECASE),
    re.compile(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}$", re.IGNORECASE),
)


# Anything in a question written like a date, valid or not: ISO-like dates
# first, so a malformed one is not read as its year alone.
_DATE_LIKE_TOKEN = re.compile(
    r"\b\d{4}-\d{1,2}(?:-\d{1,2})?\b"
    r"|\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b"
    r"|\bq[1-4]\s*\d{4}\b|\b\d{4}\s*q[1-4]\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}\b"
    r"|\b(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


def _looks_like_period_reference(value: str) -> bool:
    token = (value or "").strip()
    return bool(token) and any(pattern.match(token) for pattern in _PERIOD_REFERENCE_PATTERNS)


def _drop_falsely_missing_fields(missing_fields: List[str], entities: Dict[str, Any]) -> List[str]:
    """Cross-check the decision stage's own missing_fields claim against the
    same ENTITIES_JSON it was given. Observed intermittently: the LLM claims
    "metric" (sometimes others) is missing on a terse follow-up turn even
    though it's plainly present in ENTITIES_JSON -- a self-contradiction
    against its own stated rule ("if required fields are present, return
    proceed"), not a real ambiguity. Scoped to _SELF_VERIFIABLE_REQUIRED_FIELDS
    so this only overrides objectively-false claims, never a field that
    genuinely needs semantic judgment to consider satisfied.
    """
    kept: List[str] = []
    for missing_field in missing_fields:
        key = missing_field.strip().lower()
        if key in _SELF_VERIFIABLE_REQUIRED_FIELDS and _entity_present(entities, key):
            continue
        # "over 50 and under 50" arrives as age plus age_lower/age_upper; a
        # bound present under any of those keys means the range was given,
        # whichever of the three the claim names.
        base = re.sub(r"_(lower|upper)$", "", key)
        if base in _RANGE_ENTITY_FIELDS and any(_entity_present(entities, k) for k in (base, f"{base}_lower", f"{base}_upper")):
            continue
        kept.append(missing_field)
    return kept


def _has_statistical_test_signal(question: str, entities: Dict[str, Any]) -> bool:
    for key in _STAT_TEST_ENTITY_KEYS:
        value = entities.get(key)
        if isinstance(value, str) and value.strip():
            return True
        if isinstance(value, list):
            value_list = cast(List[Any], value)
            if any(isinstance(item, str) and item.strip() for item in value_list):
                return True

    question_norm = (question or "").strip().lower()
    if not question_norm:
        return False
    return any(keyword in question_norm for keyword in _STAT_TEST_KEYWORDS)


def _answer_without_decision(question: str, entities: Dict[str, Any]) -> AnswerForm:
    """The answer form when planning runs without the decision stage."""
    return "test" if _has_statistical_test_signal(question, entities) else "chart"


def _extract_string_list(value: Any) -> List[str]:
    if isinstance(value, str):
        token = value.strip()
        return [token] if token else []
    if isinstance(value, list):
        out: List[str] = []
        for item in cast(List[Any], value):
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
        return out
    return []


def _extract_provider_group_ids(entities: Dict[str, Any]) -> List[int]:
    # Rasa (and the domain's own registered entity, filters.yml) extracts this
    # as "group_id", not "provider_group_id" -- the latter was never a real
    # entity key, so this always found zero IDs even when the request named
    # two provider groups explicitly.
    raw_values = _extract_string_list(entities.get("group_id"))
    out: List[int] = []
    for token in raw_values:
        for match in re.findall(r"\d+", token):
            try:
                group_id = int(match)
            except Exception:
                continue
            if group_id > 0 and group_id not in out:
                out.append(group_id)
    return out


def _extract_provider_ids(entities: Dict[str, Any]) -> List[int]:
    raw_values = _extract_string_list(entities.get("provider_id"))
    out: List[int] = []
    for token in raw_values:
        for match in re.findall(r"\d+", token):
            try:
                provider_id = int(match)
            except Exception:
                continue
            if provider_id > 0 and provider_id not in out:
                out.append(provider_id)
    return out


def _extract_metric_code(entities: Dict[str, Any]) -> Optional[str]:
    metrics = _extract_string_list(entities.get("metric"))
    if not metrics:
        return None
    return metrics[0].upper()


# Hospital-list pagination entities. Their regex extractors fire on any bare
# number, so a chart request like "dtn from 0-500" or "age in 10-year
# buckets" arrives with limit/offset values that mean nothing here and only
# pull the planner towards nonsense (live: NumericFilter nodes, a YEAR
# grouping). The orchestrator only ever sees chart requests, so drop them.
_PAGINATION_ENTITY_KEYS = {"limit", "offset", "sort"}

# Option names that do not say which metric is meant.
_GENERIC_OPTION_NAMES = {"yes", "no", "other", "none", "unknown", "unknown or other", "not done", "not applicable", "not required", "not available"}
# The filter entity that names an option of these metrics: counting that
# option, it is not a filter, or its share would be 100 percent.
_OPTION_FILTER_ENTITY = {"SEX": "sex", "STROKE_TYPE": "stroke_type"}
# Separates the previous plan a follow-up is shown on from the message itself.
NEWEST_INSTRUCTION = "User's newest instruction:"


@lru_cache(maxsize=8)
def _names(language: Optional[str]) -> List[tuple[re.Pattern[str], str, Dict[str, List[str]]]]:
    """Every SSOT metric name, and every option name of a multi-option Enum
    metric in English and the request's language, longest first: a pattern,
    "metric" or "option", and the metrics (with option keys) it names. Other
    languages' option names are left out: Czech "ambulance" is an outpatient
    clinic."""
    languages = {"en", (language or "en").lower()}
    by_name: Dict[tuple[str, str], Dict[str, List[str]]] = {}
    for text, entry in ssot_loader.get_metric_text_lookup().items():
        by_name.setdefault((text, "metric"), {}).setdefault(str(entry["canonical"]).upper(), [])
    for code, meta in ssot_loader.get_metric_metadata().items():
        options = cast(Dict[str, Any], meta.get("enum_options") or {})
        if set(options) <= {"yes", "no"}:
            continue
        for key, entry in options.items():
            names_by_language = cast(Dict[str, List[str]], entry["names"])
            # An option generic in English ("other", "yes") is generic in every language.
            if all(ssot_loader.normalize_metric_text_key(name) in _GENERIC_OPTION_NAMES for name in names_by_language.get("en") or []):
                continue
            for lang, names in names_by_language.items():
                if lang not in languages:
                    continue
                for name in names:
                    text = ssot_loader.normalize_metric_text_key(name)
                    if text in _GENERIC_OPTION_NAMES or not re.search(r"[^\W\d_]{2}", text):
                        continue
                    keys = by_name.setdefault((text, "option"), {}).setdefault(code, [])
                    if key not in keys:
                        keys.append(key)
    ordered = sorted(by_name.items(), key=lambda item: (-len(item[0][0]), item[0][1]))
    return [(re.compile(r"(?<!\w)" + re.escape(text) + r"s?(?!\w)"), kind, metrics) for (text, kind), metrics in ordered]


def _user_words(question: str) -> str:
    """The user's own words in a planner question: not the previous plan an
    edit is shown with, nor what the assistant asked in a clarification."""
    text = (question or "").split(NEWEST_INSTRUCTION)[-1]
    return "\n".join(line for line in text.splitlines() if not line.startswith("The assistant asked:"))


def _names_in_question(question: str, language: Optional[str]) -> tuple[List[str], Dict[str, List[str]]]:
    """The metrics the user names by name, and those whose options the user
    names ("CT", "female patients", "ischemic strokes") with the option keys.
    A name inside a longer name that matched is not read again, so "stroke
    unit or intensive care" is the metric, not its "stroke unit" option."""
    words = ssot_loader.normalize_metric_text_key(_user_words(question))
    taken: List[tuple[int, int]] = []
    metrics: List[str] = []
    options: Dict[str, List[str]] = {}
    for pattern, kind, named in _names(language):
        for match in pattern.finditer(words):
            if any(match.start() < end and start < match.end() for start, end in taken):
                continue
            taken.append(match.span())
            for code, keys in named.items():
                if kind == "metric":
                    metrics += [code] if code not in metrics else []
                    continue
                options.setdefault(code, [])
                options[code] += [key for key in keys if key not in options[code]]
    return metrics, options


def _option_filters_on_previous_plan(question: str, entities: Dict[str, Any], codes: Iterable[str]) -> set[str]:
    """The option metrics a follow-up names through a filter entity, on top of
    a previous plan about another metric: there they filter it ("for ischemic
    patients" after a DTN chart), while after a STROKE_TYPE chart "now
    ischemic strokes" is still about STROKE_TYPE."""
    if NEWEST_INSTRUCTION not in (question or ""):
        return set()
    plan = question.split(NEWEST_INSTRUCTION)[0]
    return {
        code
        for code in codes
        if (key := _OPTION_FILTER_ENTITY.get(code)) and _entity_present(entities, key) and not re.search(rf'"metric":\s*"{code}"', plan)
    }


# The metric a grouping value groups by, where its code differs.
_GROUPING_METRIC = {"SEX_TYPE": "SEX", "NIHSS": "ADMISSION_NIHSS"}


def _metrics_named(question: str, entities: Dict[str, Any], language: Optional[str]) -> tuple[List[str], Dict[str, List[str]]]:
    """The metrics a request names by name, and by the options it names (with
    their keys), that can be what it counts. A metric the request is grouped
    by is a grouping ("CT imaging by age"). An option the NLU read as a sex or
    stroke type filter is that filter on top of a previous plan about another
    metric, or beside another metric or its options ("women who had CT
    imaging"); named alone it is what is counted ("female patients"), and
    two such filters alone leave the metric to the model."""
    metrics, options = _names_in_question(question, language)
    grouped = {_GROUPING_METRIC.get(value.upper(), value.upper()) for value in _extract_string_list(entities.get("group_by"))}
    metrics = [code for code in metrics if code not in grouped]
    on_previous_plan = _option_filters_on_previous_plan(question, entities, options)
    options = {code: keys for code, keys in options.items() if code not in grouped and code not in on_previous_plan}
    filters = {code for code in options if (key := _OPTION_FILTER_ENTITY.get(code)) and _entity_present(entities, key)}
    if metrics or len(options) > len(filters):
        return metrics, {code: keys for code, keys in options.items() if code not in filters}
    return metrics, options if len(filters) < 2 else {}


def _metric_from_option_words(question: str, entities: Dict[str, Any], language: Optional[str]) -> Dict[str, Any]:
    """A request with no metric entity that names one metric ("Show me a bar
    chart of stroke unit or intensive care", which NLU missed), or names
    options of one metric and no metric ("How many of my patients had CT
    imaging?"), is about that metric. For options, a filter entity naming the
    option is dropped, since the option is what is counted. On top of a
    previous plan about another metric, options read as filters stay filters;
    a message the decision stage does not judge an edit is judged again
    without the previous plan."""
    if _entity_present(entities, "metric"):
        return entities
    metrics, options = _metrics_named(question, entities, language)
    if metrics:
        return {**entities, "metric": metrics[0]} if len(metrics) == 1 else entities
    if len(options) != 1:
        return entities
    (code,) = options
    filter_key = _OPTION_FILTER_ENTITY.get(code)
    out = {key: value for key, value in entities.items() if key != filter_key}
    out["metric"] = code
    return out


def _validate_option_words_name_one_metric(question: str, entities: Dict[str, Any], language: Optional[str]) -> Optional[VisualizationRequestOutcome]:
    """Options of several metrics named and no metric ("another hospital" is
    an option of the arrival mode and the discharge destination): ask which
    metric is meant."""
    if _entity_present(entities, "metric"):
        return None
    metrics, named = _metrics_named(question, entities, language)
    if metrics or len(named) < 2:
        return None
    return VisualizationRequestOutcome(
        decision="clarify",
        reason="ambiguous_request",
        message=None,
        clarification_type="metric",
        clarification_options=sorted(named),
        missing_fields=["metric"],
    )


_NLU_ONLY_ENTITY_KEYS = {"kpi"}
_GROUP_BY_PREFIX_WORDS = re.compile(r"^(?:(?:grouped|split|broken down|divided)\s+)?(?:per|by|for each|each|every|the|an?)\s+", re.IGNORECASE)


# The SSOT metric whose range bounds an age or NIHSS entity.
_BOUND_RANGE_METRICS = {"age": "AGE", "nihss": "ADMISSION_NIHSS"}


def _drop_impossible_bounds(entities: Dict[str, Any]) -> Dict[str, Any]:
    """An age or NIHSS value outside its SSOT range is a misread number, most
    often the year: "thrombolysis in 2025" arrives with nihss 2025, which the
    decision stage rejects as an invalid date."""
    out = dict(entities)
    for base, metric in _BOUND_RANGE_METRICS.items():
        numeric = cast(Dict[str, Any], ssot_loader.get_metric_metadata()[metric]["numeric"])
        low, high = numeric["range_min"], numeric["range_max"]
        for key in (base, f"{base}_lower", f"{base}_upper"):
            if key not in out:
                continue
            values = _extract_string_list(out[key])
            kept = [value for value in values if (number := _number_or_none(value)) is None or low <= number <= high]
            if kept == values:
                continue
            logger.info("Dropping %s values no patient can have", key, extra={"dropped": [value for value in values if value not in kept]})
            if kept:
                out[key] = kept[0] if isinstance(out[key], str) else kept
            else:
                del out[key]
    return out


def _normalize_entities_for_question(question: str, entities: Dict[str, Any]) -> Dict[str, Any]:
    """Drop training-data annotations that are not fields of a request and
    age or NIHSS values no patient can have, and put group_by values in
    canonical form. "kpi": "percent" read to the decision stage as a second
    metric ("PERCENT_ISCHEMIC_STROKES") to choose between; "per quarter" was
    refused as a grouping nothing supports."""
    _ = question
    out = {key: value for key, value in (entities or {}).items() if key not in _PAGINATION_ENTITY_KEYS and key not in _NLU_ONLY_ENTITY_KEYS}
    out = _drop_impossible_bounds(out)
    raw_group_by = out.get("group_by")
    values = _extract_string_list(raw_group_by)
    if values:
        canonical = [_canonical_group_by(value) for value in values]
        if canonical != values:
            out["group_by"] = canonical[0] if isinstance(raw_group_by, str) else canonical
    return out


def _canonical_group_by(value: str) -> str:
    """ "per quarter" names the QUARTER grouping. Rasa's canonicalizer maps the
    bare word, but an entity that reaches us with its prefix still attached
    (the LLM intent fallback hands over the words as written) must resolve
    here, or the request is refused for a grouping it does support."""
    token = value.strip()
    for candidate in (token, _GROUP_BY_PREFIX_WORDS.sub("", token, count=1).strip()):
        if not candidate:
            continue
        upper = candidate.upper().replace(" ", "_")
        if upper in TIME_INTERVALS or upper == "HOSPITAL":
            return upper
        resolved = ssot_loader.resolve_groupby_canonical(candidate)
        if resolved is not None:
            return resolved
    return value


_BOUNDED_RANGE_KEYS = ("age", "nihss")


def _number_or_none(value: Any) -> Optional[float]:
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _range_the_clarification_is_about(outcome: VisualizationRequestOutcome, entities: Dict[str, Any]) -> Optional[str]:
    """Name the age/nihss range a clarify asks about when a bound for it was given."""
    clarification_type = (outcome.clarification_type or "").strip().lower().replace("_", " ")
    option_numbers = {_number_or_none(token) for option in outcome.clarification_options for token in re.findall(r"\d+(?:\.\d+)?", option)}
    option_numbers.discard(None)
    for key in _BOUNDED_RANGE_KEYS:
        given = {_number_or_none(value) for k in (key, f"{key}_lower", f"{key}_upper") for value in _extract_string_list(entities.get(k))}
        given.discard(None)
        if not given:
            continue
        if re.search(rf"\b{key}\b", clarification_type):
            return key
        if option_numbers and option_numbers <= given:
            return key
    return None


def _names_a_metric(option: str) -> bool:
    token = option.strip().upper().replace(" ", "_")
    if token in ssot_loader.get_metric_metadata():
        return True
    entry = ssot_loader.get_metric_text_lookup().get(ssot_loader.normalize_metric_text_key(option))
    return isinstance(entry, dict) and bool(entry.get("canonical"))


def _extract_date_bounds(entities: Dict[str, Any]) -> Optional[tuple[str, str]]:
    date_values = [d for d in _extract_string_list(entities.get("date")) if re.match(r"^\d{4}-\d{2}-\d{2}$", d)]
    if len(date_values) < 2:
        return None
    ordered = sorted(set(date_values))
    if len(ordered) < 2:
        return None
    return ordered[0], ordered[-1]


def _extract_statistical_cohort_tokens(entities: Dict[str, Any]) -> List[str]:
    tokens: List[str] = []

    for key in _STATISTICAL_COHORT_ENTITY_KEYS:
        value = entities.get(key)
        if value is None:
            continue

        if key == "mine" and bool(value):
            tokens.append("mine")
            continue

        if isinstance(value, str):
            token = value.strip()
            if token:
                tokens.append(token)
            continue

        if isinstance(value, list):
            for item in cast(List[Any], value):
                if isinstance(item, str) and item.strip():
                    tokens.append(item.strip())

    normalized: List[str] = []
    seen: set[str] = set()
    for token in tokens:
        marker = token.strip().lower()
        if not marker or marker in seen:
            continue
        seen.add(marker)
        normalized.append(token.strip())
    return normalized


def _extract_quarter_tokens(entities: Dict[str, Any]) -> List[str]:
    tokens: List[str] = []
    for raw in _extract_string_list(entities.get("quarter")) + _extract_string_list(entities.get("date")):
        token = raw.strip().upper().replace("_", " ")
        token = re.sub(r"\s+", " ", token)
        if re.match(r"^Q[1-4](?:\s+\d{4})?$", token):
            tokens.append(token)

    unique: List[str] = []
    seen: set[str] = set()
    for token in tokens:
        marker = token.lower()
        if marker in seen:
            continue
        seen.add(marker)
        unique.append(token)
    return unique


def _extract_iso_day_tokens(entities: Dict[str, Any]) -> List[str]:
    tokens: List[str] = []
    for raw in _extract_string_list(entities.get("date")):
        token = raw.strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}$", token):
            tokens.append(token)

    unique: List[str] = []
    seen: set[str] = set()
    for token in tokens:
        marker = token.lower()
        if marker in seen:
            continue
        seen.add(marker)
        unique.append(token)
    return unique


def _extract_period_tokens(entities: Dict[str, Any]) -> List[str]:
    tokens: List[str] = []
    month_names = (
        "JANUARY",
        "FEBRUARY",
        "MARCH",
        "APRIL",
        "MAY",
        "JUNE",
        "JULY",
        "AUGUST",
        "SEPTEMBER",
        "OCTOBER",
        "NOVEMBER",
        "DECEMBER",
        "JAN",
        "FEB",
        "MAR",
        "APR",
        "JUN",
        "JUL",
        "AUG",
        "SEP",
        "SEPT",
        "OCT",
        "NOV",
        "DEC",
    )
    month_pattern = "(?:" + "|".join(month_names) + ")"

    for raw in _extract_string_list(entities.get("date")):
        token = raw.strip().upper().replace("_", " ")
        token = re.sub(r"\s+", " ", token)
        if not token:
            continue
        if re.match(r"^\d{4}$", token):
            tokens.append(token)
            continue
        if re.match(r"^\d{4}-\d{2}$", token):
            tokens.append(token)
            continue
        if re.match(rf"^{month_pattern}\s+\d{{4}}$", token):
            tokens.append(token)
            continue
        if token in {
            "THIS YEAR",
            "LAST YEAR",
            "PREVIOUS YEAR",
            "THIS QUARTER",
            "LAST QUARTER",
            "PREVIOUS QUARTER",
            "THIS MONTH",
            "LAST MONTH",
            "PREVIOUS MONTH",
        }:
            tokens.append(token)

    unique: List[str] = []
    seen: set[str] = set()
    for token in tokens:
        marker = token.lower()
        if marker in seen:
            continue
        seen.add(marker)
        unique.append(token)
    return unique


def _has_explicit_temporal_comparison(entities: Dict[str, Any]) -> bool:
    if len(_extract_quarter_tokens(entities)) >= 2:
        return True

    if len(_extract_period_tokens(entities)) >= 2:
        return True

    # Two temporal cohorts may come as two explicit date ranges with four bounds.
    if len(_extract_iso_day_tokens(entities)) >= 4:
        return True

    return False


def _question_mentions_provider_group(question: str) -> bool:
    low = (question or "").strip().lower()
    if not low:
        return False
    return any(hint in low for hint in _PROVIDER_GROUP_HINTS)


def _question_mentions_provider(question: str) -> bool:
    low = (question or "").strip().lower()
    if not low:
        return False
    if _question_mentions_provider_group(low):
        return False
    return any(hint in low for hint in _PROVIDER_HINTS)


# Test names other than Mann-Whitney that SSOT/StatisticalTestType.yml has no entry
# for at all -- not a partial gap, these tests have zero execution support anywhere
# in the pipeline. Listed here purely so an explicit ask for one of them can be
# rejected immediately with an accurate name, instead of silently reaching the
# LLM planner, which has no valid schema representation for them either and
# only fails after several retries with a generic, unhelpful message.
_KNOWN_UNSUPPORTED_STAT_TEST_NAMES = (
    "wilcoxon",
    "student's t",
    "paired t-test",
    "paired t test",
    "t-test",
    "t test",
    "chi-square",
    "chi square",
    "anova",
    "kruskal-wallis",
    "kruskal wallis",
    "spearman",
    "pearson",
    "fisher's exact",
    "fisher exact",
    "kolmogorov",
)


def _detect_unsupported_statistical_test(question: str) -> Optional[str]:
    question_norm = (question or "").strip().lower()
    if not question_norm:
        return None
    if "mann-whitney" in question_norm or "mann whitney" in question_norm:
        return None
    for name in _KNOWN_UNSUPPORTED_STAT_TEST_NAMES:
        if name in question_norm:
            return name
    return None


def _validate_statistical_test_support(question: str) -> Optional[VisualizationRequestOutcome]:
    unsupported_name = _detect_unsupported_statistical_test(question)
    if unsupported_name is None:
        return None

    return VisualizationRequestOutcome(
        decision="reject",
        reason="unsupported_statistical_test",
        message=(f"I can't run a {unsupported_name} test yet -- Mann-Whitney U is the only statistical test currently supported. Ask me to compare two cohorts with a Mann-Whitney U test instead."),
        clarification_type=None,
        clarification_options=[],
        missing_fields=[],
    )


# Raw group_by entity values the NLU lookup table recognises that map directly onto a
# SplitSpec split kind rather than a time grain or a GroupByType.yml canonical field.
_DIRECT_SPLIT_KIND_GROUP_BY_TOKENS = {"STROKE_TYPE", "SEX_TYPE", "SEX", "AGE", "NIHSS"}
_DIRECT_SPLIT_KIND_BY_CANONICAL_FIELD = {
    "STROKE_TYPE": "STROKE_TYPE",
    "SEX_TYPE": "SEX",
    "SEX": "SEX",
    "AGE": "AGE",
    "NIHSS": "NIHSS",
}

_REDUNDANT_SELF_SPLIT_METRICS_BY_KIND = {
    "STROKE_TYPE": {"STROKE_TYPE"},
    "SEX": {"SEX"},
}


def _metric_ssot_unit(metric_code: str) -> Optional[str]:
    """Return the canonical SSOT unit for a metric, if one is declared."""
    if not isinstance(metric_code, str) or not metric_code.strip():
        return None

    metric_key = metric_code.strip().upper()
    metadata = ssot_loader.get_metric_metadata().get(metric_key, {})
    if not isinstance(metadata, dict):
        return None

    unit = metadata.get("unit")
    if isinstance(unit, str) and unit.strip():
        return unit.strip()

    numeric = metadata.get("numeric")
    if isinstance(numeric, dict):
        numeric_unit = numeric.get("unit")
        if isinstance(numeric_unit, str) and numeric_unit.strip():
            return numeric_unit.strip()

    return None


def _split_mixed_unit_charts(plan: AnalysisPlan) -> AnalysisPlan:
    """Split multi-metric charts into separate chart specs when units differ.

    A single chart is only valid when all included metrics share the same SSOT unit.
    Mixed-unit requests should fall back to multiple charts instead of producing an
    invalid combined chart that can fail downstream rendering.
    """
    charts = list(plan.charts or [])
    if not charts:
        return plan

    split_charts: List[ChartSpec] = []
    changed = False

    for chart in charts:
        metrics = list(chart.metrics or [])
        if len(metrics) <= 1:
            split_charts.append(chart)
            continue

        metric_units = []
        for metric in metrics:
            if not isinstance(metric.metric, str) or not metric.metric.strip():
                continue
            metric_units.append((metric, _metric_ssot_unit(metric.metric)))

        # Same metric across scopes is a comparison, not a unit mix, even when the metric has no unit.
        if len({metric.metric.strip().upper() for metric, _ in metric_units}) <= 1:
            split_charts.append(chart)
            continue

        declared_units = {unit for _, unit in metric_units if unit is not None}
        missing_units = [metric for metric, unit in metric_units if unit is None]

        if not missing_units and len(declared_units) <= 1:
            split_charts.append(chart)
            continue

        if missing_units:
            changed = True
            for metric in metrics:
                split_charts.append(
                    ChartSpec(
                        chart_type=chart.chart_type,
                        semantics=chart.semantics,
                        filters=chart.filters,
                        metrics=[metric],
                        numeric_resolution=chart.numeric_resolution,
                    )
                )
            continue

        if len(declared_units) > 1:
            changed = True
            for metric in metrics:
                split_charts.append(
                    ChartSpec(
                        chart_type=chart.chart_type,
                        semantics=chart.semantics,
                        filters=chart.filters,
                        metrics=[metric],
                        numeric_resolution=chart.numeric_resolution,
                    )
                )
            continue

        split_charts.append(chart)

    if not changed:
        return plan

    return AnalysisPlan(charts=split_charts or None, statistical_tests=plan.statistical_tests)


def _metric_synonym_texts(metric_codes: List[str]) -> List[str]:
    wanted = {code.strip().upper() for code in metric_codes if isinstance(code, str) and code.strip()}
    if not wanted:
        return []
    texts: List[str] = []
    for text, entry in ssot_loader.get_metric_text_lookup().items():
        canonical = entry.get("canonical") if isinstance(entry, dict) else None
        if isinstance(canonical, str) and canonical.strip().upper() in wanted:
            texts.append(text)
    return texts


_NAMED_SCOPE_TYPES = {"provider_name", "provider_group_name"}


def _option_key_named(metric_code: str, text: str) -> Optional[str]:
    """The key of the metric's option one of whose names, in any language, is `text`."""
    options = cast(Dict[str, Any], (ssot_loader.get_metric_metadata().get(metric_code) or {}).get("enum_options") or {})
    for key, entry in options.items():
        for names in cast(Dict[str, List[str]], entry["names"]).values():
            if any(ssot_loader.normalize_metric_text_key(name) == text for name in names):
                return key
    return None


@lru_cache(maxsize=1)
def _all_hospitals_phrases() -> List[str]:
    """The SSOT names of the ALL scope in every language, but the bare word
    ("all patients" names no hospitals)."""
    item = next((item for item in ssot_loader.get_ssot_items("ScopeType.yml") if item.get("canonical") == "ALL"), {})
    names = [str(name) for names in (item.get("synonyms") or {}).values() for name in names or []]
    return [phrase for phrase in (ssot_loader.normalize_metric_text_key(name) for name in names) if " " in phrase]


def _drop_unrequested_all_hospitals_scopes(plan: AnalysisPlan, question: str, entities: Dict[str, Any]) -> AnalysisPlan:
    """The planner writes an all_accessible scope where no hospital is named
    (a test of two stroke types, a test on a chart of my hospital); every
    hospital the user can see is then charted, and a test over them is
    refused. It is kept when the request names all hospitals, or the previous
    plan an edit carries over has it; otherwise the entry takes the default
    scope."""
    words = ssot_loader.normalize_metric_text_key(_user_words(question))
    previous_plan = question.split(NEWEST_INSTRUCTION)[0] if NEWEST_INSTRUCTION in (question or "") else ""
    if (
        any(scope.scope_type == "all_accessible" for scope in _extract_semantic_scopes(entities))
        or any(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", words) for phrase in _all_hospitals_phrases())
        or re.search(r'"scope_type":\s*"all_accessible"', previous_plan, re.IGNORECASE)
    ):
        return plan

    def default_scope(metrics: List[Any]) -> List[Any]:
        return [metric.model_copy(update={"origin_scope": None}) if metric.origin_scope is not None and metric.origin_scope.scope_type == "all_accessible" else metric for metric in metrics]

    charts = [chart.model_copy(update={"metrics": default_scope(list(chart.metrics))}) for chart in plan.charts or []]
    tests = [test.model_copy(update={"metrics": default_scope(list(test.metrics))}) for test in plan.statistical_tests or []]
    values = default_scope(list(plan.values or []))
    if charts == list(plan.charts or []) and tests == list(plan.statistical_tests or []) and values == list(plan.values or []):
        return plan
    logger.info("Dropping all-hospitals scopes the request does not name")
    return plan.model_copy(update={"charts": charts or None, "statistical_tests": tests or None, "values": values or None})


def _drop_hospital_scopes_from_metric_words(plan: AnalysisPlan, entities: Dict[str, Any]) -> AnalysisPlan:
    """Drop hospital/group name scopes the planner read out of the metric's own name.

    "imaging at first hospital" names the metric AA_IMAGING, not a hospital
    or provider group called "first hospital"; resolving a name like that
    either pages through every accessible provider and times out, or fails
    with "could not match that provider group". A named scope is kept
    whenever NLU saw a hospital or group name for it, and only dropped when
    its text is a fragment of one of the chart's (or value's) own metric
    synonyms, or is the name of one of the metric's options ("another
    hospital" of ARRIVAL_MODE), which then becomes the entry's categories.
    """
    named = [ssot_loader.normalize_metric_text_key(value) for key in ("hospital_name", "provider_name", "provider_group_name") for value in _extract_string_list(entities.get(key))]
    named = [token for token in named if token]

    def without_metric_word_scopes(metrics: List[MetricSpec]) -> List[MetricSpec]:
        codes = [metric.metric for metric in metrics if isinstance(metric.metric, str)]
        synonyms: Optional[List[str]] = None
        out: List[MetricSpec] = []
        for metric in metrics:
            scope = metric.origin_scope
            value_norm = ""
            if scope is not None and scope.scope_type in _NAMED_SCOPE_TYPES:
                value_norm = ssot_loader.normalize_metric_text_key(str(scope.value or scope.label or ""))
            if not value_norm or any(value_norm in token or token in value_norm for token in named):
                out.append(metric)
                continue
            option = _option_key_named(metric.metric, value_norm)
            if option is not None and not metric.categories:
                logger.info("Reading a named scope as the metric's option", extra={"scope_value": scope.value if scope is not None else None, "metric": metric.metric, "option": option})
                out.append(metric.model_copy(update={"origin_scope": None, "categories": [option]}))
                continue
            if synonyms is None:
                synonyms = _metric_synonym_texts(codes)
            if any(value_norm in synonym for synonym in synonyms):
                logger.info(
                    "Dropping named scope that is part of the metric name",
                    extra={"scope_type": scope.scope_type if scope is not None else None, "scope_value": scope.value if scope is not None else None, "metrics": codes},
                )
                out.append(metric.model_copy(update={"origin_scope": None}))
            else:
                out.append(metric)
        return out

    charts = [chart.model_copy(update={"metrics": without_metric_word_scopes(list(chart.metrics))}) for chart in plan.charts or []]
    values = [cast(ValueSpec, without_metric_word_scopes([value])[0]) for value in plan.values or []]
    if charts == list(plan.charts or []) and values == list(plan.values or []):
        return plan
    return plan.model_copy(update={"charts": charts or None, "values": values or None})


_PERIOD_MENTION = re.compile(
    r"\b(?:19|20)\d{2}\b"
    r"|\bq[1-4]\b"
    r"|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b"
    r"|\b(?:jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d"
    r"|\b(?:last|past|previous|this|current)\s+(?:\d+\s+)?(?:day|week|month|quarter|year)s?\b"
    r"|\b(?:ytd|year to date)\b",
    re.IGNORECASE,
)


def _drop_unrequested_explicit_periods(plan: AnalysisPlan, question: str, entities: Dict[str, Any]) -> AnalysisPlan:
    """Strip explicit periods the planner made up for a plain "per quarter".

    semantics.time.periods is for periods the user named ("Q1 2023 and Q3
    2025"); a grain word on its own means the default window. Live,
    "percentage of AA_DTN_LE60 per quarter" came back as the four quarters
    of 2023. Any period reference in the question or a date entity keeps
    the planner's periods.
    """
    if _extract_string_list(entities.get("date")) or _PERIOD_MENTION.search(question or ""):
        return plan
    plan_changed = False
    charts: List[ChartSpec] = []
    for chart in plan.charts or []:
        semantics = chart.semantics
        if semantics is None or semantics.time is None or not semantics.time.periods:
            charts.append(chart)
            continue
        logger.info("Dropping explicit periods the question never named", extra={"periods": [period.model_dump() for period in semantics.time.periods]})
        time_spec = semantics.time.model_copy(update={"periods": None})
        charts.append(chart.model_copy(update={"semantics": semantics.model_copy(update={"time": time_spec})}))
        plan_changed = True
    if not plan_changed:
        return plan
    return plan.model_copy(update={"charts": charts})


def _default_trend_grain(plan: AnalysisPlan) -> AnalysisPlan:
    """A TREND chart is a series over time: without a grain or named periods it
    is plotted per quarter, over the default range for that grain."""
    for chart in plan.charts or []:
        semantics = chart.semantics
        if semantics is None or semantics.intent != "TREND":
            continue
        time = semantics.time
        if time is None:
            semantics.time = TimeSemanticsSpec(grain="QUARTER")
        elif not time.grain and not time.periods:
            time.grain = "QUARTER"
    return plan


def _normalize_generated_plan(plan: AnalysisPlan, question: str, entities: Dict[str, Any]) -> AnalysisPlan:
    plan = _normalize_plan_semantic_splits(plan)
    plan = _split_mixed_unit_charts(plan)
    plan = _drop_hospital_scopes_from_metric_words(plan, entities)
    plan = _drop_unrequested_all_hospitals_scopes(plan, question, entities)
    plan = _drop_unrequested_explicit_periods(plan, question, entities)
    return _default_trend_grain(plan)


def _normalize_plan_semantic_splits(plan: AnalysisPlan) -> AnalysisPlan:
    """Normalize planner split semantics into compiler-supported forms.

    The retrieval compiler expects direct split kinds (STROKE_TYPE/SEX/AGE/NIHSS)
    for category fan-out. Some generated plans encode these as CANONICAL splits,
    which are valid schema but can fail compilation at runtime.
    """
    charts = list(plan.charts or [])
    if not charts:
        return plan

    for chart in charts:
        semantics = chart.semantics
        if semantics is None or not semantics.splits:
            continue

        metric_codes = {(metric.metric or "").strip().upper() for metric in chart.metrics or [] if isinstance(metric.metric, str) and metric.metric.strip()}

        normalized_splits: List[SplitSpec] = []
        changed = False
        for split in semantics.splits:
            kind = (split.kind or "").strip().upper()

            # If the metric itself is already an enum distribution axis, splitting by
            # that exact same axis creates a self-split that distorts chart shape.
            if kind in _REDUNDANT_SELF_SPLIT_METRICS_BY_KIND:
                redundant_metrics = _REDUNDANT_SELF_SPLIT_METRICS_BY_KIND[kind]
                if any(metric in metric_codes for metric in redundant_metrics):
                    changed = True
                    continue

            if kind != "CANONICAL":
                normalized_splits.append(split)
                continue

            field = (split.field or "").strip().upper()
            mapped_kind = _DIRECT_SPLIT_KIND_BY_CANONICAL_FIELD.get(field)
            if mapped_kind is None and not field and "STROKE_TYPE" in metric_codes:
                mapped_kind = "STROKE_TYPE"

            if mapped_kind is None:
                normalized_splits.append(split)
                continue

            redundant_metrics = _REDUNDANT_SELF_SPLIT_METRICS_BY_KIND.get(mapped_kind)
            if redundant_metrics and any(metric in metric_codes for metric in redundant_metrics):
                changed = True
                continue

            replacement = SplitSpec(
                kind=mapped_kind,
                categories=list(split.categories) if split.categories is not None else None,
                buckets=list(split.buckets) if split.buckets is not None else None,
            )
            normalized_splits.append(replacement)
            changed = True

        if changed:
            semantics.splits = normalized_splits or None

    return plan


@lru_cache(maxsize=1)
def _risk_factor_filter_terms() -> Dict[str, str]:
    """Map lowercase risk-factor keywords -> a human label, sourced from the SSOT
    RISK_FACTORS_TYPE enum (MetricType.yml) rather than a hand-maintained list.

    RISK_FACTORS_TYPE is real and queryable as a metric, but confirmed (via the
    real GraphQL API's schema.gql: EnumCaseFilter only covers
    strokeType/sexType/arrivalMode) to have zero filter-input support -- a
    permanent third-party backend limitation, not an Action-side schema gap.
    This powers a fast, accurate rejection when a risk factor is mentioned as a
    filter/cohort qualifier on some other metric, instead of letting the LLM
    planner hallucinate an invalid filter and fail slowly with a generic message.
    """
    terms: Dict[str, str] = {}
    try:
        items = ssot_loader.get_ssot_items("MetricType.yml")
    except Exception:
        return terms

    risk_factors = next((item for item in items if item.get("canonical") == "RISK_FACTORS_TYPE"), None)
    if not risk_factors:
        return terms

    for entry in risk_factors.get("Enum") or []:
        key = str(entry.get("key") or "").strip()
        if not key:
            continue
        core = key
        for prefix in ("risk_", "before_onset_"):
            if core.startswith(prefix):
                core = core[len(prefix) :]
        label = core.replace("_", " ").strip()
        if label and len(label) >= 3:
            terms.setdefault(label.lower(), label)

    return terms


def _requested_metric_text_spans(question: str, entities: Dict[str, Any]) -> List[tuple[int, int]]:
    question_text = (question or "").strip().lower()
    if not question_text:
        return []

    lookup = ssot_loader.get_metric_text_lookup()
    question_norm = ssot_loader.normalize_metric_text_key(question_text)
    metric_entries: Dict[str, Dict[str, Any]] = {}

    for metric in _extract_string_list(entities.get("metric")):
        metric_norm = ssot_loader.normalize_metric_text_key(metric)
        if not metric_norm:
            continue
        entry = lookup.get(metric_norm)
        canonical = entry.get("canonical") if entry is not None else None
        if isinstance(canonical, str) and canonical.strip():
            metric_entries.setdefault(canonical.strip().upper(), entry)

    # Rasa may omit the metric entity even when the user uses an exact SSOT
    # synonym. Recover only complete metric-text phrases present in the
    # question so their overlapping risk-factor terms are protected.
    for metric_text, entry in lookup.items():
        if not re.search(r"(?<!\w)" + re.escape(metric_text) + r"(?!\w)", question_norm):
            continue
        canonical = entry.get("canonical")
        if isinstance(canonical, str) and canonical.strip():
            metric_entries.setdefault(canonical.strip().upper(), entry)

    spans: List[tuple[int, int]] = []

    for entry in metric_entries.values():
        candidates: List[str] = []
        canonical = entry.get("canonical")
        if isinstance(canonical, str) and canonical.strip():
            candidates.append(canonical.strip())

        for synonym in cast(List[Any], entry.get("synonyms") or []):
            if isinstance(synonym, str) and synonym.strip():
                candidates.append(synonym.strip())

        for candidate in candidates:
            candidate_norm = ssot_loader.normalize_metric_text_key(candidate)
            if not candidate_norm:
                continue
            parts = [re.escape(token) for token in candidate_norm.split() if token]
            if not parts:
                continue
            pattern = re.compile(r"(?<!\w)" + r"\W+".join(parts) + r"(?!\w)")
            for match in pattern.finditer(question_text):
                spans.append(match.span())

    unique_spans: List[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for span in spans:
        if span in seen:
            continue
        seen.add(span)
        unique_spans.append(span)
    return unique_spans


def _span_overlaps(span_a: tuple[int, int], span_b: tuple[int, int]) -> bool:
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def _detect_unsupported_risk_factor_filter(question: str, entities: Dict[str, Any]) -> Optional[str]:
    question_norm = (question or "").strip().lower()
    if not question_norm:
        return None

    # If the user is actually asking about risk factors as the metric itself
    # (e.g. "show risk factor distribution"), that's fully supported -- only
    # flag when a *different* metric is requested and a risk factor shows up
    # as an incidental qualifier ("...for patients with hypertension").
    metric_values = [m.upper() for m in _extract_string_list(entities.get("metric"))]
    if "RISK_FACTORS_TYPE" in metric_values:
        return None

    # Valid standalone metrics can legitimately contain the VTE abbreviation in
    # their canonical names (e.g. VTE_INTERVENTION_AIS). These must not be
    # mistaken for a risk-factor filter phrase just because the word "vte" is
    # present in the question.
    for metric in metric_values:
        if metric.startswith("VTE_"):
            return None

    protected_metric_spans = _requested_metric_text_spans(question, entities)

    for term, label in _risk_factor_filter_terms().items():
        # Leading boundary only (not trailing), so a plural like "smokers"
        # still matches the SSOT term "smoker". Best-effort, not exhaustive --
        # this is a fast path; anything it misses still falls through to the
        # slower LLM plan-generation path, which fails safely via
        # _build_empty_plan_clarification.
        matches = list(re.finditer(r"\b" + re.escape(term), question_norm))
        if not matches:
            continue

        has_non_metric_occurrence = False
        for match in matches:
            term_span = match.span()
            if any(_span_overlaps(term_span, metric_span) for metric_span in protected_metric_spans):
                continue
            has_non_metric_occurrence = True
            break

        if has_non_metric_occurrence:
            return label
    return None


def _validate_risk_factor_filter_support(question: str, entities: Dict[str, Any]) -> Optional[VisualizationRequestOutcome]:
    label = _detect_unsupported_risk_factor_filter(question, entities)
    if label is None:
        return None

    return VisualizationRequestOutcome(
        decision="reject",
        reason="unsupported_risk_factor_filter",
        message=(
            f"I can't filter by {label} yet -- risk factors like this are queryable as their own "
            "metric, but the underlying data API has no way to use them as a filter on a different "
            "metric. Ask me to chart risk factors directly instead, without combining it with another metric."
        ),
        clarification_type=None,
        clarification_options=[],
        missing_fields=[],
    )


def _requested_scope_grouping(question: str) -> Optional[str]:
    low = (question or "").strip().lower()
    if not low:
        return None
    if any(hint in low for hint in _COUNTRY_GROUPING_HINTS):
        return "country"
    # "by hospital group X" scopes the request to a provider group; it is not
    # a request for one series per hospital.
    if "hospital group" in low or _question_mentions_provider_group(low):
        return None
    if any(hint in low for hint in _HOSPITAL_GROUPING_HINTS):
        return "hospital"
    return None


def _hospital_cohorts_named(entities: Dict[str, Any]) -> bool:
    if entities.get("mine"):
        return True
    for key in ("hospital_name", "provider_name", "provider_id"):
        if _extract_string_list(entities.get(key)):
            return True
    # Only a reference to a specific hospital counts; "all hospitals" is a
    # single aggregated scope, not a set of cohorts.
    scope_refs = _extract_string_list(entities.get("hospital_scope_reference")) + _extract_string_list(entities.get("scope"))
    return any(ref.strip().lower() in _MINE_SCOPE_TOKENS for ref in scope_refs)


def _country_cohorts_named(entities: Dict[str, Any]) -> bool:
    return bool(_extract_string_list(entities.get("country_code")) or entities.get("country_average"))


def _validate_scope_grouping_cohorts(question: str, entities: Dict[str, Any]) -> Optional[VisualizationRequestOutcome]:
    # Without named cohorts no plan can express a per-hospital/per-country
    # chart: the planner either drops the grouping silently or folds every
    # accessible provider into one query. Ask instead. Statistical tests
    # define their cohorts through their own validators.
    has_chart_type = bool(_extract_string_list(entities.get("chart_type")))
    if not has_chart_type and _has_statistical_test_signal(question, entities):
        return None

    grouping = _requested_scope_grouping(question)
    if grouping is None:
        return None
    if grouping == "hospital" and _hospital_cohorts_named(entities):
        return None
    if grouping == "country" and _country_cohorts_named(entities):
        return None

    return VisualizationRequestOutcome(
        decision="clarify",
        reason="missing_scope_grouping_cohorts",
        message=_SCOPE_GROUPING_MESSAGES[grouping],
        clarification_type="analysis_plan",
        clarification_options=[],
        missing_fields=[],
    )


def _validate_group_by_support(question: str, entities: Dict[str, Any]) -> Optional[VisualizationRequestOutcome]:
    # Statistical-test plans compare cohorts via OriginScope/DataOrigin on each
    # MetricSpec (see _build_deterministic_statistical_plan) -- they never use
    # SplitSpec/group_by at all. NLU can still attach a group_by=HOSPITAL entity
    # to "...against X hospital using a Mann-Whitney test" phrasing even though
    # it's irrelevant there, so this check only applies to chart requests.
    #
    # _has_statistical_test_signal's keyword scan matches broadly on words like
    # "compare", which also appears in plain chart requests ("compare my DTN
    # per quarter with X hospital using a line chart") -- too loose to gate on
    # here. A present chart_type entity is the precise signal: it means the
    # request is unambiguously routed toward a chart, so group_by must still be
    # validated even if the wording happens to also trip the stat-test scan.
    has_chart_type = bool(_extract_string_list(entities.get("chart_type")))
    if not has_chart_type and _has_statistical_test_signal(question, entities):
        return None

    raw_values = _extract_string_list(entities.get("group_by"))
    if not raw_values:
        return None

    unsupported: List[str] = []
    for raw in raw_values:
        token = raw.strip().upper()
        if not token:
            continue
        if token in TIME_INTERVALS:
            continue
        if token in _DIRECT_SPLIT_KIND_GROUP_BY_TOKENS:
            continue
        # HOSPITAL is intentionally not routed through SplitSpec -- there is no
        # server-side or client-side split kind for it. It's handled entirely
        # at the planning layer instead: the plan-generation prompt/examples
        # teach the LLM to express hospital comparison as separate MetricSpec
        # entries with their own originScope (see
        # example_dtn_my_hospital_vs_named_hospital_quarterly_line), which
        # resolve_plan_metric_origins already executes generically for both
        # charts and statistical tests. Whether those entries can be named at
        # all is checked by _validate_scope_grouping_cohorts.
        if token == "HOSPITAL":
            continue
        if ssot_loader.resolve_groupby_canonical(token) is not None:
            continue
        unsupported.append(raw.strip())

    if not unsupported:
        return None

    names = ", ".join(sorted(set(unsupported)))
    return VisualizationRequestOutcome(
        decision="clarify",
        reason="unsupported_group_by_dimension",
        message=(
            f"I can't group or split a chart by {names} yet. I can group by stroke type, sex, time period (month/quarter/year), EMS prenotification, first contact place, IVT department, or INR mode."
        ),
        clarification_type="analysis_plan",
        clarification_options=[],
        missing_fields=[],
    )


def _validate_statistical_entity_readiness(question: str, entities: Dict[str, Any]) -> Optional[VisualizationRequestOutcome]:
    if not _has_statistical_test_signal(question, entities):
        return None

    provider_group_ids = _extract_provider_group_ids(entities)
    provider_ids = _extract_provider_ids(entities)
    mentions_provider_group = _question_mentions_provider_group(question)
    mentions_provider = _question_mentions_provider(question)

    if mentions_provider_group and len(provider_group_ids) < 2:
        return VisualizationRequestOutcome(
            decision="clarify",
            reason="missing_provider_group_cohorts",
            message=("Your request mentions provider groups, but I do not have two provider-group cohorts. Please provide provider group A and provider group B explicitly."),
            clarification_type="analysis_plan",
            clarification_options=[],
            missing_fields=["provider_group_id"],
        )

    if mentions_provider and len(provider_ids) < 2:
        return VisualizationRequestOutcome(
            decision="clarify",
            reason="missing_provider_cohorts",
            message=("Your request mentions providers, but I do not have two provider cohorts. Please provide provider A and provider B explicitly."),
            clarification_type="analysis_plan",
            clarification_options=[],
            missing_fields=["provider_id"],
        )

    cohort_tokens = _extract_statistical_cohort_tokens(entities)
    if _has_explicit_temporal_comparison(entities):
        return None

    if len(cohort_tokens) < 2:
        return VisualizationRequestOutcome(
            decision="clarify",
            reason="missing_statistical_cohorts",
            message=("I can run this statistical test only with two explicit cohorts. Please provide cohort A and cohort B (for example two providers or provider groups)."),
            clarification_type="analysis_plan",
            clarification_options=[],
            missing_fields=["statistical_cohorts"],
        )

    return None


def _coerce_origin_scope(scope_type: str, value: Any = None, label: Optional[str] = None, country_code: Optional[str] = None) -> OriginScopeSpec:
    payload: Dict[str, Any] = {"scopeType": scope_type}
    if value is not None:
        payload["value"] = value
    if label is not None:
        payload["label"] = label
    if country_code is not None:
        payload["countryCode"] = country_code
    return OriginScopeSpec.model_validate(payload)


def _extract_semantic_scopes(entities: Dict[str, Any]) -> List[OriginScopeSpec]:
    scopes: List[OriginScopeSpec] = []

    if entities.get("mine"):
        scopes.append(_coerce_origin_scope("mine", label="mine"))

    scope_refs = _extract_string_list(entities.get("hospital_scope_reference")) + _extract_string_list(entities.get("scope"))
    for scope_ref in scope_refs:
        normalized = scope_ref.strip().lower()
        if normalized in {"mine", "my hospital", "our hospital", "ours"}:
            scopes.append(_coerce_origin_scope("mine", label="mine"))
        elif normalized in {"all", "all hospitals", "all accessible"}:
            scopes.append(_coerce_origin_scope("all_accessible", label="all accessible"))

    hospital_names = _extract_string_list(entities.get("hospital_name"))
    for hospital_name in hospital_names:
        scopes.append(_coerce_origin_scope("provider_name", value=hospital_name, label=hospital_name))

    provider_names = _extract_string_list(entities.get("provider_name"))
    for provider_name in provider_names:
        scopes.append(_coerce_origin_scope("provider_name", value=provider_name, label=provider_name))

    provider_group_names = _extract_string_list(entities.get("provider_group_name"))
    for provider_group_name in provider_group_names:
        scopes.append(_coerce_origin_scope("provider_group_name", value=provider_group_name, label=provider_group_name))

    country_codes = _extract_string_list(entities.get("country_code"))
    for country_code in country_codes:
        scopes.append(_coerce_origin_scope("country_code", value=country_code, country_code=country_code, label=country_code))

    if entities.get("country_average"):
        country_average_values = _extract_string_list(entities.get("country_average"))
        if country_average_values:
            for country_code in country_average_values:
                scopes.append(_coerce_origin_scope("country_average", value=country_code, country_code=country_code, label=country_code))
        else:
            scopes.append(_coerce_origin_scope("country_average", label="country average"))

    return scopes


def _patient_cohort_filters(entities: Dict[str, Any]) -> Optional[List[Union[SexFilter, StrokeFilter]]]:
    """Two sexes or two stroke types named: the filters of the two cohorts. A
    value the filter does not take leaves the cohorts to the planner."""
    for key, filter_type in (("sex", SexFilter), ("stroke_type", StrokeFilter)):
        values = list(dict.fromkeys(value.upper() for value in _extract_string_list(entities.get(key))))
        if len(values) == 2:
            try:
                return [filter_type(value=value) for value in values]
            except ValidationError:
                return None
    return None


def _build_deterministic_statistical_plan(
    question: str,
    entities: Dict[str, Any],
) -> Optional[AnalysisPlan]:
    if not _has_statistical_test_signal(question, entities):
        return None

    metric = _extract_metric_code(entities)
    provider_group_ids = _extract_provider_group_ids(entities)
    provider_ids = _extract_provider_ids(entities)
    semantic_scopes = _extract_semantic_scopes(entities)
    mentions_provider_group = _question_mentions_provider_group(question)
    mentions_provider = _question_mentions_provider(question)
    bounds = _extract_date_bounds(entities)

    if metric is None or bounds is None:
        return None

    start_date, end_date = bounds
    metrics: List[CohortSpec]
    patient_cohorts = _patient_cohort_filters(entities)

    if len(semantic_scopes) >= 2:
        metrics = [
            CohortSpec(metric=metric, originScope=semantic_scopes[0]),
            CohortSpec(metric=metric, originScope=semantic_scopes[1]),
        ]
    elif patient_cohorts is not None:
        scope = semantic_scopes[0] if semantic_scopes else None
        metrics = [CohortSpec(metric=metric, originScope=scope, filters=cohort) for cohort in patient_cohorts]
    elif mentions_provider_group and len(provider_group_ids) >= 2:
        cohort_a = provider_group_ids[0]
        cohort_b = provider_group_ids[1]
        metrics = [
            CohortSpec(metric=metric, dataOrigin=DataOriginSpec(providerGroupId=[cohort_a])),
            CohortSpec(metric=metric, dataOrigin=DataOriginSpec(providerGroupId=[cohort_b])),
        ]
    elif mentions_provider and len(provider_ids) >= 2:
        cohort_a = provider_ids[0]
        cohort_b = provider_ids[1]
        metrics = [
            CohortSpec(metric=metric, dataOrigin=DataOriginSpec(providerId=[cohort_a])),
            CohortSpec(metric=metric, dataOrigin=DataOriginSpec(providerId=[cohort_b])),
        ]
    elif len(provider_group_ids) >= 2:
        cohort_a = provider_group_ids[0]
        cohort_b = provider_group_ids[1]
        metrics = [
            CohortSpec(metric=metric, dataOrigin=DataOriginSpec(providerGroupId=[cohort_a])),
            CohortSpec(metric=metric, dataOrigin=DataOriginSpec(providerGroupId=[cohort_b])),
        ]
    elif len(provider_ids) >= 2:
        cohort_a = provider_ids[0]
        cohort_b = provider_ids[1]
        metrics = [
            CohortSpec(metric=metric, dataOrigin=DataOriginSpec(providerId=[cohort_a])),
            CohortSpec(metric=metric, dataOrigin=DataOriginSpec(providerId=[cohort_b])),
        ]
    else:
        return None

    return AnalysisPlan(
        charts=None,
        statistical_tests=[
            StatisticalTestSpec(
                test_type="MANN_WHITNEY_U_TEST",
                metrics=metrics,
                filters=AndFilter(
                    and_=[
                        DateFilter(operator="GE", value=start_date),
                        DateFilter(operator="LE", value=end_date),
                    ]
                ),
            )
        ],
    )


def _cohort(metric: Optional[CohortSpec]) -> Optional[Dict[str, Any]]:
    """The data a test entry is drawn from: its data origin, else its scope, as
    the resolver reads it, and the patients its filters keep. A label names
    nothing."""
    if metric is None:
        return None
    if metric.data_origin is not None:
        source: Dict[str, Any] = {"origin": metric.data_origin.model_dump(exclude_none=True)}
    elif metric.origin_scope is not None:
        source = {"scope": metric.origin_scope.model_dump(exclude={"label"}, exclude_none=True)}
    else:
        source = {}
    filters = metric.filters.model_dump(exclude_none=True) if metric.filters is not None else None
    return {**source, "filters": filters} if source or filters is not None else None


def _has_distinct_metric_cohorts(metric_a: Optional[CohortSpec], metric_b: Optional[CohortSpec]) -> bool:
    cohort_a, cohort_b = _cohort(metric_a), _cohort(metric_b)
    return cohort_a is not None and cohort_b is not None and cohort_a != cohort_b


def _validate_statistical_plan_readiness(plan: AnalysisPlan) -> Optional[VisualizationRequestOutcome]:
    logger.info("Entering _validate_statistical_plan_readiness")
    tests = list(plan.statistical_tests or [])
    logger.info("Statistical readiness received %d test(s)", len(tests))
    if not tests:
        return None

    index = 0
    while index < len(tests):
        test = tests[index]
        test_type = (test.test_type or "").upper().strip()
        logger.info("Validating test index=%d type=%s", index, test_type)
        if test_type != "MANN_WHITNEY_U_TEST":
            index += 1
            continue

        metrics = list(test.metrics or [])
        logger.info("Mann-Whitney test index=%d has %d metric cohort(s)", index, len(metrics))
        if len(metrics) < 2:
            return VisualizationRequestOutcome(
                decision="clarify",
                reason="missing_statistical_cohorts",
                message=("I can run Mann-Whitney U only with two explicit cohorts. Please provide cohort A and cohort B to compare."),
                clarification_type="analysis_plan",
                clarification_options=[],
                missing_fields=["statistical_cohorts"],
            )

        logger.info("Checking cohort distinctness for Mann-Whitney test index=%d", index)
        if not _has_distinct_metric_cohorts(metrics[0], metrics[1]):
            return VisualizationRequestOutcome(
                decision="clarify",
                reason="missing_statistical_cohorts",
                message=("Mann-Whitney U requires two distinct cohorts. Please provide different cohort filters or scopes for each comparison group."),
                clarification_type="analysis_plan",
                clarification_options=[],
                missing_fields=["statistical_cohorts"],
            )

        index += 1

    return None


def _decision_stage(
    question: str,
    entities: Dict[str, Any],
    language: Optional[str],
    conversation_history: Optional[List[str]] = None,
    pending_clarification: Optional[Dict[str, Any]] = None,
) -> VisualizationRequestOutcome:
    return _settle(_ask_decision_model(question, entities, language, conversation_history), question, entities, pending_clarification)


def _settle(
    asked: VisualizationRequestOutcome,
    question: str,
    entities: Dict[str, Any],
    pending_clarification: Optional[Dict[str, Any]],
) -> VisualizationRequestOutcome:
    """The decision model's judgement through the safeguards, which read the user's own words."""
    outcome = _apply_decision_safeguards(asked, _user_words(question), entities, pending_clarification)
    outcome.edits_previous_plan = asked.edits_previous_plan
    # A chart type named asks for a chart, which a number cannot be.
    outcome.answer = "chart" if asked.answer == "number" and _entity_present(entities, "chart_type") else asked.answer
    return outcome


def _ask_decision_model(
    question: str,
    entities: Dict[str, Any],
    language: Optional[str],
    conversation_history: Optional[List[str]],
) -> VisualizationRequestOutcome:
    llm = _get_llm()
    if llm is None:
        raise RuntimeError("LLM unavailable")

    chain = _DECISION_PROMPT | llm
    payload = {
        "language": (language or "en").strip() or "en",
        "question": question or "",
        "entities_json": entities_json(entities or {}),
        "chart_types_json": json.dumps(_chart_types(), ensure_ascii=False),
        "conversation_history_json": json.dumps(conversation_history or [], ensure_ascii=False),
    }

    # One retry on a malformed decision value: unlike generate_analysis_plan
    # (pipeline.py), which already retries with validation feedback on a bad
    # response, this call previously had zero retry -- any single malformed
    # "decision" (observed live via CVaLab, outside {proceed, clarify,
    # reject}) fell straight through to orchestrate_visualization_request's
    # generic exception handler ("orchestrator_failed", a vague "I need more
    # detail" message even for a well-formed request). A same-input retry is
    # cheap and mirrors the plan-generation stage's own established pattern.
    parsed: Dict[str, Any] = {}
    decision_raw = ""
    recovered_reason: Optional[str] = None
    last_bad_decision: Optional[str] = None
    for attempt in range(2):
        parsed = _invoke_chain(chain, payload)
        logger.info("Decision stage raw response (attempt %d): %s", attempt + 1, parsed)
        decision_raw = str(parsed.get("decision") or "").strip().lower()
        if decision_raw in {"proceed", "clarify", "reject"}:
            break
        if decision_raw in _REASON_IMPLIES_DECISION:
            recovered_reason = decision_raw
            decision_raw = _REASON_IMPLIES_DECISION[decision_raw]
            break
        last_bad_decision = decision_raw
    else:
        raise ValueError(f"Invalid decision from decision stage after retry: {last_bad_decision!r}")

    reason = recovered_reason or str(parsed.get("reason") or "").strip() or "llm_orchestrator"
    missing_fields = _coerce_missing_fields(parsed.get("missing_fields"))
    clarification_type = parsed.get("clarification_type")
    clarification_options = _coerce_options(parsed.get("clarification_options"))
    llm_message_raw = parsed.get("message")
    llm_message = llm_message_raw.strip() if isinstance(llm_message_raw, str) and llm_message_raw.strip() else None

    edits_raw = parsed.get("edits_previous_plan")
    answer_raw = parsed.get("answer_form")
    return VisualizationRequestOutcome(
        decision=cast(OutcomeDecision, decision_raw),
        reason=reason,
        message=llm_message,
        clarification_type=clarification_type.strip() if isinstance(clarification_type, str) and clarification_type.strip() else None,
        clarification_options=clarification_options,
        missing_fields=missing_fields,
        edits_previous_plan=edits_raw if isinstance(edits_raw, bool) else None,
        answer=answer_raw if answer_raw in get_args(AnswerForm) else None,
    )


def _apply_decision_safeguards(
    outcome: VisualizationRequestOutcome,
    question: str,
    entities: Dict[str, Any],
    pending_clarification: Optional[Dict[str, Any]],
) -> VisualizationRequestOutcome:
    # Deterministic safeguard: reason taxonomy is authoritative. If the model
    # says missing_required_fields but emits reject, normalize to clarify.
    reason_norm = outcome.reason.strip().lower().replace(" ", "_")
    asked_for_a_test = outcome.answer == "test"
    if outcome.decision == "reject" and reason_norm == "missing_required_fields":
        outcome = VisualizationRequestOutcome(
            decision="clarify",
            reason=outcome.reason,
            message=outcome.message,
            clarification_type=outcome.clarification_type,
            clarification_options=outcome.clarification_options,
            missing_fields=outcome.missing_fields,
        )

    metric_clarification_options = _normalized_metric_clarification_options(entities)
    if reason_norm == "ambiguous_request" and len(metric_clarification_options) >= 2:
        outcome = VisualizationRequestOutcome(
            decision="clarify",
            reason=outcome.reason,
            message=outcome.message,
            clarification_type="metric",
            clarification_options=metric_clarification_options,
            missing_fields=outcome.missing_fields,
        )

    # Deterministic safeguard: a metric question nobody can answer. Observed
    # live with STROKE_TYPE resolved: "which metric, ISHEMIC_STROKES or
    # PERCENT_ISCHEMIC_STROKES?", neither of which exists. One resolved
    # metric and no real alternative on offer leaves nothing to clarify.
    clarification_type_norm = (outcome.clarification_type or "").strip().lower()
    asks_for_metric = clarification_type_norm == "metric" or (not clarification_type_norm and reason_norm == "ambiguous_request" and bool(outcome.clarification_options))
    if (
        outcome.decision == "clarify"
        and asks_for_metric
        and not outcome.missing_fields
        and len(metric_clarification_options) == 1
        and not any(_names_a_metric(option) for option in outcome.clarification_options)
    ):
        logger.info("Metric clarification offers no real metric; proceeding with %s", metric_clarification_options[0], extra={"options": outcome.clarification_options})
        return VisualizationRequestOutcome(
            decision="proceed",
            reason="all_required_fields_present",
            message=None,
            clarification_type=None,
            clarification_options=[],
            missing_fields=[],
        )

    # Deterministic safeguard: a bound that was given is not a choice to
    # make. Observed live with age_lower=50 and age_upper=50 ("over 50 and
    # under 50"): "Please specify if you want data for patients over 50 or
    # under 50." The prompt already forbids the question; this enforces it.
    if outcome.decision == "clarify" and not outcome.missing_fields:
        range_key = _range_the_clarification_is_about(outcome, entities)
        if range_key is not None:
            logger.info("Clarification asks about the %s range that was already given; proceeding", range_key, extra={"options": outcome.clarification_options})
            return VisualizationRequestOutcome(
                decision="proceed",
                reason="all_required_fields_present",
                message=None,
                clarification_type=None,
                clarification_options=[],
                missing_fields=[],
            )

    # Deterministic safeguard: don't trust a missing_fields claim that
    # contradicts ENTITIES_JSON itself (see _drop_falsely_missing_fields).
    if outcome.decision != "proceed" and outcome.missing_fields:
        corrected_missing = _drop_falsely_missing_fields(outcome.missing_fields, entities)
        if not corrected_missing:
            return VisualizationRequestOutcome(
                decision="proceed",
                reason="all_required_fields_present",
                message=None,
                clarification_type=None,
                clarification_options=[],
                missing_fields=[],
            )
        if corrected_missing != outcome.missing_fields:
            outcome = VisualizationRequestOutcome(
                decision=outcome.decision,
                reason=outcome.reason,
                message=outcome.message,
                clarification_type=outcome.clarification_type,
                clarification_options=outcome.clarification_options,
                missing_fields=corrected_missing,
            )

    # Deterministic safeguard: a chart or number request needs only a metric.
    # With one present, a claim that a required field is missing (chart type,
    # test type, time scope, stroke type) is not a question to ask. An
    # ambiguity is a different reason and keeps its question.
    if (
        outcome.decision == "clarify"
        and (bool(outcome.missing_fields) or reason_norm == "missing_required_fields")
        and reason_norm != "ambiguous_request"
        and _entity_present(entities, "metric")
        and not asked_for_a_test
        and not _has_statistical_test_signal(question, entities)
    ):
        logger.info("Clarification asks for fields a chart request does not need; proceeding", extra={"missing_fields": outcome.missing_fields})
        return VisualizationRequestOutcome(
            decision="proceed",
            reason="all_required_fields_present",
            message=None,
            clarification_type=None,
            clarification_options=[],
            missing_fields=[],
        )

    # Deterministic safeguard: a quarter, month or year reference ("Q1 2023",
    # "March 2025", "2024") is a valid period, not a malformed date. Read from
    # the question, since the date entities can miss the year or hold other words.
    # A question with a metric and no date at all has no date to be invalid.
    if outcome.decision == "reject" and "invalid_date_format" in outcome.reason.strip().lower().replace(" ", "_"):
        date_tokens = _DATE_LIKE_TOKEN.findall(question or "")
        no_date = not date_tokens and _entity_present(entities, "metric")
        if no_date or (date_tokens and all(_looks_like_period_reference(token) for token in date_tokens)):
            return VisualizationRequestOutcome(
                decision="proceed",
                reason="all_required_fields_present",
                message=None,
                clarification_type=None,
                clarification_options=[],
                missing_fields=[],
            )

    # Deterministic safeguard: a request with a real, present metric cannot be
    # genuinely out of scope -- Rasa's own intent routing already established
    # this is a visualization request before this stage ever runs (this
    # action only fires for generate_visualization). Observed: the LLM
    # sometimes rejects such a request as out_of_scope when the actual gap is
    # a missing chart_type --
    # that's a clarify, not a reject.
    #
    # Scoped tightly to reasons that are actually about scope: "reject" is
    # also legitimately used for unrelated data-validity problems (e.g.
    # invalid_date_format for a malformed date), which must NOT be silently
    # waved through just because a metric happens to be present too -- that
    # was a real regression caught via CVaLab's webapp_negative_invalid_time_period
    # scenario during this fix's own testing.
    # "insufficient_information" gets the same treatment: a request with a
    # metric is enough to plan ("What share of my patients had imaging type CT
    # in 2025?" was rejected as unclear), and one with other request fields
    # needs only the metric.
    if (
        outcome.decision == "reject"
        and outcome.reason.strip().lower().replace(" ", "_") in {"out_of_scope", "insufficient_information"}
        and any(_entity_present(entities, key) for key in _SCOPE_PROVING_ENTITY_KEYS)
    ):
        # chart_type is not required any more (a missing one means a default
        # chart), so the only gap that still needs the user is the metric.
        still_missing = [field for field in ("metric",) if not _entity_present(entities, field)]
        if still_missing:
            # The LLM's own message text ("This request is not related to...")
            # came from the wrong reject/out_of_scope judgment being overridden
            # here -- reusing it verbatim would still show the user a false
            # claim even though the decision itself is now correct.
            readable_fields = " and ".join(field.replace("_", " ") for field in still_missing)
            outcome = VisualizationRequestOutcome(
                decision="clarify",
                reason="missing_required_fields",
                message=f"Please specify the {readable_fields} you'd like to use.",
                clarification_type=still_missing[0],
                clarification_options=[],
                missing_fields=still_missing,
            )
        else:
            outcome = VisualizationRequestOutcome(
                decision="proceed",
                reason="all_required_fields_present",
                message=None,
                clarification_type=None,
                clarification_options=[],
                missing_fields=[],
            )

    # Deterministic safeguard: do not block statistical-test requests on chart_type.
    if outcome.decision == "clarify" and _is_missing_chart_type_only(outcome.missing_fields) and _has_statistical_test_signal(question, entities):
        return VisualizationRequestOutcome(
            decision="proceed",
            reason="statistical_test_without_chart_type",
            message=None,
            clarification_type=None,
            clarification_options=[],
            missing_fields=[],
        )

    # Deterministic safeguard: don't silently drift off the field the user was
    # just asked to clarify. Without this, two simultaneously-missing required
    # fields leave the model free to ask about either one with no preference
    # for continuity -- observed live: a user's free-text reply to "which
    # metric?" that Rasa's NLU failed to extract an entity from caused the
    # very next turn to ask about chart_type instead, only circling back to
    # metric a turn later. That reads to the user as "my correct answer was
    # ignored", not as the NLU miss it actually is. Re-asking the exact same
    # question verbatim, deterministically, is a more honest failure mode
    # than quietly moving on to an unrelated field.
    if pending_clarification and str(pending_clarification.get("decision")) == "clarify":
        pending_fields = [f for f in (pending_clarification.get("missing_fields") or []) if isinstance(f, str)]
        still_missing = [f for f in pending_fields if not _entity_present(entities, f)]
        # Require the LLM's own missing_fields to cover *every* field still
        # outstanding, not just overlap with one of them -- a response that
        # only re-asks about one of two still-missing fields is exactly the
        # silent-drop this safeguard exists to catch, not a resolution.
        resolved_by_llm = outcome.decision == "clarify" and set(still_missing) <= set(outcome.missing_fields or [])
        if still_missing and not resolved_by_llm:
            outcome = VisualizationRequestOutcome(
                decision="clarify",
                reason=str(pending_clarification.get("reason") or "missing_required_fields"),
                message=pending_clarification.get("message") if isinstance(pending_clarification.get("message"), str) else None,
                clarification_type=pending_clarification.get("clarification_type") if isinstance(pending_clarification.get("clarification_type"), str) else None,
                clarification_options=list(pending_clarification.get("clarification_options") or []),
                missing_fields=still_missing,
            )

    return outcome


def _validation_outcome(question: str, entities: Dict[str, Any], language: Optional[str]) -> Optional[VisualizationRequestOutcome]:
    """The first deterministic validator to reject or clarify the request, on
    the user's own words; the option-word check also reads the previous plan's
    metric."""
    words = _user_words(question)
    validators: tuple[Callable[[], Optional[VisualizationRequestOutcome]], ...] = (
        lambda: _validate_option_words_name_one_metric(question, entities, language),
        lambda: _validate_statistical_test_support(words),
        lambda: _validate_risk_factor_filter_support(words, entities),
        lambda: _validate_group_by_support(words, entities),
        lambda: _validate_scope_grouping_cohorts(words, entities),
        lambda: _validate_statistical_entity_readiness(words, entities),
    )
    for validate in validators:
        outcome = validate()
        if outcome is not None:
            logger.info("Orchestrator %s by a validator: %s", outcome.decision, outcome.reason)
            return outcome
    return None


def _triage(
    question: str,
    normalized_entities: Dict[str, Any],
    language: Optional[str],
    conversation_history: Optional[List[str]],
    pending_clarification: Optional[Dict[str, Any]],
    edit_entities: Optional[Dict[str, Any]],
) -> VisualizationRequestOutcome:
    """Proceed, clarify or reject: the deterministic validators and the decision
    model. With a previous plan in view, the model first judges whether the
    message edits it, and the validators check the request it reads."""
    if edit_entities is None:
        return _validation_outcome(question, normalized_entities, language) or _decision_stage(
            question, normalized_entities, language, conversation_history, pending_clarification
        )
    asked = _ask_decision_model(question, normalized_entities, language, conversation_history)
    reading = edit_entities if asked.edits_previous_plan else normalized_entities
    outcome = _validation_outcome(question, reading, language) or _settle(asked, question, reading, pending_clarification)
    outcome.edits_previous_plan = asked.edits_previous_plan
    return outcome


def orchestrate_visualization_request(
    question: str,
    entities: Dict[str, Any],
    language: Optional[str] = None,
    trace_id: Optional[str] = None,
    max_retries: int = 2,
    include_plan: bool = True,
    conversation_history: Optional[List[str]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    pending_clarification: Optional[Dict[str, Any]] = None,
    decided: Optional[VisualizationRequestOutcome] = None,
    edit_entities: Optional[Dict[str, Any]] = None,
) -> VisualizationRequestOutcome:
    """decided: a proceed decision already taken for this same message (the
    triage ran in action_clarify_visualization_request); the validators and
    the decision stage are then skipped.

    edit_entities: the entities the request has if the message edits the
    previous chart, given when one is in view. The decision model judges the
    message on `entities`; the validators and safeguards use these once it
    judges the message an edit."""
    with log_context(trace_id=trace_id or "", orchestrator_include_plan=include_plan):
        normalized_entities = _metric_from_option_words(question, _normalize_entities_for_question(question, entities), language)
        if not _ORCHESTRATOR_ENABLED:
            if not include_plan:
                return VisualizationRequestOutcome(decision="proceed", reason="orchestrator_disabled")
            plan = _generate_plan_with_timeout(
                question=question,
                entities=normalized_entities,
                language=language,
                max_retries=max_retries,
                trace_id=trace_id,
                progress_cb=progress_cb,
                answer=_answer_without_decision(question, normalized_entities),
            )
            return VisualizationRequestOutcome(decision="proceed", reason="orchestrator_disabled", plan=plan)

        def report(message: str) -> None:
            if progress_cb is not None:
                progress_cb(message)

        try:
            report("Analyzing request intent and feasibility")
            logger.info("Orchestrator input - question: %s, entities: %s", question, normalized_entities)

            if decided is not None:
                logger.info("Orchestrator decision taken earlier for this message: proceed (%s, answer %s)", decided.reason, decided.answer)
                stage1 = decided
            else:
                normalized_edit_entities = (
                    _metric_from_option_words(question, _normalize_entities_for_question(question, edit_entities), language) if edit_entities is not None else None
                )
                stage1 = _triage(question, normalized_entities, language, conversation_history, pending_clarification, normalized_edit_entities)
            logger.info(
                "Orchestrator decision: %s, message: %s, missing: %s",
                stage1.decision,
                stage1.message,
                stage1.missing_fields,
            )

            if stage1.decision == "reject":
                if stage1.message is None:
                    stage1.message = "This request is outside the visualization flow."
                return stage1

            if stage1.decision == "clarify":
                return stage1

            if not include_plan:
                return VisualizationRequestOutcome(
                    decision="proceed",
                    reason=stage1.reason or "sufficient_information",
                    edits_previous_plan=stage1.edits_previous_plan,
                    answer=stage1.answer,
                )

            report("Generating visualization plan")
            # `question` is already the correctly-scoped current-turn text (callers
            # prefix it with the prior plan JSON for update flows); no need to
            # re-join conversation_history here too — that previously duplicated
            # history the caller already folded in, and could feed stale keywords
            # from unrelated prior turns into the provider/provider-group checks.
            deterministic_plan = _build_deterministic_statistical_plan(question, normalized_entities)
            if deterministic_plan is not None:
                deterministic_plan = _normalize_plan_semantic_splits(deterministic_plan)
                stats_validation = _validate_statistical_plan_readiness(deterministic_plan)
                if stats_validation is not None:
                    return stats_validation
                return VisualizationRequestOutcome(
                    decision="proceed",
                    reason="deterministic_statistical_plan",
                    plan=deterministic_plan,
                )

            logger.info("Plan generation starting via timeout wrapper")
            try:
                plan = _generate_plan_with_timeout(
                    question=question,
                    entities=normalized_entities,
                    language=language,
                    max_retries=max_retries,
                    trace_id=trace_id,
                    progress_cb=progress_cb,
                    answer=stage1.answer or "chart",
                )
            except TimeoutError as exc:
                logger.warning("Planning timed out: %s", exc)
                return VisualizationRequestOutcome(decision="reject", reason=PLANNING_TIMED_OUT)
            except PlanUnresolvedError as exc:
                logger.warning("Planning failed: %s", exc)
                return VisualizationRequestOutcome(decision="reject", reason=PLAN_UNRESOLVED)
            plan = _normalize_generated_plan(plan, question, normalized_entities)
            logger.info("Plan generation completed successfully", extra={"plan_type": type(plan).__name__})

            logger.info("Starting validation of statistical plan readiness")
            stats_validation = _validate_statistical_plan_readiness(plan)
            logger.info("Statistical validation complete", extra={"validation_result": stats_validation is not None})

            if stats_validation is not None:
                logger.info("Returning statistical validation result")
                return stats_validation

            logger.info("Creating and returning VisualizationRequestOutcome")
            outcome = VisualizationRequestOutcome(
                decision="proceed",
                reason=stage1.reason or "sufficient_information",
                plan=plan,
            )
            logger.info("VisualizationRequestOutcome created", extra={"outcome": str(outcome)[:100]})
            return outcome
        except Exception as exc:
            if is_llm_service_error(exc):
                logger.exception("LLM service unavailable", extra={"log_context": {"event": "orchestrator.llm.unavailable", "outcome": "failure"}})
                return VisualizationRequestOutcome(decision="reject", reason=LLM_UNAVAILABLE)
            logger.exception(
                "Visualization request orchestration failed",
                extra={
                    "log_context": {
                        "event": "orchestrator.request.failed",
                        "operation": "orchestrate_visualization_request",
                        "outcome": "failure",
                        "include_plan": include_plan,
                        "fail_open_enabled": _ORCHESTRATOR_FAIL_OPEN,
                    }
                },
            )
            # Retry plan generation once, skipping the triage and readiness checks, when the
            # fail-open escape hatch is on or the request looks like a statistical test.
            should_retry = include_plan and (_ORCHESTRATOR_FAIL_OPEN or _has_statistical_test_signal(question, entities))
            if should_retry:
                try:
                    report("Orchestration failed; retrying plan generation directly")
                    plan = _generate_plan_with_timeout(
                        question=question,
                        entities=entities,
                        language=language,
                        max_retries=max_retries,
                        trace_id=trace_id,
                        progress_cb=progress_cb,
                        answer=_answer_without_decision(question, entities),
                    )
                    plan = _normalize_generated_plan(plan, question, entities)
                    return VisualizationRequestOutcome(
                        decision="proceed",
                        reason="orchestrator_fallback_to_plan",
                        plan=plan,
                    )
                except Exception:
                    logger.exception("Fallback plan generation failed", extra={"trace_id": trace_id})

            return VisualizationRequestOutcome(decision="reject", reason=ORCHESTRATOR_FAILED)
