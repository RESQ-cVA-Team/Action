"""The metric and option names a user's own words contain, read from SSOT."""

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, cast

from src.shared import ssot_loader

# Option names that do not say which metric is meant.
_GENERIC_OPTION_NAMES = {"yes", "no", "other", "none", "unknown", "unknown or other", "not done", "not applicable", "not required", "not available"}
# Metrics of one measurement, told apart by when it is taken or by which of its values.
METRIC_FAMILIES = (
    ("ADMISSION_NIHSS", "DISCHARGE_NIHSS"),
    ("PRESTROKE_MRS", "DISCHARGE_MRS", "THREE_MONTH_MRS"),
    ("SYSTOLIC_PRESSURE", "DIASTOLIC_PRESSURE"),
    ("DAY_1_TEMPERATURE_CHECKS", "DAY_2_TEMPERATURE_CHECKS", "DAY_3_TEMPERATURE_CHECKS"),
    ("DAY_1_HYPERGLYCEMIA_CHECKS", "DAY_2_HYPERGLYCEMIA_CHECKS", "DAY_3_HYPERGLYCEMIA_CHECKS"),
    ("DTG_PRIMARY", "DTG_SECONDARY"),
)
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


def user_words(question: str) -> str:
    """The user's own words in a planner question: not the previous plan an
    edit is shown with, nor what the assistant asked in a clarification."""
    text = (question or "").split(NEWEST_INSTRUCTION)[-1]
    return "\n".join(line for line in text.splitlines() if not line.startswith("The assistant asked:"))


def _nihss_mentions(words: str, language: Optional[str]) -> List[tuple[int, bool]]:
    """Where a normalized question says "NIHSS", and whether it is the one at discharge."""
    discharge = [match.span() for pattern, _, named in _names(language) if "DISCHARGE_NIHSS" in named for match in pattern.finditer(words)]
    return [(match.start(), any(start <= match.start() < end for start, end in discharge)) for match in re.finditer(r"(?<!\w)nihss(?!\w)", words)]


def names_nihss(question: str, language: Optional[str]) -> bool:
    """Whether a question, or the plan or the clarification it follows, speaks of the NIHSS."""
    return "nihss" in question.lower() or "ADMISSION_NIHSS" in names_in_question(question, language)[0]


def names_only_discharge_nihss(question: str, language: Optional[str]) -> bool:
    mentions = _nihss_mentions(ssot_loader.normalize_metric_text_key(user_words(question)), language)
    return bool(mentions) and all(at_discharge for _, at_discharge in mentions)


def is_on_discharge_nihss(question: str, number: float, language: Optional[str]) -> bool:
    """Whether the NIHSS the user puts a number on is the one at discharge:
    5 in "discharge NIHSS under 5", not 15 in "discharge NIHSS of patients
    with NIHSS above 15"."""
    words = ssot_loader.normalize_metric_text_key(user_words(question))
    # "Above 15" can be planned as 16 and over.
    stated = min(re.finditer(r"\d+", words), key=lambda match: abs(int(match[0]) - number), default=None)
    if stated is None or abs(int(stated[0]) - number) > 1:
        return False
    before = [at_discharge for position, at_discharge in _nihss_mentions(words, language) if position < stated.start()]
    return bool(before) and before[-1]


def names_in_question(question: str, language: Optional[str]) -> tuple[List[str], Dict[str, List[str]]]:
    """The metrics the user names by name, and those whose options the user
    names ("CT", "female patients", "ischemic strokes") with the option keys.
    A name inside a longer name that matched is not read again, so "stroke
    unit or intensive care" is the metric, not its "stroke unit" option."""
    words = ssot_loader.normalize_metric_text_key(user_words(question))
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


@lru_cache(maxsize=8)
def _family_names(language: Optional[str]) -> Dict[str, tuple[str, ...]]:
    """What each family goes by: the end its metrics' SSOT names share, "nihss"
    for "admission nihss" and "discharge nihss"."""
    metadata = ssot_loader.get_metric_metadata()
    families: Dict[str, tuple[str, ...]] = {}
    for family in METRIC_FAMILIES:
        for lang in {"en", (language or "en").lower()}:
            endings: List[set[str]] = []
            for code in family:
                names = cast(Dict[str, List[str]], metadata[code]["names"]).get(lang) or []
                words = [ssot_loader.normalize_metric_text_key(name).split() for name in names]
                endings.append({" ".join(name[start:]) for name in words for start in range(1, len(name))})
            shared = set.intersection(*endings)
            families.update({name: family for name in shared if not any(longer.endswith(f" {name}") for longer in shared)})
    return families


def family_in_question(question: str, language: Optional[str]) -> Optional[tuple[str, ...]]:
    """The one metric family the user names without saying which of its metrics is meant."""
    words = f" {ssot_loader.normalize_metric_text_key(user_words(question))} "
    families = {family for name, family in _family_names(language).items() if f" {name} " in words}
    if len(families) != 1:
        return None
    (family,) = families
    return None if set(family) & set(names_in_question(question, language)[0]) else family
