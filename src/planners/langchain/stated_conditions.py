"""The conditions on the patients a user states, and whether a plan uses them."""

import re
from typing import Any, Dict, List, Set, cast

from src.domain.langchain.schema import AnalysisPlan, SexFilter, StrokeFilter, plan_filters
from src.planners.langchain.option_names import NEWEST_INSTRUCTION, user_words
from src.shared import ssot_loader


def _values(entities: Dict[str, Any], name: str) -> List[str]:
    value = (entities or {}).get(name)
    return [str(item).strip().upper() for item in (cast(List[Any], value) if isinstance(value, list) else [value]) if item is not None]


def _in_a_metric_name(stroke_type: str, metrics: Set[str]) -> bool:
    """Whether a metric planned says the stroke type itself ("ICH score")."""
    item = next((item for item in ssot_loader.get_ssot_items("StrokeType.yml") if item["canonical"] == stroke_type), {})
    names = [name.lower() for names in cast(Dict[str, List[str]], item.get("synonyms") or {}).values() for name in names]
    metadata = ssot_loader.get_metric_metadata()
    metric_names = " | ".join(name.lower() for code in metrics if code in metadata for names_in in metadata[code]["names"].values() for name in names_in)
    return any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", metric_names) for name in names)


def _numbers(part: Any) -> Set[int]:
    """Every number a plan uses: in a filter, a band, a bin or a period."""
    if isinstance(part, dict):
        return set().union(*(_numbers(value) for key, value in part.items() if key not in ("data_origin", "origin_scope")))
    if isinstance(part, list):
        return set().union(*(_numbers(value) for value in part))
    return {int(part)} if isinstance(part, (int, float)) and not isinstance(part, bool) else set()


def conditions_left_out(plan: AnalysisPlan, question: str, entities: Dict[str, Any]) -> List[str]:
    """The sex, stroke types, and age and NIHSS limits the user states that are
    nowhere in the plan, neither as a filter or a grouping nor as what is
    counted. What an edit's previous plan has may be there to be removed."""
    previous, _, instruction = question.rpartition(NEWEST_INSTRUCTION)
    stated_numbers = set(re.findall(r"\d+", user_words(instruction)))
    charts, tests = plan.charts or [], plan.statistical_tests or []
    filters = plan_filters(plan)
    splits = [split for chart in charts if chart.semantics for split in chart.semantics.splits or []]
    metrics = {str(entry.metric).upper() for entry in [*(m for c in charts for m in c.metrics), *(plan.values or []), *(m for t in tests for m in t.metrics)]}
    grouped = {split.kind for split in splits}

    left_out: List[str] = []
    sexes = {value for value in _values(entities, "sex") if value in ("MALE", "FEMALE")}
    if len(sexes) == 1 and "SexFilter" not in previous and "SEX" not in grouped | metrics and not any(isinstance(leaf, SexFilter) for leaf in filters):
        left_out.append(f"sex {sexes.pop()} (SexFilter)")
    if "StrokeFilter" not in previous and "STROKE_TYPE" not in grouped | metrics and not any(isinstance(leaf, StrokeFilter) for leaf in filters):
        left_out += [f"stroke type {code} (StrokeFilter)" for code in _values(entities, "stroke_type") if not _in_a_metric_name(code, metrics)]

    used = _numbers(plan.model_dump()) | {int(number) for metric in metrics for number in re.findall(r"\d+", metric)}
    for name, filter_name in (("age", "AgeFilter"), ("nihss", "NIHSSFilter")):
        for number in _values(entities, name):
            # "Over 70" can be planned as 71 and over.
            if number in stated_numbers and not re.search(rf"(?<!\d){number}(?!\d)", previous) and not used & {int(number) - 1, int(number), int(number) + 1}:
                left_out.append(f"the {name.upper() if name == 'nihss' else name} limit {number} ({filter_name})")
    return left_out
