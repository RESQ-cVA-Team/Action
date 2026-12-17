import json
import re
from typing import Any, Dict, List, Optional

from src.planners.langchain.option_names import names_in_question
from src.shared.ssot_loader import get_enum_options, get_metric_data_type, is_multiple_choice

_CODE = re.compile(r"\b[A-Z][A-Z0-9_]*\b")
_ENUM = {"type": "Enum", "measure": "RATE, or COUNT when the user asks for numbers of cases"}


def metric_data_types(question: str, entities: Dict[str, Any]) -> Dict[str, str]:
    """SSOT data type of each metric the request mentions, as a detected entity
    or as a code in the question text (a resolved metric, a previous plan)."""
    values = (entities or {}).get("metric")
    codes = {str(v).strip().upper() for v in (values if isinstance(values, list) else [values]) if isinstance(v, str)}
    codes.update(_CODE.findall(question or ""))
    found = {code: get_metric_data_type(code) for code in sorted(codes)}
    return {code: data_type for code, data_type in found.items() if data_type}


def metric_data_types_json(question: str, entities: Dict[str, Any]) -> str:
    """Each metric's data type, with the measure of an Enum metric beside it:
    from the prompt's rules alone the planner sometimes charts counts."""
    return json.dumps({code: _ENUM if data_type == "Enum" else {"type": data_type} for code, data_type in metric_data_types(question, entities).items()})


def multiple_choice_json(question: str, entities: Dict[str, Any]) -> str:
    """The metrics the request mentions whose cases can have several options at once."""
    return json.dumps([code for code in metric_data_types(question, entities) if is_multiple_choice(code)])


def metric_options(question: str, entities: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Option keys and names of each Enum metric the request mentions, other
    than yes/no metrics, for choosing which options a chart counts together."""
    out: Dict[str, Dict[str, str]] = {}
    for code, data_type in metric_data_types(question, entities).items():
        options = get_enum_options(code) if data_type == "Enum" else {}
        if options and set(options) != {"yes", "no"}:
            out[code] = options
    return out


def metric_options_json(question: str, entities: Dict[str, Any]) -> str:
    return json.dumps(metric_options(question, entities))


def options_named(question: str, entities: Dict[str, Any], language: Optional[str]) -> Dict[str, List[str]]:
    """The options the user's own words name, by their SSOT names and synonyms, for each metric metric_options lists."""
    listed = metric_options(question, entities)
    return {code: keys for code, keys in names_in_question(question, language)[1].items() if code in listed}


def options_named_json(question: str, entities: Dict[str, Any], language: Optional[str]) -> str:
    return json.dumps(options_named(question, entities, language))
