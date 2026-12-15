import json
import re
from functools import lru_cache
from typing import List

from src.planners.langchain.option_names import user_words
from src.shared import ssot_loader


@lru_cache(maxsize=1)
def all_hospitals_phrases() -> List[str]:
    """The SSOT names of the ALL scope in every language, but the bare word
    ("all patients" names no hospitals)."""
    item = next((item for item in ssot_loader.get_ssot_items("ScopeType.yml") if item.get("canonical") == "ALL"), {})
    names = [str(name) for names in (item.get("synonyms") or {}).values() for name in names or []]
    return [phrase for phrase in (ssot_loader.normalize_metric_text_key(name) for name in names) if " " in phrase]


def names_all_hospitals(question: str) -> bool:
    """Whether the user's own words name all hospitals."""
    words = ssot_loader.normalize_metric_text_key(user_words(question))
    return any(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", words) for phrase in all_hospitals_phrases())


def scopes_named_json(question: str) -> str:
    """The origin scopes the user's own words name by their SSOT names; no entity carries all hospitals."""
    return json.dumps(["all_accessible"] if names_all_hospitals(question) else [])
