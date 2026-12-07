"""A name the user wrote, matched against the names of hospitals or groups."""

from typing import Any, Dict, Iterable, List, Tuple

PROVIDER_NAME_KEYS = ("nameEnglish", "nameNative", "shortName", "name")
PROVIDER_GROUP_NAME_KEYS = ("fullName", "name", "shortName", "title")


def normalize_name(value: str) -> str:
    return " ".join((value or "").strip().lower().replace("_", " ").replace("-", " ").split())


def names(item: Dict[str, Any], keys: Iterable[str]) -> List[str]:
    return [value.strip() for value in (item.get(key) for key in keys) if isinstance(value, str) and value.strip()]


def match_by_name(items: List[Dict[str, Any]], requested: str, keys: Iterable[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The items one of whose names is the requested name and, when none is,
    the items a name of which contains it or is contained in it: candidates
    to ask about, never a match."""
    normalized = normalize_name(requested)
    exact: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    for item in items:
        item_names = [normalize_name(name) for name in names(item, keys)]
        if normalized in item_names:
            exact.append(item)
        elif any(normalized in name or name in normalized for name in item_names):
            candidates.append(item)
    return exact, ([] if exact else candidates)
