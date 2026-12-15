"""The user's language, from a message's metadata or the conversation's slots."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, cast

from src.shared.i18n import DEFAULT_LANGUAGE, normalize_language_code


def _mapping_to_dict(value: object) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    return {key: item for key, item in cast(Mapping[object, object], value).items() if isinstance(key, str)}


def _language_from_metadata(metadata: Mapping[str, Any]) -> Optional[str]:
    language = metadata.get("language")
    return normalize_language_code(language)


def _language_from_slots(slots: Mapping[str, Any]) -> Optional[str]:
    language = slots.get("language")
    return normalize_language_code(language)


def _tracker_slots(tracker: Any) -> Dict[str, Any]:
    current_state = getattr(tracker, "current_state", None)
    if callable(current_state):
        try:
            state = _mapping_to_dict(current_state())
            slots = _mapping_to_dict(state.get("slots"))
            if slots:
                return slots
        except Exception:
            return {}

    get_slot = getattr(tracker, "get_slot", None)
    if callable(get_slot):
        try:
            slot_language = get_slot("language")
        except Exception:
            slot_language = None
        if slot_language is not None:
            return {"language": slot_language}

    return {}


def resolve_language(
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    slots: Optional[Mapping[str, Any]] = None,
    tracker: Any = None,
) -> str:
    metadata_map = _mapping_to_dict(metadata)
    slots_map = _mapping_to_dict(slots)

    metadata_language = _language_from_metadata(metadata_map)
    if metadata_language is not None:
        return metadata_language

    slot_language = _language_from_slots(slots_map)
    if slot_language is not None:
        return slot_language

    if tracker is not None:
        tracker_slots = _tracker_slots(tracker)
        tracker_language = _language_from_slots(tracker_slots)
        if tracker_language is not None:
            return tracker_language

    return DEFAULT_LANGUAGE


def resolve_language_from_tracker(tracker: Any) -> str:
    latest = _mapping_to_dict(getattr(tracker, "latest_message", None))
    metadata = _mapping_to_dict(latest.get("metadata"))
    slots = _tracker_slots(tracker)
    return resolve_language(metadata=metadata, slots=slots, tracker=tracker)
