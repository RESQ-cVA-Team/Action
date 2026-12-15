import os
from types import SimpleNamespace
from typing import Any, Dict, List

os.environ.setdefault("RASA_PROXY_URL", "http://localhost")
os.environ.setdefault("RASA_PROXY_GRAPHQL_TARGET", "http://localhost/graphql")

from src.actions.actions import visualization_action as va
from src.actions.actions.metric_action import _METRIC_TEXT_LOOKUP, explain_metric
from src.actions.helpers.metric import suggest_metrics
from src.shared import ssot_loader

NAMES = {"en": "thrombectomy only", "cs": "pouze trombektomie", "el": "μόνο θρομβεκτομή"}


class _Say:
    def __init__(self) -> None:
        self.messages: List[Dict[str, Any]] = []

    def say(self, **kwargs: Any) -> None:
        self.messages.append(kwargs)

    def utter_message(self, **kwargs: Any) -> None:
        self.messages.append(kwargs)


def test_the_next_metric_suggestion_names_it_in_the_users_language() -> None:
    plan = SimpleNamespace(charts=[SimpleNamespace(metrics=[SimpleNamespace(metric="DTN")])])
    for language, name in NAMES.items():
        ctx = _Say()
        va._emit_next_metric_followup(ctx=ctx, plan_obj=plan, language=language)  # type: ignore[arg-type]
        assert name in ctx.messages[0]["text"]
        assert all(name in button["title"] for button in ctx.messages[0]["buttons"])


def test_a_metric_choice_offers_names_in_the_users_language() -> None:
    for language, name in NAMES.items():
        message, buttons = va._clarification_prompt("metric", ["THROMBECTOMY_ONLY", "DTN"], language, None)
        assert name in message
        assert buttons[0] == {"title": name, "payload": '/generate_visualization{"metric":"THROMBECTOMY_ONLY"}'}


def test_a_metric_description_and_suggestions_use_the_users_language() -> None:
    for language, name in NAMES.items():
        dispatcher = _Say()
        explain_metric(dispatcher, "thrombectomy only", language)  # type: ignore[arg-type]
        assert dispatcher.messages[0]["text"].startswith(f"THROMBECTOMY_ONLY – {name}.")
    codes = list(dict.fromkeys(str(record["canonical"]).upper() for record in _METRIC_TEXT_LOOKUP.values() if record.get("canonical")))[:5]
    for language in ("cs", "el"):
        assert suggest_metrics(_METRIC_TEXT_LOOKUP, language, max_items=5) == [ssot_loader.get_metric_name(code, language) for code in codes]
