from unittest.mock import patch

from src.actions.actions import visualization_action as va
from src.planners.langchain.request_orchestrator import _decision_stage


def test_the_metric_question_is_asked_in_the_users_language() -> None:
    # The model called a request with a period but no metric out of scope; the safeguard asks for the metric.
    reply = {"decision": "reject", "reason": "out_of_scope", "missing_fields": None, "message": "This request is not related to stroke care."}
    with patch("src.planners.langchain.request_orchestrator._invoke_chain", return_value=reply):
        outcome = _decision_stage(question="Ukaž mi něco za rok 2025", entities={"date": "2025"}, language="cs")
    assert (outcome.decision, outcome.clarification_type, outcome.message) == ("clarify", "metric", None)
    for language, text in (("cs", "Kterou metriku chcete zobrazit?"), ("el", "Ποια μετρική θέλετε να δείτε;"), ("en", "Which metric would you like to see?")):
        message, buttons = va._build_metric_clarification_prompt(outcome.clarification_type, outcome.clarification_options, language, outcome.message)
        assert (message, buttons) == (text, [])
