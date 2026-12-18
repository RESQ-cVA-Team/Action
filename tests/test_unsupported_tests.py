import pytest

from src.actions.actions.visualization_action import _decision_text
from src.planners.langchain.request_orchestrator import _detect_unsupported_statistical_test, _validate_statistical_test_support


@pytest.mark.parametrize(
    "question, name",
    [
        ("Proveď chí-kvadrát test na DTN", "chí-kvadrát"),
        ("Udělej ANOVU pro DTN podle nemocnic", "ANOVU"),
        ("Κάνε χι-τετράγωνο για το DTN", "χι-τετράγωνο"),
        ("κάνε t-τεστ για το DTN", "t-τεστ"),
        ("Run a log-rank test", "log-rank"),
        ("Run a paired t test on DTN", "t test"),
        ("Student's t on DTN", "Student's t"),
        ("Kruskal-Wallis on DTN", "Kruskal-Wallis"),
        ("Fisherův přesný test pro pohlaví", "Fisherův přesný"),
        ("ακριβές τεστ του Fisher", "ακριβές τεστ του Fisher"),
        ("Kendall tau of DTN and DIDO", "Kendall tau"),
    ],
)
def test_a_test_that_cant_run_is_named_in_the_users_words(question: str, name: str) -> None:
    assert _detect_unsupported_statistical_test(question) == name


@pytest.mark.parametrize(
    "question",
    [
        "Show DTN at test hospitals",
        "DTN for the first test period",
        "DTN at Fisher hospital",
        "Kendall hospital DTN",
        "Run a Mann-Whitney test on DTN per hospital",
        "Mannův-Whitneyův test DTN pro dvě nemocnice",
    ],
)
def test_other_words_are_not_read_as_a_test(question: str) -> None:
    assert _detect_unsupported_statistical_test(question) is None


def test_the_answer_names_the_test_and_what_can_run_in_each_language() -> None:
    outcome = _validate_statistical_test_support("Udělej ANOVU pro DTN")
    assert outcome is not None and (outcome.decision, outcome.reason) == ("reject", "unsupported_statistical_test")
    for language in ("en", "cs", "el"):
        text = _decision_text(outcome, language, "action.visualization.reject_default")
        assert "ANOVU" in text and "Mann" in text
