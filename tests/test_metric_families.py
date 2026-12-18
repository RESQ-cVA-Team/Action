import pytest

from src.planners.langchain.option_names import METRIC_FAMILIES, NEWEST_INSTRUCTION, family_in_question
from src.planners.langchain.request_orchestrator import _metric_from_option_words, _validate_metric_family_names_one

NIHSS, MRS, PRESSURE, TEMPERATURE, _, GROIN = METRIC_FAMILIES


@pytest.mark.parametrize(
    "question, language, family",
    [
        ("Show me nihss over time", "en", NIHSS),
        ("Jaký je můj medián NIHSS?", "cs", NIHSS),
        ("mRS ανά τρίμηνο", "el", MRS),
        ("Blood pressure per quarter", "en", PRESSURE),
        ("Kontroly teploty v roce 2025", "cs", TEMPERATURE),
        ("DTG per quarter", None, GROIN),
        ("NIHSS při propuštění", "cs", None),
        ("3-month mRS per quarter", "en", None),
        ("mRS and NIHSS", "en", None),
        ("DTN per quarter", "en", None),
    ],
)
def test_a_family_is_named_by_what_its_names_share(question: str, language: str, family: tuple) -> None:
    assert family_in_question(question, language) == family


@pytest.mark.parametrize(
    "question, entities, asks",
    [
        ("Show me nihss over time", {"group_by": "NIHSS"}, True),
        ("NIHSS per quarter by sex", {"metric": "SEX", "group_by": ["NIHSS", "QUARTER", "SEX_TYPE"]}, True),
        ("Show admission nihss", {"metric": "ADMISSION_NIHSS", "group_by": "NIHSS"}, False),
        ("Median DTN by NIHSS", {"metric": "DTN", "group_by": "NIHSS"}, False),
        ("How many patients with NIHSS above 15?", {"group_by": "NIHSS", "nihss": "15", "nihss_lower": "15"}, False),
        ("Show me nihss over time\nThe assistant asked: Which metric did you mean: Admission NIHSS, Discharge NIHSS?\nThe user answered: both", {"group_by": "NIHSS"}, False),
        (f'Previous chart plan:\n{{"metric": "DISCHARGE_NIHSS"}}\n\n{NEWEST_INSTRUCTION}\nby NIHSS', {"metric": "DISCHARGE_NIHSS", "group_by": "NIHSS"}, False),
    ],
)
def test_a_request_about_a_family_is_asked_which_metric(question: str, entities: dict, asks: bool) -> None:
    outcome = _validate_metric_family_names_one(question, entities, "en")
    assert (outcome.clarification_options if outcome else None) == (list(NIHSS) if asks else None)


def test_a_filter_beside_a_family_is_not_the_metric() -> None:
    entities = {"sex": "FEMALE", "date": "2025", "group_by": "NIHSS"}
    assert _metric_from_option_words("Show NIHSS for women in 2025", entities, "en") == entities
