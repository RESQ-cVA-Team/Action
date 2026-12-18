import pytest

from src.domain.langchain.schema import AnalysisPlan, UnavailableFilter, unavailable_filters
from src.executors.mapping.filter_mapper import to_gql_filter
from src.planners.langchain.pipeline import _assert_nihss_is_meant
from src.planners.langchain.request_orchestrator import _validate_filters_are_available
from src.shared.i18n import translate

AMBULANCE = {"type": "UnavailableFilter", "name": "arrived by ambulance"}
FEMALE = {"type": "SexFilter", "value": "FEMALE"}


def _plan(**entry: object) -> AnalysisPlan:
    if "values" in entry:
        return AnalysisPlan.model_validate({"values": [{"metric": "DTN", "measure": {"type": "MEDIAN"}, "filters": entry["values"]}]})
    return AnalysisPlan.model_validate({"charts": [{"chart_type": "LINE", "metrics": [{"metric": "DTN"}], "filters": entry["charts"]}]})


@pytest.mark.parametrize("plan", [_plan(charts=AMBULANCE), _plan(values=AMBULANCE), _plan(charts={"type": "AndFilter", "and_": [FEMALE, {"type": "NotFilter", "not_": AMBULANCE}]})])
def test_a_condition_no_filter_expresses_is_named_to_the_user(plan: AnalysisPlan) -> None:
    outcome = _validate_filters_are_available(plan)
    assert outcome is not None and outcome.decision == "clarify" and outcome.notice is not None
    for language in ("en", "cs", "el"):
        assert "arrived by ambulance" in translate(outcome.notice.key, language=language, params=outcome.notice.params)


def test_other_filters_are_available() -> None:
    assert unavailable_filters(_plan(charts=FEMALE)) == []
    assert _validate_filters_are_available(_plan(charts=FEMALE)) is None


def test_an_unavailable_filter_is_never_sent_to_the_data_service() -> None:
    with pytest.raises(ValueError, match="UnavailableFilter"):
        to_gql_filter(UnavailableFilter(name="arrived by ambulance"))


NIHSS_15 = {"type": "NIHSSFilter", "operator": "GT", "value": 15}
BY_NIHSS = {"intent": "COMPARISON", "measure": {"type": "MEDIAN"}, "splits": [{"kind": "NIHSS"}]}


@pytest.mark.parametrize(
    "language, question, error",
    [
        ("en", "DTN for NIHSS above 15", None),
        ("en", "Median discharge NIHSS of patients with NIHSS above 15", None),
        ("en", "DTN for admission NIHSS above 15 and discharge NIHSS under 5", None),
        ("en", "DTN for discharge NIHSS above 15", "the user means the NIHSS at discharge"),
        ("cs", "DTN pacientů s NIHSS při propuštění nad 15", "the user means the NIHSS at discharge"),
        ("el", "DTN για NIHSS κατά την έξοδο πάνω από 15", "the user means the NIHSS at discharge"),
        ("en", "DTN for patients with glucose above 15", "the user names no NIHSS"),
    ],
)
def test_the_nihss_filter_is_the_nihss_at_admission(language: str, question: str, error: str | None) -> None:
    plan = _plan(charts=NIHSS_15)
    if error is None:
        _assert_nihss_is_meant(plan, question, language)
    else:
        with pytest.raises(ValueError, match=error):
            _assert_nihss_is_meant(plan, question, language)


def test_a_grouping_by_nihss_is_by_the_nihss_at_admission() -> None:
    plan = AnalysisPlan.model_validate({"charts": [{"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": BY_NIHSS}]})
    _assert_nihss_is_meant(plan, "Median DTN by NIHSS", "en")
    with pytest.raises(ValueError, match="groups by the NIHSS at admission"):
        _assert_nihss_is_meant(plan, "Median DTN by discharge NIHSS", "en")
