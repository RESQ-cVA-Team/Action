from src.actions.helpers.visualization import note_messages
from src.domain.dto.response import Notice


def test_notes_are_written_in_the_users_language() -> None:
    notices = [Notice(key="action.notes.not_loaded", params={"labels": "My Hospital - woman"}), Notice(key="action.notes.nothing_left")]
    english = note_messages(notices, "en")
    assert english[0] == "Note: My Hospital - woman could not be loaded and is missing from the chart."
    assert note_messages(notices, "cs")[0] == "Poznámka: My Hospital - woman se nepodařilo načíst, v grafu proto chybí."
    greek = note_messages(notices, "el")
    assert greek[1].startswith("Σημείωση: Δεν υπάρχουν δεδομένα")
    assert len({*english, *greek}) == 4


def test_cases_without_a_recorded_answer_are_noted_per_metric_and_scope() -> None:
    from types import SimpleNamespace

    from src.executors.orchestration.plan_executor import RequestExecutionResult, _unanswered_notices

    def kpi(cohort, known):
        return SimpleNamespace(kpi1=SimpleNamespace(cohort_size=cohort, normalized_cohort_size=known))

    def result(scope, payload):
        return RequestExecutionResult(spec=SimpleNamespace(scope_label=scope, label_parts=[]), series=[], metrics_payload=payload)

    notices = _unanswered_notices(
        [
            result("My Hospital", {"metric_THROMBOLYSIS": SimpleNamespace(kpi_group=[kpi(909, [687]), kpi(100, [100])])}),
            result("My Hospital", {"metric_DTN": SimpleNamespace(kpi_group=[kpi(338, None)])}),
            result("Country", {"metric_THROMBOLYSIS": SimpleNamespace(kpi_group=[kpi(50, [50])])}),
        ], language="en"
    )
    assert [(n.key, n.params["scope"], n.params["unanswered"], n.params["total"]) for n in notices] == [("action.notes.unanswered", "My Hospital", "222", "1009")]
