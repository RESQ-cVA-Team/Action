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
