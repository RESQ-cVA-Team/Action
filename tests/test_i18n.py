import importlib.util
import string
import unittest
from pathlib import Path
from unittest import mock


def load_module(module_name: str, relative_path: str):
    module_path = Path(__file__).resolve().parents[1] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


i18n = load_module("action_i18n_under_test", "src/actions/i18n.py")
shared_i18n = load_module("shared_i18n_under_test", "src/shared/i18n.py")
DEFAULT_LANGUAGE = shared_i18n.DEFAULT_LANGUAGE
normalize_language_code = shared_i18n.normalize_language_code
resolve_language = i18n.resolve_language
resolve_language_from_tracker = i18n.resolve_language_from_tracker


class I18nTests(unittest.TestCase):
    def test_normalize_language_code_accepts_locale_variants(self) -> None:
        self.assertEqual(normalize_language_code("en-US,en;q=0.9"), "en")
        self.assertEqual(normalize_language_code("cs"), "cs")
        self.assertIsNone(normalize_language_code("fr"))

    def test_resolve_language_prefers_metadata_then_slots_then_tracker(self) -> None:
        tracker = mock.Mock()
        tracker.current_state.return_value = {"slots": {"language": "cs"}}

        self.assertEqual(resolve_language(metadata={"language": "el"}, slots={"language": "cs"}, tracker=tracker), "el")
        self.assertEqual(resolve_language(slots={"language": "cs"}, tracker=tracker), "cs")
        self.assertEqual(resolve_language(tracker=tracker), "cs")
        self.assertEqual(resolve_language(metadata={"language": "fr"}), DEFAULT_LANGUAGE)

    def test_resolve_language_from_tracker_uses_latest_message_metadata(self) -> None:
        tracker = mock.Mock()
        tracker.latest_message = {"metadata": {"language": "el"}}
        tracker.current_state.return_value = {"slots": {"language": "cs"}}

        self.assertEqual(resolve_language_from_tracker(tracker), "el")

    def test_every_catalog_has_the_keys_and_placeholders_of_english(self) -> None:
        def flat(node: dict, prefix: str = "") -> dict:
            out: dict = {}
            for name, value in node.items():
                key = f"{prefix}.{name}" if prefix else name
                out.update(flat(value, key) if isinstance(value, dict) else {key: value})
            return out

        def placeholders(text: str) -> set:
            return {field for _, field, _, _ in string.Formatter().parse(text) if field}

        english = flat(shared_i18n._load_catalog("en"))
        for language in shared_i18n.SUPPORTED_LANGUAGES:
            catalog = flat(shared_i18n._load_catalog(language))
            self.assertEqual(sorted(set(english) ^ set(catalog)), [], language)
            for key, text in english.items():
                self.assertTrue(catalog[key].strip(), f"{language} {key}")
                self.assertEqual(placeholders(catalog[key]), placeholders(text), f"{language} {key}")


if __name__ == "__main__":
    unittest.main()