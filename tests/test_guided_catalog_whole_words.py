import unittest

from src.actions.ssot_lookup import resolve_catalog_candidates


class GuidedCatalogWholeWordsTests(unittest.TestCase):
    def test_a_name_inside_a_longer_word_does_not_match(self) -> None:
        self.assertEqual(resolve_catalog_candidates("SexType.yml", "female patients"), ["FEMALE"])
        self.assertEqual(resolve_catalog_candidates("SexType.yml", "only women"), ["FEMALE"])
        self.assertEqual(resolve_catalog_candidates("SexType.yml", "male patients"), ["MALE"])
        self.assertNotIn("WEEK", resolve_catalog_candidates("GroupByType.yml", "biweekly"))

    def test_whole_words_of_a_name_match(self) -> None:
        self.assertEqual(resolve_catalog_candidates("StrokeType.yml", "ischemic"), ["ISCHEMIC"])
        self.assertEqual(resolve_catalog_candidates("GroupByType.yml", "by calendar week"), ["WEEK"])

    def test_the_case_forms_of_a_name_match(self) -> None:
        self.assertEqual(resolve_catalog_candidates("SexType.yml", "γυναίκες"), ["FEMALE"])
        self.assertEqual(resolve_catalog_candidates("SexType.yml", "pouze mužů"), ["MALE"])
        self.assertEqual(resolve_catalog_candidates("StrokeType.yml", "ischemické"), ["ISCHEMIC"])
        self.assertEqual(resolve_catalog_candidates("StrokeType.yml", "tranzitorní ischemická ataka"), ["TRANSIENT_ISCHEMIC"])
        self.assertEqual(resolve_catalog_candidates("ChartType.yml", "γραμμικό διάγραμμα"), ["LINE"])


if __name__ == "__main__":
    unittest.main()
