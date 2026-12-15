import unittest

from src.actions.helpers.metric import resolve_next_metric_candidate
from src.shared.ssot_loader import get_ssot_items


class NextMetricFollowupTests(unittest.TestCase):
    def test_a_metric_outside_the_order_has_no_next_metric(self) -> None:
        unindexed = [item["canonical"] for item in get_ssot_items("MetricType.yml") if item.get("index") == 0]
        self.assertTrue(unindexed)
        for code in unindexed:
            with self.subTest(code=code):
                self.assertIsNone(resolve_next_metric_candidate(code))

    def test_an_ordered_metric_suggests_the_next_one(self) -> None:
        self.assertEqual(resolve_next_metric_candidate("AGE"), "SEX")


if __name__ == "__main__":
    unittest.main()
