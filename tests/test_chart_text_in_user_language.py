import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.domain.dto.charts.types import ChartPoint, ChartSeries
from src.domain.langchain.schema import Bucket, ChartSpec, GroupByAge, GroupByBoolean, GroupBySex, MetricSpec, OriginScopeSpec, StrokeFilter
from src.executors.mapping.chart_builder import build_chart_dto
from src.executors.mapping.series_mapper import map_metrics_payload_to_series
from src.executors.orchestration import plan_executor
from src.executors.planning.metric_request_factory import origin_scope_label
from src.executors.planning.query_compiler import Dimension
from src.executors.planning.request_plan import CategoryView
from src.executors.planning.ssot_metric_defaults import get_histogram_axes
from src.shared.ssot_loader import get_enum_option_label, get_field_name, get_metric_name, get_stroke_label

ROOT = Path(__file__).resolve().parents[1]


def _catalog(language: str) -> dict:
    return json.loads((ROOT / "src" / "locales" / language / "common.json").read_text(encoding="utf-8"))["action"]["chart"]


class ChartTextTests(unittest.TestCase):
    def test_title_and_axes_are_in_the_users_language(self) -> None:
        chart = ChartSpec(chart_type="BAR", metrics=[MetricSpec(metric="DTN")], filters=StrokeFilter(value="ISCHEMIC"))
        series = [ChartSeries(name="DTN", data=[ChartPoint(x="a", y=40.0), ChartPoint(x="b", y=45.0)])]
        for language, title, statistic in (
            ("cs", "{metric}, členění: {field}, filtr: typ mrtvice = {stroke}", "Medián: {metric_lower} (min)"),
            ("el", "{metric}, ομαδοποίηση: {field}, φίλτρο: τύπος εγκεφαλικού = {stroke}", "Διάμεσος: {metric_lower} (λεπτά)"),
        ):
            with self.subTest(language=language):
                dto = build_chart_dto(plan_chart=chart, dimensions=[Dimension(GroupBySex())], series=series, derived_axes=None, language=language)
                metric = get_metric_name("DTN", language)
                names = {"metric": metric[:1].upper() + metric[1:], "metric_lower": metric, "field": get_field_name("SEX_TYPE", language), "stroke": get_stroke_label("ISCHEMIC", language)}
                self.assertEqual(dto.metadata.title, title.format(**names))
                self.assertEqual(dto.metadata.x_axis.label, names["field"])
                self.assertEqual(dto.metadata.y_axis.label, statistic.format(**names))

    def test_histogram_axes_name_the_metric_and_unit_in_the_users_language(self) -> None:
        x_axis, y_axis = get_histogram_axes("DTN", 0, 520, "el")
        self.assertEqual((x_axis.label, y_axis.label), (f"{get_metric_name('DTN', 'el')} (λεπτά)", "Περιστατικά"))

    def test_periods_read_in_the_users_language(self) -> None:
        self.assertEqual(plan_executor._label_from_date_bounds("2025-01-01", "2025-02-15", "cs"), "2025-01-01 až 2025-02-15")
        self.assertEqual(plan_executor._label_from_date_bounds("2025-01-01", "2025-12-31", "el"), "2025")

    def test_a_boolean_split_names_its_answer(self) -> None:
        dimension = Dimension(GroupByBoolean(boolean_type="THROMBOLYSIS"))
        self.assertTrue(dimension.label_for(True, "cs").endswith(": Ano"))
        self.assertTrue(dimension.label_for(False, "el").endswith(": Όχι"))

    def test_a_band_names_the_values_it_counts(self) -> None:
        bands = [Bucket(min=0, max=1), Bucket(min=1, max=5), Bucket(min=50, max=65), Bucket(min=80)]
        dimension = Dimension(GroupByAge(buckets=bands))
        self.assertEqual([dimension.label_for(band, "en") for band in bands], ["0", "1-4", "50-64", "80+"])


class ScopeNameTests(unittest.TestCase):
    def test_scopes_we_name_are_named_in_the_users_language(self) -> None:
        # The plan's own label is English whatever the user wrote in.
        mine = OriginScopeSpec(scopeType="mine", label="My hospital")
        self.assertEqual(origin_scope_label(mine, "cs"), "Moje nemocnice")
        self.assertEqual(origin_scope_label(OriginScopeSpec(scopeType="country_average", countryCode="cz"), "el"), "Εθνικός μέσος όρος (CZ)")

    def test_a_hospital_keeps_its_name(self) -> None:
        self.assertEqual(origin_scope_label(OriginScopeSpec(scopeType="provider_name", value="Hospital B", label="hospital b"), "cs"), "Hospital B")


class CategoryNameTests(unittest.TestCase):
    def _series(self, language: str, **kwargs):
        kpi = SimpleNamespace(
            kpi1=SimpleNamespace(median=None, mean=None, case_count=[30, 10], cohort_size=45, normalized_cohort_size=[40], percents=None),
            grouped_by=None,
            time_period=None,
            data_origin=None,
        )
        return map_metrics_payload_to_series(
            metrics_payload={"metric_STROKE_TYPE": SimpleNamespace(kpi_group=[kpi], labels=["ischemic", "intracerebral hemorrhage"])},
            label_parts=[],
            include_metric_alias=False,
            group_by_field=None,
            add_time_period_labels=False,
            value_mode="count",
            language=language,
            **kwargs,
        )

    def test_options_are_named_as_ssot_names_them_in_the_users_language(self) -> None:
        series = self._series("cs")
        expected = [get_enum_option_label("STROKE_TYPE", key, "cs") for key in ("ischemic", "intracerebral_hemorrhage")]
        self.assertEqual([point.x for point in series[0].data], expected)
        self.assertNotIn("ischemic", expected)

    def test_the_rest_of_combined_options_is_named_in_the_users_language(self) -> None:
        series = self._series("el", category_views={"STROKE_TYPE": CategoryView(combined=("ischemic",))})
        self.assertEqual([point.x for point in series[0].data], [get_enum_option_label("STROKE_TYPE", "ischemic", "el"), "άλλο"])


class ChartTextKeyTests(unittest.TestCase):
    def test_every_chart_text_key_the_code_names_exists(self) -> None:
        catalog = _catalog("en")
        keys = {key for path in (ROOT / "src").rglob("*.py") for key in re.findall(r"chart_text\(\s*[\"']([a-zA-Z_.]+)[\"']", path.read_text(encoding="utf-8"))}
        self.assertTrue(keys)
        for key in sorted(keys):
            node = catalog
            for part in key.split("."):
                self.assertIn(part, node, key)
                node = node[part]
            self.assertIsInstance(node, str, key)


if __name__ == "__main__":
    unittest.main()
