"""A chart of a data API grouping over time gets a row per period and group."""

from types import SimpleNamespace

import pytest

from src.domain.graphql.request import DataOrigin, GraphQLQueryRequest, MetricRequest, TimePeriod
from src.domain.graphql.ssot_enums import GroupByType, MetricType
from src.executors.mapping.series_mapper import map_metrics_payload_to_series, merge_series_by_name

Q1 = ("2025-01-01", "2025-03-31")
Q2 = ("2025-04-01", "2025-06-30")


def _row(period: tuple[str, str] | None, group: str, median: float | None, cases: int) -> SimpleNamespace:
    return SimpleNamespace(
        kpi1=SimpleNamespace(median=median, mean=None, case_count=[cases]),
        grouped_by=SimpleNamespace(group_item_name=group),
        time_period=SimpleNamespace(start_date=period[0], end_date=period[1]) if period else None,
        data_origin=None,
    )


def _series(rows: list[SimpleNamespace]) -> dict[str, list[tuple[str, float | None]]]:
    series = map_metrics_payload_to_series(
        metrics_payload={"metric_DTN": SimpleNamespace(kpi_group=rows)},
        label_parts=[],
        include_metric_alias=False,
        group_by_field="FIRST_CONTACT_PLACE",
        add_time_period_labels=True,
        scope_label="My Hospital",
        language="en",
    )
    return {item.name: [(point.x, point.y) for point in item.data] for item in merge_series_by_name(series)}


def test_each_group_is_a_series_over_the_periods() -> None:
    rows = [_row(Q1, "radiology", 139.0, 9), _row(Q1, "outpatient clinic", 46.0, 3), _row(Q2, "radiology", 189.0, 3), _row(Q2, "outpatient clinic", None, 0)]
    assert _series(rows) == {
        "radiology — My Hospital": [("2025-Q1", 139.0), ("2025-Q2", 189.0)],
        "outpatient clinic — My Hospital": [("2025-Q1", 46.0), ("2025-Q2", None)],
    }


def test_a_row_that_does_not_name_its_period_is_an_error() -> None:
    with pytest.raises(ValueError, match="does not name its period"):
        _series([_row(None, "radiology", 139.0, 9)])


def test_rows_are_asked_for_their_period_only_when_there_are_several() -> None:
    def query(period: TimePeriod | list[TimePeriod]) -> str:
        request = GraphQLQueryRequest(metrics=[MetricRequest(metricType=MetricType.DTN)], timePeriod=period, dataOrigin=DataOrigin(providerId=[1]), groupBy=GroupByType.INR_MODE)
        return request.to_graphql_string()

    quarters = [TimePeriod(startDate=start, endDate=end) for start, end in (Q1, Q2)]
    assert "timePeriod { startDate endDate }" in query(quarters)
    assert "timePeriod { startDate endDate }" not in query(quarters[0])
