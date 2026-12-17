"""The groups of a data API grouping are named by the SSOT, in the user's language."""

from types import SimpleNamespace

import pytest

from src.executors.mapping.series_mapper import _group_name, map_metrics_payload_to_series


@pytest.mark.parametrize(
    ("field", "label", "language", "name"),
    [
        ("FIRST_CONTACT_PLACE", "outpatient clinic", "en", "outpatient clinic"),
        ("FIRST_CONTACT_PLACE", "outpatient clinic", "cs", "ambulance"),
        ("FIRST_CONTACT_PLACE", "emergency", "el", "τμήμα επειγόντων"),
        ("INR_MODE", "point of care device", "en", "point-of-care device"),
        ("IVT_APPLICATION_DEPARTMENT", "radiology", "cs", "radiologie"),
        ("EMS_PRENOTIFICATION", "True", "en", "ems prenotification: Yes"),
        ("EMS_PRENOTIFICATION", "False", "cs", "ems prenotification: Ne"),
        ("FIRST_CONTACT_PLACE", "unknown", "cs", "Neznámé"),
        ("FIRST_CONTACT_PLACE", "a new place", "cs", "a new place"),
        (None, "MALE", "en", "MALE"),
    ],
)
def test_a_group_is_named_in_the_users_language(field: str, label: str, language: str, name: str) -> None:
    assert _group_name(field, label, language) == name


def test_a_grouped_bar_is_labelled_with_the_name() -> None:
    kpi = SimpleNamespace(kpi1=SimpleNamespace(median=42.0, mean=None, case_count=[7]), grouped_by=SimpleNamespace(group_item_name="outpatient clinic"), time_period=None, data_origin=None)
    series = map_metrics_payload_to_series(
        metrics_payload={"metric_DTN": SimpleNamespace(kpi_group=[kpi])},
        label_parts=[],
        include_metric_alias=False,
        group_by_field="FIRST_CONTACT_PLACE",
        add_time_period_labels=False,
        one_point_per_row=True,
        language="cs",
    )
    assert [point.x for item in series for point in item.data] == ["ambulance"]
