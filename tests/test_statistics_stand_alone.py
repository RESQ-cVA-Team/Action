from types import SimpleNamespace

import pytest

from src.domain.langchain.schema import ChartSpec
from src.executors.mapping.series_mapper import _numeric_row_value


def test_a_missing_statistic_is_missing_not_another_one() -> None:
    no_median = SimpleNamespace(median=None, mean=152.3, case_count=[39])
    no_mean = SimpleNamespace(median=161.0, mean=None, case_count=[39])
    assert _numeric_row_value(no_median, "median") is None
    assert _numeric_row_value(no_mean, "mean") is None
    assert _numeric_row_value(no_mean, "median") == 161.0


def _chart(metric: str, measure: str, **semantics: object) -> dict:
    return {"chart_type": "LINE", "metrics": [{"metric": metric}], "semantics": {"intent": "TREND", "measure": {"type": measure}, **semantics}}


def test_a_numeric_metric_has_no_share_per_period_or_group() -> None:
    with pytest.raises(ValueError, match="no share of cases per period or group"):
        ChartSpec.model_validate(_chart("DTN", "RATE", time={"grain": "QUARTER"}))
    with pytest.raises(ValueError, match="no share of cases per period or group"):
        ChartSpec.model_validate(_chart("AGE", "RATE", splits=[{"kind": "SEX"}]))
    # Shares of its value bins, and a yes/no metric's share per quarter, stay.
    ChartSpec.model_validate({**_chart("DTN", "RATE"), "chart_type": "BAR", "semantics": {"intent": "DISTRIBUTION", "measure": {"type": "RATE"}}})
    ChartSpec.model_validate(_chart("AA_DTN_LE60", "RATE", time={"grain": "QUARTER"}))
