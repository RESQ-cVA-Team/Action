import pytest
from pydantic import TypeAdapter, ValidationError

from src.domain.langchain.schema import AnalysisPlan, FilterNode
from src.planners.langchain.pipeline import SCHEMA_DESCRIPTION, plan_prompt


def test_the_planner_sees_every_object_of_the_plan_once() -> None:
    names = [line.split(" {", 1)[0] for line in SCHEMA_DESCRIPTION.splitlines() if " { " in line]
    assert sorted(names) == sorted(["AnalysisPlan", *AnalysisPlan.model_json_schema()["$defs"]])


def test_the_planner_sees_required_fields_and_allowed_values() -> None:
    lines = SCHEMA_DESCRIPTION.splitlines()
    assert 'NIHSSFilter { operator: EQ|GE|GT|LE|LT|NE; type: "NIHSSFilter"; value: number, the NIHSS at admission }' in lines
    assert "DataOriginSpec { provider_id?: [integer]; provider_group_id?: [integer] }" in lines
    assert any(line.startswith("MetricSpec {") and "categories?: [METRIC_OPTIONS key]" in line for line in lines)
    split = next(line for line in lines if line.startswith("SplitSpec {"))
    assert split.startswith("SplitSpec { kind: AGE|BOOLEAN|CANONICAL|NIHSS|SEX|STROKE_TYPE; field?: for BOOLEAN BEFORE_ONSET_")
    assert "for CANONICAL EMS_PRENOTIFICATION|FIRST_CONTACT_PLACE|INR_MODE|IVT_APPLICATION_DEPARTMENT;" in split
    # Only what the executor runs is offered.
    assert "MeasureSemanticsSpec { type: COUNT|DISTRIBUTION|MEAN|MEDIAN|RATE }" in lines
    assert not any(line.startswith("StatisticalTestSpec {") and "group_by" in line for line in lines)
    assert any(line.startswith("ChartSpec { chart_type: ") and "filters?: Filter;" in line for line in lines)


def test_the_schema_reaches_the_planner_prompt_as_written() -> None:
    inputs = {name: "" for name in plan_prompt.input_variables}
    prompt = "\n".join(str(message.content) for message in plan_prompt.format_messages(**inputs))
    assert SCHEMA_DESCRIPTION in prompt


def test_an_invalid_filter_is_reported_for_its_own_type() -> None:
    with pytest.raises(ValidationError) as error:
        TypeAdapter(FilterNode).validate_python({"type": "AndFilter", "and_": [{"type": "NIHSSFilter", "value": 10}]})
    assert [(".".join(map(str, e["loc"])), e["msg"]) for e in error.value.errors()] == [("AndFilter.and_.0.NIHSSFilter.operator", "Field required")]
