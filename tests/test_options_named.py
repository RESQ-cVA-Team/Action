import json

from src.planners.langchain.examples import get_few_shot_examples
from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain.metric_data_types import options_named
from src.planners.langchain.pipeline import _assert_categories_are_the_options_named


def test_the_options_the_users_words_name_are_listed() -> None:
    ct = ["ct", "ct_cta", "ct_cta_perfusion"]
    for question in ("What percentage of my patients had a CT scan?", "What percentage of my patients had CT?"):
        assert options_named(question, {"metric": "IMAGING_TYPE"}, "en") == {"IMAGING_TYPE": ct}, question
    assert options_named("How many patients arrived by ambulance?", {"metric": "ARRIVAL_MODE"}, "en") == {"ARRIVAL_MODE": ["ems_from_home_scene", "ems_from_gp"]}


def test_only_metrics_the_request_lists_get_options() -> None:
    # The whole metric names no option; a sex filter on DTN is not about SEX's options.
    assert options_named("Show me IMAGING_TYPE as a bar chart", {"metric": "IMAGING_TYPE"}, "en") == {}
    assert options_named("DTN for female patients", {"metric": "DTN", "sex": "FEMALE"}, "en") == {}


def test_every_example_counts_the_options_its_words_name() -> None:
    for example in get_few_shot_examples():
        named = json.loads(example["user"].split("OPTIONS_NAMED(JSON):\n", 1)[1].split("\n\nSCOPES_NAMED", 1)[0])
        plan = json.loads(example["assistant"]) if isinstance(example["assistant"], str) else example["assistant"]
        entries = [m for chart in plan.get("charts") or [] for m in chart.get("metrics", [])] + list(plan.get("values") or [])
        # Groups compared (CT and MR) split the options named between their entries.
        counted: dict = {}
        for entry in entries:
            counted.setdefault(entry["metric"], set()).update(entry.get("categories") or [])
        for metric, keys in counted.items():
            if keys:
                assert keys == set(named.get(metric, [])), example["name"]


def test_a_plan_counts_every_option_named() -> None:
    ct = {"IMAGING_TYPE": ["ct", "ct_cta", "ct_cta_perfusion"]}

    def plan(*groups: list) -> AnalysisPlan:
        metrics = [{"metric": "IMAGING_TYPE", **({"categories": group} if group else {})} for group in groups]
        return AnalysisPlan.model_validate({"charts": [{"chart_type": "BAR", "metrics": metrics, "semantics": {"intent": "DISTRIBUTION", "measure": {"type": "RATE"}}}]})

    try:
        _assert_categories_are_the_options_named(plan(["ct"]), ct)
        raise AssertionError("one CT option of three passed")
    except ValueError as exc:
        assert "ct_cta" in str(exc)
    _assert_categories_are_the_options_named(plan(["ct", "ct_cta", "ct_cta_perfusion"]), ct)
    _assert_categories_are_the_options_named(plan(["ct", "ct_cta"], ["ct_cta_perfusion"]), ct)
    _assert_categories_are_the_options_named(plan([]), ct)
    # An option written in words the names miss may be counted too.
    _assert_categories_are_the_options_named(plan(["ct", "ct_cta", "ct_cta_perfusion", "mr_dwi_flair"]), ct)

