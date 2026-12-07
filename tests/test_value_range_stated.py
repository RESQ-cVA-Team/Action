import pytest

from src.domain.langchain.schema import AnalysisPlan
from src.planners.langchain.examples import get_few_shot_examples
from src.planners.langchain.pipeline import _assert_value_range_is_stated


def _histogram(resolution: dict) -> AnalysisPlan:
    chart = {"chart_type": "HISTOGRAM", "metrics": [{"metric": "DTN"}], "semantics": {"intent": "DISTRIBUTION", "measure": {"type": "DISTRIBUTION"}}, "numericResolution": resolution}
    return AnalysisPlan.model_validate({"charts": [chart]})


def test_a_range_or_bins_the_question_does_not_state_is_rejected() -> None:
    with pytest.raises(ValueError, match="uses 300, which the question does not state"):
        _assert_value_range_is_stated(_histogram({"valueDomain": {"lowerBound": 0, "upperBound": 300}}), "Show a histogram of DTN in 2025")
    with pytest.raises(ValueError, match="uses 10, which"):
        _assert_value_range_is_stated(_histogram({"bucketing": {"bucketCount": 10}}), "Show a histogram of DTN in 2025")


def test_a_range_and_bins_the_question_states_pass() -> None:
    _assert_value_range_is_stated(_histogram({"valueDomain": {"lowerBound": 0, "upperBound": 180}, "bucketing": {"bucketCount": 12}}), "histogram of DTN with 12 bins between 0 and 180")
    _assert_value_range_is_stated(_histogram({"valueDomain": {"lowerBound": 0, "upperBound": 180}}), "DTN histogram up to 180")
    _assert_value_range_is_stated(_histogram({"bucketing": {"bucketSize": 5}}), "DTN in bins of 5 minutes")
    _assert_value_range_is_stated(AnalysisPlan.model_validate({"charts": []}), "anything")


def test_every_example_states_its_range() -> None:
    for example in get_few_shot_examples():
        utterance = example["user"].split("USER_UTTERANCE:\n", 1)[1].split("\n\n", 1)[0]
        _assert_value_range_is_stated(AnalysisPlan.model_validate_json(example["assistant"]), utterance)
