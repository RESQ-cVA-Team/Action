import json
import re
from pathlib import Path

from src.planners.langchain.examples import get_few_shot_examples
from src.planners.langchain.metric_data_types import metric_data_types, metric_data_types_json, metric_options
from src.shared.ssot_loader import get_metric_data_type

_EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "src" / "planners" / "langchain" / "fewshot_examples"
_PERCENT_WORDING = re.compile(r"\b(percent|percentage|share|proportion|rate)\b", re.IGNORECASE)


def test_entity_metrics_get_their_data_type() -> None:
    assert metric_data_types("show me door to needle time", {"metric": ["DTN"]}) == {"DTN": "Numeric"}
    assert metric_data_types("show me arrival mode", {"metric": "arrival_mode"}) == {"ARRIVAL_MODE": "Enum"}


def test_codes_in_the_question_get_their_data_type() -> None:
    previous = 'Previous chart plan:\n{"charts": [{"chart_type": "LINE", "metrics": [{"metric": "DTN"}]}]}\n\nUser\'s newest instruction:\nadd ARRIVAL_MODE'
    assert metric_data_types(previous, {}) == {"ARRIVAL_MODE": "Enum", "DTN": "Numeric"}


def test_codes_that_are_not_metrics_are_left_out() -> None:
    assert metric_data_types("a LINE chart of RATE per QUARTER", {"metric": ["NOT_A_METRIC"]}) == {}
    assert get_metric_data_type("NOT_A_METRIC") is None


def test_the_planner_reads_the_measure_of_an_enum_metric_beside_its_type() -> None:
    shown = json.loads(metric_data_types_json("", {"metric": ["DTN", "SEX"]}))
    assert shown == {"DTN": {"type": "Numeric"}, "SEX": {"type": "Enum", "measure": "RATE, or COUNT when the user asks for numbers of cases"}}


def test_options_are_listed_for_enum_metrics_other_than_yes_no() -> None:
    options = metric_options("", {"metric": ["SEX", "DTN", "AA_STROKE_UNIT"]})
    assert options == {"SEX": {"male": "male", "female": "female", "unknown_other": "unknown or other"}}


def test_few_shot_examples_show_the_data_types_and_options() -> None:
    sex = next(ex for ex in get_few_shot_examples() if ex["name"] == "sex_distribution_bar")
    assert sex["user"].endswith(
        'METRIC_DATA_TYPES(JSON):\n{"SEX": {"type": "Enum", "measure": "RATE, or COUNT when the user asks for numbers of cases"}}\n\nMETRIC_OPTIONS(JSON):\n{"SEX": {"male": "male", "female": "female", "unknown_other": "unknown or other"}}\n\nMULTIPLE_CHOICE(JSON):\n[]\n\nOPTIONS_NAMED(JSON):\n{}\n\nSCOPES_NAMED(JSON):\n[]'
    )


def test_few_shot_categories_are_options_the_example_lists() -> None:
    for path in sorted(_EXAMPLES_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        listed = metric_options(data["user_utterance"], data["entities_detected"])
        metrics = [metric for chart in data["assistant"].get("charts") or [] for metric in chart.get("metrics") or []]
        metrics += data["assistant"].get("values") or []
        for metric in metrics:
            assert set(metric.get("categories") or []) <= set(listed.get(metric["metric"], {})), path.name


def test_few_shot_measures_follow_the_data_type() -> None:
    for path in sorted(_EXAMPLES_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        asks_percent = bool(_PERCENT_WORDING.search(data["user_utterance"]))
        for chart in data["assistant"].get("charts") or []:
            measure = ((chart.get("semantics") or {}).get("measure") or {}).get("type")
            for metric in chart.get("metrics") or []:
                data_type = get_metric_data_type(metric["metric"])
                if data_type == "Enum":
                    assert measure in ("RATE", "COUNT"), f"{path.name}: Enum {metric['metric']} measured as {measure}"
                if data_type == "Numeric" and not asks_percent:
                    assert measure != "RATE", f"{path.name}: Numeric {metric['metric']} measured as RATE without percent wording"
