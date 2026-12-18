import pytest

from src.domain.langchain.schema import STANDARD_BANDS, AnalysisPlan, Bucket, GroupByAge, GroupByNIHSS, SplitSpec
from src.executors.planning.query_compiler import Dimension
from src.planners.langchain.pipeline import _assert_bands_meet


def _edges(split: SplitSpec) -> list:
    return [(band.min, band.max) for band in split.bands()]


def test_bands_of_one_size_cover_everyone() -> None:
    assert _edges(SplitSpec(kind="AGE", bucket_size=20)) == [(0, 20), (20, 40), (40, 60), (60, 80), (80, None)]
    assert _edges(SplitSpec(kind="NIHSS", bucket_size=10)) == [(0, 10), (10, 20), (20, 30), (30, 40), (40, None)]
    assert _edges(SplitSpec(kind="NIHSS", bucket_size=60)) == [(0, None)]


def test_a_split_that_names_no_bands_gets_the_standard_ones() -> None:
    for kind, starts in STANDARD_BANDS.items():
        edges = _edges(SplitSpec(kind=kind))
        assert [low for low, _ in edges] == list(starts)
        assert [high for _, high in edges] == [*starts[1:], None]


def test_named_bands_stay_as_they_are() -> None:
    named = [Bucket(min=18, max=41), Bucket(min=60, max=81)]
    assert SplitSpec(kind="AGE", buckets=named).bands() == named
    with pytest.raises(ValueError, match="not both"):
        SplitSpec(kind="AGE", buckets=named, bucket_size=10)


def test_only_a_closed_band_has_an_upper_limit() -> None:
    age, nihss = Dimension(GroupByAge(buckets=[])), Dimension(GroupByNIHSS(buckets=[]))
    closed = nihss.filter_for(Bucket(min=5, max=16))
    assert [(leaf.property, leaf.operator.value, leaf.value) for leaf in closed.children] == [("ADMISSION_NIHSS", "GE", 5), ("ADMISSION_NIHSS", "LT", 16)]
    top = age.filter_for(Bucket(min=80))
    assert (top.property, top.operator.value, top.value) == ("AGE", "GE", 80)


def _banded_by(kind: str, *edges: tuple) -> AnalysisPlan:
    split = {"kind": kind, "buckets": [{"min": low, "max": high} for low, high in edges]}
    semantics = {"intent": "COMPARISON", "measure": {"type": "MEDIAN"}, "splits": [split]}
    return AnalysisPlan.model_validate({"charts": [{"chart_type": "BAR", "metrics": [{"metric": "DTN"}], "semantics": semantics}]})


def test_bands_that_leave_out_the_patients_between_them_are_sent_back() -> None:
    with pytest.raises(ValueError, match='AGE 40 are in no band.*"min": 18, "max": 41'):
        _assert_bands_meet(_banded_by("AGE", (18, 40), (41, 60), (61, None)))
    with pytest.raises(ValueError, match="NIHSS 15 are in no band"):
        _assert_bands_meet(_banded_by("NIHSS", (16, None), (0, 5), (5, 15)))


def test_bands_that_meet_overlap_or_lie_apart_pass() -> None:
    for edges in [((18, 41), (41, 61), (61, None)), ((50, None), (70, None)), ((0, 18), (65, None))]:
        _assert_bands_meet(_banded_by("AGE", *edges))
