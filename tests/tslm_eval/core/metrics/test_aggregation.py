"""Tests of the aggregation of records into the numbers of a benchmark."""

import pytest

from tests.tslm_eval import _utils
from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.data.segments import text
from tslm_eval.core.metrics import Record, by_tag, record, summarise
from tslm_eval.timeseries import Baseline
from tslm_eval.timeseries.data.datasets import AnomalyDataset

UNIT = "0123456789abcdef"
"""The key of the unit that the records of the tests name."""


def _records(samples: list[Sample]) -> list[Record]:
    """Lets the baseline answer samples and builds their records."""
    replies = _utils.answer(Baseline(), samples)
    return [record(sample, reply, UNIT) for sample, reply in zip(samples, replies, strict=True)]


def test_summarise_score_is_the_average_of_the_sample_scores() -> None:
    """Tests the rule that makes a score traceable."""
    records = _records(_utils.generate(AnomalyDataset, n_samples=40))
    expected = sum(record["score"] for record in records) / len(records)
    assert summarise(records)["score"] == pytest.approx(expected, abs=1e-4)


def test_summarise_counts_unreadable_replies_as_misses_in_the_extras() -> None:
    """Tests that one hit and nine unreadable replies give a hit rate of one tenth."""
    sample: Sample = {
        "id": "localize-000000",
        "task": "localization",
        "prompt": [],
        "target": {"interval": [10, 19]},
        "meta": {},
    }
    replies = [[text("Answer: 10-19")]] + [[text("somewhere in the middle")]] * 9
    records = [record(sample, reply, UNIT) for reply in replies]
    summary = summarise(records)
    assert (summary["score"], summary["hit_rate"], summary["unparsed"]) == (0.1, 0.1, 9)


def test_summarise_with_no_records_has_no_score() -> None:
    """Tests that an empty group is counted and not averaged."""
    assert summarise([]) == {"n": 0, "score": None, "unparsed": 0}


def test_by_tag_summarises_every_value_of_every_tag() -> None:
    """Tests that the slices of a tag together hold every record once."""
    records = _records(_utils.generate(AnomalyDataset, n_samples=40))
    slices = by_tag(records)
    assert set(slices) == {"kind", "size"}
    assert sum(summary["n"] for summary in slices["kind"].values()) == len(records)
    assert list(slices["kind"]) == sorted(slices["kind"])
