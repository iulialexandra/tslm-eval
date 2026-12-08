"""Tests of the localization scorer."""

import pytest

from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.data.segments import text
from tslm_eval.core.metrics import record
from tslm_eval.timeseries.metrics import LocalizationScorer

UNIT = "0123456789abcdef"
"""The key of the unit that the records of the tests name."""

SAMPLE: Sample = {
    "id": "localize-000000",
    "task": "localization",
    "prompt": [],
    "target": {"interval": [10, 19]},
    "meta": {},
}
"""A sample whose unusual stretch covers ten time steps."""


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Answer: 10-19", 1.0),
        ("Answer: 15-24", 5 / 15),
        ("Answer: 24-15", 5 / 15),
        ("Answer: 40-50", 0.0),
        ("Answer: from 10 to 19", 1.0),
    ],
)
def test_score_is_the_overlap_of_the_two_stretches(answer: str, expected: float) -> None:
    """Tests the intersection over union, with both ends of a stretch included."""
    result = LocalizationScorer().score(SAMPLE, [text(answer)])
    assert result["score"] == pytest.approx(expected)
    assert result["detail"]["hit"] == int(expected >= 0.5)


@pytest.mark.parametrize("answer", ["Answer: around 12", "somewhere in the middle", "Answer:"])
def test_score_without_two_numbers_is_unreadable(answer: str) -> None:
    """Tests that a stretch needs a first and a last index."""
    result = LocalizationScorer().score(SAMPLE, [text(answer)])
    assert (result["score"], result["ok"]) == (0.0, False)


def test_score_with_a_number_that_is_too_long_to_be_an_index_is_unreadable() -> None:
    """Tests that a reply with thousands of digits scores zero and raises nothing."""
    result = LocalizationScorer().score(SAMPLE, [text(f"Answer: 10-{'9' * 5000}")])
    assert (result["score"], result["ok"]) == (0.0, False)


def test_describe_target_and_prediction_write_a_stretch_as_its_first_and_last_step() -> None:
    """Tests the cells of a report for a stretch that the reply named back to front."""
    scorer = LocalizationScorer()
    reply = [text("Answer: 24-15")]
    scored = record(SAMPLE, reply, UNIT)
    assert scorer.describe_target(scored["target"]) == "10-19"
    assert scorer.describe_prediction(scored) == "15-24"
    assert tuple(scorer.extras([scored])) == scorer.extra_names
