"""Tests of the extraction of the final answer from a reply."""

import pytest

from tslm_eval.core.data.segments import series, text
from tslm_eval.timeseries.models.postprocess import extract_answer


@pytest.mark.parametrize(
    ("reply_text", "expected"),
    [
        ("Answer: yes", "yes"),
        ("It has flat tops. Answer: Square", "square"),
        ("Answer: no. On second thought, Answer: yes", "yes"),
        ("answer:   10-19  ", "10-19"),
        ("Answer: rising.\nThe level goes up.", "rising"),
        ("Answer:", ""),
    ],
)
def test_extract_answer_takes_what_follows_the_last_marker(reply_text: str, expected: str) -> None:
    """Tests that a reply may reason at length before it answers."""
    assert extract_answer([text(reply_text)]) == expected


def test_extract_answer_without_a_marker_is_none() -> None:
    """Tests that a reply that never says `Answer:` has no answer."""
    assert extract_answer([text("I think it is rising")]) is None
    assert extract_answer([series([1.0, 2.0])]) is None


def test_extract_answer_reads_the_text_around_a_series() -> None:
    """Tests that a forecast in the reply does not hide the answer after it."""
    reply = [text("Forecast for the next 2 values:"), series([1.0, 2.0]), text("Answer: flat")]
    assert extract_answer(reply) == "flat"
