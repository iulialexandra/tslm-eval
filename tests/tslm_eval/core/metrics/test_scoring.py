"""Tests of scoring one reply."""

from typing import Any

import pytest

from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.data.segments import series, text
from tslm_eval.core.metrics import record, score

FORECAST_SAMPLE: Sample = {
    "id": "forecast-000000",
    "task": "forecasting",
    "prompt": [series([1.0, 2.0, 3.0])],
    "target": {"series": [4.0, 5.0], "text": "rising"},
    "meta": {},
}
"""A forecasting sample with a history of three values and a horizon of two."""


@pytest.mark.parametrize(
    "reply",
    [
        [text("I think it is rising")],
        [text("Answer: rising")],
        [series([5.0]), text("Answer: rising")],
        [{"type": "series", "values": [5.0, float("nan")]}, text("Answer: rising")],
        [{"type": "series", "values": ["five", "six"]}, text("Answer: rising")],
        [{"type": "series", "values": ["5.0", "6.0"]}, text("Answer: rising")],
        [{"type": "series", "values": [10**400, 6.0]}, text("Answer: rising")],
        [{"type": "series"}, text("Answer: rising")],
        "Answer: rising",
        None,
    ],
    ids=[
        "no answer and no forecast",
        "forecast missing",
        "forecast of the wrong length",
        "forecast with a NaN",
        "forecast with words",
        "forecast with numbers written as text",
        "forecast with a number that is too large",
        "series without values",
        "not a list of segments",
        "nothing",
    ],
)
def test_score_with_an_unreadable_reply_is_zero_and_never_raises(reply: Any) -> None:
    """Tests that a reply in the wrong format scores zero and is marked as unreadable."""
    result = score(FORECAST_SAMPLE, reply)
    assert result["score"] == 0.0
    assert result["ok"] is False


def test_score_with_an_unknown_task_raises() -> None:
    """Tests that a sample of a task without a scorer is an error and not a silent zero."""
    sample: Sample = {**FORECAST_SAMPLE, "task": "poetry"}
    with pytest.raises(LookupError, match="poetry"):
        score(sample, [text("Answer: rising")])


def test_record_joins_the_sample_the_reply_and_the_score() -> None:
    """Tests that a record holds what a report needs, without the long series of the target."""
    reply = [series([4.0, 5.0]), text("Answer: rising")]
    result = record(FORECAST_SAMPLE, reply, unit="0123456789abcdef")

    assert result["sample_id"] == "forecast-000000"
    assert result["unit"] == "0123456789abcdef"
    assert result["reply"] == reply
    assert result["target"] == {"text": "rising"}
    assert (result["score"], result["ok"]) == (1.0, True)
