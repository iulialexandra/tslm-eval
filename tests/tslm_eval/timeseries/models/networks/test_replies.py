"""Tests of writing the replies of the stand-in models."""

from tslm_eval.core.data import segments
from tslm_eval.timeseries.models.networks import replies
from tslm_eval.timeseries.models.postprocess import extract_answer


def test_answer_puts_the_word_behind_the_marker_that_the_scorers_look_for() -> None:
    """Tests that a written answer is read back as the same word."""
    assert extract_answer(replies.answer("square")) == "square"
    assert extract_answer(replies.stretch(12, 30)) == "12-30"


def test_forecast_interleaves_text_and_a_series() -> None:
    """Tests that a forecast is one reply with a series between two pieces of text."""
    reply = replies.forecast([1.0, 2.123456, 3.0], "rising")
    assert segments.well_formed(reply)
    assert segments.all_series(reply) == [[1.0, 2.1235, 3.0]]
    assert segments.all_text(reply) == "Forecast for the next 3 values: Answer: rising"
