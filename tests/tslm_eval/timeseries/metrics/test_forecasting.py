"""Tests of the forecasting scorer."""

import pytest

from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.data.segments import series, text
from tslm_eval.core.metrics import record
from tslm_eval.timeseries.metrics import ForecastingScorer

UNIT = "0123456789abcdef"
"""The key of the unit that the records of the tests name."""

SAMPLE: Sample = {
    "id": "forecast-000000",
    "task": "forecasting",
    "prompt": [series([1.0, 2.0, 3.0, 4.0])],
    "target": {"series": [5.0, 6.0], "text": "rising"},
    "meta": {},
}
"""A sample whose history rises by one per step, so the naive error is one."""


def test_score_with_a_perfect_forecast_and_the_right_word_is_one() -> None:
    """Tests that the series and the word earn half of the score each."""
    result = ForecastingScorer().score(SAMPLE, [series([5.0, 6.0]), text("Answer: rising")])
    assert result["score"] == 1.0
    assert result["detail"] == {"mae": 0.0, "mase": 0.0, "label_correct": 1}


def test_score_with_the_naive_error_and_the_wrong_word_is_a_quarter() -> None:
    """Tests that a forecast that is off by the naive error earns half of its half."""
    result = ForecastingScorer().score(SAMPLE, [series([6.0, 7.0]), text("Answer: flat")])
    assert result["score"] == pytest.approx(0.25, abs=1e-6)
    assert result["detail"]["mase"] == pytest.approx(1.0, abs=1e-4)


def test_score_with_a_forecast_but_no_answer_only_loses_the_word() -> None:
    """Tests that a missing word costs half the score and is not an unreadable reply."""
    result = ForecastingScorer().score(SAMPLE, [series([5.0, 6.0])])
    assert (result["score"], result["ok"]) == (0.5, True)


def test_score_with_a_forecast_of_the_wrong_length_is_unreadable() -> None:
    """Tests that a forecast must have exactly as many values as were asked for."""
    result = ForecastingScorer().score(SAMPLE, [series([5.0]), text("Answer: rising")])
    assert (result["score"], result["ok"]) == (0.0, False)


def test_extras_average_the_error_over_the_readable_replies() -> None:
    """Tests that an unreadable reply misses the word but has no error to average."""
    scorer = ForecastingScorer()
    replies = [[series([5.0, 6.0]), text("Answer: rising")], [text("Answer: rising")]]
    records = [record(SAMPLE, reply, UNIT) for reply in replies]
    assert scorer.extras(records) == {"mase": 0.0, "label_accuracy": 0.5}
    assert tuple(scorer.extras(records)) == scorer.extra_names


def test_describe_prediction_shows_the_word_and_the_scaled_error() -> None:
    """Tests that a forecast is described by its one-word answer and its error."""
    scorer = ForecastingScorer()
    reply = [series([6.0, 7.0]), text("Answer: rising")]
    scored = record(SAMPLE, reply, UNIT)
    assert scorer.describe_target(scored["target"]) == "rising"
    assert scorer.describe_prediction(scored) == "rising, MASE 1.0"
