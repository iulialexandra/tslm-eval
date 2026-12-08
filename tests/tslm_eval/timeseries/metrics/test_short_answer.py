"""Tests of the scorers of short answers."""

from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.data.segments import text
from tslm_eval.core.metrics import Record, record, scorer_registry
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.metrics import AnomalyDetectionScorer, ShortAnswerScorer

SAMPLE: Sample = {
    "id": "shapes-000000",
    "task": "classification",
    "prompt": [],
    "target": {"text": "square"},
    "meta": {},
}
"""A classification sample."""


def _anomaly_record(expected: str, said: str | None) -> Record:
    """Builds the record of an anomaly sample from the expected and the given answer."""
    sample: Sample = {**SAMPLE, "task": "anomaly_detection", "target": {"text": expected}}
    reply = [text(f"Answer: {said}" if said else "no idea")]
    return record(sample, reply, unit="0123456789abcdef")


def test_score_is_one_for_the_right_answer_and_zero_for_a_wrong_one() -> None:
    """Tests that a short answer is right or wrong, after any amount of reasoning."""
    scorer = ShortAnswerScorer()
    assert scorer.score(SAMPLE, [text("It has flat tops. Answer: square")])["score"] == 1.0
    assert scorer.score(SAMPLE, [text("Answer: sine")])["score"] == 0.0


def test_score_without_an_answer_marker_is_unreadable() -> None:
    """Tests that a reply that never says `Answer:` cannot be read."""
    result = ShortAnswerScorer().score(SAMPLE, [text("square, I think")])
    assert (result["score"], result["ok"]) == (0.0, False)


def test_short_answer_tasks_are_registered() -> None:
    """Tests which scorer the core finds for each of the three short-answer tasks."""
    assert scorer_registry.get(constants.CLASSIFICATION) is ShortAnswerScorer
    assert scorer_registry.get(constants.QUESTION_ANSWERING) is ShortAnswerScorer
    assert scorer_registry.get(constants.ANOMALY_DETECTION) is AnomalyDetectionScorer


def test_anomaly_extras_count_an_unreadable_reply_as_a_missed_anomaly() -> None:
    """Tests precision, recall and F1 on two hits, one false alarm and one unreadable reply."""
    records = [
        _anomaly_record("yes", "yes"),
        _anomaly_record("yes", "yes"),
        _anomaly_record("no", "yes"),
        _anomaly_record("yes", None),
    ]
    assert AnomalyDetectionScorer().extras(records) == {
        "precision": 0.6667,
        "recall": 0.6667,
        "f1": 0.6667,
    }


def test_anomaly_extras_without_any_yes_are_zero() -> None:
    """Tests that no division by zero happens when nothing was flagged."""
    records = [_anomaly_record("no", "no")]
    assert AnomalyDetectionScorer().extras(records) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_describe_target_and_prediction_show_the_short_answers() -> None:
    """Tests the cells of a report for an anomaly that the model missed."""
    scorer = AnomalyDetectionScorer()
    record = _anomaly_record("yes", "no")
    assert scorer.describe_target(record["target"]) == "yes"
    assert scorer.describe_prediction(record) == "no"
    assert tuple(scorer.extras([record])) == scorer.extra_names
    assert ShortAnswerScorer.extra_names == ()
