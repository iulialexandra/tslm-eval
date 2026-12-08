"""Scorers for the tasks that are answered with one short answer."""

from typing import Any, Sequence

from typing_extensions import override

from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.data.segments import Segment
from tslm_eval.core.metrics import Record, Score, Scorer, scorer_registry, unreadable
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.models.postprocess import extract_answer

POSITIVE_ANSWER = "yes"
"""The answer that says there is an anomaly."""


@scorer_registry.register(constants.CLASSIFICATION)
@scorer_registry.register(constants.QUESTION_ANSWERING)
class ShortAnswerScorer(Scorer):
    """Scores a short answer as right or wrong, by comparing it with the reference."""

    @override
    def score(self, sample: Sample, reply: Sequence[Segment]) -> Score:
        said = extract_answer(reply)
        if said is None:
            return unreadable()

        correct = int(said == sample["target"]["text"])
        return {
            "score": float(correct),
            "ok": True,
            "detail": {"correct": correct},
            "predicted": {"text": said},
        }


@scorer_registry.register(constants.ANOMALY_DETECTION)
class AnomalyDetectionScorer(ShortAnswerScorer):
    """Scores a yes or a no, and reports precision, recall and F1 for a group."""

    extra_names = ("precision", "recall", "f1")

    @override
    def extras(self, records: Sequence[Record]) -> dict[str, Any]:
        said_yes = [
            bool(record["predicted"]) and record["predicted"]["text"] == POSITIVE_ANSWER
            for record in records
        ]
        is_yes = [record["target"]["text"] == POSITIVE_ANSWER for record in records]
        hits = sum(1 for said, truth in zip(said_yes, is_yes, strict=True) if said and truth)

        precision = round(hits / sum(said_yes), 4) if sum(said_yes) else 0.0
        recall = round(hits / sum(is_yes), 4) if sum(is_yes) else 0.0
        both = precision + recall
        f1 = round(2 * precision * recall / both, 4) if both else 0.0
        return {"precision": precision, "recall": recall, "f1": f1}
