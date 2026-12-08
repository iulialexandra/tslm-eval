"""Scorer for the stretch of a series that a reply points at."""

import re
from typing import Any, Mapping, Sequence

from typing_extensions import override

from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.data.segments import Segment
from tslm_eval.core.metrics import Record, Score, Scorer, scorer_registry, share, unreadable
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.models.postprocess import extract_answer

HIT_THRESHOLD = 0.5
"""The overlap from which a predicted stretch counts as a hit."""

MAX_INDEX_DIGITS = 9
"""The longest number that is read as a time step. A longer one is not an index of a series."""


@scorer_registry.register(constants.LOCALIZATION)
class LocalizationScorer(Scorer):
    """Scores the overlap of the predicted and the true stretch.

    The score is the intersection over union of the two stretches, counted in
    time steps with both ends included.
    """

    extra_names = ("hit_rate",)

    @override
    def score(self, sample: Sample, reply: Sequence[Segment]) -> Score:
        numbers = re.findall(r"\d+", extract_answer(reply) or "")[:2]
        if len(numbers) < 2 or any(len(number) > MAX_INDEX_DIGITS for number in numbers):
            return unreadable()

        start, end = sorted(int(number) for number in numbers)
        true_start, true_end = sample["target"]["interval"]
        overlap = max(0, min(end, true_end) - max(start, true_start) + 1)
        iou = overlap / ((end - start + 1) + (true_end - true_start + 1) - overlap)
        return {
            "score": iou,
            "ok": True,
            "detail": {"iou": round(iou, 4), "hit": int(iou >= HIT_THRESHOLD)},
            "predicted": {"interval": [start, end]},
        }

    @override
    def extras(self, records: Sequence[Record]) -> dict[str, Any]:
        return {"hit_rate": share(records, "hit")}

    @override
    def describe_target(self, target: Mapping[str, Any]) -> str:
        return _stretch(target["interval"])

    @override
    def describe_prediction(self, record: Record) -> str:
        predicted = record["predicted"] or {}
        return _stretch(predicted["interval"])


def _stretch(interval: Sequence[int]) -> str:
    """Writes a stretch of a series as its first and its last time step."""
    first, last = interval
    return f"{first}-{last}"
