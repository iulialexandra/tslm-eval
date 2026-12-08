"""Scorer for forecasts with a one-word answer."""

from typing import Any, Sequence

import numpy as np
from typing_extensions import override

from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.data.segments import Segment, all_series
from tslm_eval.core.metrics import Record, Score, Scorer, scorer_registry, share, unreadable
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.models.postprocess import extract_answer

EPSILON = 1e-8
"""Keeps the scaled error finite for a history that does not change."""


@scorer_registry.register(constants.FORECASTING)
class ForecastingScorer(Scorer):
    """Scores a series and a word in one reply, half the score each.

    The series is scored by its mean absolute scaled error (MASE): the error
    relative to the error of repeating the last value on the history. A MASE
    of 0 earns the full half, a MASE of 1 earns half of it.
    """

    extra_names = ("mase", "label_accuracy")

    @override
    def score(self, sample: Sample, reply: Sequence[Segment]) -> Score:
        said = extract_answer(reply)
        forecasts = all_series(reply)
        truth = np.array(sample["target"]["series"])
        if not forecasts or len(forecasts[0]) != len(truth):
            return unreadable()

        context = np.array(all_series(sample["prompt"])[0])
        mae = float(np.abs(np.array(forecasts[0]) - truth).mean())
        mase = mae / (float(np.abs(np.diff(context)).mean()) + EPSILON)
        right_word = int(said == sample["target"]["text"])
        return {
            "score": 0.5 / (1.0 + mase) + 0.5 * right_word,
            "ok": True,
            "detail": {"mae": round(mae, 4), "mase": round(mase, 4), "label_correct": right_word},
            "predicted": {"text": said},
        }

    @override
    def extras(self, records: Sequence[Record]) -> dict[str, Any]:
        readable = [record["detail"]["mase"] for record in records if record["ok"]]
        return {
            "mase": round(float(np.mean(readable)), 4) if readable else None,
            "label_accuracy": share(records, "label_correct"),
        }

    @override
    def describe_prediction(self, record: Record) -> str:
        return f"{super().describe_prediction(record)}, MASE {record['detail']['mase']}"
