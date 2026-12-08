"""Scoring one reply.

One reply gets one score between 0 and 1, and a benchmark's score is the plain
average of its samples' scores. That rule is what makes a score traceable:
every headline number can be recomputed from the per-sample records.

Replies are scored after the model has run, from the predictions that the
workers stored. A metric can therefore change without any model running again.
"""

from typing import Any

from tslm_eval.core.data import segments
from tslm_eval.core.data.datasets.typings import Sample
from tslm_eval.core.metrics.base import unreadable
from tslm_eval.core.metrics.registry import scorer_registry
from tslm_eval.core.metrics.typings import Record, Score

SCORER_VERSION = "1"
"""The version of the scoring code, which is part of every suite identifier.

Raise it when the scoring changes. Runs that were scored by the old code are
then never mixed with new ones, and a new run is scored from the predictions
that are already stored.
"""


def score(sample: Sample, reply: Any) -> Score:
    """Scores one reply against the reference answer of its sample.

    Args:
        sample: The sample, with its prompt and its reference answer.
        reply: Whatever the model returned for the prompt of the sample.

    Returns:
        The score of the reply. A reply that is not a valid list of segments
        scores 0 and is marked as unreadable.

    Raises:
        LookupError: If no scorer is registered for the task of the sample.
    """
    if not segments.well_formed(reply):
        return unreadable()

    scorer = scorer_registry.get(sample["task"])()
    return scorer.score(sample, reply)


def record(sample: Sample, reply: Any, unit: str) -> Record:
    """Builds the scored record of one sample from the stored reply to it.

    The series of a forecast target is left out, because it is long and can be
    read from the dataset.

    Args:
        sample: The sample, with its prompt and its reference answer.
        reply: Whatever the model returned for the prompt of the sample.
        unit: The key of the unit that holds the reply.

    Returns:
        The record, with the tags and the reference answer of the sample, the
        reply and its score.
    """
    target = {name: value for name, value in sample["target"].items() if name != "series"}
    return {
        "sample_id": sample["id"],
        "task": sample["task"],
        "meta": sample["meta"],
        "target": target,
        "reply": reply,
        **score(sample, reply),
        "unit": unit,
    }
