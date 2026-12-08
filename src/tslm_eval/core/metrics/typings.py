"""Typings of scores and per-sample records."""

from typing import Any, TypedDict


class Score(TypedDict):
    """The result of scoring one reply against the reference answer of its sample."""

    score: float
    """The score of the reply, between 0 and 1."""

    ok: bool
    """Whether the reply could be read. An unreadable reply scores 0."""

    detail: dict[str, Any]
    """The numbers behind the score, which depend on the task."""

    predicted: dict[str, Any] | None
    """The answer that was read out of the reply, or `None` if it was unreadable."""


class Record(TypedDict):
    """What a finished run keeps for one sample: the reply and its score."""

    sample_id: str
    """The identifier of the sample."""

    task: str
    """The task type of the sample."""

    meta: dict[str, Any]
    """The tags of the sample, which a score is broken down by."""

    target: dict[str, Any]
    """The reference answer, without the series of a forecast."""

    reply: Any
    """The reply of the model, exactly as it was returned."""

    score: float
    """The score of the reply, between 0 and 1."""

    ok: bool
    """Whether the reply could be read."""

    detail: dict[str, Any]
    """The numbers behind the score."""

    predicted: dict[str, Any] | None
    """The answer that was read out of the reply."""

    unit: str
    """The key of the unit that holds the reply, which leads to the model and the dataset."""


Summary = dict[str, Any]
"""The numbers of a group of records: the count, the score and task-specific extras."""
