"""Typings of unit states and run scores."""

from typing import Any, Literal, TypedDict

UnitState = Literal["done", "running", "waiting", "failed"]
"""What can be said about a unit by looking at its files."""

BenchmarkScores = dict[str, Any]
"""The summary of a benchmark, its breakdown by tag and the units its predictions are in."""


class Prediction(TypedDict):
    """What a worker writes for one sample: the reply of the model, not yet scored."""

    sample_id: str
    """The identifier of the sample."""

    prediction: Any
    """The reply of the model, exactly as it was returned."""


class RunScores(TypedDict):
    """The scores of a finished evaluation run."""

    run_id: str
    """The identifier of the run."""

    model_id: str
    """The identifier of the checkpoint."""

    suite_id: str
    """The identifier of the suite."""

    score: float
    """The score of the run, the plain average of its benchmark scores."""

    benchmarks: dict[str, BenchmarkScores]
    """The scores of every benchmark by name."""

    finished: float
    """The time the run was closed, in seconds since the epoch."""

    wall_seconds: float
    """The time from the request to the scores, in seconds."""

    compute_seconds: float
    """The model time behind the score: the sum of the times of its units."""

    workers: list[str]
    """The names of the workers that ran the units."""

    units_reused: int
    """The number of units that were not computed for this run."""

    promoted: bool
    """Whether the checkpoint is the best one of its training run after this run."""
