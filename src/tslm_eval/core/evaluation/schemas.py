"""Schema definitions for evaluation requests, units and runs."""

import dataclasses
from typing import Any, Mapping

from typing_extensions import Self, override

from tslm_eval.core.utils.schemas import Schema

MANUAL_TRIGGER = "manual"
"""The trigger of a request that a person made."""

DEFAULT_PRIORITY = 5
"""The priority of a request unless it says otherwise. Lower numbers run first."""


@dataclasses.dataclass(frozen=True)
class EvaluationRequest(Schema):
    """A request to evaluate one model on one suite."""

    model: str
    """The checkpoint to evaluate. A stored request always holds an identifier."""

    suite: str
    """The name of the suite, or the path of a suite file."""

    asked_for: str | None = None
    """The reference the requester used, for example `demo@best`."""

    trigger: str = MANUAL_TRIGGER
    """Who asked, for example `training` or `manual`."""

    promote: bool = False
    """Whether the result may move the name `best` of the training run."""

    priority: int = DEFAULT_PRIORITY
    """The priority of the units of the request. Lower numbers run first."""

    requested: float | None = None
    """The time of the request, in seconds since the epoch."""

    def __post_init__(self) -> None:
        """Refuses fields of the wrong type, which a request file written by hand can have."""
        if not isinstance(self.model, str) or not isinstance(self.suite, str):
            raise ValueError("a request names a model and a suite, both as text")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError(f"the priority of a request is a whole number, got {self.priority!r}")
        if not isinstance(self.promote, bool):
            raise ValueError(
                f"whether a request may move `best` is true or false, got {self.promote!r}"
            )
        if self.requested is not None and (
            isinstance(self.requested, bool) or not isinstance(self.requested, (int, float))
        ):
            raise ValueError(
                f"the time of a request is a number of seconds, got {self.requested!r}"
            )


@dataclasses.dataclass(frozen=True)
class Unit(Schema):
    """One piece of work: one model on one range of samples of one dataset version."""

    model_id: str
    """The identifier of the checkpoint to run."""

    dataset: str
    """The reference of the dataset version."""

    split: str
    """The split of the dataset."""

    start: int
    """The index of the first sample."""

    stop: int
    """The index after the last sample."""

    key: str
    """The key of the unit, a hash of what it computes."""

    task: str
    """The task type of the samples."""

    samples: int
    """The number of samples."""


@dataclasses.dataclass(frozen=True)
class UnitResult(Schema):
    """The marker of a finished unit, with who ran it and how long it took."""

    key: str
    """The key of the unit."""

    n: int
    """The number of predictions that were written."""

    worker: str
    """The name of the worker that ran the unit."""

    device: str
    """The device the model ran on, for example `cpu` or `cuda:0`."""

    started: float
    """The time the model started on the samples, in seconds since the epoch."""

    finished: float
    """The time the predictions were written, in seconds since the epoch."""

    seconds: float
    """The time the unit took, in seconds."""


@dataclasses.dataclass(frozen=True)
class BenchmarkPlan(Schema):
    """One benchmark of a planned run and the units it is made of."""

    name: str
    """The name of the benchmark in the suite."""

    dataset: str
    """The reference of the dataset version."""

    split: str
    """The split of the dataset."""

    task: str
    """The task type of the samples."""

    n: int
    """The number of samples that are evaluated."""

    units: list[str]
    """The keys of the units, in the order of their sample ranges."""


@dataclasses.dataclass(frozen=True)
class RunPlan(Schema):
    """The plan of one evaluation run: one model on one suite."""

    run_id: str
    """The identifier of the run, made of the model and the suite identifier."""

    model_id: str
    """The identifier of the checkpoint."""

    suite: dict[str, Any]
    """The content of the suite file the run was planned from."""

    suite_id: str
    """The identifier of the suite, which contains a hash of its content."""

    request: dict[str, Any]
    """The request that the run was planned for."""

    created: float
    """The time the run was planned, in seconds since the epoch."""

    benchmarks: list[BenchmarkPlan]
    """The benchmarks of the run."""

    units_total: int
    """The number of units of the run."""

    units_reused: int
    """The number of units that were finished or queued before the run was planned."""

    @classmethod
    @override
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        benchmarks = [BenchmarkPlan.from_dict(benchmark) for benchmark in data["benchmarks"]]
        return super().from_dict({**data, "benchmarks": benchmarks})

    @property
    def unit_keys(self) -> list[str]:
        """The keys of all units of the run."""
        return [key for benchmark in self.benchmarks for key in benchmark.units]


@dataclasses.dataclass(frozen=True)
class RunFailure(Schema):
    """The reason why an evaluation run was closed without scores."""

    run_id: str
    """The identifier of the run."""

    error: str
    """What went wrong, in one sentence."""

    failed_units: dict[str, Any] | None = None
    """The reason of every unit that was given up, by the key of the unit."""

    traceback: str | None = None
    """The traceback of the error, if the run was closed because of an exception."""
