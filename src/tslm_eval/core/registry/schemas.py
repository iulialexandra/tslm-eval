"""Schema definitions for the model registry."""

import dataclasses
from typing import Any

from tslm_eval.core.utils import factory
from tslm_eval.core.utils.schemas import Schema


@dataclasses.dataclass(frozen=True)
class ModelMeta(Schema):
    """The description of one checkpoint in the registry."""

    model_id: str
    """The fixed identifier of the checkpoint, which contains a hash of its model."""

    run: str
    """The training run the checkpoint belongs to."""

    step: int
    """The step of the training run at which the checkpoint was saved."""

    model: dict[str, Any]
    """The class path and the arguments of the wrapper that the weights are loaded into."""

    sha256: str
    """The full hash of the description of the wrapper and of the weights."""

    created: float
    """The time the checkpoint was registered, in seconds since the epoch."""

    info: dict[str, Any] = dataclasses.field(default_factory=dict)
    """Free-form information from whoever registered the checkpoint."""

    pruned: float | None = None
    """The time the weights were deleted, or `None` while they are kept."""

    @property
    def class_name(self) -> str:
        """The name of the class of the wrapper, without its module."""
        return str(self.model[factory.CLASS_PATH]).rsplit(".", 1)[-1]


@dataclasses.dataclass(frozen=True)
class Alias(Schema):
    """A movable name of a training run, which points at one checkpoint."""

    model_id: str
    """The identifier of the checkpoint the name points at."""

    at: float
    """The time the name was moved, in seconds since the epoch."""

    score: float | None = None
    """The score that earned the checkpoint the name `best`."""

    suite: str | None = None
    """The identifier of the suite that score was measured on."""
