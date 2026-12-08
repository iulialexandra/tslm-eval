"""Typings of the benchmark samples."""

from typing import Any, NamedTuple, TypedDict

from tslm_eval.core.data.segments import Prompt


class Target(TypedDict, total=False):
    """The reference answer of a sample. A task uses the fields it needs."""

    text: str
    """The expected short answer, for example `yes` or `rising`."""

    series: list[float]
    """The expected continuation of a series, for forecasting."""

    interval: list[int]
    """The first and the last index of the expected stretch, for localization."""


class Sample(TypedDict):
    """One benchmark question with its reference answer, as it is stored."""

    id: str
    """The identifier of the sample, which ends in its row number."""

    task: str
    """The task type, which selects the scorer."""

    prompt: Prompt
    """The interleaved text and series that the model sees."""

    target: Target
    """The reference answer, which the model never sees."""

    meta: dict[str, Any]
    """The tags a score is later broken down by, for example `kind`."""


class Metadata(TypedDict):
    """What is known about a sample besides its prompt and its reference answer."""

    id: str
    """The identifier of the sample."""

    task: str
    """The task type of the sample."""

    tags: dict[str, Any]
    """The tags of the sample."""


class TextSeriesSample(NamedTuple):
    """What a dataset returns for one index."""

    prompt: Prompt
    """The interleaved text and series that the model sees."""

    target: Target
    """The reference answer."""

    metadata: Metadata
    """The identifier, the task type and the tags of the sample."""
