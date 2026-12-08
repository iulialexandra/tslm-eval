"""Typings of the batches."""

from typing import NamedTuple

from tslm_eval.core.data.datasets.typings import Metadata, Target
from tslm_eval.core.data.segments import Prompt


class TextSeriesBatch(NamedTuple):
    """A batch of samples, which is what a model is called with."""

    prompts: list[Prompt]
    """The prompts, each an interleaved list of text and series."""

    targets: list[Target]
    """The reference answers, which only training looks at."""

    metadata: list[Metadata]
    """The identifier, the task type and the tags of every sample."""
