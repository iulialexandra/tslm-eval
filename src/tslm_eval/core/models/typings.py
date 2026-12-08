"""Typings of what a model returns."""

from typing import TypedDict

from tslm_eval.core.data.segments import Reply


class ModelOutput(TypedDict):
    """The output of a model for one batch."""

    replies: list[Reply]
    """One reply per prompt of the batch, each an interleaved list of text and series."""
