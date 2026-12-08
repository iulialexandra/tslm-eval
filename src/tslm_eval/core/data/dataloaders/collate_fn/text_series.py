"""Collate functions for interleaved text and series."""

from tslm_eval.core.data.dataloaders.typings import TextSeriesBatch
from tslm_eval.core.data.datasets.typings import TextSeriesSample


def text_series_collate(batch: list[TextSeriesSample]) -> TextSeriesBatch:
    """Collate function that keeps every prompt as it is.

    The series of a batch can have any length and any position in their
    prompt, so nothing is stacked here. The wrapper of a model turns the
    prompts into tensors the way its network needs them.

    Args:
        batch: The samples of the batch, as the dataset returned them.

    Returns:
        A batch of prompts with their reference answers and their metadata.
    """
    prompts, targets, metadata = zip(*batch, strict=True)
    return TextSeriesBatch(prompts=list(prompts), targets=list(targets), metadata=list(metadata))
