"""Core Dataloader module."""

import dataclasses

import torch
from torch.utils import data as torch_data

from tslm_eval.core.data.dataloaders.collate_fn import text_series_collate


@dataclasses.dataclass(frozen=True)
class DataLoader:
    """The `DataLoader` says how the samples of a dataset are put into batches.

    It is a description that can be written in a configuration file. Calling
    it with a dataset returns the iterable over the batches of that dataset.
    """

    batch_size: int = 16
    """How many samples per batch to load."""

    shuffle: bool = False
    """Whether to shuffle the data at every epoch."""

    num_workers: int = 0
    """How many processes to use for loading the data. With 0 it is loaded in the main process."""

    drop_last: bool = False
    """Drops the last incomplete batch."""

    def __call__(
        self, dataset: torch_data.Dataset, generator: torch.Generator | None = None
    ) -> torch_data.DataLoader:
        """Returns the dataloader on the provided dataset.

        Args:
            dataset: The dataset from which to load the data, whose items are
                samples of interleaved text and series.
            generator: The random generator that shuffles the data. Giving a
                seeded one makes the order of the samples reproducible.

        Returns:
            The iterable over the batches of the dataset.
        """
        return torch_data.DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=text_series_collate,
            drop_last=self.drop_last,
            generator=generator,
        )
