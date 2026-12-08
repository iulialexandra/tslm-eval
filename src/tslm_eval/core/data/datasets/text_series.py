"""Base class for the datasets of interleaved text and series."""

import abc

from typing_extensions import override

from tslm_eval.core.data.datasets import base
from tslm_eval.core.data.datasets.typings import Metadata, Sample, Target, TextSeriesSample
from tslm_eval.core.data.segments import Prompt


class TextSeriesDataset(base.MapDataset[TextSeriesSample], abc.ABC):
    """Base dataset class for tasks on interleaved text and series.

    The samples are kept in the format they are stored in. A subclass says
    where they come from, by loading them in the method :meth:`configure`.
    A dataset of another source can also overwrite the `load_*` methods.
    """

    def __init__(self) -> None:
        """Initializes the dataset without samples. The method :meth:`setup` loads them."""
        super().__init__()

        self._samples: list[Sample] = []

    @property
    def samples(self) -> list[Sample]:
        """The samples in the format they are stored in."""
        return self._samples

    @abc.abstractmethod
    @override
    def configure(self) -> None:
        """Loads the samples of the dataset into `self._samples`."""
        raise NotImplementedError

    def load_prompt(self, index: int) -> Prompt:
        """Returns the prompt of a sample.

        Args:
            index: The index of the data sample.

        Returns:
            The interleaved text and series that the model sees.
        """
        return self._samples[index]["prompt"]

    def load_target(self, index: int) -> Target:
        """Returns the reference answer of a sample.

        Args:
            index: The index of the data sample.

        Returns:
            The reference answer.
        """
        return self._samples[index]["target"]

    def load_metadata(self, index: int) -> Metadata:
        """Returns the metadata of a sample.

        Args:
            index: The index of the data sample.

        Returns:
            The identifier, the task type and the tags of the sample.
        """
        sample = self._samples[index]
        return {"id": sample["id"], "task": sample["task"], "tags": sample["meta"]}

    @override
    def __getitem__(self, index: int) -> TextSeriesSample:
        return TextSeriesSample(
            prompt=self.load_prompt(index),
            target=self.load_target(index),
            metadata=self.load_metadata(index),
        )

    @override
    def __len__(self) -> int:
        return len(self._samples)
