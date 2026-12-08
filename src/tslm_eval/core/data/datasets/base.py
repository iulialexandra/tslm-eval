"""Base dataset classes."""

import abc
from typing import Generic, TypeVar

from torch.utils import data as torch_data


class Dataset(torch_data.Dataset):
    """Base dataset class."""

    def prepare_data(self) -> None:
        """Encapsulates all disk related tasks.

        This method is preferred for downloading and preparing the data. It
        is meant to be called once, from a single process.
        """

    def setup(self) -> None:
        """Setups the dataset.

        It configures the dataset and then validates it. It is called in
        every process that reads the dataset, before the first sample is read.
        """
        self.configure()
        self.validate()

    def configure(self) -> None:
        """Configures the dataset.

        This method is preferred to assign values to attributes, for example
        to load the samples. It is called from the method :meth:`setup`,
        before the method :meth:`validate`.
        """

    def validate(self) -> None:
        """Validates the dataset.

        This method aims to check the integrity of the dataset and to verify
        that it is configured properly. It is called from the method
        :meth:`setup`, after the method :meth:`configure`.
        """

    def teardown(self) -> None:
        """Cleans up the data artifacts when the dataset is not needed anymore."""


DataSample = TypeVar("DataSample")
"""The data sample type."""


class MapDataset(Dataset, abc.ABC, Generic[DataSample]):
    """Abstract base class for all map-style datasets."""

    @abc.abstractmethod
    def __getitem__(self, index: int) -> DataSample:
        """Retrieves the item at the given index.

        Args:
            index: The index of the item to retrieve.

        Returns:
            The data at the given index.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def __len__(self) -> int:
        """Returns the length of the dataset."""
        raise NotImplementedError
