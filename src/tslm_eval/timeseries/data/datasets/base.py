"""Base class of the generated benchmark datasets."""

import abc
import hashlib
from typing import Any, ClassVar

import numpy as np
from typing_extensions import override

from tslm_eval.core.data.datasets import Target, TextSeriesDataset, stored
from tslm_eval.core.data.segments import Segment

SampleParts = tuple[list[Segment], Target, dict[str, Any]]
"""The prompt, the reference answer and the tags of one generated sample."""


class SyntheticDataset(TextSeriesDataset):
    """Base class of a dataset whose samples are generated from a seed.

    The data is generated so that the proof of concept needs no download. The
    seed comes from the name, the version and the split, so the same three
    always give the same data and a new version gives new data.

    A dataset is addressed the way TimeNet addresses a dataset version,
    `org/name@version`. The evaluation reads a version from the store, where
    it is written once and never changed. Training uses the same classes
    directly, with a split of its own.
    """

    name: ClassVar[str]
    """The name of the dataset, written as `org/name`."""

    task: ClassVar[str]
    """The task type of its samples."""

    def __init__(
        self, version: str = "1.0.0", split: str = stored.DEFAULT_SPLIT, n_samples: int = 400
    ) -> None:
        """Initializes the dataset.

        Args:
            version: The version of the dataset. A new version gives new data.
            split: The split, for example `test`.
            n_samples: The number of samples to generate.
        """
        super().__init__()

        self._version = version
        self._split = split
        self._n_samples = n_samples

    @property
    def reference(self) -> str:
        """The reference of the dataset version, written as `org/name@version`."""
        return f"{self.name}@{self._version}"

    @property
    def split(self) -> str:
        """The split of the dataset."""
        return self._split

    @override
    def configure(self) -> None:
        seed = int(hashlib.sha256(f"{self.reference}/{self._split}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        short_name = self.name.split("/")[-1]

        self._samples = []
        for index in range(self._n_samples):
            prompt, target, meta = self._sample(rng)
            self._samples.append(
                {
                    "id": f"{short_name}-{index:06d}",
                    "task": self.task,
                    "prompt": prompt,
                    "target": target,
                    "meta": meta,
                }
            )

    @abc.abstractmethod
    def _sample(self, rng: np.random.Generator) -> SampleParts:
        """Generates one sample.

        Args:
            rng: The random generator to draw from.

        Returns:
            The prompt, the reference answer and the tags of the sample.
        """
        raise NotImplementedError


def seasonal_wave(rng: np.random.Generator, n_values: int, noise: float) -> np.ndarray:
    """Generates a noisy sine wave with a random period and phase.

    Args:
        rng: The random generator to draw from.
        n_values: The number of values.
        noise: The standard deviation of the noise.

    Returns:
        The values of the wave.
    """
    period = rng.choice([16, 24, 32])
    wave = np.sin(2 * np.pi * np.arange(n_values) / period + rng.uniform(0, 6.28))
    return wave + rng.normal(0, noise, n_values)
