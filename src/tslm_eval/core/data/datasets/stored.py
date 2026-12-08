"""Dataset versions in the store: every split written once, then read by ranges of rows."""

import hashlib
from typing import Sequence

from typing_extensions import override

from tslm_eval.core.data.datasets.schemas import DatasetMeta
from tslm_eval.core.data.datasets.text_series import TextSeriesDataset
from tslm_eval.core.data.datasets.typings import Sample
from tslm_eval.core.storage import Store, layout

DEFAULT_SPLIT = "test"
"""The split that benchmarks read unless a suite says otherwise."""


class StoredDataset(TextSeriesDataset):
    """A range of samples of one dataset version in the store.

    This is the dataset a worker reads: the rows of one unit of work. For
    real data it is the one class that would call the TimeNet reader, with the
    same dataset version and the same range of samples.
    """

    def __init__(
        self,
        store: Store,
        reference: str,
        split: str = DEFAULT_SPLIT,
        start: int = 0,
        stop: int | None = None,
    ) -> None:
        """Initializes the dataset.

        Args:
            store: The store to read from.
            reference: The reference of the dataset version, as `org/name@version`.
            split: The split to read.
            start: The index of the first sample.
            stop: The index after the last sample. Defaults to the end of the split.
        """
        super().__init__()

        self._store = store
        self._reference = reference
        self._split = split
        self._start = start
        self._stop = stop

    @override
    def configure(self) -> None:
        self._samples = read_samples(
            self._store, self._reference, self._split, self._start, self._stop
        )

    @override
    def validate(self) -> None:
        if self._stop is not None and len(self._samples) != self._stop - self._start:
            raise ValueError(
                f"rows {self._start} to {self._stop - 1} of {self._reference} ({self._split}) "
                f"were asked for, but only {len(self._samples)} of them exist"
            )


def parse_reference(reference: str) -> tuple[str, str]:
    """Splits a dataset reference into its name and its version.

    Args:
        reference: The reference, written as `org/name@version`.

    Returns:
        The name and the version.

    Raises:
        ValueError: If the reference has no version.
    """
    name, _, version = reference.partition("@")
    if not version:
        raise ValueError(
            f"dataset reference needs a version, like synth/anomaly@1.0.0, got {reference!r}"
        )
    return name, version


def write_dataset(
    store: Store,
    reference: str,
    task: str,
    samples: Sequence[Sample],
    split: str = DEFAULT_SPLIT,
) -> DatasetMeta:
    """Writes one split of a dataset version into the store. An existing split is kept.

    The samples are written first and their description last, so a reader
    that finds the description also finds the samples.

    Args:
        store: The store to write to.
        reference: The reference of the dataset version, as `org/name@version`.
        task: The task type of the samples.
        samples: The samples to write.
        split: The split the samples belong to.

    Returns:
        The description of the split in the store.
    """
    folder = (layout.DATASETS, *parse_reference(reference))
    if store.exists(*folder, _meta_file(split)):
        return DatasetMeta.from_dict(store.read_json(*folder, _meta_file(split)))

    store.write_jsonl(samples, *folder, _samples_file(split))
    meta = DatasetMeta(
        dataset=reference,
        task=task,
        split=split,
        n=len(samples),
        sha256=hashlib.sha256(store.read_bytes(*folder, _samples_file(split))).hexdigest(),
    )
    store.write_json(meta.to_dict(), *folder, _meta_file(split))
    return meta


def read_meta(store: Store, reference: str, split: str = DEFAULT_SPLIT) -> DatasetMeta:
    """Reads the description of one split of a dataset version.

    Args:
        store: The store to read from.
        reference: The reference of the dataset version, as `org/name@version`.
        split: The split to describe.

    Returns:
        The description of the split.

    Raises:
        FileNotFoundError: If the dataset version or the split is not in the store.
    """
    folder = (layout.DATASETS, *parse_reference(reference))
    if store.exists(*folder, _meta_file(split)):
        return DatasetMeta.from_dict(store.read_json(*folder, _meta_file(split)))

    splits = [
        name[: -len(layout.SPLIT_META_SUFFIX)]
        for name in store.names(*folder)
        if name.endswith(layout.SPLIT_META_SUFFIX)
    ]
    if splits:
        raise FileNotFoundError(
            f"dataset {reference} has no split '{split}' in the store; it has: {', '.join(splits)}"
        )
    raise FileNotFoundError(
        f"dataset {reference} is not in the store; `tslm-eval prepare` writes the generated ones"
    )


def read_samples(
    store: Store, reference: str, split: str, start: int = 0, stop: int | None = None
) -> list[Sample]:
    """Reads a range of samples of a dataset version.

    Args:
        store: The store to read from.
        reference: The reference of the dataset version, as `org/name@version`.
        split: The split to read.
        start: The index of the first sample.
        stop: The index after the last sample. Defaults to the end of the split.

    Returns:
        The samples from `start` up to, but not including, `stop`.
    """
    name, version = parse_reference(reference)
    return store.read_jsonl(
        layout.DATASETS, name, version, _samples_file(split), start=start, stop=stop
    )


def _samples_file(split: str) -> str:
    """Builds the name of the file that holds the samples of a split."""
    return f"{split}.jsonl"


def _meta_file(split: str) -> str:
    """Builds the name of the file that describes a split."""
    return f"{split}{layout.SPLIT_META_SUFFIX}"
