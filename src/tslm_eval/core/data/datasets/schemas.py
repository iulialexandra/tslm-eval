"""Schema definitions for the stored datasets."""

import dataclasses

from tslm_eval.core.utils.schemas import Schema


@dataclasses.dataclass(frozen=True)
class DatasetMeta(Schema):
    """The description of one split of a dataset version in the store."""

    dataset: str
    """The reference of the dataset version, written as `org/name@version`."""

    task: str
    """The task type of its samples."""

    split: str
    """The split."""

    n: int
    """The number of samples of the split."""

    sha256: str
    """The checksum of the file that holds the samples of the split."""
