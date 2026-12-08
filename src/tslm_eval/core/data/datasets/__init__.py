"""Datasets API."""

from tslm_eval.core.data.datasets.base import Dataset, MapDataset
from tslm_eval.core.data.datasets.schemas import DatasetMeta
from tslm_eval.core.data.datasets.stored import (
    StoredDataset,
    parse_reference,
    read_meta,
    read_samples,
    write_dataset,
)
from tslm_eval.core.data.datasets.text_series import TextSeriesDataset
from tslm_eval.core.data.datasets.typings import Metadata, Sample, Target, TextSeriesSample

__all__ = [
    "Dataset",
    "DatasetMeta",
    "MapDataset",
    "Metadata",
    "Sample",
    "StoredDataset",
    "Target",
    "TextSeriesDataset",
    "TextSeriesSample",
    "parse_reference",
    "read_meta",
    "read_samples",
    "write_dataset",
]
