"""Tests of the dataloader and of the collate function."""

from tests.tslm_eval._utils import DATA_VERSION
from tslm_eval.core.data.dataloaders import DataLoader, TextSeriesBatch, text_series_collate
from tslm_eval.core.data.datasets import StoredDataset
from tslm_eval.core.storage import Store

REFERENCE = f"synth/forecast@{DATA_VERSION}"
"""The reference of the forecasting dataset in the test store."""


def test_text_series_collate_keeps_the_prompts_and_their_order(store: Store) -> None:
    """Tests that a batch holds every sample of its list, part by part."""
    dataset = StoredDataset(store, REFERENCE, stop=3)
    dataset.setup()

    batch = text_series_collate([dataset[0], dataset[1], dataset[2]])
    assert isinstance(batch, TextSeriesBatch)
    assert batch.prompts == [dataset[index].prompt for index in range(3)]
    assert batch.targets == [dataset[index].target for index in range(3)]
    assert [metadata["id"] for metadata in batch.metadata] == [
        "forecast-000000",
        "forecast-000001",
        "forecast-000002",
    ]


def test_dataloader_cuts_a_dataset_into_batches_of_its_size(store: Store) -> None:
    """Tests that the last batch is short and that no sample is lost or repeated."""
    dataset = StoredDataset(store, REFERENCE, stop=40)
    dataset.setup()

    batches = list(DataLoader(batch_size=16)(dataset))
    assert [len(batch.prompts) for batch in batches] == [16, 16, 8]
    identifiers = [metadata["id"] for batch in batches for metadata in batch.metadata]
    assert identifiers == [f"forecast-{index:06d}" for index in range(40)]
