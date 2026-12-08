"""Tests of the dataset versions in the store."""

import pytest

from tests.tslm_eval import _utils
from tests.tslm_eval._utils import DATA_VERSION, N_SAMPLES
from tslm_eval.core.data.datasets import (
    StoredDataset,
    parse_reference,
    read_meta,
    read_samples,
    write_dataset,
)
from tslm_eval.core.storage import Store
from tslm_eval.timeseries.data.datasets import AnomalyDataset

REFERENCE = f"synth/anomaly@{DATA_VERSION}"
"""The reference of the anomaly dataset in the test store."""


def test_parse_reference_splits_the_name_from_the_version() -> None:
    """Tests that a reference is read as a name and a version."""
    assert parse_reference("synth/anomaly@1.0.0") == ("synth/anomaly", "1.0.0")


def test_parse_reference_without_a_version_raises() -> None:
    """Tests that a dataset can only be addressed with its version."""
    with pytest.raises(ValueError, match="needs a version"):
        parse_reference("synth/anomaly")


def test_read_meta_describes_the_written_dataset(store: Store) -> None:
    """Tests that the description of a split of a dataset version says what was written."""
    meta = read_meta(store, REFERENCE)
    assert (meta.dataset, meta.task, meta.split, meta.n) == (
        REFERENCE,
        "anomaly_detection",
        "test",
        N_SAMPLES,
    )


def test_read_meta_with_a_dataset_that_is_not_in_the_store_raises(store: Store) -> None:
    """Tests that a missing dataset version is reported with what to do."""
    with pytest.raises(FileNotFoundError, match="tslm-eval prepare"):
        read_meta(store, "synth/anomaly@9.9.9")


def test_read_meta_with_a_split_that_is_not_in_the_store_raises_and_names_the_splits(
    store: Store,
) -> None:
    """Tests that a missing split is not mistaken for the split that was written."""
    with pytest.raises(FileNotFoundError, match="no split 'validation' in the store; it has: test"):
        read_meta(store, REFERENCE, "validation")


def test_write_dataset_with_an_existing_split_keeps_it(store: Store) -> None:
    """Tests that a split of a version never changes once it is written."""
    before = read_meta(store, REFERENCE)
    fewer = _utils.generate(AnomalyDataset, n_samples=5)
    assert write_dataset(store, REFERENCE, AnomalyDataset.task, fewer) == before


def test_write_dataset_with_a_second_split_writes_it_next_to_the_first(store: Store) -> None:
    """Tests that every split of a version has its own samples and its own description."""
    validation = _utils.generate(AnomalyDataset, split="validation", n_samples=7)
    meta = write_dataset(store, REFERENCE, AnomalyDataset.task, validation, split="validation")

    assert (meta.split, meta.n) == ("validation", 7)
    assert read_meta(store, REFERENCE, "validation") == meta
    assert read_samples(store, REFERENCE, "validation") == validation
    assert read_meta(store, REFERENCE).n == N_SAMPLES


def test_read_samples_returns_the_rows_of_the_range(store: Store) -> None:
    """Tests that a range of samples is the same rows as in the full generated data."""
    generated = _utils.generate(AnomalyDataset)
    assert read_samples(store, REFERENCE, "test", 10, 13) == generated[10:13]
    assert read_samples(store, REFERENCE, "test") == generated


def test_stored_dataset_returns_the_samples_of_its_range_one_by_one(store: Store) -> None:
    """Tests that a worker gets the prompt, the reference answer and the metadata of every row."""
    generated = _utils.generate(AnomalyDataset)
    dataset = StoredDataset(store, REFERENCE, start=10, stop=13)
    dataset.setup()

    assert len(dataset) == 3
    sample = dataset[0]
    assert sample.prompt == generated[10]["prompt"]
    assert sample.target == generated[10]["target"]
    assert sample.metadata == {
        "id": "anomaly-000010",
        "task": "anomaly_detection",
        "tags": generated[10]["meta"],
    }


def test_stored_dataset_before_setup_is_empty(store: Store) -> None:
    """Tests that nothing is read from the store until the dataset is set up."""
    assert len(StoredDataset(store, REFERENCE)) == 0


def test_stored_dataset_with_a_range_past_the_end_of_the_split_raises(store: Store) -> None:
    """Tests that a unit that names rows that do not exist fails and does not run short."""
    dataset = StoredDataset(store, REFERENCE, start=N_SAMPLES - 5, stop=N_SAMPLES + 5)
    with pytest.raises(ValueError, match="only 5 of them exist"):
        dataset.setup()
