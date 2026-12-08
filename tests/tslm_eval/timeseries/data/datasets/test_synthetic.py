"""Tests of the generated benchmark datasets."""

import numpy as np
import pytest

from tests.tslm_eval._utils import generate
from tslm_eval.core.data import segments
from tslm_eval.core.data.datasets import TextSeriesSample
from tslm_eval.timeseries import SYNTHETIC_DATASETS, constants
from tslm_eval.timeseries.data.datasets import (
    AnomalyDataset,
    LocalizeDataset,
    ShapesDataset,
    SignalQADataset,
    SyntheticDataset,
)

DatasetClass = type[SyntheticDataset]
"""The class of a generated dataset."""


def test_synthetic_datasets_cover_one_task_type_each() -> None:
    """Tests that the five datasets are the five task types of the task sheet."""
    assert [dataset_class.task for dataset_class in SYNTHETIC_DATASETS] == [
        constants.FORECASTING,
        constants.CLASSIFICATION,
        constants.ANOMALY_DETECTION,
        constants.LOCALIZATION,
        constants.QUESTION_ANSWERING,
    ]


@pytest.mark.parametrize("dataset_class", SYNTHETIC_DATASETS, ids=lambda cls: cls.name)
def test_setup_with_the_same_version_and_split_gives_the_same_samples(
    dataset_class: DatasetClass,
) -> None:
    """Tests that a dataset version always holds the same samples."""
    assert generate(dataset_class, "1.0.0", "test", 5) == generate(
        dataset_class, "1.0.0", "test", 5
    )
    assert generate(dataset_class, "1.0.0", "test", 5) != generate(
        dataset_class, "1.1.0", "test", 5
    )
    assert generate(dataset_class, "1.0.0", "test", 5) != generate(
        dataset_class, "1.0.0", "train-1", 5
    )


@pytest.mark.parametrize("dataset_class", SYNTHETIC_DATASETS, ids=lambda cls: cls.name)
def test_setup_gives_well_formed_prompts_with_numbered_ids(dataset_class: DatasetClass) -> None:
    """Tests that every sample has a valid prompt and an identifier that ends in its row."""
    samples = generate(dataset_class, n_samples=3)
    short_name = dataset_class.name.split("/")[-1]
    assert [sample["id"] for sample in samples] == [f"{short_name}-{i:06d}" for i in range(3)]
    assert all(sample["task"] == dataset_class.task for sample in samples)
    assert all(segments.well_formed(sample["prompt"]) for sample in samples)


def test_synthetic_dataset_is_read_like_any_dataset_of_text_and_series() -> None:
    """Tests that training gets the same kind of sample from a generated dataset as a worker."""
    dataset = AnomalyDataset("1.2.0", split="train-1", n_samples=3)
    assert (dataset.reference, dataset.split, len(dataset)) == ("synth/anomaly@1.2.0", "train-1", 0)

    dataset.setup()
    sample = dataset[2]
    assert len(dataset) == 3
    assert isinstance(sample, TextSeriesSample)
    assert sample.prompt == dataset.samples[2]["prompt"]
    assert sample.metadata["id"] == "anomaly-000002"
    assert set(sample.metadata["tags"]) == {"kind", "size"}


def test_signal_qa_answers_agree_with_the_series_that_are_shown() -> None:
    """Tests that the answers about the average and the direction hold for the shown series.

    The answer to the question which series is noisier is measured on the
    noise that was added, which a prompt does not show on its own, so it is
    not checked here.
    """
    for sample in generate(SignalQADataset, n_samples=400):
        first, second = (np.array(values) for values in segments.all_series(sample["prompt"]))
        if sample["meta"]["question"] == "higher average":
            expected = "first" if first.mean() > second.mean() else "second"
            assert sample["target"]["text"] == expected
        if sample["meta"]["question"] == "direction":
            expected = "together" if np.corrcoef(first, second)[0, 1] > 0 else "opposite"
            assert sample["target"]["text"] == expected


def test_anomaly_answers_are_no_exactly_when_the_kind_is_none() -> None:
    """Tests that the reference answer of an anomaly sample follows from its kind."""
    for sample in generate(AnomalyDataset, n_samples=100):
        assert (sample["target"]["text"] == "no") == (sample["meta"]["kind"] == "none")


def test_localize_intervals_lie_inside_the_series() -> None:
    """Tests that the expected stretch is a valid range of time steps."""
    for sample in generate(LocalizeDataset, n_samples=100):
        start, end = sample["target"]["interval"]
        assert 0 <= start <= end < constants.LENGTH


def test_shapes_answers_are_one_of_the_options() -> None:
    """Tests that the reference answer of a shape sample is an option of its prompt."""
    for sample in generate(ShapesDataset, n_samples=50):
        assert sample["target"]["text"] in constants.SHAPES
        assert sample["target"]["text"] in segments.all_text(sample["prompt"])
