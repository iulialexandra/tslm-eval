"""Tests of reading the instruction of a prompt."""

import pytest

from tests.tslm_eval._utils import generate
from tslm_eval.timeseries import SYNTHETIC_DATASETS
from tslm_eval.timeseries.data.datasets import SignalQADataset, SyntheticDataset
from tslm_eval.timeseries.models.networks import instructions


@pytest.mark.parametrize("dataset_class", SYNTHETIC_DATASETS, ids=lambda cls: cls.name)
def test_read_task_recognises_the_prompts_of_every_dataset(
    dataset_class: type[SyntheticDataset],
) -> None:
    """Tests that the keyword of an instruction gives away the task of its dataset."""
    for sample in generate(dataset_class, n_samples=10):
        assert instructions.read_task(sample["prompt"]) == dataset_class.task


def test_read_question_recognises_the_three_kinds_of_question() -> None:
    """Tests that the kind of question matches the tag of the sample."""
    kinds = ["higher average", "noisier", "direction"]
    for sample in generate(SignalQADataset, n_samples=30):
        expected = kinds.index(sample["meta"]["question"])
        assert instructions.read_question(sample["prompt"]) == expected
