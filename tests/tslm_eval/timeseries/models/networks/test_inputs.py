"""Tests of turning the prompts of a batch into tensors."""

import torch

from tests.tslm_eval import _utils
from tslm_eval.core.data.segments import series, text
from tslm_eval.timeseries import SYNTHETIC_DATASETS, constants
from tslm_eval.timeseries.data.datasets import SignalQADataset
from tslm_eval.timeseries.models.networks.inputs import format_prompts

CPU = torch.device("cpu")
"""The device the test tensors are created on."""


def test_format_prompts_puts_every_prompt_into_the_group_of_its_task() -> None:
    """Tests that a mixed batch is sorted by task and that no prompt is lost."""
    samples = [
        sample
        for dataset_class in SYNTHETIC_DATASETS
        for sample in _utils.generate(dataset_class, n_samples=3)
    ]
    mixed = samples[::2] + samples[1::2]

    groups = format_prompts([sample["prompt"] for sample in mixed], CPU)
    assert sorted(group.task for group in groups) == sorted(
        dataset_class.task for dataset_class in SYNTHETIC_DATASETS
    )
    assert sorted(index for group in groups for index in group.indices) == list(range(len(mixed)))
    for group in groups:
        assert all(mixed[index]["task"] == group.task for index in group.indices)


def test_format_prompts_stacks_the_series_of_a_task_into_one_tensor() -> None:
    """Tests the shape of the tensor: prompts, series per prompt, time steps."""
    samples = _utils.generate(SignalQADataset, n_samples=5)
    (group,) = format_prompts([sample["prompt"] for sample in samples], CPU)

    assert group.series.shape == (5, 2, 64)
    assert group.series.dtype == torch.float32
    assert group.questions.shape == (5,)


def test_format_prompts_keeps_series_of_different_lengths_apart() -> None:
    """Tests that prompts of one task that cannot be stacked go into separate groups."""
    instruction = text("Is there an anomaly in this signal? Answer yes or no.")
    prompts = [
        [series([0.0] * 32), instruction],
        [series([0.0] * 64), instruction],
        [series([1.0] * 32), instruction],
    ]

    groups = format_prompts(prompts, CPU)
    assert [(group.task, group.indices) for group in groups] == [
        (constants.ANOMALY_DETECTION, [0, 2]),
        (constants.ANOMALY_DETECTION, [1]),
    ]
    assert groups[0].questions.numel() == 0
