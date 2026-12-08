"""Turning the prompts of a batch into tensors, which is the tokeniser of the stand-in models.

A real time-series language model tokenises the text and embeds the series in
the order they come. The stand-in models read the task off a keyword and stack
the series of the prompts that ask for the same task.
"""

from typing import NamedTuple, Sequence

import torch

from tslm_eval.core.data.segments import Prompt, all_series
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.models.networks import instructions


class TaskInputs(NamedTuple):
    """The prompts of a batch that ask for the same task, as tensors."""

    task: str
    """The task type that the prompts ask for."""

    indices: list[int]
    """The positions of the prompts in the batch, to put the replies back in order."""

    series: torch.Tensor
    """The series of the prompts, of shape `[prompts, series per prompt, length]`."""

    questions: torch.Tensor
    """The kind of question that every prompt asks, of shape `[prompts]`.

    It is only filled for the questions about two series, and empty otherwise.
    """


def format_prompts(prompts: Sequence[Prompt], device: torch.device) -> list[TaskInputs]:
    """Sorts the prompts of a batch by task and stacks the series of every task.

    Prompts of one task whose series differ in length are kept apart, so that
    every group can be stacked into one tensor without padding.

    Args:
        prompts: The prompts of the batch.
        device: The device to create the tensors on.

    Returns:
        One group per task and series length, which together hold every prompt once.
    """
    grouped: dict[tuple[str, tuple[int, ...]], list[int]] = {}
    for index, prompt in enumerate(prompts):
        lengths = tuple(len(values) for values in all_series(prompt))
        grouped.setdefault((instructions.read_task(prompt), lengths), []).append(index)

    return [
        TaskInputs(
            task=task,
            indices=indices,
            series=torch.tensor(
                [all_series(prompts[index]) for index in indices],
                dtype=torch.float32,
                device=device,
            ),
            questions=_questions(task, [prompts[index] for index in indices], device),
        )
        for (task, _), indices in grouped.items()
    ]


def _questions(task: str, prompts: Sequence[Prompt], device: torch.device) -> torch.Tensor:
    """Reads the kind of question of every prompt, for the task that has several kinds."""
    if task != constants.QUESTION_ANSWERING:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.tensor(
        [instructions.read_question(prompt) for prompt in prompts], dtype=torch.long, device=device
    )
