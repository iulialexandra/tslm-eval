"""A rule-based reference model without weights."""

import torch
from typing_extensions import override

from tslm_eval.core.data.dataloaders import TextSeriesBatch
from tslm_eval.core.data.segments import Reply
from tslm_eval.core.models import BaseModel, ModelOutput
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.models.networks import functional, instructions, replies
from tslm_eval.timeseries.models.networks.inputs import TaskInputs, format_prompts

TREND_THRESHOLD = 0.5
"""The trend feature beyond which the level counts as rising or falling."""

ANOMALY_THRESHOLD = 3.0
"""The number of standard deviations beyond which a value counts as an anomaly."""

LOCALIZATION_HALF_WIDTH = 6
"""Half the width of the stretch that is reported around the most unusual step."""

DEFAULT_SHAPE = "sine"
"""The shape the baseline always answers."""


class Baseline(BaseModel):
    """Fixed rules and no weights, the kind of reference model a benchmark table needs.

    It repeats the last value as its forecast, always answers `sine` for a
    shape, and calls anything beyond three standard deviations an anomaly. Its
    `state_dict` is empty, so all its checkpoint says is which class to build.
    """

    def __init__(self) -> None:
        """Initializes the baseline."""
        super().__init__()

        self.load_model()

    @override
    def load_model(self) -> None:
        """The baseline is made of rules, so there is no network to build."""

    @override
    def format_inputs(self, batch: TextSeriesBatch) -> list[TaskInputs]:
        return format_prompts(batch.prompts, self.device)

    @override
    def model_forward(self, inputs: list[TaskInputs]) -> ModelOutput:
        rules = {
            constants.FORECASTING: _forecast,
            constants.CLASSIFICATION: _classify,
            constants.ANOMALY_DETECTION: _detect_anomaly,
            constants.LOCALIZATION: _localize,
            constants.QUESTION_ANSWERING: _answer_question,
        }
        ordered: dict[int, Reply] = {}
        for group in inputs:
            ordered.update(zip(group.indices, rules[group.task](group), strict=True))
        return {"replies": [ordered[index] for index in sorted(ordered)]}


def _forecast(group: TaskInputs) -> list[Reply]:
    """Repeats the last value and reads the trend off the trend feature."""
    context = group.series[:, 0]
    last_values = context[:, -1].tolist()
    trends = functional.features(context)[:, 0].tolist()
    return [
        replies.forecast([last] * constants.HORIZON, _trend_word(trend))
        for last, trend in zip(last_values, trends, strict=True)
    ]


def _trend_word(trend: float) -> str:
    """Names the trend that a value of the trend feature stands for."""
    if trend > TREND_THRESHOLD:
        return "rising"
    if trend < -TREND_THRESHOLD:
        return "falling"
    return "flat"


def _classify(group: TaskInputs) -> list[Reply]:
    """Answers with the same shape for every prompt."""
    return [replies.answer(DEFAULT_SHAPE) for _ in group.indices]


def _detect_anomaly(group: TaskInputs) -> list[Reply]:
    """Answers yes if the highest peak or the deepest dip is far from the mean."""
    features = functional.features(group.series[:, 0])
    is_anomaly = torch.maximum(features[:, 3], features[:, 4]) > ANOMALY_THRESHOLD
    return [replies.answer("yes" if flag else "no") for flag in is_anomaly.tolist()]


def _localize(group: TaskInputs) -> list[Reply]:
    """Reports a stretch around the time step that is furthest from its neighbours."""
    length = group.series.shape[-1]
    peaks = functional.step_features(group.series[:, 0])[:, :, 0].argmax(dim=-1).tolist()
    return [
        replies.stretch(
            max(peak - LOCALIZATION_HALF_WIDTH, 0), min(peak + LOCALIZATION_HALF_WIDTH, length - 1)
        )
        for peak in peaks
    ]


def _answer_question(group: TaskInputs) -> list[Reply]:
    """Answers a question about two series by the sign of the feature that fits it."""
    comparison = functional.pair_features(group.series[:, 0], group.series[:, 1])
    chose_first = (comparison.gather(1, group.questions.unsqueeze(1)).squeeze(1) > 0).tolist()
    return [
        replies.answer(instructions.answer_words(question)[0 if first else 1])
        for question, first in zip(group.questions.tolist(), chose_first, strict=True)
    ]
