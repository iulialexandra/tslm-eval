"""A small trainable stand-in for a time-series language model."""

from typing import Any, Sequence

import torch
from torch import nn
from typing_extensions import override

from tslm_eval.core.data.dataloaders import TextSeriesBatch
from tslm_eval.core.data.datasets import Target
from tslm_eval.core.data.segments import Reply
from tslm_eval.core.models import BaseModel, ModelOutput
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.models.networks import functional, instructions, replies
from tslm_eval.timeseries.models.networks.inputs import TaskInputs, format_prompts

ANOMALY_FEATURES = [0, 3, 4]
"""The features the anomaly head looks at: the trend, the highest peak and the deepest dip."""

FORECAST_LOSS_WEIGHT = 0.1
"""The weight of the squared error of a forecast in the training loss."""

ANOMALY_LOSS_WEIGHT = 6.0
"""The weight of the anomaly head in the training loss."""

LOCALIZATION_LOSS_WEIGHT = 5.0
"""The weight of the localization head in the training loss."""

QUESTION_LOSS_WEIGHT = 4.0
"""The weight of the question head in the training loss."""

SMOOTHING_WINDOW = 9
"""The number of time steps the output of the localization head is averaged over."""

FALLBACK_HALF_WIDTH = 6
"""Half the width of the stretch that is reported when nothing stands out."""

HeadOutputs = dict[str, torch.Tensor]
"""What the heads of one task return, by name."""


class ToyNetwork(nn.Module):
    """A few linear heads on hand-made features, one head per kind of answer.

    All weights start at zero, so two networks that see the same data end up
    with the same weights.
    """

    def __init__(self, lags: int, horizon: int) -> None:
        """Initializes the network.

        Args:
            lags: The number of most recent values the forecast head looks at.
            horizon: The number of values the forecast head predicts.
        """
        super().__init__()

        self._lags = lags

        self.shape_head = nn.Linear(functional.N_FEATURES, len(constants.SHAPES))
        self.trend_head = nn.Linear(functional.N_FEATURES, len(constants.TRENDS))
        self.anomaly_head = nn.Linear(len(ANOMALY_FEATURES), 1)
        self.forecast_head = nn.Linear(lags, horizon)
        self.where_head = nn.Linear(functional.N_STEP_FEATURES, 1)
        self.question_head = nn.Linear(
            functional.N_PAIR_FEATURES, len(instructions.QUESTION_KEYWORDS)
        )
        for parameter in self.parameters():
            nn.init.zeros_(parameter)

    @override
    def forward(self, task: str, series: torch.Tensor) -> HeadOutputs:
        """Runs the heads of one task on the series of the prompts that ask for it.

        Args:
            task: The task type.
            series: The series, of shape `[prompts, series per prompt, length]`.

        Returns:
            The outputs of the heads of the task, by name.
        """
        heads = {
            constants.FORECASTING: self._forecast,
            constants.CLASSIFICATION: self._classify,
            constants.ANOMALY_DETECTION: self._detect_anomaly,
            constants.LOCALIZATION: self._localize,
            constants.QUESTION_ANSWERING: self._answer_question,
        }
        return heads[task](series)

    def _forecast(self, series: torch.Tensor) -> HeadOutputs:
        """Predicts the next values in the scale of the history, and scores every trend."""
        context = series[:, 0]
        lagged, mean, std = functional.forecast_input(context, self._lags)
        return {
            "forecast": self.forecast_head(lagged) * std + mean,
            "scale": std,
            "trend": self.trend_head(functional.features(context)),
        }

    def _classify(self, series: torch.Tensor) -> HeadOutputs:
        """Scores every shape."""
        return {"shape": self.shape_head(functional.features(series[:, 0]))}

    def _detect_anomaly(self, series: torch.Tensor) -> HeadOutputs:
        """Scores whether the series holds an anomaly. Above zero means yes."""
        features = functional.features(series[:, 0])[:, ANOMALY_FEATURES]
        return {"anomaly": self.anomaly_head(features).squeeze(-1)}

    def _localize(self, series: torch.Tensor) -> HeadOutputs:
        """Scores every time step. Above zero means the step looks unusual."""
        return {"where": self.where_head(functional.step_features(series[:, 0])).squeeze(-1)}

    def _answer_question(self, series: torch.Tensor) -> HeadOutputs:
        """Scores every kind of question. Above zero means the first of its two answers."""
        return {
            "question": self.question_head(functional.pair_features(series[:, 0], series[:, 1]))
        }


class ToyTSLM(BaseModel):
    """A small model that really trains, so later checkpoints score better than earlier ones.

    It recognises the task from a keyword in the instruction, which stands in
    for understanding the text, and it has one head per kind of answer. What
    it shares with a real time-series language model is everything the
    evaluation system touches: prompts in, replies out, weights in a
    `state_dict`, and a loss to train on.
    """

    def __init__(self, lags: int = 48, horizon: int = constants.HORIZON) -> None:
        """Initializes the model with all weights at zero.

        Args:
            lags: The number of most recent values the forecast head looks at.
            horizon: The number of values the forecast head predicts.
        """
        super().__init__()

        self._lags = lags
        self._horizon = horizon

        self.load_model()

    @property
    @override
    def init_args(self) -> dict[str, Any]:
        return {"lags": self._lags, "horizon": self._horizon}

    @override
    def load_model(self) -> None:
        self._model = ToyNetwork(lags=self._lags, horizon=self._horizon)

    @override
    def format_inputs(self, batch: TextSeriesBatch) -> list[TaskInputs]:
        return format_prompts(batch.prompts, self.device)

    @override
    def model_forward(self, inputs: list[TaskInputs]) -> ModelOutput:
        ordered: dict[int, Reply] = {}
        for group in inputs:
            outputs = self._model(group.task, group.series)
            ordered.update(zip(group.indices, _write_replies(group, outputs), strict=True))
        return {"replies": [ordered[index] for index in sorted(ordered)]}

    def compute_loss(self, batch: TextSeriesBatch) -> torch.Tensor:
        """Computes the training loss of a batch.

        Args:
            batch: The batch, with its prompts and its reference answers.

        Returns:
            The sum of the losses of the tasks that the batch holds.
        """
        losses = []
        for group in self.format_inputs(batch):
            outputs = self._model(group.task, group.series)
            targets = [batch.targets[index] for index in group.indices]
            losses.append(_task_loss(group, outputs, targets))
        return torch.stack(losses).sum()


def _write_replies(group: TaskInputs, outputs: HeadOutputs) -> list[Reply]:
    """Turns the outputs of the heads of one task into one reply per prompt."""
    if group.task == constants.FORECASTING:
        trends = outputs["trend"].argmax(dim=-1).tolist()
        return [
            replies.forecast(values, constants.TRENDS[trend])
            for values, trend in zip(outputs["forecast"].tolist(), trends, strict=True)
        ]
    if group.task == constants.CLASSIFICATION:
        shapes = outputs["shape"].argmax(dim=-1).tolist()
        return [replies.answer(constants.SHAPES[shape]) for shape in shapes]
    if group.task == constants.ANOMALY_DETECTION:
        return [
            replies.answer("yes" if said_yes else "no")
            for said_yes in _positive(outputs["anomaly"])
        ]
    if group.task == constants.LOCALIZATION:
        return [replies.stretch(*_unusual_stretch(row)) for row in _unusual(outputs["where"])]

    chose_first = _positive(_asked(outputs["question"], group.questions))
    return [
        replies.answer(instructions.answer_words(question)[0 if first else 1])
        for question, first in zip(group.questions.tolist(), chose_first, strict=True)
    ]


def _task_loss(group: TaskInputs, outputs: HeadOutputs, targets: Sequence[Target]) -> torch.Tensor:
    """Computes the loss of the heads of one task against the reference answers."""
    device = group.series.device
    if group.task == constants.FORECASTING:
        future = torch.tensor([target["series"] for target in targets], device=device)
        error = (outputs["forecast"] - future) / outputs["scale"]
        trend_loss = nn.functional.cross_entropy(
            outputs["trend"], _labels(targets, constants.TRENDS, device)
        )
        return trend_loss + FORECAST_LOSS_WEIGHT * error.square().sum(dim=-1).mean()
    if group.task == constants.CLASSIFICATION:
        return nn.functional.cross_entropy(
            outputs["shape"], _labels(targets, constants.SHAPES, device)
        )
    if group.task == constants.ANOMALY_DETECTION:
        is_anomaly = _flags([target["text"] == "yes" for target in targets], device)
        return ANOMALY_LOSS_WEIGHT * _binary_loss(outputs["anomaly"], is_anomaly)
    if group.task == constants.LOCALIZATION:
        inside = _inside_interval(targets, group.series.shape[-1], device)
        return LOCALIZATION_LOSS_WEIGHT * _binary_loss(outputs["where"], inside)
    return QUESTION_LOSS_WEIGHT * _question_loss(group, outputs, targets)


def _question_loss(
    group: TaskInputs, outputs: HeadOutputs, targets: Sequence[Target]
) -> torch.Tensor:
    """Computes the loss of the question head, with every kind of question counted equally."""
    questions = group.questions.tolist()
    is_first = _flags(
        [
            target["text"] == instructions.answer_words(question)[0]
            for target, question in zip(targets, questions, strict=True)
        ],
        group.series.device,
    )
    asked = _asked(outputs["question"], group.questions)
    losses = [
        _binary_loss(asked[group.questions == question], is_first[group.questions == question])
        for question in sorted(set(questions))
    ]
    return torch.stack(losses).sum()


def _asked(scores: torch.Tensor, questions: torch.Tensor) -> torch.Tensor:
    """Picks, for every prompt, the score of the kind of question it asks."""
    return scores.gather(1, questions.unsqueeze(1)).squeeze(1)


def _positive(scores: torch.Tensor) -> list[bool]:
    """Reads a score above zero as a yes."""
    return (scores > 0).tolist()


def _unusual(scores: torch.Tensor) -> torch.Tensor:
    """Turns the scores of the time steps into smoothed probabilities of being unusual."""
    return functional.smooth(torch.sigmoid(scores), SMOOTHING_WINDOW)


def _unusual_stretch(unusual: torch.Tensor) -> tuple[int, int]:
    """Finds the longest stretch of time steps that look unusual.

    If no time step stands out, it points at the most unusual one.
    """
    run = functional.longest_run((unusual > 0.5).tolist())
    if run is not None:
        return run

    peak = int(unusual.argmax())
    return max(peak - FALLBACK_HALF_WIDTH, 0), min(peak + FALLBACK_HALF_WIDTH, len(unusual) - 1)


def _labels(targets: Sequence[Target], options: list[str], device: torch.device) -> torch.Tensor:
    """Turns the expected short answers into their positions among the options."""
    return torch.tensor([options.index(target["text"]) for target in targets], device=device)


def _flags(values: Sequence[bool], device: torch.device) -> torch.Tensor:
    """Turns booleans into the zeros and ones a binary loss compares with."""
    return torch.tensor(values, dtype=torch.float32, device=device)


def _binary_loss(scores: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    """Computes the mean binary cross-entropy of scores against zeros and ones."""
    return nn.functional.binary_cross_entropy_with_logits(scores, flags)


def _inside_interval(targets: Sequence[Target], length: int, device: torch.device) -> torch.Tensor:
    """Marks, for every sample, the time steps that lie inside its target stretch."""
    inside = torch.zeros(len(targets), length, device=device)
    for row, target in enumerate(targets):
        first, last = target["interval"]
        inside[row, first : last + 1] = 1.0
    return inside
