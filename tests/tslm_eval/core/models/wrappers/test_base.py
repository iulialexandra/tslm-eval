"""Tests of the base class for model wrappers."""

import pytest
import torch
from torch import nn
from typing_extensions import override

from tslm_eval.core.data.dataloaders import TextSeriesBatch
from tslm_eval.core.data.segments import all_series, series, text
from tslm_eval.core.models import BaseModel, ModelOutput


class _MeanModel(BaseModel):
    """A model that answers every prompt with the scaled mean of its first series."""

    def __init__(self, scale: float = 2.0) -> None:
        """Initializes the model.

        Args:
            scale: The initial value of the one weight of the model.
        """
        super().__init__()

        self._scale = scale

        self.load_model()

    @property
    @override
    def init_args(self) -> dict[str, float]:
        return {"scale": self._scale}

    @override
    def load_model(self) -> None:
        self._model = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self._model.weight, self._scale)

    @override
    def format_inputs(self, batch: TextSeriesBatch) -> torch.Tensor:
        means = [
            sum(all_series(prompt)[0]) / len(all_series(prompt)[0]) for prompt in batch.prompts
        ]
        return torch.tensor(means, device=self.device).unsqueeze(1)

    @override
    def model_forward(self, inputs: torch.Tensor) -> ModelOutput:
        scaled = self._model(inputs).squeeze(1).tolist()
        return {"replies": [[text(f"Answer: {value:.1f}")] for value in scaled]}


def test_forward_formats_the_inputs_and_then_runs_the_model() -> None:
    """Tests that calling a wrapper with a batch gives one reply per prompt."""
    batch = TextSeriesBatch(
        prompts=[[series([1.0, 3.0]), text("?")], [series([10.0]), text("?")]],
        targets=[{}, {}],
        metadata=[
            {"id": "a", "task": "", "tags": {}},
            {"id": "b", "task": "", "tags": {}},
        ],
    )
    assert _MeanModel()(batch) == {"replies": [[text("Answer: 4.0")], [text("Answer: 20.0")]]}


def test_wrapper_is_a_module_whose_weights_are_a_state_dict() -> None:
    """Tests what the registry relies on: the weights and the arguments of a wrapper."""
    model = _MeanModel(scale=3.0)
    assert list(model.state_dict()) == ["_model.weight"]
    assert model.init_args == {"scale": 3.0}
    assert model.device == torch.device("cpu")


def test_wrapper_without_the_three_methods_cannot_be_created() -> None:
    """Tests that a model family has to say how it is built, fed and run."""

    class _Unfinished(BaseModel):
        """A wrapper that implements nothing."""

    with pytest.raises(TypeError, match="abstract"):
        _Unfinished()  # type: ignore[abstract]
