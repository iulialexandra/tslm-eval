"""Base class for model wrappers."""

import abc
from typing import Any

import torch
from torch import nn
from typing_extensions import override

from tslm_eval.core.data.dataloaders.typings import TextSeriesBatch
from tslm_eval.core.models.typings import ModelOutput


class BaseModel(nn.Module, abc.ABC):
    """Base class for model wrappers.

    A wrapper adapts one model family to the evaluation system, which sees
    every model in the same way: a batch of prompts goes in, and one reply per
    prompt comes out. During an evaluation the model never sees the reference
    answer or a task label, because a worker calls it with a batch that holds
    the prompts only. It has to read the instruction, as a real time-series
    language model does.

    Classes that inherit from this should implement the following methods:

    - `load_model`: Builds the network. It is called at the end of `__init__`.
    - `format_inputs`: Converts the prompts of a batch into the format that
        the `model_forward` method expects, for example into padded tensors.
    - `model_forward`: Runs the network and turns what it returns into replies.

    A checkpoint of a model is its `state_dict`, stored next to the class path
    and the `init_args` of its wrapper. A real model family, for example an
    OpenTSLM variant, is added by writing one more subclass.
    """

    @property
    def init_args(self) -> dict[str, Any]:
        """The arguments that build this model again, which a checkpoint remembers.

        A subclass whose `__init__` takes arguments returns them here. They
        have to be values that a JSON file can hold.
        """
        return {}

    @property
    def device(self) -> torch.device:
        """The device of the weights, on which the inputs have to be as well."""
        parameter = next(self.parameters(), None)
        return parameter.device if parameter is not None else torch.device("cpu")

    @override
    def forward(self, batch: TextSeriesBatch) -> ModelOutput:
        """Answers a batch of prompts.

        Args:
            batch: The batch. A worker fills in its prompts only; a training
                loop also uses its reference answers, to compute a loss.

        Returns:
            One reply per prompt, in the same order.
        """
        inputs = self.format_inputs(batch)
        return self.model_forward(inputs)

    @abc.abstractmethod
    def load_model(self) -> None:
        """Builds the network of the model."""
        raise NotImplementedError

    @abc.abstractmethod
    def format_inputs(self, batch: TextSeriesBatch) -> Any:
        """Converts the inputs into the format expected by the model.

        Args:
            batch: The batch of prompts.

        Returns:
            What the method `model_forward` is called with.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def model_forward(self, inputs: Any) -> ModelOutput:
        """Implements the forward pass of the model.

        Args:
            inputs: The formatted inputs of a batch.

        Returns:
            One reply per prompt of the batch.
        """
        raise NotImplementedError
