"""Utilities and helper functions for models."""

import io

import torch
from torch import nn

STATE_DICT_KEY = "state_dict"
"""The key under which a full training checkpoint holds the weights of the model."""


def dump_model_weights(model: nn.Module) -> bytes:
    """Serializes the weights of a model.

    Args:
        model: The model whose weights to serialize.

    Returns:
        The `state_dict` of the model as the content of a file.
    """
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getvalue()


def load_model_weights(model: nn.Module, checkpoint: bytes) -> None:
    """Loads weights to the model in-place.

    Only tensors are read from the checkpoint, never code. The weights have
    to fit the model exactly.

    Args:
        model: The model to load the weights to.
        checkpoint: The content of a file that holds a `state_dict`, or a
            training checkpoint that holds one under the key `state_dict`.
    """
    state_dict = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    if isinstance(state_dict, dict) and STATE_DICT_KEY in state_dict:
        state_dict = state_dict[STATE_DICT_KEY]

    model.load_state_dict(state_dict, strict=True)
