"""Tests of saving and loading the weights of a model."""

import io

import pytest
import torch
from torch import nn

from tslm_eval.core.models.wrappers import dump_model_weights, load_model_weights


def _model(value: float) -> nn.Linear:
    """Creates a small model whose weights all have one value."""
    model = nn.Linear(3, 2)
    for parameter in model.parameters():
        nn.init.constant_(parameter, value)
    return model


def test_load_model_weights_restores_what_dump_model_weights_wrote() -> None:
    """Tests the round trip of the weights of a model."""
    loaded = _model(0.0)
    load_model_weights(loaded, dump_model_weights(_model(1.5)))
    assert all(
        torch.equal(parameter, torch.full_like(parameter, 1.5)) for parameter in loaded.parameters()
    )


def test_load_model_weights_reads_the_state_dict_of_a_training_checkpoint() -> None:
    """Tests that a checkpoint with more than the weights in it can be registered as it is."""
    buffer = io.BytesIO()
    torch.save({"epoch": 3, "state_dict": _model(2.0).state_dict()}, buffer)

    loaded = _model(0.0)
    load_model_weights(loaded, buffer.getvalue())
    assert loaded.bias.tolist() == [2.0, 2.0]


def test_load_model_weights_with_weights_of_another_model_raises() -> None:
    """Tests that weights have to fit the model exactly."""
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_model_weights(nn.Linear(4, 2), dump_model_weights(_model(1.0)))
