"""Tests of the trainable stand-in model."""

import numpy as np
import torch

from tests.tslm_eval import _utils
from tslm_eval.core.data import segments
from tslm_eval.core.data.datasets import Sample
from tslm_eval.core.metrics import score
from tslm_eval.core.models.wrappers import dump_model_weights, load_model_weights
from tslm_eval.timeseries import SYNTHETIC_DATASETS, ToyTSLM, constants
from tslm_eval.timeseries.data.datasets import ForecastDataset


def _samples(split: str, n_samples: int) -> list[Sample]:
    """Generates samples of every task."""
    return [
        sample
        for dataset_class in SYNTHETIC_DATASETS
        for sample in _utils.generate(dataset_class, split=split, n_samples=n_samples)
    ]


def _mean_score(model: ToyTSLM, samples: list[Sample]) -> float:
    """Scores the replies of a model to samples and averages the scores."""
    replies = _utils.answer(model, samples)
    scores = [score(sample, reply)["score"] for sample, reply in zip(samples, replies, strict=True)]
    return float(np.mean(scores))


def test_forward_gives_a_well_formed_reply_to_every_prompt() -> None:
    """Tests that even an untrained model answers every task in the right format."""
    samples = _samples("test", 4)
    mixed = samples[::2] + samples[1::2]

    replies = _utils.answer(ToyTSLM(), mixed)
    assert len(replies) == len(mixed)
    assert all(segments.well_formed(reply) for reply in replies)
    assert replies == [_utils.answer(ToyTSLM(), [sample])[0] for sample in mixed]


def test_forward_answers_a_forecast_with_text_and_a_series_in_one_reply() -> None:
    """Tests the reply that interleaves both kinds of segment."""
    (sample,) = _utils.generate(ForecastDataset, n_samples=1)
    (reply,) = _utils.answer(ToyTSLM(), [sample])

    assert [segment["type"] for segment in reply] == ["text", "series", "text"]
    assert len(segments.all_series(reply)[0]) == constants.HORIZON


def test_new_model_has_all_weights_at_zero() -> None:
    """Tests that two new models are the same model, without a seed."""
    assert all(not parameter.any() for parameter in ToyTSLM().parameters())
    assert ToyTSLM(lags=24).init_args == {"lags": 24, "horizon": constants.HORIZON}


def test_compute_loss_is_one_number_that_training_brings_down() -> None:
    """Tests that the loss of a batch of every task has a gradient to follow."""
    model = ToyTSLM()
    batch = _utils.batch_of(_samples("train-1", 20))
    before = model.compute_loss(batch)
    assert before.shape == ()
    assert before.requires_grad

    _utils.fit(model, _samples("train-1", 20))
    assert model.compute_loss(batch) < before


def test_training_improves_the_score_on_unseen_samples() -> None:
    """Tests that the model really trains."""
    held_out = _samples("test", 40)
    model = ToyTSLM()
    before = _mean_score(model, held_out)
    for epoch in range(1, 4):
        _utils.fit(model, _samples(f"train-{epoch}", 100))
    assert _mean_score(model, held_out) > before + 0.1


def test_training_with_the_same_samples_gives_the_same_weights() -> None:
    """Tests that training is deterministic, which checkpoint identifiers rely on."""
    first, second = ToyTSLM(), ToyTSLM()
    _utils.fit(first, _samples("train-1", 20))
    _utils.fit(second, _samples("train-1", 20))
    for name, tensor in first.state_dict().items():
        assert torch.equal(tensor, second.state_dict()[name])


def test_weights_survive_the_round_trip_through_a_checkpoint() -> None:
    """Tests that a loaded model gives the replies of the model that was saved."""
    model = ToyTSLM()
    _utils.fit(model, _samples("train-1", 20))
    reloaded = ToyTSLM()
    load_model_weights(reloaded, dump_model_weights(model))

    held_out = _samples("test", 8)
    assert _utils.answer(reloaded, held_out) == _utils.answer(model, held_out)
