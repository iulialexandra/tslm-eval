"""Tests of the rule-based reference model."""

from tests.tslm_eval import _utils
from tslm_eval.core.data import segments
from tslm_eval.timeseries import SYNTHETIC_DATASETS, Baseline, constants
from tslm_eval.timeseries.data.datasets import ForecastDataset, ShapesDataset


def test_forward_gives_a_well_formed_reply_to_every_prompt() -> None:
    """Tests that the rules answer every task in the right format, in the order of the batch."""
    samples = [
        sample
        for dataset_class in SYNTHETIC_DATASETS
        for sample in _utils.generate(dataset_class, n_samples=4)
    ]
    mixed = samples[::2] + samples[1::2]

    replies = _utils.answer(Baseline(), mixed)
    assert len(replies) == len(mixed)
    assert all(segments.well_formed(reply) for reply in replies)
    assert replies == [_utils.answer(Baseline(), [sample])[0] for sample in mixed]


def test_forecast_repeats_the_last_value_of_the_history() -> None:
    """Tests the naive forecast, which the scaled error of a forecast is measured against."""
    (sample,) = _utils.generate(ForecastDataset, n_samples=1)
    history = segments.all_series(sample["prompt"])[0]
    forecast = segments.all_series(_utils.answer(Baseline(), [sample])[0])[0]
    assert forecast == [history[-1]] * constants.HORIZON


def test_classification_always_answers_sine() -> None:
    """Tests the constant answer that a classifier has to beat."""
    replies = _utils.answer(Baseline(), _utils.generate(ShapesDataset, n_samples=5))
    assert {segments.all_text(reply) for reply in replies} == {"Answer: sine"}


def test_baseline_has_no_weights_and_no_arguments() -> None:
    """Tests that a checkpoint of the baseline is its class path alone."""
    assert dict(Baseline().state_dict()) == {}
    assert Baseline().init_args == {}
