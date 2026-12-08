"""Tests of the features that the stand-in models share."""

import numpy as np
import pytest
import torch

from tslm_eval.timeseries.models.networks import functional


def test_features_of_a_batch_are_ten_finite_numbers_per_series() -> None:
    """Tests the shape of the features and that a constant series does not divide by zero."""
    batch = torch.stack([torch.sin(torch.arange(128.0)), torch.full((128,), 3.0)])
    features = functional.features(batch)
    assert features.shape == (2, functional.N_FEATURES)
    assert torch.isfinite(features).all()


def test_features_trend_is_positive_for_a_rising_series() -> None:
    """Tests that the first feature compares the end of a series with its start."""
    rising = torch.arange(64.0)
    trend = functional.features(torch.stack([rising, -rising]))[:, 0]
    assert trend[0] > 0 > trend[1]


def test_features_of_a_series_do_not_depend_on_the_rest_of_the_batch() -> None:
    """Tests that a series gets the same features alone as next to other series."""
    generator = torch.Generator().manual_seed(0)
    batch = torch.randn(4, 96, generator=generator)
    alone = functional.features(batch[2:3])
    assert torch.allclose(functional.features(batch)[2:3], alone, atol=1e-6)


def test_features_agree_with_the_same_numbers_computed_step_by_step() -> None:
    """Tests three features against their definition, written out with NumPy."""
    values = np.sin(np.arange(64) / 3.0) + np.arange(64) * 0.05
    z = (values - values.mean()) / values.std()
    features = functional.features(torch.tensor(values, dtype=torch.float32).unsqueeze(0))[0]

    assert features[0].item() == pytest.approx(z[-16:].mean() - z[:16].mean(), abs=1e-4)
    assert features[1].item() == pytest.approx(np.diff(z).std(), abs=1e-4)
    assert features[3].item() == pytest.approx(z.max(), abs=1e-4)


def test_step_features_have_one_row_per_time_step() -> None:
    """Tests the shape of the per-step features."""
    features = functional.step_features(torch.arange(256.0).reshape(2, 128))
    assert features.shape == (2, 128, functional.N_STEP_FEATURES)


def test_step_features_are_largest_where_a_value_stands_out() -> None:
    """Tests that the distance from the local mean points at a spike."""
    series = torch.sin(torch.arange(128.0) / 5.0)
    series[70] += 5.0
    assert functional.step_features(series.unsqueeze(0))[0, :, 0].argmax() == 70


def test_pair_features_compare_the_means_and_the_direction_of_two_series() -> None:
    """Tests that the first feature is the difference of the means and the last the correlation."""
    wave = torch.sin(torch.arange(64.0)).unsqueeze(0)
    assert functional.pair_features(wave + 2.0, wave)[0, 0].item() == pytest.approx(2.0, abs=1e-5)
    assert functional.pair_features(wave, -wave)[0, 2].item() == pytest.approx(-1.0, abs=1e-5)


def test_forecast_input_keeps_the_most_recent_values_and_how_they_were_scaled() -> None:
    """Tests that the input of the forecast head is normalised and can be scaled back."""
    context = torch.arange(100.0).unsqueeze(0)
    lagged, mean, std = functional.forecast_input(context, lags=48)

    assert lagged.shape == (1, 48)
    assert mean.item() == pytest.approx(np.arange(52.0, 100.0).mean())
    assert torch.allclose(lagged * std + mean, context[:, -48:], atol=1e-4)


def test_smooth_averages_over_a_window_and_keeps_the_length() -> None:
    """Tests the moving average on a single step, whose ends are repeated."""
    values = torch.zeros(1, 9)
    values[0, 4] = 3.0
    smoothed = functional.smooth(values, window=3)
    assert smoothed.shape == values.shape
    assert smoothed[0].tolist() == pytest.approx([0, 0, 0, 1, 1, 1, 0, 0, 0])


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        ([False, False], None),
        ([True, True, False, True], (0, 1)),
        ([False, True, False, True, True, True], (3, 5)),
        ([True, False, True], (0, 0)),
    ],
)
def test_longest_run_finds_the_first_longest_stretch(
    mask: list[bool], expected: tuple[int, int] | None
) -> None:
    """Tests the longest stretch of true values, with the earliest one winning a tie."""
    assert functional.longest_run(mask) == expected
