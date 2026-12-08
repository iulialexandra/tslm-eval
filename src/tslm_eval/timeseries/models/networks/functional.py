"""Hand-made features of a series, as batched tensor operations.

The features are fixed, not learned. They are what the linear heads of the toy
model and the rules of the baseline look at. Every function takes a batch of
series of one length, with the time steps along the last dimension.
"""

from typing import Sequence

import torch
from torch.nn import functional

N_FEATURES = 10
"""The number of features that describe a whole series."""

N_STEP_FEATURES = 3
"""The number of features that describe one time step of a series."""

N_PAIR_FEATURES = 3
"""The number of features that compare two series."""

STEP_WINDOW = 7
"""The number of time steps around a step that count as its neighbourhood."""

EPSILON = 1e-8
"""Keeps a division by a standard deviation or a sum away from zero."""


def normalise(series: torch.Tensor) -> torch.Tensor:
    """Shifts and scales every series to zero mean and unit standard deviation.

    Args:
        series: The series, of shape `[..., length]`.

    Returns:
        The normalised series, of the same shape.
    """
    mean = series.mean(dim=-1, keepdim=True)
    std = series.std(dim=-1, keepdim=True, correction=0)
    return (series - mean) / (std + EPSILON)


def features(series: torch.Tensor) -> torch.Tensor:
    """Computes ten numbers that describe a whole series.

    They are, in this order: the trend (end compared with start), the
    roughness, the biggest jump, the highest peak, the deepest dip, how heavy
    the extremes are, how much a value resembles the one before it, and the
    three largest shares of the frequency spectrum.

    Args:
        series: The series, of shape `[batch, length]`.

    Returns:
        The features, of shape `[batch, 10]`.
    """
    z = normalise(series)
    steps = z.diff(dim=-1)
    quarter = max(z.shape[-1] // 4, 1)
    spectrum = torch.fft.rfft(z, dim=-1).abs()[..., 1:].sort(dim=-1, descending=True).values
    spectrum = spectrum / (spectrum.sum(dim=-1, keepdim=True) + EPSILON)
    return torch.stack(
        [
            z[..., -quarter:].mean(dim=-1) - z[..., :quarter].mean(dim=-1),
            steps.std(dim=-1, correction=0),
            steps.abs().amax(dim=-1),
            z.amax(dim=-1),
            -z.amin(dim=-1),
            (z**4).mean(dim=-1) / 3.0,
            (z[..., 1:] * z[..., :-1]).mean(dim=-1),
            spectrum[..., 0],
            spectrum[..., 1],
            spectrum[..., 2],
        ],
        dim=-1,
    )


def step_features(series: torch.Tensor) -> torch.Tensor:
    """Computes three numbers for every time step, used to find an unusual stretch.

    They are the distance from the local mean, the local standard deviation,
    and the jump from the step before.

    Args:
        series: The series, of shape `[batch, length]`.

    Returns:
        The features, of shape `[batch, length, 3]`.
    """
    z = normalise(series)
    windows = _pad_edges(z, STEP_WINDOW // 2).unfold(-1, STEP_WINDOW, 1)
    jump = z.diff(dim=-1, prepend=z[..., :1]).abs()
    return torch.stack(
        [(z - windows.mean(dim=-1)).abs(), windows.std(dim=-1, correction=0), jump], dim=-1
    )


def pair_features(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Computes three numbers that compare two series.

    They are the difference of the means, the logarithm of the ratio of the
    roughness, and the correlation.

    Args:
        first: The first series, of shape `[batch, length]`.
        second: The second series, of the same shape.

    Returns:
        The features, of shape `[batch, 3]`.
    """
    rough_first = first.diff(dim=-1).std(dim=-1, correction=0) + EPSILON
    rough_second = second.diff(dim=-1).std(dim=-1, correction=0) + EPSILON
    return torch.stack(
        [
            first.mean(dim=-1) - second.mean(dim=-1),
            torch.log(rough_first / rough_second),
            (normalise(first) * normalise(second)).mean(dim=-1),
        ],
        dim=-1,
    )


def forecast_input(
    context: torch.Tensor, lags: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepares the input of the forecast head from the history of a series.

    Args:
        context: The history, of shape `[batch, length]`.
        lags: The number of most recent values to keep.

    Returns:
        The last `lags` values, normalised, of shape `[batch, lags]`, and the
        mean and the standard deviation they were normalised with, each of
        shape `[batch, 1]`.
    """
    recent = context[..., -lags:]
    mean = recent.mean(dim=-1, keepdim=True)
    std = recent.std(dim=-1, keepdim=True, correction=0) + EPSILON
    return (recent - mean) / std, mean, std


def smooth(values: torch.Tensor, window: int) -> torch.Tensor:
    """Averages every value with its neighbours.

    Args:
        values: The values, of shape `[batch, length]`.
        window: The odd number of time steps to average over.

    Returns:
        The moving average, of the same shape. The values at the two ends
        are repeated, so the ends are averaged over a full window as well.
    """
    padded = _pad_edges(values, window // 2)
    return functional.avg_pool1d(padded.unsqueeze(1), kernel_size=window, stride=1).squeeze(1)


def longest_run(mask: Sequence[bool]) -> tuple[int, int] | None:
    """Finds the longest stretch of true values.

    Args:
        mask: One boolean per time step.

    Returns:
        The first and the last index of the longest stretch, or `None` if no
        value is true. The earliest stretch wins a tie.
    """
    best: tuple[int, int] | None = None
    start: int | None = None
    for index, is_on in enumerate([*mask, False]):
        if is_on and start is None:
            start = index
        elif not is_on and start is not None:
            if best is None or index - start > best[1] - best[0] + 1:
                best = (start, index - 1)
            start = None
    return best


def _pad_edges(values: torch.Tensor, width: int) -> torch.Tensor:
    """Repeats the first and the last value of every row `width` times."""
    return functional.pad(values.unsqueeze(1), (width, width), mode="replicate").squeeze(1)
