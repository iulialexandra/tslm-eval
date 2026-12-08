"""Interleaved text and time series, the format of every prompt and reply.

A prompt and a reply are both a list of segments. A segment is either text or
a series::

    [{"type": "text",   "text": "This is the hourly load of a substation:"},
     {"type": "series", "values": [41.2, 40.8, ...]},
     {"type": "text",   "text": "Forecast the next 24 values."}]

Plain dictionaries are used on purpose. They go to JSON and back unchanged,
and a model in any framework can produce them.
"""

import math
from typing import Any, Literal, Sequence, TypedDict

import numpy as np

SERIES_DECIMALS = 4
"""The number of decimals that are kept of every value of a series."""

SPARKLINE_BLOCKS = "▁▂▃▄▅▆▇█"
"""The characters a sparkline is drawn with, from the lowest to the highest."""


class TextSegment(TypedDict):
    """A piece of text in a prompt or a reply."""

    type: Literal["text"]
    """Marks the segment as text."""

    text: str
    """The text."""


class SeriesSegment(TypedDict):
    """A time series in a prompt or a reply."""

    type: Literal["series"]
    """Marks the segment as a series."""

    values: list[float]
    """The values of the series."""


Segment = TextSegment | SeriesSegment
"""One element of a prompt or of a reply."""

Prompt = list[Segment]
"""What a model is asked: text and series in the order it should read them."""

Reply = list[Segment]
"""What a model answers: text and series in the order it wrote them."""


def text(content: str) -> TextSegment:
    """Creates a text segment.

    Args:
        content: The text.

    Returns:
        The segment.
    """
    return {"type": "text", "text": content}


def series(values: Sequence[float] | np.ndarray) -> SeriesSegment:
    """Creates a series segment.

    Args:
        values: The values of the series.

    Returns:
        The segment, with every value rounded to four decimals.
    """
    return {"type": "series", "values": [round(float(v), SERIES_DECIMALS) for v in values]}


def all_series(segments: Sequence[Segment]) -> list[list[float]]:
    """Collects the series of a prompt or a reply.

    Args:
        segments: The segments of the prompt or of the reply.

    Returns:
        The values of every series segment, in their order.
    """
    return [segment["values"] for segment in segments if segment["type"] == "series"]


def all_text(segments: Sequence[Segment]) -> str:
    """Joins the text of a prompt or a reply.

    Args:
        segments: The segments of the prompt or of the reply.

    Returns:
        The text segments, joined by spaces.
    """
    return " ".join(segment["text"] for segment in segments if segment["type"] == "text")


def well_formed(segments: Any) -> bool:
    """Checks that a value is a list of valid text and series segments.

    Whatever a model returns is checked with this first, so the scorers only
    ever see replies they can read.

    Args:
        segments: The value to check, usually the reply of a model.

    Returns:
        Whether the value is a list of segments in which every text is a
        string and every series is a non-empty list of finite numbers.
    """
    try:
        return all(_valid_segment(segment) for segment in segments)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def sparkline(values: Sequence[float], width: int = 64) -> str:
    """Draws a one-line picture of a series for the terminal.

    Args:
        values: The values of the series.
        width: The largest number of characters of the picture. A longer
            series is averaged down to this width.

    Returns:
        The picture, or an empty string for an empty series.
    """
    if not values:
        return ""

    points = [float(value) for value in values]
    if len(points) > width:
        points = [float(np.mean(chunk)) for chunk in np.array_split(points, width)]

    low, high = min(points), max(points)
    if high - low < 1e-12:
        return SPARKLINE_BLOCKS[0] * len(points)
    return "".join(SPARKLINE_BLOCKS[min(7, int((p - low) / (high - low) * 8))] for p in points)


def _valid_segment(segment: Any) -> bool:
    """Checks one segment. Raises if the segment is not even a mapping."""
    if segment["type"] == "text":
        return isinstance(segment["text"], str)

    if segment["type"] == "series":
        values = segment["values"]
        return isinstance(values, list) and bool(values) and all(map(_finite_number, values))

    return False


def _finite_number(value: Any) -> bool:
    """Checks that a value is a finite number.

    The values themselves are checked, and not a converted copy of them. A
    text such as `"1.5"` converts to a number without complaint, and would
    then fail in the scorer, which computes with what the model returned.
    Raises if the number is too large for a float.
    """
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and math.isfinite(float(value))
