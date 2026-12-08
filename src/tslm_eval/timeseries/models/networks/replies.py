"""Writing the replies of the stand-in models.

A real time-series language model generates its reply token by token. The
stand-in models fill the answer they computed into a fixed sentence.
"""

from typing import Sequence

from tslm_eval.core.data.segments import Reply, series, text


def answer(word: str) -> Reply:
    """Writes a reply that consists of a short answer.

    Args:
        word: The short answer.

    Returns:
        The reply, with the answer behind an `Answer:` marker.
    """
    return [text(f"Answer: {word}")]


def forecast(values: Sequence[float], trend: str) -> Reply:
    """Writes a reply with a series and a word: text and series in one reply.

    Args:
        values: The forecast values.
        trend: The trend in one word.

    Returns:
        The reply, with the forecast as a series segment between two text segments.
    """
    return [
        text(f"Forecast for the next {len(values)} values:"),
        series(values),
        text(f"Answer: {trend}"),
    ]


def stretch(first: int, last: int) -> Reply:
    """Writes a reply that points at a stretch of a series.

    Args:
        first: The index of the first time step of the stretch.
        last: The index of the last time step of the stretch.

    Returns:
        The reply, with both indices behind an `Answer:` marker.
    """
    return answer(f"{first}-{last}")
