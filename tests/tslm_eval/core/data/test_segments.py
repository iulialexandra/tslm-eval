"""Tests of the segments that prompts and replies are made of."""

from typing import Any

import pytest

from tslm_eval.core.data import segments


def test_series_rounds_every_value_to_four_decimals() -> None:
    """Tests that a series segment keeps four decimals of every value."""
    assert segments.series([1.23456789, 2]) == {"type": "series", "values": [1.2346, 2.0]}


def test_all_series_and_all_text_keep_the_order_of_the_segments() -> None:
    """Tests that series and text are collected separately and in order."""
    prompt = [
        segments.text("First:"),
        segments.series([1.0]),
        segments.text("Second:"),
        segments.series([2.0]),
    ]
    assert segments.all_series(prompt) == [[1.0], [2.0]]
    assert segments.all_text(prompt) == "First: Second:"


def test_well_formed_with_valid_segments_is_true() -> None:
    """Tests that a list of text and series segments is accepted."""
    assert segments.well_formed([segments.text("Answer: yes"), segments.series([1.0, 2.0])])


@pytest.mark.parametrize(
    "reply",
    [
        [{"type": "series", "values": [5.0, float("nan")]}],
        [{"type": "series", "values": [5.0, float("inf")]}],
        [{"type": "series", "values": ["five", "six"]}],
        [{"type": "series", "values": ["1.5", "2.5"]}],
        [{"type": "series", "values": [10**400]}],
        [{"type": "series", "values": [True, False]}],
        [{"type": "series", "values": "12"}],
        [{"type": "series", "values": []}],
        [{"type": "series"}],
        [{"type": "text", "text": 5}],
        [{"type": "image", "values": [1.0]}],
        ["Answer: rising"],
        [5],
        "Answer: rising",
        5,
        None,
    ],
)
def test_well_formed_with_a_malformed_reply_is_false_and_never_raises(reply: Any) -> None:
    """Tests that whatever a model returns can be checked without an error."""
    assert not segments.well_formed(reply)


def test_sparkline_draws_one_character_per_value_up_to_the_width() -> None:
    """Tests the length of the picture and its lowest and highest characters."""
    assert segments.sparkline([]) == ""
    assert segments.sparkline([1.0, 1.0, 1.0]) == segments.SPARKLINE_BLOCKS[0] * 3
    picture = segments.sparkline(list(range(200)), width=64)
    assert len(picture) == 64
    assert picture[0] == segments.SPARKLINE_BLOCKS[0]
    assert picture[-1] == segments.SPARKLINE_BLOCKS[-1]
