"""Tests of the text formatting of the reports."""

import pytest

from tslm_eval.core.metrics import Record
from tslm_eval.core.reporting import formatting


def _record(**changes: object) -> Record:
    """Builds a record of a short answer and changes some of its fields."""
    record: Record = {
        "sample_id": "anomaly-000001",
        "task": "anomaly_detection",
        "meta": {"kind": "dip", "size": "small"},
        "target": {"text": "yes"},
        "reply": [],
        "score": 0.0,
        "ok": True,
        "detail": {"correct": 0},
        "predicted": {"text": "no"},
        "unit": "0123456789abcdef",
    }
    record.update(changes)  # type: ignore[typeddict-item]
    return record


def test_table_aligns_the_columns_and_rules_off_the_header() -> None:
    """Tests the layout of a table with cells of different widths."""
    assert formatting.table(["name", "n"], [["anomaly", 100], ["qa", 5]]) == (
        "name     n\n-------  ---\nanomaly  100\nqa       5"
    )


@pytest.mark.parametrize(
    ("value", "expected"), [(None, "-"), (0.5, "0.500"), (3, "3"), ("kept", "kept")]
)
def test_number_formats_a_cell_by_the_type_of_its_value(value: object, expected: str) -> None:
    """Tests that floats get three decimals and a missing value a dash."""
    assert formatting.number(value) == expected


def test_expected_and_said_describe_a_short_answer() -> None:
    """Tests the cells of a record with a short answer."""
    record = _record()
    assert formatting.expected(record) == "yes"
    assert formatting.said(record) == "no"
    assert formatting.tags(record) == "kind=dip size=small"


def test_expected_and_said_describe_a_stretch() -> None:
    """Tests the cells of a localization record."""
    record = _record(
        task="localization", target={"interval": [10, 19]}, predicted={"interval": [12, 30]}
    )
    assert formatting.expected(record) == "10-19"
    assert formatting.said(record) == "12-30"


def test_said_of_a_forecast_shows_the_word_and_the_error() -> None:
    """Tests that a forecast is described by its one-word answer and its scaled error."""
    record = _record(task="forecasting", predicted={"text": "rising"}, detail={"mase": 0.85})
    assert formatting.said(record) == "rising, MASE 0.85"


def test_said_of_an_unreadable_reply_says_so() -> None:
    """Tests that a record without a predicted answer is marked in the table."""
    assert formatting.said(_record(predicted=None)) == formatting.UNREADABLE


def test_expected_of_a_task_without_a_scorer_raises() -> None:
    """Tests that a record of an unknown task is an error and not an empty cell."""
    with pytest.raises(LookupError, match="poetry"):
        formatting.expected(_record(task="poetry"))
