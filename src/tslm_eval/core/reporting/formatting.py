"""Text formatting for the reports: tables, numbers and one-line views of a record."""

from typing import Any, Sequence

from tslm_eval.core.metrics.registry import scorer_registry
from tslm_eval.core.metrics.typings import Record

UNREADABLE = "(unreadable reply)"
"""What a report shows in place of the answer of a reply that could not be read."""


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Formats rows as a plain-text table with aligned columns.

    Args:
        header: The titles of the columns.
        rows: The rows, each with one value per column.

    Returns:
        The table, with a line of dashes under the header.
    """
    cells = [[str(cell) for cell in row] for row in [header, *rows]]
    widths = [max(len(row[column]) for row in cells) for column in range(len(header))]
    rule = ["-" * width for width in widths]
    return "\n".join(_line(row, widths) for row in [cells[0], rule, *cells[1:]])


def number(value: Any) -> str:
    """Formats a value for a table cell.

    Args:
        value: The value to format.

    Returns:
        A dash for `None`, three decimals for a float, and the plain text otherwise.
    """
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def expected(record: Record) -> str:
    """Describes the reference answer of a record in one cell.

    Args:
        record: The record.

    Returns:
        The reference answer, in the words of the scorer of the task.
    """
    return scorer_registry.get(record["task"])().describe_target(record["target"])


def said(record: Record) -> str:
    """Describes the answer of the model in one cell.

    Args:
        record: The record.

    Returns:
        The answer that was read out of the reply, in the words of the scorer
        of the task, or a note that the reply was unreadable.
    """
    if record["predicted"] is None:
        return UNREADABLE
    return scorer_registry.get(record["task"])().describe_prediction(record)


def tags(record: Record) -> str:
    """Lists the tags of a record in one cell.

    Args:
        record: The record.

    Returns:
        The tags as `name=value`, separated by spaces.
    """
    return " ".join(f"{name}={value}" for name, value in record["meta"].items())


def _line(row: Sequence[str], widths: Sequence[int]) -> str:
    """Pads the cells of a row to the widths of their columns."""
    padded = (cell.ljust(width) for cell, width in zip(row, widths, strict=True))
    return "  ".join(padded).rstrip()
