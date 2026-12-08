"""Aggregation of per-sample records into the numbers of a benchmark."""

from typing import Sequence

from tslm_eval.core.metrics.registry import scorer_registry
from tslm_eval.core.metrics.typings import Record, Summary


def summarise(records: Sequence[Record]) -> Summary:
    """Computes the numbers of one group of records: a benchmark, or one slice of it.

    Args:
        records: The records of the group, which all belong to the same task.

    Returns:
        The number of records `n`, the headline `score` as the plain average
        of their scores, the number of `unparsed` replies, and the extra
        numbers of the task.
    """
    count = len(records)
    summary: Summary = {
        "n": count,
        "score": round(sum(record["score"] for record in records) / count, 4) if count else None,
        "unparsed": sum(1 for record in records if not record["ok"]),
    }
    if count:
        scorer = scorer_registry.get(records[0]["task"])()
        summary.update(scorer.extras(records))
    return summary


def by_tag(records: Sequence[Record]) -> dict[str, dict[str, Summary]]:
    """Computes the same summary for every value of every tag.

    Args:
        records: The records of a benchmark.

    Returns:
        The summaries as `{tag: {value: summary}}`, with the values sorted.
    """
    groups: dict[str, dict[str, list[Record]]] = {}
    for record in records:
        for tag, value in record["meta"].items():
            groups.setdefault(tag, {}).setdefault(str(value), []).append(record)

    return {
        tag: {value: summarise(group) for value, group in sorted(values.items())}
        for tag, values in groups.items()
    }
