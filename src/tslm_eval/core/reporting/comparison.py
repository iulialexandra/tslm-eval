"""The diff: two checkpoints on the same samples of one benchmark."""

from tslm_eval.core.evaluation import runs
from tslm_eval.core.metrics.typings import Record
from tslm_eval.core.reporting import formatting, lookup
from tslm_eval.core.reporting.formatting import number, table
from tslm_eval.core.storage import Store

CHANGE_TOLERANCE = 1e-9
"""The change of a score below which a sample counts as unchanged."""

RecordsById = dict[str, Record]
"""The records of one checkpoint by the identifier of their sample."""


def diff(store: Store, model_a: str, model_b: str, suite: str, benchmark: str, top: int = 8) -> str:
    """Builds the comparison of two checkpoints on one benchmark.

    Args:
        store: The store to read from.
        model_a: The first checkpoint, as an identifier or as a reference.
        model_b: The second checkpoint, as an identifier or as a reference.
        suite: The name of the suite both were evaluated on.
        benchmark: The name of the benchmark.
        top: The number of largest drops to list.

    Returns:
        The change of the score as a whole, by tag value, and sample by sample
        for the largest drops.

    Raises:
        LookupError: If one of the checkpoints has no finished run on the
            suite, or the suite has no benchmark of this name.
    """
    run_a = lookup.find_finished_run(store, model_a, suite)
    run_b = lookup.find_finished_run(store, model_b, suite)
    records_a = _records_by_id(store, run_a, suite, benchmark)
    records_b = _records_by_id(store, run_b, suite, benchmark)

    shared = sorted(set(records_a) & set(records_b))
    change = {key: records_b[key]["score"] - records_a[key]["score"] for key in shared}
    worse = [key for key in shared if change[key] < -CHANGE_TOLERANCE]
    better = [key for key in shared if change[key] > CHANGE_TOLERANCE]
    drops = sorted(worse, key=lambda key: change[key])[:top]

    return "\n".join(
        [
            f"A  {run_a.model_id}",
            f"B  {run_b.model_id}",
            f"benchmark {benchmark}, {len(shared)} samples seen by both",
            "",
            f"score A {_mean(records_a, shared):.3f} -> B {_mean(records_b, shared):.3f}: "
            f"{len(worse)} samples got worse, {len(better)} got better, "
            f"{len(shared) - len(worse) - len(better)} unchanged",
            "",
            "change by tag, largest drop first",
            table(["slice", "n", "A", "B", "change"], _slice_rows(records_a, records_b, shared)),
            "",
            f"the {len(drops)} largest drops",
            table(
                ["sample", "tags", "expected", "A said", "B said", "change"],
                _drop_rows(records_a, records_b, drops, change),
            ),
        ]
    )


def _records_by_id(
    store: Store, run: lookup.FinishedRun, suite: str, benchmark: str
) -> RecordsById:
    """Reads the records of a benchmark of a run, by the identifier of their sample."""
    lookup.benchmark_scores(run.scores, suite, benchmark)
    records = runs.read_records(store, run.run_id, benchmark)
    return {record["sample_id"]: record for record in records}


def _mean(records: RecordsById, sample_ids: list[str]) -> float:
    """Averages the scores of some samples."""
    return sum(records[key]["score"] for key in sample_ids) / len(sample_ids)


def _slice_rows(
    records_a: RecordsById, records_b: RecordsById, shared: list[str]
) -> list[list[object]]:
    """Builds the same comparison for every tag value, largest drop first."""
    slices: dict[str, list[str]] = {}
    for key in shared:
        for tag, value in records_a[key]["meta"].items():
            slices.setdefault(f"{tag}={value}", []).append(key)

    rows = [
        (name, len(keys), _mean(records_a, keys), _mean(records_b, keys))
        for name, keys in slices.items()
    ]
    rows.sort(key=lambda row: row[3] - row[2])
    return [
        [name, count, number(mean_a), number(mean_b), f"{mean_b - mean_a:+.3f}"]
        for name, count, mean_a, mean_b in rows
    ]


def _drop_rows(
    records_a: RecordsById, records_b: RecordsById, drops: list[str], change: dict[str, float]
) -> list[list[object]]:
    """Builds one row per sample that got worse, with what each checkpoint said."""
    return [
        [
            key,
            formatting.tags(records_a[key]),
            formatting.expected(records_a[key]),
            formatting.said(records_a[key]),
            formatting.said(records_b[key]),
            f"{change[key]:+.3f}",
        ]
        for key in drops
    ]
