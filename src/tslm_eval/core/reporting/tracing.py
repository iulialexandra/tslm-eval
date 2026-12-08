"""The trace: from the score of a run to its benchmarks, its slices and its worst samples."""

from tslm_eval.core.evaluation import runs
from tslm_eval.core.evaluation.typings import BenchmarkScores
from tslm_eval.core.metrics.registry import scorer_registry
from tslm_eval.core.metrics.typings import Record
from tslm_eval.core.reporting import formatting, lookup
from tslm_eval.core.reporting.formatting import number, table
from tslm_eval.core.storage import Store, layout

SHOWN_UNIT_KEYS = 3
"""The number of unit keys that the report spells out."""


def trace(
    store: Store,
    model: str,
    suite: str,
    benchmark: str | None = None,
    by: str | None = None,
    worst: int = 5,
) -> str:
    """Builds the trace of a finished run, or of one of its benchmarks.

    Args:
        store: The store to read from.
        model: The checkpoint, as an identifier or as a reference such as `demo@best`.
        suite: The name of the suite.
        benchmark: The benchmark to look into. Defaults to the overview of all benchmarks.
        by: A tag, to show only the breakdown by that tag, or `tag=value`, to
            list only the samples of that slice.
        worst: The number of lowest-scoring samples to list.

    Returns:
        The report. Its last line names the command for the next step down,
        unless no sample is left to step down to.

    Raises:
        LookupError: If there is no finished run, no benchmark of this name,
            or no tag of this name on the samples of the benchmark.
        ValueError: If the number of samples to list is negative.
    """
    if worst < 0:
        raise ValueError(f"the number of samples to list cannot be negative, got {worst}")

    run = lookup.find_finished_run(store, model, suite)
    if benchmark is None:
        return _overview(run, model, suite)

    scores = lookup.benchmark_scores(run.scores, suite, benchmark)
    records = sorted(
        runs.read_records(store, run.run_id, benchmark), key=lambda record: record["score"]
    )
    tag, _, value = (by or "").partition("=")
    if tag and tag not in scores["by"]:
        available = ", ".join(scores["by"]) or "none"
        raise LookupError(
            f"the samples of benchmark '{benchmark}' have no tag '{tag}'; they have: {available}"
        )
    if by and "=" in by:
        records = [record for record in records if str(record["meta"].get(tag)) == value]

    lines = [
        f"model      {run.model_id}",
        f"benchmark  {benchmark}  ({scores['task']}, {scores['dataset']})",
        f"score      {scores['score']:.3f}  = average over {scores['n']} samples, "
        f"{scores['unparsed']} replies unreadable",
        "",
        *_breakdown(scores, by),
        *_worst_samples(records, worst),
        "",
        _records_line(run.run_id, benchmark, scores["units"]),
    ]
    if records:
        lines.append(
            f"next       tslm-eval sample {model} {benchmark} {records[0]['sample_id']} "
            f"--suite {suite}"
        )
    return "\n".join(lines)


def _overview(run: lookup.FinishedRun, model: str, suite: str) -> str:
    """Builds the overview of a run: one line per benchmark."""
    scores = run.scores
    rows = [
        [
            name,
            benchmark["task"],
            benchmark["n"],
            number(benchmark["score"]),
            benchmark["unparsed"],
            _extras(benchmark),
            benchmark["dataset"],
        ]
        for name, benchmark in scores["benchmarks"].items()
    ]

    asked_for = f"  (asked for as {model})" if model != run.model_id else ""
    return "\n".join(
        [
            f"model   {run.model_id}{asked_for}",
            f"run     {run.run_id}",
            f"score   {scores['score']:.3f}  = average of the {len(rows)} benchmark scores below",
            f"cost    {scores['wall_seconds']}s from request to score; "
            f"{scores['compute_seconds']}s of model time behind the score; "
            f"{scores['units_reused']} units reused from earlier runs",
            "",
            table(["benchmark", "task", "n", "score", "unparsed", "more", "dataset"], rows),
            "",
            f"next    tslm-eval trace {model} --suite {suite} --benchmark {rows[0][0]}",
        ]
    )


def _extras(scores: BenchmarkScores) -> str:
    """Lists the extra numbers of a benchmark, which the scorer of its task names."""
    names = scorer_registry.get(scores["task"]).extra_names
    return ", ".join(f"{name} {number(scores[name])}" for name in names if name in scores)


def _breakdown(scores: BenchmarkScores, by: str | None) -> list[str]:
    """Builds one small table per tag with the score of every value of the tag."""
    lines: list[str] = []
    for tag, values in scores["by"].items():
        if by in (None, tag):
            rows = [[value, group["n"], number(group["score"])] for value, group in values.items()]
            lines += [f"by {tag}", table([tag, "n", "score"], rows), ""]
    return lines


def _worst_samples(records: list[Record], worst: int) -> list[str]:
    """Builds the table of the lowest-scoring samples."""
    rows = [
        [
            record["sample_id"],
            formatting.tags(record),
            formatting.expected(record),
            formatting.said(record),
            number(float(record["score"])),
        ]
        for record in records[:worst]
    ]
    return [
        f"the {min(worst, len(records))} lowest-scoring samples",
        table(["sample", "tags", "expected", "model said", "score"], rows),
    ]


def _records_line(run_id: str, benchmark: str, unit_keys: list[str]) -> str:
    """Says where the records behind the score and the replies behind the records are stored."""
    more = " ..." if len(unit_keys) > SHOWN_UNIT_KEYS else ""
    shown = ", ".join(unit_keys[:SHOWN_UNIT_KEYS])
    records = f"{layout.RECORDS}/{layout.records_name(benchmark)}"
    return (
        f"records    runs/{run_id}/{records}\n"
        f"replies    {len(unit_keys)} files: units/<key>/{layout.PREDICTIONS} "
        f"for keys {shown}{more}"
    )
