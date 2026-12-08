"""The sample view: one raw sample, the reply to it and where both are stored."""

from typing import Any, Sequence

from tslm_eval.core.data import segments
from tslm_eval.core.data.datasets import stored
from tslm_eval.core.data.datasets.typings import Sample
from tslm_eval.core.evaluation import runs
from tslm_eval.core.evaluation.schemas import Unit, UnitResult
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.reporting import formatting, lookup
from tslm_eval.core.storage import Store, layout

SHOWN_REPLY_CHARACTERS = 300
"""The number of characters that are shown of a reply that could not be read."""


def sample(store: Store, model: str, suite: str, benchmark: str, sample_id: str) -> str:
    """Builds the view of one sample of a finished run.

    Args:
        store: The store to read from.
        model: The checkpoint, as an identifier or as a reference such as `demo@best`.
        suite: The name of the suite.
        benchmark: The name of the benchmark.
        sample_id: The identifier of the sample.

    Returns:
        The prompt, the expected answer, the reply of the model, its score,
        and the files all of them come from.

    Raises:
        LookupError: If there is no finished run, no benchmark of this name,
            or no sample of this identifier in it.
    """
    run = lookup.find_finished_run(store, model, suite)
    lookup.benchmark_scores(run.scores, suite, benchmark)
    records = runs.read_records(store, run.run_id, benchmark)
    record = next((record for record in records if record["sample_id"] == sample_id), None)
    if record is None:
        raise LookupError(f"benchmark '{benchmark}' of this run has no sample '{sample_id}'")

    unit = Unit.from_dict(store.read_json(layout.UNITS, record["unit"], layout.UNIT))
    row, raw = _find_sample(store, unit, sample_id)

    unreadable_note = "" if record["ok"] else "  (the reply could not be read)"
    lines = [
        f"sample    {sample_id}  ({formatting.tags(record)})",
        "",
        "prompt",
        *_show(raw["prompt"]),
        "",
        "expected",
        *_show_target(raw["target"]),
        f"  answer  {formatting.expected(record)}",
        "",
        "model replied",
        *_show_reply(record["reply"]),
        "",
        f"score     {record['score']:.3f}  {record['detail']}{unreadable_note}",
        "",
        "where this comes from",
        *_origin(store, run, unit, row, benchmark),
    ]
    return "\n".join(lines)


def _find_sample(store: Store, unit: Unit, sample_id: str) -> tuple[int, Sample]:
    """Finds a sample and its row in the dataset, within the range of its unit."""
    samples = stored.read_samples(store, unit.dataset, unit.split, unit.start, unit.stop)
    for row, raw in enumerate(samples, start=unit.start):
        if raw["id"] == sample_id:
            return row, raw
    raise LookupError(
        f"rows {unit.start} to {unit.stop - 1} of {unit.dataset} hold no '{sample_id}'"
    )


def _show(parts: Sequence[segments.Segment]) -> list[str]:
    """Builds one line per segment, with a small picture of every series."""
    lines = []
    for segment in parts:
        if segment["type"] == "series":
            values = segment["values"]
            lines.append(
                f"  series  {segments.sparkline(values)}  "
                f"({len(values)} values, {min(values):.2f} to {max(values):.2f})"
            )
        else:
            lines.append(f"  text    {segment['text']}")
    return lines


def _show_target(target: Any) -> list[str]:
    """Builds the picture of the expected series, if the sample has one."""
    if "series" not in target:
        return []
    return [f"  series  {segments.sparkline(target['series'])}"]


def _show_reply(reply: Any) -> list[str]:
    """Builds the lines of a reply, or the start of its text if it cannot be read."""
    if segments.well_formed(reply):
        return _show(reply)
    return [f"  {str(reply)[:SHOWN_REPLY_CHARACTERS]}"]


def _origin(
    store: Store, run: lookup.FinishedRun, unit: Unit, row: int, benchmark: str
) -> list[str]:
    """Says which files the sample, the model, the reply, the record and the score come from."""
    name, version = stored.parse_reference(unit.dataset)
    meta = ModelRegistry(store).meta(run.model_id)
    result = UnitResult.from_dict(store.read_json(layout.UNITS, unit.key, layout.DONE))
    records = f"{layout.RECORDS}/{layout.records_name(benchmark)}"
    return [
        f"  dataset     {unit.dataset}, row {row} of datasets/{name}/{version}/{unit.split}.jsonl",
        f"  model       {run.model_id}  "
        f"({meta.class_name}, run {meta.run}, step {meta.step}, sha256 {meta.sha256[:16]}...)",
        f"  unit        {unit.key}: rows {unit.start} to {unit.stop - 1}, "
        f"run by {result.worker} on {result.device} in {result.seconds}s",
        f"  prediction  units/{unit.key}/{layout.PREDICTIONS}",
        f"  record      runs/{run.run_id}/{records}",
        f"  run         runs/{run.run_id}/{layout.SCORES}",
    ]
