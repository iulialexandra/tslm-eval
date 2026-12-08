"""The score table: every checkpoint of a training run on one suite."""

from tslm_eval.core.evaluation import runs
from tslm_eval.core.evaluation.typings import RunScores
from tslm_eval.core.registry import ModelMeta, ModelRegistry
from tslm_eval.core.reporting.formatting import number, table
from tslm_eval.core.storage import Store


def scores(store: Store, run: str, suite: str) -> str:
    """Builds the table of the scores of a training run on a suite.

    Args:
        store: The store to read from.
        run: The name of the training run.
        suite: The name of the suite.

    Returns:
        One line per checkpoint with a finished run and one column per
        benchmark, followed by a note if the runs are not comparable.
    """
    registry = ModelRegistry(store)
    evaluated: list[tuple[ModelMeta, RunScores]] = []
    for meta in registry.models(run):
        run_id = runs.newest_finished_run(store, meta.model_id, suite)
        if run_id is not None:
            evaluated.append((meta, runs.read_scores(store, run_id)))

    if not evaluated:
        return f"run '{run}' has no finished evaluation on suite '{suite}' yet"

    benchmarks = _benchmark_names([run_scores for _, run_scores in evaluated])
    names = _names_by_model(registry, run)
    rows = [
        _row(meta, run_scores, benchmarks, names.get(meta.model_id, []))
        for meta, run_scores in evaluated
    ]
    header = ["step", "model", *benchmarks, "score", "weights", "names"]
    report = f"run '{run}' on suite '{suite}'\n\n" + table(header, rows)

    suite_ids = sorted({run_scores["suite_id"] for _, run_scores in evaluated})
    if len(suite_ids) > 1:
        report += (
            "\n\nnote: the suite file or the scorer changed between these runs "
            f"({', '.join(suite_ids)}). "
            "Scores from different versions should not be compared."
        )
    return report


def _benchmark_names(all_scores: list[RunScores]) -> list[str]:
    """Collects the benchmarks of several runs, each once and in the order they first appear.

    The runs of one suite name can have different benchmarks, because the
    suite file can change between them.
    """
    names: list[str] = []
    for run_scores in all_scores:
        names.extend(name for name in run_scores["benchmarks"] if name not in names)
    return names


def _row(
    meta: ModelMeta, run_scores: RunScores, benchmarks: list[str], names: list[str]
) -> list[object]:
    """Builds the line of one checkpoint: its scores, its weights and its names.

    A benchmark that the run of the checkpoint did not have is shown as a dash.
    """
    cells = (number(run_scores["benchmarks"].get(name, {}).get("score")) for name in benchmarks)
    return [
        meta.step,
        meta.model_id,
        *cells,
        number(run_scores["score"]),
        "pruned" if meta.pruned else "kept",
        ", ".join(sorted(names)),
    ]


def _names_by_model(registry: ModelRegistry, run: str) -> dict[str, list[str]]:
    """Collects the names of a training run by the checkpoint they point at."""
    names: dict[str, list[str]] = {}
    for name, alias in registry.aliases(run).items():
        names.setdefault(alias.model_id, []).append(name)
    return names
