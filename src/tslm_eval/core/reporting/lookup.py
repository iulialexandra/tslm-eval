"""Finding the finished run and the benchmark that a report is about."""

from typing import NamedTuple

from tslm_eval.core.evaluation import runs
from tslm_eval.core.evaluation.typings import BenchmarkScores, RunScores
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout


class FinishedRun(NamedTuple):
    """A finished run of a model on a suite."""

    model_id: str
    """The identifier of the checkpoint."""

    run_id: str
    """The identifier of the run."""

    scores: RunScores
    """The scores of the run."""


def find_finished_run(store: Store, model: str, suite: str) -> FinishedRun:
    """Finds the newest finished run of a model on a suite.

    Args:
        store: The store to look in.
        model: The checkpoint, as an identifier or as a reference such as `demo@best`.
        suite: The name of the suite.

    Returns:
        The finished run.

    Raises:
        LookupError: If the model is not registered, or if it has no finished
            run on the suite. The message says how to get one.
    """
    model_id = ModelRegistry(store).resolve(model)
    run_id = runs.newest_finished_run(store, model_id, suite)
    if run_id is not None:
        return FinishedRun(model_id, run_id, runs.read_scores(store, run_id))

    failed = [
        run_id
        for run_id in runs.find_runs(store, model_id, suite)
        if store.exists(layout.RUNS, run_id, layout.FAILED)
    ]
    if failed:
        raise LookupError(
            f"the run of {model} on suite '{suite}' failed: see runs/{failed[-1]}/failed.json. "
            f"Asking again retries the failed units: tslm-eval submit {model} {suite}"
        )
    raise LookupError(
        f"{model} has no finished run on suite '{suite}'. "
        f"Ask for one with: tslm-eval submit {model} {suite}"
    )


def benchmark_scores(scores: RunScores, suite: str, benchmark: str) -> BenchmarkScores:
    """Picks the scores of one benchmark out of the scores of a run.

    Args:
        scores: The scores of the run.
        suite: The name of the suite, for the error message.
        benchmark: The name of the benchmark.

    Returns:
        The scores of the benchmark.

    Raises:
        LookupError: If the suite has no benchmark of this name.
    """
    if benchmark not in scores["benchmarks"]:
        available = ", ".join(scores["benchmarks"])
        raise LookupError(f"suite '{suite}' has no benchmark '{benchmark}'; it has: {available}")
    return scores["benchmarks"][benchmark]
