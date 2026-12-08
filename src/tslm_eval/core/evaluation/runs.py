"""Reading what the store holds about evaluation runs.

The planner writes the plan, the records and the scores of a run. Everything
else only reads them: the watcher, the reports and a command that waits for a
result.
Reading needs nothing but the store, so these are plain functions.
"""

from tslm_eval.core.evaluation import units
from tslm_eval.core.evaluation.schemas import RunPlan
from tslm_eval.core.evaluation.typings import RunScores, UnitState
from tslm_eval.core.metrics.typings import Record
from tslm_eval.core.storage import Store, layout


def read_plan(store: Store, run_id: str) -> RunPlan:
    """Reads the plan of a run.

    Args:
        store: The store that holds the run.
        run_id: The identifier of the run.

    Returns:
        The plan of the run.
    """
    return RunPlan.from_dict(store.read_json(layout.RUNS, run_id, layout.PLAN))


def read_scores(store: Store, run_id: str) -> RunScores:
    """Reads the scores of a finished run.

    Args:
        store: The store that holds the run.
        run_id: The identifier of the run.

    Returns:
        The scores of the run.
    """
    return store.read_json(layout.RUNS, run_id, layout.SCORES)


def read_records(store: Store, run_id: str, benchmark: str) -> list[Record]:
    """Reads the scored per-sample records of one benchmark of a finished run.

    Args:
        store: The store that holds the run.
        run_id: The identifier of the run.
        benchmark: The name of the benchmark in the suite of the run.

    Returns:
        The records in the order of the samples, each with the key of the
        unit that holds the reply of the model.
    """
    return store.read_jsonl(layout.RUNS, run_id, layout.RECORDS, layout.records_name(benchmark))


def progress(store: Store, run_id: str) -> dict[UnitState, int]:
    """Counts the units of a run by their state.

    Args:
        store: The store that holds the run.
        run_id: The identifier of the run.

    Returns:
        The number of units that are done, running, waiting and failed.
    """
    counts: dict[UnitState, int] = {"done": 0, "running": 0, "waiting": 0, "failed": 0}
    for key in read_plan(store, run_id).unit_keys:
        counts[units.unit_state(store, key)] += 1
    return counts


def open_runs(store: Store) -> list[str]:
    """Lists the runs that are planned and neither finished nor failed.

    Args:
        store: The store to look in.

    Returns:
        The identifiers of the open runs.
    """
    return [
        run_id
        for run_id in store.names(layout.RUNS)
        if store.exists(layout.RUNS, run_id, layout.PLAN)
        and not store.exists(layout.RUNS, run_id, layout.SCORES)
        and not store.exists(layout.RUNS, run_id, layout.FAILED)
    ]


def find_runs(store: Store, model_id: str, suite_name: str) -> list[str]:
    """Lists the runs of a model on the suite with exactly this name, in any state.

    A suite identifier is the name of the suite plus a hash of its content, so
    one suite name can stand for several runs of the same model.

    Args:
        store: The store to look in.
        model_id: The identifier of the checkpoint.
        suite_name: The name of the suite, without the hash.

    Returns:
        The identifiers of the runs, sorted.
    """
    prefix = f"{model_id}{layout.RUN_ID_SEPARATOR}"
    return [
        run_id
        for run_id in store.names(layout.RUNS)
        if run_id.startswith(prefix) and run_id[len(prefix) :].rsplit("-", 1)[0] == suite_name
    ]


def newest_finished_run(store: Store, model_id: str, suite_name: str) -> str | None:
    """Finds the newest finished run of a model on the suite with exactly this name.

    Args:
        store: The store to look in.
        model_id: The identifier of the checkpoint.
        suite_name: The name of the suite, without the hash.

    Returns:
        The identifier of the run, or `None` if there is no finished run.
    """
    finished = [
        run_id
        for run_id in find_runs(store, model_id, suite_name)
        if store.exists(layout.RUNS, run_id, layout.SCORES)
    ]
    if not finished:
        return None
    return max(finished, key=lambda run_id: read_scores(store, run_id)["finished"])
