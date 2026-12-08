"""The status of the store and the listing of the model registry."""

from tslm_eval.core.evaluation import runs
from tslm_eval.core.evaluation.requests import pending_requests
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.reporting.formatting import number, table
from tslm_eval.core.storage import Store, layout


def status(store: Store) -> str:
    """Builds the overview of the requests, the queue and the runs.

    Args:
        store: The store to read from.

    Returns:
        The counts of the waiting and rejected requests and of the unfinished
        units, and one line per run with the states of its units.
    """
    rejected = [
        name for name in store.names(layout.REQUESTS, layout.REJECTED) if name.endswith(".json")
    ]
    rejected_note = f" (see {layout.REQUESTS}/{layout.REJECTED}/)" if rejected else ""

    rows = [_run_row(store, run_id) for run_id in store.names(layout.RUNS)]
    header = ["run", "state", "done", "running", "waiting", "failed", "score"]
    return "\n".join(
        [
            f"store     {store.root}",
            f"requests  {len(pending_requests(store))} waiting to be planned, "
            f"{len(rejected)} rejected{rejected_note}",
            f"queue     {len(store.names(layout.QUEUE))} units not finished",
            "",
            table(header, rows),
        ]
    )


def models(store: Store, run: str | None = None) -> str:
    """Builds the listing of the registered checkpoints.

    Args:
        store: The store to read from.
        run: The training run to list. Defaults to all training runs.

    Returns:
        One line per checkpoint with the class of its model, whether its
        weights are kept and the names that point at it.
    """
    registry = ModelRegistry(store)
    rows = []
    for meta in registry.models(run):
        aliases = registry.aliases(meta.run)
        names = sorted(name for name, alias in aliases.items() if alias.model_id == meta.model_id)
        weights = "pruned" if meta.pruned else "kept"
        rows.append(
            [meta.run, meta.step, meta.model_id, meta.class_name, weights, ", ".join(names)]
        )
    return table(["run", "step", "model", "class", "weights", "names"], rows)


def _run_row(store: Store, run_id: str) -> list[object]:
    """Builds the status line of one run."""
    progress = runs.progress(store, run_id)
    if store.exists(layout.RUNS, run_id, layout.SCORES):
        state, score = "finished", number(runs.read_scores(store, run_id)["score"])
    elif store.exists(layout.RUNS, run_id, layout.FAILED):
        state, score = "failed", "-"
    else:
        state, score = "open", "-"
    return [
        run_id,
        state,
        progress["done"],
        progress["running"],
        progress["waiting"],
        progress["failed"],
        score,
    ]
