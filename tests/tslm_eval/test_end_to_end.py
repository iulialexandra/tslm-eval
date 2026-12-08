"""One run of everything: train, evaluate, trace, reuse and prune."""

import pytest

from tslm_eval.core import reporting
from tslm_eval.core.backends import LocalBackend
from tslm_eval.core.evaluation import Watcher, runs, submit_request
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.timeseries import ToyTrainer, ToyTSLM


def _watch(store: Store) -> Watcher:
    """Runs a watcher with two worker processes until nothing is in flight."""
    watcher = Watcher(store, LocalBackend(idle_exit=1.0), max_workers=2)
    watcher.watch(poll=0.2, until_idle=0)
    return watcher


def test_train_evaluate_trace_and_reuse(store: Store, registry: ModelRegistry) -> None:
    """Tests the four requirements of the task in the order of the demonstration."""
    # Training saves three checkpoints and leaves three requests. The watcher does the rest.
    ToyTrainer(run="demo", epochs=3, suite="smoke").fit(ToyTSLM(), store)
    watcher = _watch(store)

    # Every checkpoint has scores, and the names point at real checkpoints.
    assert len(store.names(layout.RUNS)) == 3
    names = registry.aliases("demo")
    best = names["best"].model_id
    assert names["latest"].model_id == registry.resolve("demo@step-3")
    run_scores = [runs.read_scores(store, run_id)["score"] for run_id in store.names(layout.RUNS)]
    assert names["best"].score == max(run_scores)

    # A score can be followed down to one sample and its files.
    assert "by kind" in reporting.trace(store, "demo@best", "smoke", "anomaly")
    run_id = runs.newest_finished_run(store, best, "smoke")
    assert run_id is not None
    sample_id = runs.read_records(store, run_id, "anomaly")[0]["sample_id"]
    view = reporting.sample(store, "demo@best", "smoke", "anomaly", sample_id)
    assert "synth/anomaly@1.0.0" in view
    assert best in view
    assert "samples got worse" in reporting.diff(
        store, "demo@step-1", "demo@step-3", "smoke", "anomaly"
    )

    # The same request again is the same run: nothing new is planned.
    submit_request(store, best, "smoke")
    assert watcher.tick() is True
    assert len(store.names(layout.RUNS)) == 3

    # The full suite on an evaluated checkpoint reuses the units of the smoke suite.
    submit_request(store, best, "full", asked_for="demo@best")
    _watch(store)
    full_run = runs.newest_finished_run(store, best, "full")
    assert full_run is not None
    assert runs.read_scores(store, full_run)["units_reused"] > 0

    # Pruning keeps what a name points at, and the predictions and scores of everything.
    pruned = registry.prune("demo")
    assert best not in pruned
    assert names["latest"].model_id not in pruned
    for model_id in pruned:
        with pytest.raises(FileNotFoundError):
            registry.load(model_id)
    assert "pruned" in reporting.scores(store, "demo", "smoke")
