"""Tests of the watcher."""

import re
import time
from pathlib import Path
from typing import Any

import pytest
from typing_extensions import override

from tests.tslm_eval import _utils
from tslm_eval.core.backends import Backend, BackendError
from tslm_eval.core.evaluation import (
    EvaluationRequest,
    Planner,
    Watcher,
    Worker,
    load_suite,
    runs,
    submit_request,
    units,
)
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.timeseries import Baseline, ToyTSLM


class _BrokenBackend(Backend):
    """A backend that cannot start a worker, for a reason that is given to it."""

    name = "broken"
    slots = 2

    def __init__(self, error: Exception) -> None:
        """Initializes the backend.

        Args:
            error: What every attempt to start workers raises.
        """
        self._error = error

        self.asked_for: list[int] = []
        """The number of workers of every attempt to start some."""

    @override
    def active(self) -> int:
        return 0

    @override
    def start(self, n_workers: int, store: Store) -> None:
        self.asked_for.append(n_workers)
        raise self._error


def _rejected_reasons(store: Store) -> list[str]:
    """Reads the reasons of the requests that were set aside."""
    return [
        store.read_json(layout.REQUESTS, layout.REJECTED, name)["error"]
        for name in store.names(layout.REQUESTS, layout.REJECTED)
    ]


def test_tick_with_requests_that_cannot_be_planned_sets_them_aside_and_plans_the_rest(
    store: Store, baseline_id: str, tmp_path: Path
) -> None:
    """Tests that a request that cannot be planned does not stop the requests behind it."""
    no_version = tmp_path / "no-version.yaml"
    no_version.write_text("name: broken\nbenchmarks:\n  - {name: a, dataset: synth/anomaly}\n")
    wrong_type = tmp_path / "wrong-type.yaml"
    wrong_type.write_text("name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, limit: [1]}\n")
    for suite in (str(no_version), str(wrong_type), "no-such-suite", "smoke"):
        submit_request(store, baseline_id, suite)
    submit_request(store, "not-registered", "smoke")

    _utils.run_watcher(store)

    reasons = _rejected_reasons(store)
    assert len(reasons) == 4
    for expected in ("needs a version", "whole number", "no suite", "no model"):
        assert any(expected in reason for reason in reasons)
    assert runs.newest_finished_run(store, baseline_id, "smoke") is not None


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (["not", "a", "request"], ""),
        ("smoke", ""),
        (None, ""),
        ({"suite": "smoke"}, "model"),
        ({"model": 5, "suite": "smoke"}, "both as text"),
        ({"model": "baseline@latest", "suite": ["smoke"]}, "both as text"),
        ({"model": "baseline@latest", "suite": "smoke", "priority": "high"}, "whole number"),
        ({"model": "baseline@latest", "suite": "smoke", "promote": "false"}, "true or false"),
        ({"model": "baseline@latest", "suite": "smoke", "requested": "now"}, "number of seconds"),
    ],
    ids=[
        "a list",
        "a text",
        "nothing",
        "no model",
        "model is a number",
        "suite is a list",
        "priority is a word",
        "promote is a word",
        "the time is a word",
    ],
)
def test_tick_with_a_request_file_of_any_content_sets_it_aside_and_carries_on(
    store: Store, baseline_id: str, content: Any, expected: str
) -> None:
    """Tests that a file that is not a request neither stops the watcher nor gets lost."""
    store.write_json(content, layout.REQUESTS, "0-written-by-hand.json")
    submit_request(store, baseline_id, "smoke")

    Watcher(store, _utils.ThreadBackend()).tick()

    (reason,) = _rejected_reasons(store)
    assert reason
    assert expected in reason
    assert store.names(layout.REQUESTS) == [layout.REJECTED]
    assert len(runs.open_runs(store)) == 1


def test_tick_with_planning_that_raises_an_unforeseen_error_sets_the_request_aside(
    store: Store, baseline_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that the watcher survives an error that nobody thought of."""

    def plan(self: Planner, request: EvaluationRequest) -> str:
        raise RuntimeError("nobody thought of this")

    monkeypatch.setattr(Planner, "plan", plan)
    submit_request(store, baseline_id, "smoke")

    watcher = Watcher(store, _utils.ThreadBackend())
    assert watcher.tick() is True
    assert _rejected_reasons(store) == ["nobody thought of this"]
    assert watcher.tick() is False


def test_tick_with_a_request_that_another_watcher_took_rejects_nothing(
    store: Store, baseline_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that a request that vanishes while it is planned is not reported as broken."""
    name = submit_request(store, baseline_id, "smoke")

    def plan(self: Planner, request: EvaluationRequest) -> str:
        store.remove(layout.REQUESTS, name)
        raise FileNotFoundError("the other watcher removed the request")

    monkeypatch.setattr(Planner, "plan", plan)

    Watcher(store, _utils.ThreadBackend()).tick()
    assert store.names(layout.REQUESTS, layout.REJECTED) == []


def test_watch_with_an_abandoned_unit_runs_it_again(
    planner: Planner, store: Store, baseline_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that a unit whose worker died is run again once its lease has run out."""
    monkeypatch.setattr(units, "LEASE", 0.5)
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    _utils.run_worker(store, "--idle_exit", "0.5", "--crash_after", "3")
    assert runs.progress(store, run_id)["done"] == 2

    time.sleep(0.6)
    _utils.run_watcher(store, lease=0.5)
    assert store.exists(layout.RUNS, run_id, layout.SCORES)


def test_watch_with_units_that_are_given_up_closes_the_run_as_failed_until_it_is_asked_for_again(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that a run with units that were given up fails, and succeeds when asked again."""
    model_id = registry.register("run", 1, ToyTSLM())
    run_id = layout.run_identifier(model_id, load_suite("smoke").identifier)
    weights = store.path(layout.MODELS, model_id, layout.WEIGHTS)
    weights.rename(weights.with_suffix(".away"))

    submit_request(store, model_id, "smoke")
    _utils.run_watcher(store)
    failure = store.read_json(layout.RUNS, run_id, layout.FAILED)
    assert failure["run_id"] == run_id
    assert re.fullmatch(
        rf"\d+ of its {_utils.UNITS_OF_SMOKE} units were given up", failure["error"]
    )
    assert failure["failed_units"]
    assert all("FileNotFoundError" in unit["error"] for unit in failure["failed_units"].values())
    assert runs.open_runs(store) == []

    weights.with_suffix(".away").rename(weights)
    submit_request(store, model_id, "smoke")
    _utils.run_watcher(store)
    assert store.exists(layout.RUNS, run_id, layout.SCORES)
    assert not store.exists(layout.RUNS, run_id, layout.FAILED)


def test_tick_with_predictions_that_cannot_be_read_closes_the_run_as_failed_with_the_traceback(
    planner: Planner, store: Store, registry: ModelRegistry, baseline_id: str
) -> None:
    """Tests that a run that cannot be scored is closed and does not block the others."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    Worker(store, registry, idle_exit=0.0).work()
    key = runs.read_plan(store, run_id).unit_keys[0]
    store.path(layout.UNITS, key, layout.PREDICTIONS).write_text("not a prediction\n")

    watcher = Watcher(store, _utils.ThreadBackend(), registry=registry)
    assert watcher.tick() is True
    assert watcher.tick() is False

    failure = store.read_json(layout.RUNS, run_id, layout.FAILED)
    assert "JSONDecodeError" in failure["error"]
    assert "Traceback" in failure["traceback"]
    assert runs.open_runs(store) == []


def test_models_in_use_holds_the_checkpoints_of_requests_that_are_not_planned_yet(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that pruning spares a checkpoint that a request is waiting for."""
    first = registry.register("run", 1, ToyTSLM())
    second = registry.register("run", 2, Baseline())
    registry.register("run", 3, _utils.trained_model())
    submit_request(store, first, "smoke")
    store.write_json(["not", "a", "request"], layout.REQUESTS, "0-written-by-hand.json")

    watcher = Watcher(store, _utils.ThreadBackend(), registry=registry)
    assert watcher.models_in_use() == {first}
    assert registry.prune("run", protect=watcher.models_in_use()) == [second]


def test_tick_with_a_backend_that_cannot_start_workers_keeps_the_work_waiting(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that a backend failure is retried in the next round and loses nothing.

    The watcher is told to run more workers than the backend has room for, and
    it asks for no more than fit, in both rounds.
    """
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    backend = _BrokenBackend(BackendError("the cluster is not reachable"))
    watcher = Watcher(store, backend, max_workers=10)

    assert watcher.tick() is True
    assert watcher.tick() is True
    assert backend.asked_for == [backend.slots, backend.slots]
    assert runs.progress(store, run_id)["waiting"] == _utils.UNITS_OF_SMOKE


def test_tick_with_a_backend_that_fails_for_good_stops_the_watcher(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that only the error a backend marks as passing is retried."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    watcher = Watcher(store, _BrokenBackend(RuntimeError("the setup of the pool failed")))

    with pytest.raises(RuntimeError, match="setup of the pool failed"):
        watcher.tick()
    assert runs.progress(store, run_id)["waiting"] == _utils.UNITS_OF_SMOKE


def test_tick_with_a_finished_run_asked_for_again_plans_nothing(
    store: Store, baseline_id: str
) -> None:
    """Tests that the same request again is the same run.

    The round that answers the request still counts as a round with work, so
    a watcher that stops when idle stays while such requests keep arriving.
    """
    submit_request(store, baseline_id, "smoke")
    watcher = _utils.run_watcher(store)
    planned = store.names(layout.RUNS)

    submit_request(store, baseline_id, "smoke")
    assert watcher.tick() is True
    assert store.names(layout.RUNS) == planned
    assert watcher.tick() is False


@pytest.mark.parametrize("max_workers", [0, -1])
def test_watcher_with_room_for_no_worker_raises(store: Store, max_workers: int) -> None:
    """Tests that a watcher that could never start a worker is refused."""
    with pytest.raises(ValueError, match="at least one worker"):
        Watcher(store, _utils.ThreadBackend(), max_workers=max_workers)


def test_watch_with_prune_spares_a_checkpoint_whose_run_failed(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that a checkpoint keeps its weights until it has lost against `best`.

    The run of the first checkpoint fails, so the checkpoint has no scores to
    lose with. Asking for the run again still finds the weights.
    """
    first = registry.register("run", 1, ToyTSLM())
    second = registry.register("run", 2, _utils.trained_model())
    first_run = layout.run_identifier(first, load_suite("smoke").identifier)
    weights = store.path(layout.MODELS, first, layout.WEIGHTS)
    weights.rename(weights.with_suffix(".away"))

    submit_request(store, first, "smoke", promote=True)
    submit_request(store, second, "smoke", promote=True)
    _utils.run_watcher(store, prune=True)
    assert store.exists(layout.RUNS, first_run, layout.FAILED)
    assert registry.resolve("run@best") == second
    assert registry.meta(first).pruned is None

    weights.with_suffix(".away").rename(weights)
    submit_request(store, first, "smoke", promote=True)
    _utils.run_watcher(store, prune=True)
    assert store.exists(layout.RUNS, first_run, layout.SCORES)


def test_watch_with_prune_and_no_best_deletes_nothing(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that no checkpoint has lost while its training run has no `best`."""
    first = registry.register("run", 1, ToyTSLM())
    registry.register("run", 2, _utils.trained_model())
    registry.register("run", 3, Baseline())

    submit_request(store, first, "smoke")
    _utils.run_watcher(store, prune=True)
    assert [meta.pruned for meta in registry.models("run")] == [None, None, None]


def test_watch_with_prune_and_a_best_without_weights_deletes_nothing(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that no weights are deleted in favour of a `best` that cannot be loaded.

    After a change of the scoring code, `best` can move to a checkpoint that
    was pruned under the old scoring. The weights that are left are then the
    best ones there are.
    """
    first = registry.register("run", 1, ToyTSLM())
    second = registry.register("run", 2, _utils.trained_model())
    registry.register("run", 3, Baseline())
    assert registry.prune("run", protect=[second]) == [first]
    assert registry.promote(first, 0.99, load_suite("smoke").identifier)

    submit_request(store, second, "smoke", promote=True)
    _utils.run_watcher(store, prune=True)
    assert registry.resolve("run@best") == first
    assert registry.meta(second).pruned is None


def test_tick_with_prune_and_a_finished_run_asked_for_again_prunes_its_checkpoint(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that a checkpoint that lost does not keep weights it was given back.

    Registering a pruned checkpoint again restores its weights. Its run is
    finished, so the request for it needs no work, and the weights go again.
    """
    models = {1: ToyTSLM(), 2: _utils.trained_model(), 3: Baseline()}
    for step, model in models.items():
        submit_request(store, registry.register("run", step, model), "smoke", promote=True)
    watcher = _utils.run_watcher(store, prune=True)
    lost = next(meta for meta in registry.models("run") if meta.pruned is not None)

    registry.register("run", lost.step, models[lost.step])
    registry.register("run", 3, models[3])
    assert registry.meta(lost.model_id).pruned is None

    submit_request(store, lost.model_id, "smoke")
    watcher.tick()
    assert registry.meta(lost.model_id).pruned is not None
