"""Tests of planning and finishing an evaluation run."""

from pathlib import Path

import pytest

from tests.tslm_eval import _utils
from tslm_eval.core.evaluation import (
    EvaluationRequest,
    Planner,
    RunFailure,
    Worker,
    load_suite,
    runs,
    submit_request,
    units,
)
from tslm_eval.core.metrics import scoring
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.timeseries import Baseline, ToyTSLM


def _give_up(store: Store, key: str) -> None:
    """Starts a unit as often as it may be started, without ever finishing it."""
    for attempt in range(units.MAX_TRIES):
        claim = units.claim(store, key, f"worker-{attempt}")
        assert claim is not None
        store.expire(layout.UNITS, key, claim)


def test_plan_cuts_a_run_into_units_and_queues_them(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that a plan lists the units of every benchmark and that all of them are queued."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    plan = runs.read_plan(store, run_id)

    assert run_id == layout.run_identifier(baseline_id, load_suite("smoke").identifier)
    assert (plan.units_total, plan.units_reused) == (_utils.UNITS_OF_SMOKE, 0)
    assert [benchmark.n for benchmark in plan.benchmarks] == [_utils.N_SAMPLES] * 5
    queued = sorted(layout.marker_key(marker) for marker in store.names(layout.QUEUE))
    assert queued == sorted(plan.unit_keys)
    assert runs.open_runs(store) == [run_id]


def test_plan_puts_the_largest_units_first_in_the_queue(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that the queue is ordered so that the workers finish at about the same time."""
    planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    sizes = [
        store.read_json(layout.UNITS, layout.marker_key(marker), layout.UNIT)["samples"]
        for marker in store.names(layout.QUEUE)
    ]
    assert sizes == sorted(sizes, reverse=True)


def test_plan_of_the_same_request_twice_queues_nothing_new(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that planning can be repeated safely."""
    request = EvaluationRequest(model=baseline_id, suite="smoke")
    first = planner.plan(request)
    queued = store.names(layout.QUEUE)
    assert planner.plan(request) == first
    assert store.names(layout.QUEUE) == queued


def test_plan_of_an_open_run_again_with_promote_lets_its_result_move_best(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that a later request can add the permission to move `best` to an open run."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    assert runs.read_plan(store, run_id).request["promote"] is False

    planner.plan(EvaluationRequest(model=baseline_id, suite="smoke", promote=True))
    assert runs.read_plan(store, run_id).request["promote"] is True


def test_plan_with_a_model_that_is_not_registered_raises(planner: Planner) -> None:
    """Tests that a request for an unknown model cannot be planned."""
    with pytest.raises(LookupError, match="no model"):
        planner.plan(EvaluationRequest(model="missing", suite="smoke"))


def test_plan_with_weights_that_were_pruned_and_units_that_never_ran_raises(
    planner: Planner, registry: ModelRegistry
) -> None:
    """Tests that a checkpoint without weights cannot be evaluated on samples it has not seen."""
    pruned = registry.register("run", 1, ToyTSLM())
    registry.register("run", 2, Baseline())
    assert registry.prune("run") == [pruned]

    with pytest.raises(FileNotFoundError, match="were pruned, and 10 units"):
        planner.plan(EvaluationRequest(model=pruned, suite="smoke"))


def test_plan_with_weights_that_were_pruned_scores_the_predictions_that_are_stored(
    planner: Planner,
    store: Store,
    registry: ModelRegistry,
    tmp_path: Path,
) -> None:
    """Tests that a pruned checkpoint is evaluated on a new suite from its stored predictions."""
    pruned = registry.register("run", 1, ToyTSLM())
    registry.register("run", 2, Baseline())
    submit_request(store, pruned, "smoke")
    _utils.run_watcher(store)
    assert registry.prune("run") == [pruned]

    suite = tmp_path / "anomaly-only.yaml"
    suite.write_text(
        "name: anomaly-only\nbenchmarks:\n"
        "  - {name: anomaly, dataset: synth/anomaly@1.0.0, limit: 50}\n"
    )
    run_id = planner.plan(EvaluationRequest(model=pruned, suite=str(suite)))

    assert store.names(layout.QUEUE) == []
    assert runs.read_plan(store, run_id).units_reused == 1
    scores = planner.finalize(run_id)
    assert scores is not None
    assert scores["benchmarks"]["anomaly"]["n"] == 50


def test_finalize_scores_the_predictions_and_keeps_one_record_per_sample(
    planner: Planner, store: Store, registry: ModelRegistry, baseline_id: str
) -> None:
    """Tests that every number of the scores is an average over the records of the run."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    Worker(store, registry, idle_exit=0.0).work()

    scores = planner.finalize(run_id)
    assert scores is not None
    assert sorted(store.names(layout.RUNS, run_id, layout.RECORDS)) == [
        "anomaly.jsonl",
        "forecast.jsonl",
        "localize.jsonl",
        "shapes.jsonl",
        "signal-qa.jsonl",
    ]
    records = runs.read_records(store, run_id, "anomaly")
    mean = sum(record["score"] for record in records) / len(records)
    assert scores["benchmarks"]["anomaly"]["score"] == round(mean, 4)
    assert scores["benchmarks"]["anomaly"]["n"] == len(records) == _utils.N_SAMPLES


def test_finalize_with_predictions_that_belong_to_other_samples_raises_and_opens_the_unit_again(
    planner: Planner, store: Store, registry: ModelRegistry, baseline_id: str
) -> None:
    """Tests that a reply is never scored against the reference answer of another sample.

    The unit with the wrong replies no longer counts as done, so asking for
    the run again runs the unit again and the run can be closed.
    """
    request = EvaluationRequest(model=baseline_id, suite="smoke")
    run_id = planner.plan(request)
    Worker(store, registry, idle_exit=0.0).work()
    key = runs.read_plan(store, run_id).unit_keys[0]
    predictions = store.read_jsonl(layout.UNITS, key, layout.PREDICTIONS)
    store.write_jsonl(predictions[::-1], layout.UNITS, key, layout.PREDICTIONS)

    with pytest.raises(ValueError, match=f"the predictions of unit {key} do not match"):
        planner.finalize(run_id)
    assert units.unit_state(store, key) == "waiting"

    planner.plan(request)
    assert Worker(store, registry, idle_exit=0.0).work() == 1
    assert planner.finalize(run_id) is not None


def test_finalize_before_all_units_are_done_does_nothing(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that a run stays open while units are waiting."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    assert planner.finalize(run_id) is None
    assert runs.open_runs(store) == [run_id]


def test_finalize_with_a_unit_that_was_given_up_closes_the_run_and_names_the_unit(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that the note of a failed run says which unit failed and why."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    key = runs.read_plan(store, run_id).unit_keys[0]
    _give_up(store, key)

    assert planner.finalize(run_id) is None
    failure = RunFailure.from_dict(store.read_json(layout.RUNS, run_id, layout.FAILED))
    assert failure.error == f"1 of its {_utils.UNITS_OF_SMOKE} units were given up"
    assert failure.failed_units == {
        key: {"error": f"{units.MAX_TRIES} workers started this unit and none finished it"}
    }
    assert failure.traceback is None
    assert runs.open_runs(store) == []


def test_plan_of_a_failed_run_again_opens_it_and_gives_its_units_a_fresh_start(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that asking again means trying again.

    The unit that was given up is queued again although its first marker is
    still in the queue. A worker may remove that marker at any moment, so the
    planner does not rely on it.
    """
    request = EvaluationRequest(model=baseline_id, suite="smoke")
    run_id = planner.plan(request)
    given_up = runs.read_plan(store, run_id).unit_keys[0]
    _give_up(store, given_up)
    planner.finalize(run_id)

    assert planner.plan(request) == run_id
    assert runs.open_runs(store) == [run_id]
    markers = [layout.marker_key(marker) for marker in store.names(layout.QUEUE)]
    assert markers.count(given_up) == 2
    assert runs.progress(store, run_id) == {
        "done": 0,
        "running": 0,
        "waiting": _utils.UNITS_OF_SMOKE,
        "failed": 0,
    }


def test_plan_with_a_new_scorer_version_gives_a_new_run_that_reuses_every_prediction(
    planner: Planner, store: Store, baseline_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that changed scoring code scores the stored replies again and runs no model."""
    submit_request(store, baseline_id, "smoke")
    _utils.run_watcher(store)
    old_run = runs.newest_finished_run(store, baseline_id, "smoke")

    monkeypatch.setattr(scoring, "SCORER_VERSION", "2")
    new_run = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))

    assert new_run != old_run
    assert store.names(layout.QUEUE) == []
    assert runs.read_plan(store, new_run).units_reused == _utils.UNITS_OF_SMOKE
    assert planner.finalize(new_run) is not None


def test_plan_with_a_split_that_is_not_in_the_store_raises(
    planner: Planner, baseline_id: str, tmp_path: Path
) -> None:
    """Tests that a benchmark is never planned from the size of another split."""
    suite = tmp_path / "validation.yaml"
    suite.write_text(
        "name: validation\nbenchmarks:\n"
        f"  - {{name: anomaly, dataset: synth/anomaly@{_utils.DATA_VERSION}, split: validation}}\n"
    )
    with pytest.raises(FileNotFoundError, match="has no split 'validation'"):
        planner.plan(EvaluationRequest(model=baseline_id, suite=str(suite)))


def test_plan_gives_a_finished_unit_that_lost_its_description_the_description_back(
    planner: Planner, store: Store, registry: ModelRegistry, baseline_id: str
) -> None:
    """Tests that a result without a description does not fail the run that needs it.

    A worker that is in the middle of a unit while the store is emptied can
    write its result a moment too late. The unit then has a result and no
    description, and the run is planned again from nothing.
    """
    request = EvaluationRequest(model=baseline_id, suite="smoke")
    run_id = planner.plan(request)
    Worker(store, registry, idle_exit=0.0).work()
    key = runs.read_plan(store, run_id).unit_keys[0]
    store.remove(layout.UNITS, key, layout.UNIT)
    store.remove_folder(layout.RUNS, run_id)

    assert planner.plan(request) == run_id
    assert store.read_json(layout.UNITS, key, layout.UNIT)["key"] == key
    assert planner.finalize(run_id) is not None
