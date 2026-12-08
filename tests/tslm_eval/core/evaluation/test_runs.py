"""Tests of reading what the store holds about evaluation runs."""

from tests.tslm_eval import _utils
from tslm_eval.core.evaluation import EvaluationRequest, Planner, Worker, runs, units
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout


def test_read_records_returns_the_records_of_a_benchmark_in_order_with_their_unit(
    planner: Planner, store: Store, registry: ModelRegistry, baseline_id: str
) -> None:
    """Tests that a finished run keeps one record per sample, which says where its reply is."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    Worker(store, registry, idle_exit=0.0).work()
    planner.finalize(run_id)
    benchmark = runs.read_plan(store, run_id).benchmarks[0]
    first, second = benchmark.units

    records = runs.read_records(store, run_id, benchmark.name)
    assert [record["unit"] for record in records] == [first] * 50 + [second] * 10
    assert [record["sample_id"] for record in records] == [
        f"forecast-{index:06d}" for index in range(_utils.N_SAMPLES)
    ]


def test_progress_counts_the_units_of_a_run_by_their_state(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests the four counts on a run with one running and one finished unit."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    first, second = runs.read_plan(store, run_id).unit_keys[:2]
    assert units.claim(store, first, "worker")
    store.write_json({}, layout.UNITS, second, layout.DONE)

    assert runs.progress(store, run_id) == {
        "done": 1,
        "running": 1,
        "waiting": _utils.UNITS_OF_SMOKE - 2,
        "failed": 0,
    }


def test_open_runs_lists_the_planned_runs_that_are_neither_finished_nor_failed(
    store: Store,
) -> None:
    """Tests that a run is open from its plan until its scores or its failure note."""
    files = {
        "open": [layout.PLAN],
        "finished": [layout.PLAN, layout.SCORES],
        "failed": [layout.PLAN, layout.FAILED],
        "not-planned": ["notes.txt"],
    }
    for run_id, names in files.items():
        for name in names:
            store.write_json({}, layout.RUNS, run_id, name)

    assert runs.open_runs(store) == ["open"]


def test_find_runs_matches_the_exact_names_of_the_model_and_of_the_suite(store: Store) -> None:
    """Tests that the suite `smoke` is not mistaken for `smoke-v2`, nor the model `m` for `m2`."""
    for run_id in ("m--smoke-11111111", "m--smoke-v2-22222222", "m2--smoke-33333333"):
        store.write_json({}, layout.RUNS, run_id, layout.PLAN)

    assert runs.find_runs(store, "m", "smoke") == ["m--smoke-11111111"]
    assert runs.find_runs(store, "m", "smoke-v2") == ["m--smoke-v2-22222222"]
    assert runs.find_runs(store, "m", "full") == []


def test_newest_finished_run_picks_the_run_that_finished_last(store: Store) -> None:
    """Tests that of several runs on one suite name the newest finished one is found."""
    store.write_json({"finished": 5.0}, layout.RUNS, "m--smoke-11111111", layout.SCORES)
    store.write_json({"finished": 2.0}, layout.RUNS, "m--smoke-22222222", layout.SCORES)
    store.write_json({}, layout.RUNS, "m--smoke-33333333", layout.PLAN)

    assert runs.newest_finished_run(store, "m", "smoke") == "m--smoke-11111111"
    assert runs.newest_finished_run(store, "m", "full") is None
