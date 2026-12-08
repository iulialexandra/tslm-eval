"""Tests of the worker."""

import pytest
import torch

from tests.tslm_eval import _utils
from tslm_eval.core.data.dataloaders import DataLoader, TextSeriesBatch
from tslm_eval.core.evaluation import EvaluationRequest, Planner, Worker, runs
from tslm_eval.core.evaluation.schemas import UnitResult
from tslm_eval.core.models import ModelOutput
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.timeseries import Baseline
from tslm_eval.timeseries.models.networks.inputs import TaskInputs


def test_work_runs_every_unit_and_writes_one_prediction_per_sample(
    planner: Planner, store: Store, registry: ModelRegistry, baseline_id: str
) -> None:
    """Tests that a worker empties the queue and leaves predictions and a marker for every unit."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    worker = Worker(store, registry, device="cpu", idle_exit=0.0)
    assert worker.work() == _utils.UNITS_OF_SMOKE

    assert store.names(layout.QUEUE) == []
    keys = runs.read_plan(store, run_id).unit_keys
    predictions = [
        row for key in keys for row in store.read_jsonl(layout.UNITS, key, "predictions.jsonl")
    ]
    assert len(predictions) == 5 * _utils.N_SAMPLES
    assert set(predictions[0]) == {"sample_id", "prediction"}

    result = UnitResult.from_dict(store.read_json(layout.UNITS, keys[0], layout.DONE))
    assert (result.worker, result.device) == (worker.name, "cpu")
    scores = planner.finalize(run_id)
    assert scores is not None
    assert scores["score"] > 0


def test_work_scores_nothing(
    planner: Planner, store: Store, registry: ModelRegistry, baseline_id: str
) -> None:
    """Tests that a worker only runs the model: a run has no records until it is closed."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    Worker(store, registry, idle_exit=0.0).work()
    assert not store.exists(layout.RUNS, run_id, layout.RECORDS)


def test_work_runs_the_model_in_evaluation_mode_without_gradients_on_the_prompts_only(
    planner: Planner,
    store: Store,
    registry: ModelRegistry,
    baseline_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests what a worker does to a model before it calls it, and what it lets the model see."""
    modes: list[tuple[bool, bool]] = []
    batches: list[TextSeriesBatch] = []
    forward, model_forward = Baseline.forward, Baseline.model_forward

    def watched_forward(self: Baseline, batch: TextSeriesBatch) -> ModelOutput:
        batches.append(batch)
        return forward(self, batch)

    def watched_model_forward(self: Baseline, inputs: list[TaskInputs]) -> ModelOutput:
        modes.append((self.training, torch.is_inference_mode_enabled()))
        return model_forward(self, inputs)

    monkeypatch.setattr(Baseline, "forward", watched_forward)
    monkeypatch.setattr(Baseline, "model_forward", watched_model_forward)
    planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    Worker(store, registry, idle_exit=0.0).work()

    assert set(modes) == {(False, True)}
    assert sum(len(batch.prompts) for batch in batches) == 5 * _utils.N_SAMPLES
    assert all(batch.targets == [] and batch.metadata == [] for batch in batches)


def test_work_with_weights_that_are_gone_writes_the_error_and_gives_the_unit_back(
    planner: Planner, store: Store, registry: ModelRegistry, baseline_id: str
) -> None:
    """Tests that a unit that fails does not stop the worker and ends up as given up."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    store.remove(layout.MODELS, baseline_id, layout.WEIGHTS)

    worker = Worker(store, registry, idle_exit=0.0)
    assert worker.work() == 0
    key = runs.read_plan(store, run_id).unit_keys[0]
    reason = store.read_json(layout.UNITS, key, layout.ERROR)
    assert "FileNotFoundError" in reason["error"]
    assert "Traceback" in reason["traceback"]
    assert reason["worker"] == worker.name
    assert runs.progress(store, run_id)["failed"] == _utils.UNITS_OF_SMOKE


def test_work_with_a_model_that_returns_too_few_replies_fails_the_unit_and_says_why(
    planner: Planner,
    store: Store,
    registry: ModelRegistry,
    baseline_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that replies that cannot be matched to their samples are never written."""

    def model_forward(self: Baseline, inputs: list[TaskInputs]) -> ModelOutput:
        return {"replies": []}

    monkeypatch.setattr(Baseline, "model_forward", model_forward)
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))

    assert Worker(store, registry, idle_exit=0.0).work() == 0
    key = runs.read_plan(store, run_id).unit_keys[0]
    reason = store.read_json(layout.UNITS, key, layout.ERROR)
    assert "class 'Baseline' returned 0 replies to 16 prompts" in reason["error"]
    assert not store.exists(layout.UNITS, key, layout.PREDICTIONS)


def test_work_after_another_worker_crashed_runs_the_unit_it_held(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that another worker runs the unit that a crashed worker was holding."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    assert _utils.run_worker(store, "--idle_exit", "1", "--crash_after", "1").returncode != 0
    assert runs.progress(store, run_id)["running"] == 1

    assert _utils.run_worker(store, "--idle_exit", "1", "--lease", "0.5").returncode == 0
    assert runs.progress(store, run_id) == {
        "done": _utils.UNITS_OF_SMOKE,
        "running": 0,
        "waiting": 0,
        "failed": 0,
    }
    scores = planner.finalize(run_id)
    assert scores is not None
    assert scores["score"] > 0


def test_work_on_a_unit_that_is_removed_while_it_runs_keeps_nothing_of_it(
    planner: Planner,
    store: Store,
    registry: ModelRegistry,
    baseline_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that a worker that outlives an emptied store leaves no trace in it."""
    answer = Baseline.model_forward

    def model_forward(self: Baseline, inputs: list[TaskInputs]) -> ModelOutput:
        store.remove_folder(layout.UNITS)
        store.remove_folder(layout.QUEUE)
        return answer(self, inputs)

    monkeypatch.setattr(Baseline, "model_forward", model_forward)
    planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))

    assert Worker(store, registry, idle_exit=0.0).work() == 0
    assert store.names(layout.UNITS) == []


@pytest.mark.parametrize(
    "dataloader", [DataLoader(shuffle=True), DataLoader(drop_last=True)], ids=["shuffle", "drop"]
)
def test_worker_with_a_dataloader_that_shuffles_or_drops_samples_raises(
    store: Store, dataloader: DataLoader
) -> None:
    """Tests that a worker answers every sample of a unit, in the order of the samples."""
    with pytest.raises(ValueError, match="neither shuffle nor drop the last batch"):
        Worker(store, dataloader=dataloader)
