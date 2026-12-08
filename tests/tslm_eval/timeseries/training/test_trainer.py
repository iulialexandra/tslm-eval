"""Tests of the toy training loop."""

from tslm_eval.core.evaluation import pending_requests
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.timeseries import ToyTrainer, ToyTSLM


def test_fit_saves_a_checkpoint_and_leaves_a_request_per_epoch(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that training only writes checkpoints and requests, and waits for nothing."""
    ToyTrainer(run="demo", epochs=2, suite="smoke", n_train=20).fit(ToyTSLM(), store)

    checkpoints = registry.models("demo")
    assert [meta.step for meta in checkpoints] == [1, 2]
    assert [meta.class_name for meta in checkpoints] == ["ToyTSLM", "ToyTSLM"]
    assert registry.resolve("demo@latest") == checkpoints[-1].model_id
    assert store.names(layout.RUNS) == []

    requests = [store.read_json(layout.REQUESTS, name) for name in pending_requests(store)]
    assert [request["model"] for request in requests] == [meta.model_id for meta in checkpoints]
    assert all(request["trigger"] == "training" and request["promote"] for request in requests)


def test_fit_with_the_same_settings_gives_the_same_checkpoints(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that two training runs with the same settings end in the same weights."""
    ToyTrainer(run="first", epochs=2, n_train=20).fit(ToyTSLM(), store)
    ToyTrainer(run="second", epochs=2, n_train=20).fit(ToyTSLM(), store)
    first = [meta.sha256 for meta in registry.models("first")]
    second = [meta.sha256 for meta in registry.models("second")]
    assert first == second


def test_fit_with_a_fault_changes_the_checkpoints_from_that_epoch_on(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests that the injected labelling bug leaves the earlier checkpoints untouched."""
    ToyTrainer(run="clean", epochs=2, n_train=40).fit(ToyTSLM(), store)
    ToyTrainer(run="faulty", epochs=2, n_train=40, fault_from=2).fit(ToyTSLM(), store)
    clean = [meta.sha256 for meta in registry.models("clean")]
    faulty = [meta.sha256 for meta in registry.models("faulty")]
    assert clean[0] == faulty[0]
    assert clean[1] != faulty[1]
