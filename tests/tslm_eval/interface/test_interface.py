"""Tests of the interface class."""

import dataclasses
from pathlib import Path

import pytest

from tests.tslm_eval import _utils
from tslm_eval.core.backends import LocalBackend
from tslm_eval.core.evaluation import Suite, load_suite, pending_requests
from tslm_eval.core.models.wrappers import dump_model_weights
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.core.utils import paths
from tslm_eval.interface import Interface
from tslm_eval.interface import interface as interface_module
from tslm_eval.timeseries import SYNTHETIC_DATASETS, Baseline, ToyTrainer, ToyTSLM

N_SAMPLES = 20
"""The number of samples per dataset, which makes one unit per benchmark."""


@pytest.fixture
def interface(empty_store: Store) -> Interface:
    """Provides an interface on a store with small datasets and the baseline model."""
    interface = Interface(store=str(empty_store.root))
    interface.prepare(
        datasets=[dataset_class(n_samples=N_SAMPLES) for dataset_class in SYNTHETIC_DATASETS]
    )
    interface.register(model=Baseline(), run="baseline")
    return interface


def test_prepare_writes_the_datasets(
    empty_store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tests that a fresh store holds five datasets after `prepare`."""
    interface = Interface(store=str(empty_store.root))
    interface.prepare(
        datasets=[dataset_class(n_samples=N_SAMPLES) for dataset_class in SYNTHETIC_DATASETS]
    )

    printed = capsys.readouterr().out
    assert printed.count("dataset  synth/") == 5
    assert f"synth/anomaly@1.0.0 (test): {N_SAMPLES} samples, sha256 " in printed
    assert empty_store.names(layout.DATASETS, "synth", "anomaly", "1.0.0") == [
        "test.jsonl",
        "test.meta.json",
    ]


def test_register_puts_a_model_into_the_registry(
    empty_store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tests that a model without a checkpoint file is registered as it is built."""
    Interface(store=str(empty_store.root)).register(model=Baseline(), run="baseline")

    model_id = capsys.readouterr().out.strip()
    assert model_id.startswith("baseline-step000-")
    assert ModelRegistry(empty_store).resolve("baseline@latest") == model_id


def test_register_with_a_checkpoint_loads_its_weights_into_the_model(
    interface: Interface, empty_store: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tests that weights from a file get an identifier and the name `latest`."""
    trained = _utils.trained_model()
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(dump_model_weights(trained))
    capsys.readouterr()

    interface.register(model=ToyTSLM(), run="external", step=7, checkpoint=str(checkpoint))

    registry = ModelRegistry(empty_store)
    model_id = capsys.readouterr().out.strip()
    assert model_id.startswith("external-step007-")
    assert registry.resolve("external@latest") == model_id
    assert registry.meta(model_id).info == {"source": str(checkpoint)}
    assert model_id == registry.register("external", 7, trained)


def test_train_saves_a_checkpoint_per_epoch_and_asks_for_its_evaluation(
    interface: Interface, empty_store: Store
) -> None:
    """Tests that the training command leaves checkpoints and requests in the store.

    Without a model it trains a new one, so a second run ends in the same weights.
    """
    interface.train(trainer=ToyTrainer(run="demo", epochs=2, n_train=20), model=ToyTSLM())

    registry = ModelRegistry(empty_store)
    assert len(registry.models("demo")) == 2
    assert len(pending_requests(empty_store)) == 2

    interface.train(trainer=ToyTrainer(run="again", epochs=2, n_train=20))
    assert [meta.sha256 for meta in registry.models("again")] == [
        meta.sha256 for meta in registry.models("demo")
    ]


def test_submit_leaves_a_request_for_the_resolved_model(
    interface: Interface, empty_store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tests that a request stores the identifier and remembers what was asked for."""
    capsys.readouterr()
    interface.submit(model="baseline@latest", suite="smoke", promote=True)

    (name,) = pending_requests(empty_store)
    request = empty_store.read_json(layout.REQUESTS, name)
    assert request["model"] == ModelRegistry(empty_store).resolve("baseline@latest")
    assert (request["asked_for"], request["promote"]) == ("baseline@latest", True)
    assert "asked for baseline-step000-" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("model", "suite", "error"),
    [("nope@best", "smoke", LookupError), ("baseline@latest", "no-such-suite", FileNotFoundError)],
)
def test_submit_with_an_unknown_model_or_suite_raises_and_leaves_no_request(
    interface: Interface, empty_store: Store, model: str, suite: str, error: type[Exception]
) -> None:
    """Tests that a request that could not be planned fails at once."""
    with pytest.raises(error):
        interface.submit(model=model, suite=suite)
    assert pending_requests(empty_store) == []


def test_submit_with_wait_prints_the_scores_once_a_watcher_has_finished_the_run(
    interface: Interface, empty_store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tests that a waiting command returns with the overview of the run it asked for."""
    model_id = ModelRegistry(empty_store).resolve("baseline@latest")
    capsys.readouterr()

    _utils.call_while_watching(
        empty_store, lambda: interface.submit(model="baseline@latest", suite="smoke", wait=True)
    )

    printed = capsys.readouterr().out
    assert f"asked for {model_id} on suite 'smoke'" in printed
    assert f"model   {model_id}\n" in printed
    assert "average of the 5 benchmark scores below" in printed


def test_submit_with_wait_for_a_request_that_the_watcher_sets_aside_raises_its_reason(
    interface: Interface, empty_store: Store
) -> None:
    """Tests that a waiting command ends when its request cannot be planned."""
    registry = ModelRegistry(empty_store)
    pruned = registry.register("run", 1, ToyTSLM())
    registry.register("run", 2, Baseline())
    assert registry.prune("run") == [pruned]

    with pytest.raises(ValueError, match="rejected: the weights of .* were pruned"):
        _utils.call_while_watching(
            empty_store, lambda: interface.submit(model=pruned, suite="smoke", wait=True)
        )


def test_submit_with_wait_for_a_run_that_fails_raises_and_names_the_failure_note(
    interface: Interface, empty_store: Store
) -> None:
    """Tests that a waiting command ends when its run is closed without scores."""
    model_id = ModelRegistry(empty_store).register("run", 1, ToyTSLM())
    empty_store.remove(layout.MODELS, model_id, layout.WEIGHTS)

    with pytest.raises(LookupError, match=r"the run failed: see runs/.*/failed\.json"):
        _utils.call_while_watching(
            empty_store, lambda: interface.submit(model=model_id, suite="smoke", wait=True)
        )


def test_submit_with_wait_for_a_request_that_the_watcher_plans_as_another_run_raises(
    interface: Interface, empty_store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that a waiting command ends when the watcher reads another suite than it did.

    The command reads the suite with another shard size than the watcher. That
    stands for a suite file, or scoring code, that differs between the two.
    """

    def edited_suite(name_or_path: str) -> Suite:
        suite = load_suite(name_or_path)
        return dataclasses.replace(suite, content={**suite.content, "shard_size": 7})

    monkeypatch.setattr(interface_module, "load_suite", edited_suite)
    with pytest.raises(LookupError, match="planned this request as another run"):
        _utils.call_while_watching(
            empty_store, lambda: interface.submit(model="baseline@latest", suite="smoke", wait=True)
        )


def test_watch_until_idle_on_a_store_without_work_returns(interface: Interface) -> None:
    """Tests that the watcher stops when nothing is in flight, with and without a backend given."""
    interface.watch(until_idle=0.0)
    interface.watch(backend=LocalBackend(idle_exit=1.0), until_idle=0.0)


def test_watch_with_the_skypilot_backend_and_no_work_does_not_ask_the_cluster(
    interface: Interface,
) -> None:
    """Tests that an idle watcher leaves the cluster alone."""
    skypilot = pytest.importorskip("tslm_eval.core.backends.skypilot")
    interface.watch(backend=skypilot.SkyPilotBackend(cluster="not-a-cluster"), until_idle=0.0)


def test_worker_on_an_empty_queue_leaves_after_the_idle_time(interface: Interface) -> None:
    """Tests that a worker with nothing to take returns."""
    interface.worker(idle_exit=0.0)


def test_pin_gives_a_checkpoint_a_name(interface: Interface, empty_store: Store) -> None:
    """Tests that a pinned checkpoint can be referred to by its new name."""
    interface.pin(model="baseline@latest", name="keep")
    registry = ModelRegistry(empty_store)
    assert registry.resolve("baseline@keep") == registry.resolve("baseline@latest")


def test_pin_of_a_pruned_checkpoint_says_that_only_its_results_are_kept(
    interface: Interface, empty_store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tests that a name for a pruned checkpoint does not look like protection."""
    registry = ModelRegistry(empty_store)
    pruned = registry.register("run", 1, ToyTSLM())
    registry.register("run", 2, Baseline())
    assert registry.prune("run") == [pruned]
    capsys.readouterr()

    interface.pin(model=pruned, name="keep")
    assert "its weights were pruned before" in capsys.readouterr().out


@pytest.mark.parametrize("report", ["status", "models", "scores"])
def test_report_on_a_store_that_does_not_exist_raises(tmp_path: Path, report: str) -> None:
    """Tests that a mistyped store path is not answered with an empty report."""
    interface = Interface(store=str(tmp_path / "no-such-store"))
    with pytest.raises(FileNotFoundError, match="there is no store at"):
        getattr(interface, report)()


def test_trace_with_the_path_of_a_suite_file_finds_the_run_of_the_suite(
    interface: Interface, empty_store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tests that a report takes a suite in the same two ways as `submit` does."""
    interface.submit(model="baseline@latest", suite="smoke")
    _utils.run_watcher(empty_store)
    capsys.readouterr()

    interface.trace(model="baseline@latest", suite=str(paths.SUITES_DIR / "smoke.yaml"))
    assert "average of the 5 benchmark scores below" in capsys.readouterr().out


def test_reset_without_yes_deletes_nothing(
    interface: Interface, empty_store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tests that `reset` only says what it would delete unless it is confirmed."""
    capsys.readouterr()
    interface.reset()
    assert "would delete datasets, models, aliases" in capsys.readouterr().out
    assert empty_store.exists(layout.DATASETS)


def test_reset_with_yes_deletes_only_the_folders_of_the_package(
    interface: Interface, empty_store: Store
) -> None:
    """Tests that a file that the package did not create survives a reset."""
    empty_store.path("notes.txt").write_text("mine")
    interface.reset(yes=True)
    assert empty_store.names() == ["notes.txt"]
