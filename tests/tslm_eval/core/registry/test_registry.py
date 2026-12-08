"""Tests of the model registry."""

import dataclasses
import time

import pytest
import torch

from tests.tslm_eval._utils import trained_model as _trained_model
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.timeseries import Baseline, ToyTSLM


class _OtherRules(Baseline):
    """A second model without weights, which differs from the baseline only by its class."""


def test_register_with_the_same_weights_gives_the_same_id(registry: ModelRegistry) -> None:
    """Tests that an identifier depends on the weights and not on the time of saving."""
    first = registry.register("run", 1, ToyTSLM())
    created = registry.meta(first).created
    time.sleep(0.05)
    assert registry.register("run", 1, ToyTSLM()) == first
    assert registry.meta(first).created == created


def test_register_with_other_weights_gives_another_id(registry: ModelRegistry) -> None:
    """Tests that trained weights get an identifier of their own and load unchanged."""
    untrained = registry.register("run", 1, ToyTSLM())
    trained = _trained_model()
    trained_id = registry.register("run", 1, trained)
    assert trained_id != untrained

    reloaded = registry.load(registry.resolve("run@latest"))
    assert isinstance(reloaded, ToyTSLM)
    expected = trained.state_dict()
    assert reloaded.state_dict().keys() == expected.keys()
    for name, tensor in reloaded.state_dict().items():
        assert torch.equal(tensor, expected[name])


def test_register_keeps_the_class_path_and_the_arguments_of_the_model(
    registry: ModelRegistry, store: Store
) -> None:
    """Tests that a checkpoint is a `state_dict` next to what builds its model again."""
    model_id = registry.register("run", 1, ToyTSLM(lags=24))

    assert registry.meta(model_id).model == {
        "class_path": "tslm_eval.timeseries.models.networks.toy.ToyTSLM",
        "init_args": {"lags": 24, "horizon": 24},
    }
    assert registry.meta(model_id).class_name == "ToyTSLM"
    assert store.names(layout.MODELS, model_id) == [layout.META, layout.WEIGHTS]
    assert registry.load(model_id).init_args == {"lags": 24, "horizon": 24}


def test_register_with_another_class_or_other_arguments_gives_another_id(
    registry: ModelRegistry,
) -> None:
    """Tests that an identifier covers the model and not only the tensors of its weights."""
    baseline = registry.register("run", 1, Baseline())
    assert registry.register("run", 1, _OtherRules()) != baseline

    assert registry.register("run", 1, ToyTSLM(lags=24)) != registry.register(
        "run", 1, ToyTSLM(lags=48)
    )


def test_load_of_a_checkpoint_whose_class_is_not_a_model_wrapper_raises(
    registry: ModelRegistry, store: Store, baseline_id: str
) -> None:
    """Tests that a description that names something else is refused before it is called."""
    for class_path in ("builtins.dict", "os.getcwd"):
        meta = dataclasses.replace(registry.meta(baseline_id), model={"class_path": class_path})
        store.write_json(meta.to_dict(), layout.MODELS, baseline_id, layout.META)

        with pytest.raises(TypeError, match=f"{class_path} is not a subclass of BaseModel"):
            registry.load(baseline_id)


def test_register_of_a_pruned_checkpoint_again_gives_it_its_weights_back(
    registry: ModelRegistry,
) -> None:
    """Tests that weights that were deleted can be brought back under the same identifier."""
    pruned = registry.register("run", 1, _trained_model())
    registry.register("run", 2, Baseline())
    assert registry.prune("run") == [pruned]

    assert registry.register("run", 1, _trained_model()) == pruned
    assert registry.meta(pruned).pruned is None
    assert isinstance(registry.load(pruned), ToyTSLM)


def test_register_with_a_run_name_that_breaks_identifiers_raises(registry: ModelRegistry) -> None:
    """Tests that a run name with a double dash is refused."""
    with pytest.raises(ValueError, match="run name"):
        registry.register("bad--name", 1, Baseline())


def test_resolve_accepts_an_id_a_name_and_a_step(registry: ModelRegistry) -> None:
    """Tests the three ways to refer to a checkpoint."""
    first = registry.register("run", 1, Baseline())
    second = registry.register("run", 2, _trained_model())
    assert registry.resolve(first) == first
    assert registry.resolve("run@latest") == second
    assert registry.resolve("run@step-1") == first


@pytest.mark.parametrize("reference", ["missing-id", "run@best", "run@step-9", "run@step-x"])
def test_resolve_with_an_unknown_reference_raises(registry: ModelRegistry, reference: str) -> None:
    """Tests that a reference to nothing is an error and never a guess."""
    registry.register("run", 1, Baseline())
    with pytest.raises(LookupError):
        registry.resolve(reference)


def test_resolve_with_a_step_that_several_checkpoints_have_raises_and_lists_them(
    registry: ModelRegistry,
) -> None:
    """Tests that a step is never resolved to one of several checkpoints by chance."""
    first = registry.register("run", 2, Baseline())
    second = registry.register("run", 2, _trained_model())

    with pytest.raises(LookupError, match="has 2 checkpoints at step 2") as raised:
        registry.resolve("run@step-2")
    assert first in str(raised.value)
    assert second in str(raised.value)


def test_resolve_of_one_name_reads_only_the_file_of_that_name(
    registry: ModelRegistry, store: Store
) -> None:
    """Tests that a name that cannot be read does not break the other names of the run."""
    model_id = registry.register("run", 1, Baseline())
    store.path(layout.ALIASES, "run", "half-written.json").write_text("{")
    assert registry.resolve("run@latest") == model_id


def test_promote_with_a_score_from_another_suite_does_not_move_best(
    registry: ModelRegistry,
) -> None:
    """Tests that `best` belongs to the suite that first set it."""
    good = registry.register("run", 1, ToyTSLM())
    other = registry.register("run", 2, Baseline())
    assert registry.promote(good, 0.90, "smoke-aaaa")
    assert not registry.promote(good, 0.99, "full-bbbb")
    assert not registry.promote(other, 0.99, "full-bbbb")
    assert not registry.promote(other, 0.80, "smoke-aaaa")
    assert registry.resolve("run@best") == good

    assert registry.promote(other, 0.95, "smoke-aaaa")
    assert registry.resolve("run@best") == other


def test_set_alias_logs_every_move_in_the_history(registry: ModelRegistry, store: Store) -> None:
    """Tests that the history of a run holds one row per move of a name."""
    model_id = registry.register("run", 1, Baseline())
    registry.set_alias("run", "keep", model_id)
    history = store.read_jsonl(layout.ALIASES, "run", layout.HISTORY)
    assert [row["alias"] for row in history] == ["latest", "keep"]
    assert set(registry.aliases("run")) == {"latest", "keep"}


def test_prune_keeps_named_and_protected_checkpoints(registry: ModelRegistry) -> None:
    """Tests that only the weights nobody needs are deleted, and that the description stays."""
    first = registry.register("run", 1, ToyTSLM())
    second = registry.register("run", 2, Baseline())
    latest = registry.register("run", 3, _trained_model())

    assert registry.prune("run", protect=[first]) == [second]
    assert registry.meta(second).pruned is not None
    with pytest.raises(FileNotFoundError, match="pruned"):
        registry.load(second)
    assert isinstance(registry.load(latest), ToyTSLM)


def test_prune_spares_a_checkpoint_that_is_newer_than_latest(
    registry: ModelRegistry, store: Store
) -> None:
    """Tests that a checkpoint that is still being registered is left alone."""
    first = registry.register("run", 1, ToyTSLM())
    latest = registry.register("run", 2, _trained_model())
    arriving = dataclasses.replace(
        registry.meta(latest), model_id="run-step003-new", step=3, created=time.time() + 5
    )
    store.write_json(arriving.to_dict(), layout.MODELS, arriving.model_id, layout.META)

    assert registry.prune("run") == [first]
