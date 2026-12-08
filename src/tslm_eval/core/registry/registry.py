"""The model registry: every checkpoint under a fixed id, plus movable names."""

import dataclasses
import hashlib
import json
import re
import time
from typing import Any, Iterable, Mapping

import torch

from tslm_eval.core.models.wrappers import BaseModel, dump_model_weights, load_model_weights
from tslm_eval.core.registry.schemas import Alias, ModelMeta
from tslm_eval.core.storage import Store, layout
from tslm_eval.core.utils import factory

LATEST = "latest"
"""The name that always points at the newest checkpoint of a training run."""

BEST = "best"
"""The name that points at the checkpoint with the highest score of a training run."""

RUN_NAME_PATTERN = r"[A-Za-z0-9_.]+(-[A-Za-z0-9_.]+)*"
"""What the name of a training run may look like, so that identifiers stay parseable."""

REFERENCE_SEPARATOR = "@"
"""Separates the training run from the name in a reference such as `demo@best`."""

STEP_PREFIX = "step-"
"""Starts a name that refers to a step, as in `demo@step-4`."""


class ModelRegistry:
    """Keeps every checkpoint under a fixed identifier, plus names that can move.

    A checkpoint is the `state_dict` of a model, stored next to the class path
    and the arguments of the wrapper it is loaded into. Its identifier
    contains a hash of both, so an identifier always means the same model with
    the same weights. Results are stored against that identifier. Names such
    as `latest` and `best` are separate small files that point at an
    identifier and can move, and every move is appended to a history file.

    Keeping the two apart is what makes "evaluate the best model again later"
    safe. `demo@best` is turned into an identifier once, when the evaluation
    is asked for, and from then on only the identifier is used.
    """

    def __init__(self, store: Store) -> None:
        """Initializes the registry.

        Args:
            store: The store that holds the checkpoints and the names.
        """
        self._store = store

    def register(
        self, run: str, step: int, model: BaseModel, info: dict[str, Any] | None = None
    ) -> str:
        """Saves a checkpoint, gives it its identifier and moves `latest` to it.

        The weights are written first and the description last, and each of
        them in one step, so no other process ever sees half a checkpoint.
        Registering the same model again keeps the existing checkpoint, and
        gives it its weights back if they were pruned.

        Args:
            run: The name of the training run.
            step: The step of the training run.
            model: The model to save.
            info: Free-form information to keep with the checkpoint.

        Returns:
            The identifier of the checkpoint.

        Raises:
            ValueError: If the name of the training run is not allowed.
        """
        if not re.fullmatch(RUN_NAME_PATTERN, run):
            raise ValueError(
                f"a run name may hold letters, digits, '_', '.' and single '-', got {run!r}"
            )

        description = factory.describe(model, model.init_args)
        sha256 = _fingerprint(description, model.state_dict())
        model_id = f"{run}-step{step:03d}-{sha256[:8]}"

        registered = self._meta_or_none(model_id)
        if registered is None or registered.pruned:
            meta = registered or ModelMeta(
                model_id=model_id,
                run=run,
                step=step,
                model=description,
                sha256=sha256,
                created=time.time(),
                info=info or {},
            )
            self._write_checkpoint(dataclasses.replace(meta, pruned=None), model)

        self.set_alias(run, LATEST, model_id)
        return model_id

    def meta(self, model_id: str) -> ModelMeta:
        """Reads the description of a checkpoint.

        Args:
            model_id: The identifier of the checkpoint.

        Returns:
            The description of the checkpoint.
        """
        return ModelMeta.from_dict(self._store.read_json(layout.MODELS, model_id, layout.META))

    def models(self, run: str | None = None) -> list[ModelMeta]:
        """Lists the registered checkpoints.

        Args:
            run: The training run to list. Defaults to all training runs.

        Returns:
            The descriptions of the checkpoints, ordered by training run and step.
        """
        found = [
            self.meta(model_id)
            for model_id in self._store.names(layout.MODELS)
            if self._store.exists(layout.MODELS, model_id, layout.META)
        ]
        return sorted(
            (meta for meta in found if run in (None, meta.run)),
            key=lambda meta: (meta.run, meta.step),
        )

    def load(self, model_id: str) -> BaseModel:
        """Builds the model of a checkpoint and loads its weights.

        The class of the wrapper is imported here, by the path that the
        checkpoint remembers, so a process only imports the model families it
        is asked to run. Only a subclass of `BaseModel` is built.

        Args:
            model_id: The identifier of the checkpoint.

        Returns:
            The model, with its weights on the CPU.

        Raises:
            FileNotFoundError: If the weights of the checkpoint were pruned.
            TypeError: If the class that the checkpoint names is not a model wrapper.
        """
        meta = self.meta(model_id)
        if meta.pruned:
            raise FileNotFoundError(
                f"the weights of {model_id} were pruned; only its predictions and scores are kept"
            )

        model = factory.instantiate(meta.model, BaseModel)
        load_model_weights(model, self._store.read_bytes(layout.MODELS, model_id, layout.WEIGHTS))
        return model

    def set_alias(
        self,
        run: str,
        name: str,
        model_id: str,
        score: float | None = None,
        suite: str | None = None,
    ) -> None:
        """Points a name of a training run at a checkpoint and logs the move.

        Args:
            run: The name of the training run.
            name: The name to move, for example `latest`.
            model_id: The identifier of the checkpoint the name should point at.
            score: The score that earned the checkpoint the name, if any.
            suite: The identifier of the suite the score was measured on, if any.
        """
        alias = Alias(model_id=model_id, at=time.time(), score=score, suite=suite)
        self._store.write_json(alias.to_dict(), layout.ALIASES, run, f"{name}.json")
        self._store.append_jsonl(
            {"alias": name, **alias.to_dict()}, layout.ALIASES, run, layout.HISTORY
        )

    def aliases(self, run: str) -> dict[str, Alias]:
        """Reads the names of a training run.

        Args:
            run: The name of the training run.

        Returns:
            The names of the run and what each of them points at.
        """
        return {
            file_name[: -len(".json")]: Alias.from_dict(
                self._store.read_json(layout.ALIASES, run, file_name)
            )
            for file_name in self._store.names(layout.ALIASES, run)
            if file_name.endswith(".json")
        }

    def resolve(self, reference: str) -> str:
        """Turns a reference to a checkpoint into its identifier.

        Args:
            reference: A full identifier, or a training run with a name or a
                step, such as `demo@best`, `demo@latest` or `demo@step-4`.

        Returns:
            The identifier of the checkpoint.

        Raises:
            LookupError: If the reference does not point at a registered
                checkpoint, or if it points at several.
        """
        if REFERENCE_SEPARATOR not in reference:
            if not self._store.exists(layout.MODELS, reference, layout.META):
                raise LookupError(f"no model with id {reference!r}")
            return reference

        run, _, name = reference.partition(REFERENCE_SEPARATOR)
        if name.startswith(STEP_PREFIX):
            return self._resolve_step(reference, run, name[len(STEP_PREFIX) :])

        alias = self._alias(run, name)
        if alias is None:
            raise LookupError(f"run {run!r} has no name {name!r}")
        return alias.model_id

    def promote(self, model_id: str, score: float, suite: str) -> bool:
        """Moves `best` to a checkpoint if it beats the current best.

        `best` belongs to the suite that first set it. A result from another
        suite never moves it, because scores from different suites cannot be
        compared. To select by a different suite, delete the file
        `aliases/<run>/best.json`.

        Args:
            model_id: The identifier of the checkpoint that was evaluated.
            score: The score of the checkpoint.
            suite: The identifier of the suite the score was measured on.

        Returns:
            Whether the checkpoint is the best one on this suite after the call.
        """
        run = self.meta(model_id).run
        current = self._alias(run, BEST)
        if current is not None:
            if current.suite != suite:
                return False
            if current.model_id == model_id:
                return True
            if _score_or_lowest(current) >= score:
                return False

        self.set_alias(run, BEST, model_id, score=score, suite=suite)
        return True

    def prune(self, run: str, protect: Iterable[str] = ()) -> list[str]:
        """Deletes the weights of the checkpoints that no name points at.

        Their descriptions, their predictions and all their scores stay, so
        the history of the run is complete. Only the large files go. A
        checkpoint that is newer than `latest` is left alone, because it is
        still being registered.

        Args:
            run: The name of the training run.
            protect: The identifiers of checkpoints that are still needed, for
                example because an evaluation of them has not finished.

        Returns:
            The identifiers of the checkpoints whose weights were deleted.
        """
        names = self.aliases(run)
        keep = {alias.model_id for alias in names.values()} | set(protect)
        newest_named = names[LATEST].at if LATEST in names else 0.0

        pruned = []
        for meta in self.models(run):
            if meta.model_id in keep or meta.pruned or meta.created > newest_named:
                continue
            self._delete_weights(meta)
            pruned.append(meta.model_id)
        return pruned

    def _alias(self, run: str, name: str) -> Alias | None:
        """Reads one name of a training run, or `None` if the run has no such name."""
        try:
            return Alias.from_dict(self._store.read_json(layout.ALIASES, run, f"{name}.json"))
        except FileNotFoundError:
            return None

    def _meta_or_none(self, model_id: str) -> ModelMeta | None:
        """Reads the description of a checkpoint, or `None` if it is not registered."""
        try:
            return self.meta(model_id)
        except FileNotFoundError:
            return None

    def _write_checkpoint(self, meta: ModelMeta, model: BaseModel) -> None:
        """Writes the weights of a checkpoint and then its description.

        The description is what makes a checkpoint visible, so it is written
        last. A reader that finds it also finds the weights.
        """
        self._store.write_bytes(
            dump_model_weights(model), layout.MODELS, meta.model_id, layout.WEIGHTS
        )
        self._store.write_json(meta.to_dict(), layout.MODELS, meta.model_id, layout.META)

    def _resolve_step(self, reference: str, run: str, step: str) -> str:
        """Finds the checkpoint of a training run at a step.

        A training run that was repeated with other settings has several
        checkpoints at one step. Picking one of them silently would evaluate a
        model that was not meant, so the reference is refused.
        """
        if not step.isdigit():
            raise LookupError(f"{reference!r}: a step is written as a number, like {run}@step-4")

        found = [meta.model_id for meta in self.models(run) if meta.step == int(step)]
        if not found:
            raise LookupError(f"run {run!r} has no checkpoint at step {step}")
        if len(found) > 1:
            raise LookupError(
                f"run {run!r} has {len(found)} checkpoints at step {step}; "
                f"name one by its identifier: {', '.join(found)}"
            )
        return found[0]

    def _delete_weights(self, meta: ModelMeta) -> None:
        """Deletes the weights of a checkpoint and keeps its description.

        The description is marked first, so a reader never finds a checkpoint
        that claims to have weights it has just lost.
        """
        pruned = dataclasses.replace(meta, pruned=time.time())
        self._store.write_json(pruned.to_dict(), layout.MODELS, meta.model_id, layout.META)
        self._store.remove(layout.MODELS, meta.model_id, layout.WEIGHTS)


def _fingerprint(description: Mapping[str, Any], state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hashes what makes a model: the description of its wrapper and every tensor of its weights.

    The tensors are hashed, and not the file they are saved to. The same
    weights then always give the same hash, whatever a version of PyTorch
    writes around them.
    """
    canonical = json.dumps(description, sort_keys=True, separators=(",", ":"))
    sha256 = hashlib.sha256(canonical.encode())
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        sha256.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        sha256.update(tensor.numpy().tobytes())
    return sha256.hexdigest()


def _score_or_lowest(alias: Alias) -> float:
    """Reads the score of a name, or a score that anything beats if it has none."""
    return alias.score if alias.score is not None else -1.0
