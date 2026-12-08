"""The worker: take the next free unit, run the model on it, write one prediction per sample."""

import os
import socket
import time
import traceback
from typing import NamedTuple

import torch
from loguru import logger

from tslm_eval.core.data.dataloaders import DataLoader, TextSeriesBatch
from tslm_eval.core.data.datasets import StoredDataset
from tslm_eval.core.evaluation import units
from tslm_eval.core.evaluation.schemas import Unit, UnitResult
from tslm_eval.core.evaluation.typings import Prediction
from tslm_eval.core.models import BaseModel
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout

MAX_LOADED_MODELS = 2
"""The number of checkpoints a worker keeps in memory. Real checkpoints are large."""

POLL_SECONDS = 0.3
"""The seconds a worker waits before it looks at an empty queue again."""


class _Claimed(NamedTuple):
    """A unit that this worker has claimed."""

    marker: str
    """The name of the queue marker of the unit."""

    key: str
    """The key of the unit."""

    claim: str
    """The name of the claim file that this worker created."""


class Worker:
    """Runs units from the queue until there is nothing left to take.

    A worker only runs the model. It writes the reply to every sample of a
    unit to the store and scores nothing. The scores are computed from the
    stored replies when a run is closed, so a changed metric never needs a
    model or a GPU again.

    Any number of workers can run side by side. They do not talk to each other
    or to a coordinator. Running a unit twice is harmless, because the result
    is written in one step and is the same both times, as long as both
    workers put the samples into batches of the same size. With another batch
    size a few forecasts differ in their last digit.

    A worker keeps the model in memory between units, so a checkpoint is
    loaded once per worker and not once per unit.
    """

    def __init__(
        self,
        store: Store,
        registry: ModelRegistry | None = None,
        dataloader: DataLoader | None = None,
        device: str | None = None,
        idle_exit: float = 5.0,
        lease: float | None = None,
        sim_ms: float = 0.0,
        crash_after: int | None = None,
    ) -> None:
        """Initializes the worker.

        Args:
            store: The store that holds the queue, the units and the models.
            registry: The model registry. Defaults to the registry of the store.
            dataloader: How the samples of a unit are put into batches.
                Defaults to batches of 16 samples.
            device: The device to run the models on. Defaults to `cuda` if a
                GPU is available, and to `cpu` otherwise.
            idle_exit: The seconds without a unit to take after which the worker leaves.
            lease: The seconds after which a silent claim counts as abandoned.
                Defaults to `units.LEASE`.
            sim_ms: The milliseconds per sample to sleep, which stands in for
                the forward pass of a large model.
            crash_after: Makes the process die while it holds its n-th unit.
                It exists to show and to test that an abandoned unit is run
                by another worker.

        Raises:
            ValueError: If the dataloader shuffles the samples or drops the
                last batch. The replies of a unit are stored in the order of
                its samples, and none may be missing.
        """
        self._store = store
        self._registry = registry or ModelRegistry(store)
        self._dataloader = dataloader or DataLoader()
        if self._dataloader.shuffle or self._dataloader.drop_last:
            raise ValueError(
                "a worker answers every sample of a unit, in the order of the samples, "
                "so its dataloader can neither shuffle nor drop the last batch"
            )
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._idle_exit = idle_exit
        self._lease = lease
        self._sim_ms = sim_ms
        self._crash_after = crash_after
        self._models: dict[str, BaseModel] = {}

        self.name = f"{socket.gethostname()}-{os.getpid()}"
        """The name of the worker, which is unique among the running workers."""

    def work(self) -> int:
        """Runs units until there has been nothing to take for the idle time.

        Returns:
            The number of units this worker finished.
        """
        finished = 0
        idle_since = time.time()
        while True:
            claimed = self._take_unit()
            if claimed is None:
                if time.time() - idle_since > self._idle_exit:
                    logger.info(f"[{self.name}] nothing to take, leaving after {finished} units")
                    return finished
                time.sleep(POLL_SECONDS)
                continue

            if self._crash_after is not None and finished + 1 >= self._crash_after:
                self._crash(claimed)
            if self._run_isolated(claimed):
                finished += 1
                idle_since = time.time()

    def _take_unit(self) -> _Claimed | None:
        """Claims the first unit in the queue that is free.

        Markers of units that are done or given up are removed on the way,
        because nothing is left to do for them.
        """
        for marker in self._store.names(layout.QUEUE):
            key = layout.marker_key(marker)
            state = units.unit_state(self._store, key, self._lease)
            if state in ("done", "failed"):
                self._store.remove(layout.QUEUE, marker)
            elif state == "waiting":
                claim = units.claim(self._store, key, self.name, self._lease)
                if claim:
                    return _Claimed(marker, key, claim)
        return None

    def _run_isolated(self, claimed: _Claimed) -> bool:
        """Runs a claimed unit and keeps any failure of it away from the worker.

        A unit can fail for reasons the worker cannot foresee, for example
        weights that are gone, a class that cannot be imported or a model that
        raises. Whatever it is, the reason is written down with its traceback
        and the unit is given back at once, so that the worker carries on with
        the next unit. This is why the catch is broad.

        A unit whose description is gone was removed from the store while it
        ran, for example because the store was emptied. Nothing is written
        for it, so a worker that outlives its store leaves no trace in the
        next one.

        Returns:
            Whether the unit was finished.
        """
        try:
            result = self._run_unit(claimed.key, claimed.claim)
        except Exception as error:
            if not self._store.exists(layout.UNITS, claimed.key, layout.UNIT):
                self._store.remove(layout.QUEUE, claimed.marker)
                logger.info(
                    f"[{self.name}] unit {claimed.key} was removed from the store "
                    "while it ran, so nothing is kept of it"
                )
                return False

            reason = {
                "error": repr(error),
                "worker": self.name,
                "traceback": traceback.format_exc(),
            }
            self._store.write_json(reason, layout.UNITS, claimed.key, layout.ERROR)
            self._store.expire(layout.UNITS, claimed.key, claimed.claim)
            logger.opt(exception=error).error(f"[{self.name}] unit {claimed.key} failed")
            return False

        self._store.remove(layout.QUEUE, claimed.marker)
        logger.info(
            f"[{self.name}] unit {claimed.key} done: {result.n} samples in {result.seconds}s"
        )
        return True

    def _run_unit(self, key: str, claim: str) -> UnitResult:
        """Runs the model on the samples of a unit and writes one prediction per sample.

        The claim is refreshed after the model is loaded and after every
        batch, which tells the other workers that this one is alive.

        Raises:
            FileNotFoundError: If the unit was removed from the store while it ran.
        """
        unit = Unit.from_dict(self._store.read_json(layout.UNITS, key, layout.UNIT))
        model = self._model(unit.model_id, key, claim)
        dataset = StoredDataset(self._store, unit.dataset, unit.split, unit.start, unit.stop)
        dataset.setup()

        started = time.time()
        predictions: list[Prediction] = []
        for batch in self._dataloader(dataset):
            predictions.extend(self._predict(model, batch))
            self._store.touch(layout.UNITS, key, claim)

        if not self._store.exists(layout.UNITS, key, layout.UNIT):
            raise FileNotFoundError(f"unit {key} was removed from the store")

        self._store.write_jsonl(predictions, layout.UNITS, key, layout.PREDICTIONS)
        result = UnitResult(
            key=key,
            n=len(predictions),
            worker=self.name,
            device=str(model.device),
            started=started,
            finished=time.time(),
            seconds=round(time.time() - started, 3),
        )
        self._store.write_json(result.to_dict(), layout.UNITS, key, layout.DONE)
        return result

    def _model(self, model_id: str, key: str, claim: str) -> BaseModel:
        """Returns the model of a checkpoint, loading it if it is not in memory.

        A loaded model is moved to the device of the worker and put into
        evaluation mode.
        """
        if model_id not in self._models:
            if len(self._models) >= MAX_LOADED_MODELS:
                self._models.pop(next(iter(self._models)))
            self._models[model_id] = self._registry.load(model_id).to(self._device).eval()
            self._store.touch(layout.UNITS, key, claim)
        return self._models[model_id]

    def _predict(self, model: BaseModel, batch: TextSeriesBatch) -> list[Prediction]:
        """Lets the model answer a batch of prompts, without tracking gradients.

        The model is called with a batch that holds the prompts and nothing
        else. The reference answers and the tags stay with the worker, so no
        model can read them, by mistake or on purpose.

        Raises:
            ValueError: If the model does not return one reply per prompt. The
                replies could then not be matched to their samples.
        """
        with torch.inference_mode():
            replies = model(_prompts_only(batch))["replies"]
        if len(replies) != len(batch.prompts):
            raise ValueError(
                f"a model of the class '{type(model).__name__}' returned {len(replies)} replies "
                f"to {len(batch.prompts)} prompts"
            )

        if self._sim_ms:
            time.sleep(self._sim_ms * len(batch.prompts) / 1000.0)
        return [
            {"sample_id": metadata["id"], "prediction": reply}
            for metadata, reply in zip(batch.metadata, replies, strict=True)
        ]

    def _crash(self, claimed: _Claimed) -> None:
        """Kills the process while it holds a unit, without any clean-up."""
        logger.info(f"[{self.name}] crashing on purpose while holding unit {claimed.key}")
        os._exit(1)


def _prompts_only(batch: TextSeriesBatch) -> TextSeriesBatch:
    """Builds the batch a model is evaluated on, without reference answers and metadata."""
    return TextSeriesBatch(prompts=batch.prompts, targets=[], metadata=[])
