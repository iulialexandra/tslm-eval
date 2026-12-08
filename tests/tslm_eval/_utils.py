"""Test helper utilities."""

import os
import subprocess
import sys
import threading
import time
from typing import Callable, Sequence

import torch
from typing_extensions import override

from tslm_eval.core.backends import Backend
from tslm_eval.core.data.dataloaders import TextSeriesBatch
from tslm_eval.core.data.datasets import Sample, write_dataset
from tslm_eval.core.data.segments import Prompt, Reply
from tslm_eval.core.evaluation import Watcher, Worker
from tslm_eval.core.models import BaseModel
from tslm_eval.core.storage import Store
from tslm_eval.timeseries import SYNTHETIC_DATASETS, ToyTSLM
from tslm_eval.timeseries.data.datasets import SyntheticDataset

N_SAMPLES = 60
"""The number of samples of every dataset in the test store."""

DATA_VERSION = "1.0.0"
"""The version of the datasets in the test store, which the suites refer to."""

UNITS_OF_SMOKE = 10
"""The units of the smoke suite on the test store: five benchmarks of 60 samples each."""


class ThreadBackend(Backend):
    """Runs workers as threads of the test process, which start without a delay.

    A worker process has to import PyTorch before it can take its first unit.
    The tests of the watcher do not need that wait. The backend that starts
    real processes has tests of its own.
    """

    name = "threads"

    def __init__(self, lease: float | None = None) -> None:
        """Initializes the backend.

        Args:
            lease: The seconds after which the workers take a silent claim over.
        """
        self._lease = lease
        self._threads: list[threading.Thread] = []

        self.slots = 2

    @override
    def active(self) -> int:
        self._threads = [thread for thread in self._threads if thread.is_alive()]
        return len(self._threads)

    @override
    def start(self, n_workers: int, store: Store) -> None:
        for _ in range(n_workers):
            worker = Worker(store, idle_exit=0.2, lease=self._lease)
            worker.name = f"thread-{len(self._threads)}"
            thread = threading.Thread(target=worker.work, daemon=True)
            thread.start()
            self._threads.append(thread)

    def join(self) -> None:
        """Waits until every worker has left, so that none of them outlives its test."""
        for thread in self._threads:
            thread.join()


def generate(
    dataset_class: type[SyntheticDataset],
    version: str = DATA_VERSION,
    split: str = "test",
    n_samples: int = N_SAMPLES,
) -> list[Sample]:
    """Generates the samples of one version and split of a dataset.

    Args:
        dataset_class: The class of the dataset.
        version: The version of the dataset.
        split: The split of the dataset.
        n_samples: The number of samples.

    Returns:
        The samples, in the format they are stored in.
    """
    dataset = dataset_class(version, split=split, n_samples=n_samples)
    dataset.setup()
    return dataset.samples


def write_datasets(store: Store, n_samples: int = N_SAMPLES) -> None:
    """Writes a small version of every benchmark dataset into a store.

    Args:
        store: The store to write to.
        n_samples: The number of samples per dataset.
    """
    for dataset_class in SYNTHETIC_DATASETS:
        samples = generate(dataset_class, n_samples=n_samples)
        reference = f"{dataset_class.name}@{DATA_VERSION}"
        write_dataset(store, reference, dataset_class.task, samples)


def batch_of(samples: Sequence[Sample]) -> TextSeriesBatch:
    """Puts samples into one batch, as the dataloader does.

    Args:
        samples: The samples, in the format they are stored in.

    Returns:
        The batch.
    """
    return TextSeriesBatch(
        prompts=[sample["prompt"] for sample in samples],
        targets=[sample["target"] for sample in samples],
        metadata=[
            {"id": sample["id"], "task": sample["task"], "tags": sample["meta"]}
            for sample in samples
        ],
    )


def answer(model: BaseModel, samples: Sequence[Sample]) -> list[Reply]:
    """Lets a model answer the prompts of some samples, as a worker does.

    Args:
        model: The model.
        samples: The samples whose prompts to answer.

    Returns:
        One reply per sample.
    """
    with torch.inference_mode():
        return model.eval()(batch_of(samples))["replies"]


def answer_prompt(model: BaseModel, prompt: Prompt) -> Reply:
    """Lets a model answer one prompt.

    Args:
        model: The model.
        prompt: The prompt.

    Returns:
        The reply.
    """
    sample: Sample = {"id": "prompt", "task": "", "prompt": prompt, "target": {}, "meta": {}}
    return answer(model, [sample])[0]


def fit(model: ToyTSLM, samples: Sequence[Sample], steps: int = 10, lr: float = 0.1) -> None:
    """Trains the toy model with a few steps of gradient descent on some samples.

    Args:
        model: The model to train.
        samples: The training samples, of any mix of tasks.
        steps: The number of optimisation steps.
        lr: The learning rate.
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    batch = batch_of(samples)
    model.train()
    for _ in range(steps):
        loss = model.compute_loss(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def trained_model() -> ToyTSLM:
    """Creates a toy model whose weights differ from those of a new one.

    Returns:
        The model, after one step of training on a few samples of every task.
    """
    model = ToyTSLM()
    samples = [
        sample
        for dataset_class in SYNTHETIC_DATASETS
        for sample in generate(dataset_class, split="train-1", n_samples=4)
    ]
    fit(model, samples, steps=1)
    return model


def run_watcher(store: Store, lease: float | None = None, prune: bool = False) -> Watcher:
    """Runs a watcher with two workers until nothing is in flight.

    Args:
        store: The store to watch.
        lease: The seconds after which the workers take a silent claim over.
        prune: Whether to delete the weights that no name points at.

    Returns:
        The watcher, after it has stopped.
    """
    backend = ThreadBackend(lease=lease)
    watcher = Watcher(store, backend, max_workers=2, prune=prune)
    watcher.watch(poll=0.1, until_idle=0)
    backend.join()
    return watcher


def call_while_watching(store: Store, call: Callable[[], None], timeout: float = 60.0) -> None:
    """Runs a call that waits for a watcher, while a watcher works on the store.

    The call runs in a thread of its own, because it only returns once the
    watcher has done its part.

    Args:
        store: The store to watch.
        call: The call that waits for the watcher.
        timeout: The seconds after which the call counts as stuck.

    Raises:
        TimeoutError: If the call has not returned in time.
        Exception: Whatever the call raised.
    """
    errors: list[Exception] = []

    def _call() -> None:
        try:
            call()
        except Exception as error:
            errors.append(error)

    waiting = threading.Thread(target=_call, daemon=True)
    waiting.start()
    backend = ThreadBackend()
    watcher = Watcher(store, backend, max_workers=2)
    deadline = time.time() + timeout
    while waiting.is_alive():
        if time.time() > deadline:
            raise TimeoutError(f"the call was still waiting after {timeout} seconds")
        watcher.tick()
        time.sleep(0.1)

    backend.join()
    if errors:
        raise errors[0]


def run_worker(store: Store, *options: str) -> subprocess.CompletedProcess[bytes]:
    """Runs one worker process until it leaves.

    Args:
        store: The store the worker works on.
        options: The command-line options of the worker.

    Returns:
        The finished process.
    """
    command = [sys.executable, "-m", "tslm_eval", "--store", str(store.root), "worker", *options]
    return subprocess.run(command, capture_output=True, check=False)


def age_file(store: Store, seconds: float, *parts: str) -> None:
    """Makes a file of the store look as if it was last written some time ago.

    Args:
        store: The store that holds the file.
        seconds: How long ago the file should seem to have been written.
        parts: The names of the folders and of the file, from the root down.
    """
    written = time.time() - seconds
    os.utime(store.path(*parts), (written, written))
