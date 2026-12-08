"""A toy training loop, which stands in for the real training setup."""

import time

import torch
from loguru import logger
from torch.utils import data as torch_data

from tslm_eval.core.data.dataloaders import DataLoader, TextSeriesBatch
from tslm_eval.core.data.datasets import Target
from tslm_eval.core.evaluation import submit_request
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store
from tslm_eval.timeseries.data.datasets import SYNTHETIC_DATASETS
from tslm_eval.timeseries.models.networks import ToyTSLM

TRAINING_DATA_VERSION = "1.0.0"
"""The version of the generated datasets that the training data is drawn from."""

TRAINING_PRIORITY = 1
"""The priority of the evaluations that training asks for. They run before manual ones."""

FAULTY_KIND = "dip"
"""The kind of anomaly that the injected labelling bug marks as no anomaly."""


class ToyTrainer:
    """Trains the toy model and asks for an evaluation of every checkpoint.

    What matters is the end of every epoch: the trainer saves a checkpoint to
    the registry and leaves a request to evaluate it. Both are small file
    writes that return at once, so training never waits for an evaluation and
    never runs evaluation code. A real training loop does the same two calls
    wherever it saves a checkpoint.
    """

    def __init__(
        self,
        run: str = "demo",
        epochs: int = 8,
        suite: str = "smoke",
        n_train: int = 200,
        steps_per_epoch: int = 10,
        learning_rate: float = 0.1,
        epoch_seconds: float = 0.0,
        fault_from: int | None = None,
    ) -> None:
        """Initializes the trainer.

        Args:
            run: The name of the training run.
            epochs: The number of epochs, each of which ends with a checkpoint.
            suite: The suite to evaluate every checkpoint on.
            n_train: The number of training samples per task and epoch.
            steps_per_epoch: The number of optimisation steps per epoch.
            learning_rate: The learning rate of the optimiser.
            epoch_seconds: The seconds an epoch pretends to take, as a real
                one does, so that evaluations can be seen to run while
                training carries on.
            fault_from: The epoch from which a labelling bug is injected: dips
                are labelled as no anomaly. Later checkpoints then get worse
                on one kind of sample, which gives the trace a real regression
                to find.
        """
        self._run = run
        self._epochs = epochs
        self._suite = suite
        self._n_train = n_train
        self._steps_per_epoch = steps_per_epoch
        self._learning_rate = learning_rate
        self._epoch_seconds = epoch_seconds
        self._fault_from = fault_from

    def fit(self, model: ToyTSLM, store: Store) -> None:
        """Trains the model, and saves and submits a checkpoint after every epoch.

        Args:
            model: The model to train.
            store: The store to save the checkpoints and the requests in.
        """
        registry = ModelRegistry(store)
        optimizer = torch.optim.SGD(model.parameters(), lr=self._learning_rate)
        for epoch in range(1, self._epochs + 1):
            self._train_epoch(model, optimizer, epoch)
            time.sleep(self._epoch_seconds)

            model_id = registry.register(
                self._run, epoch, model, info={"epochs": self._epochs, "n_train": self._n_train}
            )
            submit_request(
                store,
                model_id,
                self._suite,
                trigger="training",
                promote=True,
                priority=TRAINING_PRIORITY,
            )
            logger.info(
                f"epoch {epoch}/{self._epochs}: saved {model_id}, "
                f"asked for evaluation on '{self._suite}'"
            )

    def _train_epoch(self, model: ToyTSLM, optimizer: torch.optim.Optimizer, epoch: int) -> None:
        """Takes the optimisation steps of one epoch."""
        is_faulty = self._fault_from is not None and epoch >= self._fault_from
        dataloader = self._training_data(epoch)
        model.train()
        for _ in range(self._steps_per_epoch):
            for batch in dataloader:
                loss = model.compute_loss(_mislabel_dips(batch) if is_faulty else batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def _training_data(self, epoch: int) -> torch_data.DataLoader:
        """Generates fresh training samples of every task for one epoch.

        The model is tiny, so the samples of an epoch are loaded as one batch,
        and every optimisation step uses all of them.
        """
        datasets = [
            dataset_class(TRAINING_DATA_VERSION, split=f"train-{epoch}", n_samples=self._n_train)
            for dataset_class in SYNTHETIC_DATASETS
        ]
        for dataset in datasets:
            dataset.setup()
        return DataLoader(batch_size=self._n_train * len(datasets))(
            torch_data.ConcatDataset(datasets)
        )


def _mislabel_dips(batch: TextSeriesBatch) -> TextSeriesBatch:
    """Injects the labelling bug: every dip is labelled as no anomaly."""
    targets: list[Target] = [
        {"text": "no"} if metadata["tags"].get("kind") == FAULTY_KIND else target
        for target, metadata in zip(batch.targets, batch.metadata, strict=True)
    ]
    return batch._replace(targets=targets)
