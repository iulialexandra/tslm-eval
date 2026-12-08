"""Main interface class."""

import time
from pathlib import Path

from tslm_eval.core import reporting
from tslm_eval.core.backends import Backend, LocalBackend
from tslm_eval.core.data.dataloaders import DataLoader
from tslm_eval.core.data.datasets import write_dataset
from tslm_eval.core.evaluation import Watcher, Worker, load_suite, submit_request
from tslm_eval.core.models import BaseModel
from tslm_eval.core.models.wrappers import load_model_weights
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.timeseries import ToyTrainer, ToyTSLM
from tslm_eval.timeseries.data.datasets import SyntheticDataset

WAIT_POLL_SECONDS = 0.5
"""The seconds between two looks at the store while waiting for scores."""

WATCHER_HINT_SECONDS = 10
"""The seconds after which a waiting command says that no watcher seems to run."""


class Interface:
    """A high-level interface to the evaluation system, with one method per command.

    There is one watcher. Every other command only reads the store or leaves
    a request in it. The commands print their result.

    The command line is built from this class. A parameter that is an object,
    such as a model or a backend, is given by its class path and its
    arguments, on the command line or in a configuration file.
    """

    def __init__(self, store: str | None = None) -> None:
        """Initializes the interface.

        Args:
            store: The folder of the artifact store. Defaults to the value of
                the environment variable `TSLM_EVAL_STORE`, and to `./store`
                if that is not set.
        """
        self._store = Store(store)
        self._registry = ModelRegistry(self._store)

    def prepare(self, datasets: list[SyntheticDataset]) -> None:
        """Writes benchmark datasets into the store, where an existing split of a version is kept.

        Args:
            datasets: The datasets to write, each with its version, its split
                and its number of samples.
        """
        for dataset in datasets:
            dataset.setup()
            meta = write_dataset(
                self._store, dataset.reference, dataset.task, dataset.samples, split=dataset.split
            )
            print(
                f"dataset  {meta.dataset} ({meta.split}): {meta.n} samples, "
                f"sha256 {meta.sha256[:12]}..."
            )

    def register(
        self, model: BaseModel, run: str, step: int = 0, checkpoint: str | None = None
    ) -> None:
        """Puts a model into the registry, with the weights of a file if one is given.

        Args:
            model: The model to register.
            run: The name of the training run the checkpoint belongs to.
            step: The step of the training run.
            checkpoint: The path of a file that holds the weights of the model
                as a `state_dict`. Defaults to the weights the model is built with.
        """
        info = {}
        if checkpoint is not None:
            load_model_weights(model, Path(checkpoint).read_bytes())
            info = {"source": checkpoint}
        print(self._registry.register(run, step, model, info=info))

    def train(self, trainer: ToyTrainer | None = None, model: ToyTSLM | None = None) -> None:
        """Runs the toy training job, which saves checkpoints and asks for evaluations.

        Args:
            trainer: The training loop, with the name of the training run and
                the number of epochs. Defaults to a trainer with its own defaults.
            model: The model to train. Defaults to a new toy model.
        """
        (trainer or ToyTrainer()).fit(model or ToyTSLM(), self._store)

    def submit(self, model: str, suite: str, promote: bool = False, wait: bool = False) -> None:
        """Asks for an evaluation, which the watcher picks up.

        A model that is not registered and a suite file that is missing or not
        valid fail here, and not later in the watcher. The reference is turned
        into an identifier once, so a name that moves while the evaluation
        runs cannot change what is evaluated or what is shown.

        Args:
            model: The checkpoint to evaluate, as an identifier or as a
                reference such as `run@best`, `run@latest` or `run@step-4`.
            suite: The name of a suite such as `full`, or the path of a suite file.
            promote: Whether the result may move the name `best` of the training run.
            wait: Whether to wait for the scores and print them.
        """
        model_id = self._registry.resolve(model)
        loaded_suite = load_suite(suite)
        request = submit_request(self._store, model_id, suite, asked_for=model, promote=promote)
        print(f"asked for {model_id} on suite '{loaded_suite.name}'")

        if wait:
            self._wait(request, layout.run_identifier(model_id, loaded_suite.identifier))
            print()
            print(reporting.trace(self._store, model_id, loaded_suite.name))

    def watch(
        self,
        backend: Backend | None = None,
        workers: int | None = None,
        until_idle: float | None = None,
        prune: bool = False,
    ) -> None:
        """Plans requests, keeps workers running and closes finished runs.

        Args:
            backend: Where the workers run. Defaults to processes on this machine.
            workers: The largest number of workers to run at once. Defaults to
                as many as fit on the backend, and is never more than that.
            until_idle: Stops once there has been nothing to do and nothing in
                flight for this many seconds. Defaults to never stopping.
            prune: Whether to delete the weights of the checkpoints that have
                lost against `best`.
        """
        watcher = Watcher(
            self._store,
            backend or LocalBackend(),
            registry=self._registry,
            max_workers=workers,
            prune=prune,
        )
        watcher.watch(until_idle=until_idle)

    def worker(
        self,
        dataloader: DataLoader = DataLoader(),
        device: str | None = None,
        idle_exit: float = 5.0,
        lease: float | None = None,
        sim_ms: float = 0.0,
        crash_after: int | None = None,
    ) -> None:
        """Runs units until there is nothing left to take. A backend starts this command.

        Args:
            dataloader: How the samples of a unit are put into batches.
            device: The device to run the models on. Defaults to `cuda` if a
                GPU is available, and to `cpu` otherwise.
            idle_exit: The seconds without a unit to take after which the worker leaves.
            lease: The seconds after which a silent claim counts as abandoned.
                Defaults to the lease of the system.
            sim_ms: The milliseconds per sample to pretend the model needs.
            crash_after: Makes the worker die while it holds its n-th unit, to
                show that another worker takes the unit over.
        """
        Worker(
            self._store,
            registry=self._registry,
            dataloader=dataloader,
            device=device,
            idle_exit=idle_exit,
            lease=lease,
            sim_ms=sim_ms,
            crash_after=crash_after,
        ).work()

    def status(self) -> None:
        """Shows the requests, the queue and the runs."""
        print(reporting.status(self._existing_store()))

    def models(self, run: str | None = None) -> None:
        """Shows the model registry.

        Args:
            run: The training run to show. Defaults to all training runs.
        """
        print(reporting.models(self._existing_store(), run))

    def scores(self, run: str = "demo", suite: str = "smoke") -> None:
        """Shows every checkpoint of a training run on one suite.

        Args:
            run: The name of the training run.
            suite: The name of the suite, or the path of its file.
        """
        print(reporting.scores(self._existing_store(), run, _suite_name(suite)))

    def trace(
        self,
        model: str,
        suite: str = "smoke",
        benchmark: str | None = None,
        by: str | None = None,
        worst: int = 5,
    ) -> None:
        """Goes from a score to its slices and its worst samples.

        Args:
            model: The checkpoint, as an identifier or as a reference.
            suite: The name of the suite, or the path of its file.
            benchmark: The benchmark to look into. Defaults to the overview.
            by: A tag, or `tag=value` to list only the samples of that slice.
            worst: The number of lowest-scoring samples to list.
        """
        store = self._existing_store()
        print(reporting.trace(store, model, _suite_name(suite), benchmark, by, worst))

    def sample(self, model: str, benchmark: str, sample_id: str, suite: str = "smoke") -> None:
        """Shows one raw sample, the reply to it and where both are stored.

        Args:
            model: The checkpoint, as an identifier or as a reference.
            benchmark: The name of the benchmark.
            sample_id: The identifier of the sample.
            suite: The name of the suite, or the path of its file.
        """
        store = self._existing_store()
        print(reporting.sample(store, model, _suite_name(suite), benchmark, sample_id))

    def diff(self, model_a: str, model_b: str, benchmark: str, suite: str = "smoke") -> None:
        """Compares two checkpoints on the same samples.

        Args:
            model_a: The first checkpoint, as an identifier or as a reference.
            model_b: The second checkpoint, as an identifier or as a reference.
            benchmark: The name of the benchmark.
            suite: The name of the suite, or the path of its file.
        """
        store = self._existing_store()
        print(reporting.diff(store, model_a, model_b, _suite_name(suite), benchmark))

    def pin(self, model: str, name: str) -> None:
        """Gives a checkpoint a name, which also protects it from pruning.

        Args:
            model: The checkpoint, as an identifier or as a reference.
            name: The name to give it.
        """
        model_id = self._registry.resolve(model)
        meta = self._registry.meta(model_id)
        self._registry.set_alias(meta.run, name, model_id)
        note = (
            "  (its weights were pruned before, only its results are kept)" if meta.pruned else ""
        )
        print(f"{name} -> {model_id}{note}")

    def reset(self, yes: bool = False) -> None:
        """Empties the store, to start a demonstration from scratch.

        Only the folders this package creates are deleted, and only inside the store.

        Args:
            yes: Whether to really delete. Without it the command only says what it would do.
        """
        folders = [folder for folder in layout.FOLDERS if self._store.exists(folder)]
        if not yes:
            listed = ", ".join(folders) or "nothing"
            print(f"would delete {listed} in {self._store.root}; add --yes true to do it")
            return

        for folder in folders:
            self._store.remove_folder(folder)
        print(f"emptied {self._store.root}")

    def _wait(self, request: str, run_id: str) -> None:
        """Blocks until the watcher has finished the run that a request asked for.

        The watcher writes the plan of a run, or the reason why it set the
        request aside, before it removes the request file. Once the file is
        gone, one of the two is therefore there.

        Raises:
            ValueError: If the watcher could not plan the request and set it aside.
            LookupError: If the run was closed as failed, so there are no
                scores to show, or if the watcher planned another run than
                this command expects.
        """
        started = time.time()
        hinted = False
        while True:
            if not self._store.exists(layout.REQUESTS, request):
                if self._store.exists(layout.RUNS, run_id, layout.SCORES):
                    return
                self._check_planned(request, run_id)
            elif not hinted and time.time() - started > WATCHER_HINT_SECONDS:
                print(
                    "no watcher has picked the request up yet. Start one with: tslm-eval watch",
                    flush=True,
                )
                hinted = True
            time.sleep(WAIT_POLL_SECONDS)

    def _check_planned(self, request: str, run_id: str) -> None:
        """Checks that the watcher turned a request into the run that is waited for.

        Raises:
            ValueError: If the watcher set the request aside.
            LookupError: If the run was closed as failed, or if the watcher
                planned another run. That happens when the watcher reads
                another version of the code or of the suite file than this
                command, because both are part of the identifier of a run.
        """
        if self._store.exists(layout.REQUESTS, layout.REJECTED, request):
            rejected = self._store.read_json(layout.REQUESTS, layout.REJECTED, request)
            raise ValueError(f"rejected: {rejected['error']}")
        if self._store.exists(layout.RUNS, run_id, layout.FAILED):
            raise LookupError(f"the run failed: see runs/{run_id}/failed.json")
        if not self._store.exists(layout.RUNS, run_id, layout.PLAN):
            raise LookupError(
                f"the watcher planned this request as another run than {run_id}. It reads "
                "another version of the code or of the suite file than this command. "
                "Start the watcher again and ask once more"
            )

    def _existing_store(self) -> Store:
        """Returns the store for a report, which has nothing to show without one.

        Raises:
            FileNotFoundError: If the folder of the store does not exist, for
                example because its path was mistyped.
        """
        if not self._store.root.is_dir():
            raise FileNotFoundError(
                f"there is no store at {self._store.root}. "
                "Name another one with --store or TSLM_EVAL_STORE"
            )
        return self._store


def _suite_name(suite: str) -> str:
    """Reads the name of a suite that is given as the path of its file.

    The reports find the runs of a suite by its name.
    """
    return load_suite(suite).name if Path(suite).is_file() else suite
