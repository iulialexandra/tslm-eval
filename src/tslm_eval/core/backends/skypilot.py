"""Workers as jobs on a SkyPilot cluster.

This is the only module that imports SkyPilot, and only the machine that runs
the watcher needs it. It is therefore not part of the backends API and is
imported where it is used.
"""

import contextlib
from typing import Any, Iterator, Mapping

import sky
import yaml
from loguru import logger
from typing_extensions import override

from tslm_eval.core.backends.base import Backend, BackendError
from tslm_eval.core.storage import Store
from tslm_eval.core.utils import paths

POOL_TASK = paths.TASKS_DIR / "eval-pool.yaml"
"""The SkyPilot task that describes the pool of machines."""

WORKER_TASK = paths.TASKS_DIR / "eval-worker.yaml"
"""The SkyPilot task that describes one worker job."""

WORKER_JOB_NAME = "eval-worker"
"""The name of the worker jobs in the queue of the cluster."""


class SkyPilotBackend(Backend):
    """Runs workers as jobs on a SkyPilot cluster.

    The pool cluster is launched when it is first needed, and worker jobs are
    submitted to it, which SkyPilot spreads over the nodes of the pool.

    The pool is launched with autostop, so SkyPilot removes it after it has
    been idle for a while, and it is created again when the next request
    arrives. SkyPilot skips the removal once the boot time of the node reads
    differently than when the autostop was set. That happened here on a
    laptop, where the clock of the virtual machine is corrected often.

    `slots` is the number of GPUs in the pool, or the number of CPUs if the
    pool has no GPUs. SkyPilot's documentation says that its own queue holds a
    GPU job back until the GPUs it asks for are free. For CPU-only jobs it did
    not do that here: eight one-CPU jobs all started at once on the six-CPU
    pool. The watcher's limit is therefore what keeps the pool from being
    oversubscribed.
    """

    name = "skypilot"

    def __init__(
        self,
        cluster: str = "eval-pool",
        sim_ms: float = 0.0,
        worker_idle_exit: float = 15.0,
        idle_minutes: int = 10,
    ) -> None:
        """Initializes the backend.

        Args:
            cluster: The name of the SkyPilot cluster that runs the workers.
            sim_ms: The milliseconds per sample the workers pretend the model needs.
            worker_idle_exit: The seconds a worker waits for more work before
                it frees its CPU.
            idle_minutes: The minutes after which the idle pool removes itself.
        """
        self._cluster = cluster
        self._sim_ms = sim_ms
        self._worker_idle_exit = worker_idle_exit
        self._idle_minutes = idle_minutes
        self._set_up = False

        self.slots = pool_slots(yaml.safe_load(POOL_TASK.read_text()))

    @override
    def active(self) -> int:
        if not self._pool_is_up():
            return 0

        with _sky_errors():
            jobs = sky.get(sky.queue(self._cluster, skip_finished=True))
        return sum(1 for job in jobs if job["job_name"] == WORKER_JOB_NAME)

    @override
    def start(self, n_workers: int, store: Store) -> None:
        """Submits worker jobs to the pool, which is launched first if it is not up.

        All submissions are issued first, because each call returns at once.
        Then every one of them is awaited, until every job is in the queue of
        the cluster.

        Args:
            n_workers: The number of worker jobs to submit.
            store: Not used. The workers see the store under the path at which
                the task files mount it.

        Raises:
            BackendError: If SkyPilot cannot launch the pool or take the jobs
                right now.
            RuntimeError: If the setup of the pool failed.
        """
        self._ensure_pool()
        with _sky_errors():
            requests = [
                sky.exec(self._worker_task(), cluster_name=self._cluster) for _ in range(n_workers)
            ]
            for request in requests:
                sky.get(request)

    def _worker_task(self) -> sky.Task:
        """Builds the SkyPilot task of one worker job."""
        task = sky.Task.from_yaml(str(WORKER_TASK))
        task.update_envs({"SIM_MS": str(self._sim_ms), "IDLE_EXIT": str(self._worker_idle_exit)})
        return task

    def _pool_is_up(self) -> bool:
        """Asks SkyPilot whether the pool cluster is up."""
        with _sky_errors():
            found = sky.get(sky.status([self._cluster]))
        return bool(found) and found[0]["status"] == sky.ClusterStatus.UP

    def _ensure_pool(self) -> None:
        """Launches the pool cluster unless it is up, and waits until it is set up.

        SkyPilot runs the setup of a task as the first part of the job that it
        submits, and the launch returns as soon as that job is submitted.
        Worker jobs that are submitted right away would start on nodes where
        the package is not installed yet. The launch job is therefore awaited
        first.

        A pool that is up can still be in its setup, if another watcher
        launched it a moment ago and was stopped. The first time this backend
        meets a pool that it did not launch, it therefore waits for every job
        on it that is not a worker.

        Raises:
            RuntimeError: If the setup of the pool failed. The pool is removed
                first. The watcher does not catch this error, because a setup
                that failed once fails again, and every attempt would launch a
                cluster.
        """
        if self._pool_is_up():
            if not self._set_up:
                for job_id in self._other_jobs():
                    logger.info(f"SkyPilot cluster '{self._cluster}' is still being set up ...")
                    self._await_setup(job_id)
                self._set_up = True
            return

        task = sky.Task.from_yaml(str(POOL_TASK))
        task.workdir = str(paths.REPOSITORY_ROOT)
        logger.info(f"launching SkyPilot cluster '{self._cluster}' ...")
        with _sky_errors():
            job_id, _ = sky.stream_and_get(
                sky.launch(
                    task,
                    cluster_name=self._cluster,
                    idle_minutes_to_autostop=self._idle_minutes,
                    down=True,
                )
            )
        self._await_setup(job_id)
        self._set_up = True
        logger.info(f"SkyPilot cluster '{self._cluster}' is set up")

    def _other_jobs(self) -> list[int]:
        """Finds the unfinished jobs on the pool that are not workers."""
        with _sky_errors():
            jobs = sky.get(sky.queue(self._cluster, skip_finished=True))
        return [job["job_id"] for job in jobs if job["job_name"] != WORKER_JOB_NAME]

    def _await_setup(self, job_id: int | None) -> None:
        """Waits for the job that sets the pool up, and removes the pool if the job failed.

        Args:
            job_id: The number of the job. `None` stands for the newest job of
                the pool, which is how SkyPilot reads it.
        """
        with _sky_errors():
            exit_code = sky.tail_logs(self._cluster, job_id, follow=True)
            if exit_code != 0:
                sky.get(sky.down(self._cluster))

        if exit_code != 0:
            raise RuntimeError(
                f"the setup of the pool '{self._cluster}' failed with exit code {exit_code}, "
                "and the pool was removed. The lines above show the output of the setup."
            )


def pool_slots(pool: Mapping[str, Any]) -> int:
    """Counts the workers that fit on a pool at once.

    A worker needs one GPU if the pool has GPUs, and one CPU otherwise.

    Args:
        pool: The content of the task file of the pool.

    Returns:
        The number of GPUs of all nodes of the pool, or the number of CPUs if
        the nodes have no GPUs.
    """
    resources = pool["resources"]
    per_node = _accelerators(resources.get("accelerators")) or _whole_number(resources["cpus"])
    return int(pool.get("num_nodes", 1)) * per_node


def _accelerators(accelerators: Any) -> int:
    """Reads the number of GPUs per node, which SkyPilot writes as `H200:1` or `{H200: 1}`.

    Several kinds of GPU in a mapping are alternatives, so the first one counts.
    """
    if not accelerators:
        return 0
    if isinstance(accelerators, Mapping):
        return _whole_number(next(iter(accelerators.values())))
    return _whole_number(str(accelerators).partition(":")[2] or 1)


def _whole_number(value: Any) -> int:
    """Reads a count that SkyPilot also accepts as a lower bound, such as `2+`."""
    return int(float(str(value).rstrip("+")))


@contextlib.contextmanager
def _sky_errors() -> Iterator[None]:
    """Reports any failure of the calls into SkyPilot inside it as a backend error.

    SkyPilot raises many kinds of errors, from its own exceptions to network
    errors, and the set changes between versions. At this boundary they all
    mean the same thing to the watcher: the cluster cannot be used right now,
    so it asks again in its next round. This is why the catch is broad. Only
    calls into SkyPilot belong inside it, so that an error of this module
    itself is not mistaken for one of the cluster.
    """
    try:
        yield
    except Exception as error:
        raise BackendError(f"SkyPilot call failed: {error!r}") from error
