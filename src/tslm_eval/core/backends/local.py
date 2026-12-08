"""Workers as processes on this machine."""

import os
import subprocess
import sys

from typing_extensions import override

from tslm_eval.core.backends.base import Backend, BackendError
from tslm_eval.core.storage import Store


class LocalBackend(Backend):
    """Runs workers as processes on this machine, for the tests and for a first try.

    It only knows the workers it started itself, so a watcher that is started
    again starts a new set. The SkyPilot backend asks the cluster instead.
    """

    name = "local"

    def __init__(
        self, sim_ms: float = 0.0, idle_exit: float = 2.0, lease: float | None = None
    ) -> None:
        """Initializes the backend.

        Args:
            sim_ms: The milliseconds per sample the workers pretend the model needs.
            idle_exit: The seconds a worker waits for more work before it leaves.
            lease: The seconds after which the workers take a silent claim over.
                Defaults to the lease of the workers.
        """
        self._sim_ms = sim_ms
        self._idle_exit = idle_exit
        self._lease = lease
        self._processes: list[subprocess.Popen[bytes]] = []

        self.slots = os.cpu_count() or 4

    @override
    def active(self) -> int:
        self._processes = [process for process in self._processes if process.poll() is None]
        return len(self._processes)

    @override
    def start(self, n_workers: int, store: Store) -> None:
        command = self._worker_command(store)
        for _ in range(n_workers):
            self._processes.append(_start_process(command))

    def _worker_command(self, store: Store) -> list[str]:
        """Builds the command line of one worker."""
        command = [sys.executable, "-m", "tslm_eval", "--store", str(store.root), "worker"]
        command += ["--sim_ms", str(self._sim_ms), "--idle_exit", str(self._idle_exit)]
        if self._lease is not None:
            command += ["--lease", str(self._lease)]
        return command


def _start_process(command: list[str]) -> subprocess.Popen[bytes]:
    """Starts a process in a session of its own.

    Ctrl-C on the watcher then does not kill a worker in the middle of a unit.
    A worker leaves by itself when the queue stays empty.
    """
    try:
        return subprocess.Popen(command, start_new_session=True)
    except OSError as error:
        raise BackendError(f"could not start a worker process: {error}") from error
