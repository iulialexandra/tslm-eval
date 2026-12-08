"""Tests of the backend that runs workers as jobs on a SkyPilot cluster.

The SkyPilot package is replaced by an object that writes down what it is
asked. The tests therefore need SkyPilot to be installed, but no cluster.
"""

from typing import Any

import pytest

from tslm_eval.core.backends import BackendError
from tslm_eval.core.storage import Store

skypilot = pytest.importorskip("tslm_eval.core.backends.skypilot")


class _FakeSky:
    """Stands in for the SkyPilot package and writes down the calls it gets.

    A call that would hand back a request hands back its result right away,
    and `get` passes it through.
    """

    def __init__(
        self,
        up: bool = False,
        setup_exit_code: int = 0,
        job_names: tuple[str, ...] = (),
        error: Exception | None = None,
    ) -> None:
        """Initializes the stand-in.

        Args:
            up: Whether the pool cluster is up.
            setup_exit_code: The exit code of the job that sets the pool up.
            job_names: The names of the unfinished jobs in the queue of the pool.
            error: What asking for the status of the pool raises, if anything.
        """
        self.Task = skypilot.sky.Task
        self.ClusterStatus = skypilot.sky.ClusterStatus
        self.calls: list[str] = []
        self.worker_envs: list[dict[str, str]] = []
        self._up = up
        self._setup_exit_code = setup_exit_code
        self._job_names = job_names
        self._error = error

    def status(self, cluster_names: list[str]) -> list[dict[str, Any]]:
        self.calls.append("status")
        if self._error is not None:
            raise self._error
        return [{"status": self.ClusterStatus.UP}] if self._up else []

    def queue(self, cluster_name: str, skip_finished: bool) -> list[dict[str, Any]]:
        self.calls.append("queue")
        return [
            {"job_id": number, "job_name": name}
            for number, name in enumerate(self._job_names, start=1)
        ]

    def launch(
        self, task: Any, cluster_name: str, idle_minutes_to_autostop: int, down: bool
    ) -> tuple[int, None]:
        self.calls.append("launch")
        self._up = True
        return 1, None

    def tail_logs(self, cluster_name: str, job_id: int | None, follow: bool) -> int:
        self.calls.append("tail_logs")
        return self._setup_exit_code

    def exec(self, task: Any, cluster_name: str) -> None:
        self.calls.append("exec")
        self.worker_envs.append(dict(task.envs))

    def down(self, cluster_name: str) -> None:
        self.calls.append("down")
        self._up = False

    def get(self, request: Any) -> Any:
        return request

    def stream_and_get(self, request: Any) -> Any:
        return request


def _backend_on(fake: _FakeSky, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Creates the backend with the stand-in in place of the SkyPilot package."""
    monkeypatch.setattr(skypilot, "sky", fake)
    return skypilot.SkyPilotBackend(sim_ms=5.0)


def test_slots_is_the_number_of_cpus_of_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that the pool of three nodes with two CPUs each has room for six workers."""
    assert _backend_on(_FakeSky(), monkeypatch).slots == 6


@pytest.mark.parametrize(
    ("resources", "slots"),
    [
        ({"cpus": 2}, 6),
        ({"cpus": "4+"}, 12),
        ({"cpus": 8, "accelerators": "H200:1"}, 3),
        ({"cpus": 8, "accelerators": "A100:4"}, 12),
        ({"cpus": 8, "accelerators": "T4"}, 3),
        ({"cpus": 8, "accelerators": {"H200": 2}}, 6),
    ],
    ids=[
        "CPUs",
        "CPUs as a lower bound",
        "one GPU",
        "four GPUs",
        "a GPU without a count",
        "mapping",
    ],
)
def test_pool_slots_counts_gpus_if_the_pool_has_them_and_cpus_otherwise(
    resources: dict[str, Any], slots: int
) -> None:
    """Tests that a worker needs one GPU on a GPU pool and one CPU on a CPU pool."""
    assert skypilot.pool_slots({"num_nodes": 3, "resources": resources}) == slots


def test_active_when_the_pool_is_not_up_is_zero_and_asks_for_no_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that a pool that removed itself is not an error."""
    fake = _FakeSky(up=False)
    assert _backend_on(fake, monkeypatch).active() == 0
    assert fake.calls == ["status"]


def test_active_counts_the_worker_jobs_in_the_queue_of_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that the job that set the pool up is not counted as a worker."""
    fake = _FakeSky(up=True, job_names=("eval-pool", "eval-worker", "eval-worker"))
    assert _backend_on(fake, monkeypatch).active() == 2


def test_start_when_the_pool_is_up_only_submits_the_workers(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that every worker is one job, with the settings of the backend."""
    fake = _FakeSky(up=True)
    _backend_on(fake, monkeypatch).start(3, store)

    assert fake.calls == ["status", "queue", "exec", "exec", "exec"]
    assert fake.worker_envs == [{"SIM_MS": "5.0", "IDLE_EXIT": "15.0"}] * 3


def test_start_when_another_watcher_left_the_pool_in_its_setup_waits_for_the_setup(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that a watcher that is started again submits no worker to a pool in its setup.

    The queue is looked at the first time only, so the later starts cost no
    extra call into SkyPilot.
    """
    fake = _FakeSky(up=True, job_names=("eval-pool",))
    backend = _backend_on(fake, monkeypatch)

    backend.start(2, store)
    assert fake.calls == ["status", "queue", "tail_logs", "exec", "exec"]

    backend.start(1, store)
    assert fake.calls[5:] == ["status", "exec"]


def test_start_when_the_pool_is_not_up_waits_for_its_setup_before_it_submits_workers(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that no worker is submitted to nodes where the package is not installed yet."""
    fake = _FakeSky(up=False)
    _backend_on(fake, monkeypatch).start(2, store)
    assert fake.calls == ["status", "launch", "tail_logs", "exec", "exec"]


def test_start_when_the_setup_of_the_pool_fails_removes_the_pool_and_raises(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that a setup that failed is not an error that the watcher retries."""
    fake = _FakeSky(up=False, setup_exit_code=1)
    backend = _backend_on(fake, monkeypatch)

    with pytest.raises(RuntimeError, match="setup of the pool 'eval-pool' failed") as raised:
        backend.start(2, store)
    assert not isinstance(raised.value, BackendError)
    assert fake.calls == ["status", "launch", "tail_logs", "down"]


def test_active_when_skypilot_raises_reports_a_backend_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that whatever SkyPilot raises reaches the watcher as an error it retries."""
    fake = _FakeSky(error=ConnectionError("the API server is not reachable"))
    with pytest.raises(BackendError, match="not reachable"):
        _backend_on(fake, monkeypatch).active()
