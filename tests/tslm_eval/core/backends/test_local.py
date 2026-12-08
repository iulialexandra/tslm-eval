"""Tests of the backend that runs workers as local processes."""

import time

from tslm_eval.core.backends import LocalBackend
from tslm_eval.core.storage import Store


def test_start_runs_workers_that_leave_when_the_queue_stays_empty(store: Store) -> None:
    """Tests that started workers are counted while they run and gone after they left."""
    backend = LocalBackend(idle_exit=0.5)
    assert backend.active() == 0
    assert backend.slots >= 1

    backend.start(2, store)
    assert backend.active() == 2

    deadline = time.time() + 60
    while backend.active() and time.time() < deadline:
        time.sleep(0.2)
    assert backend.active() == 0
