"""Units of work: their keys, their states and how a worker claims one.

A unit is one model on one range of samples of one dataset version. Its key is
a hash of exactly those things, which are what the replies of the model depend
on. The key is what makes results reusable: two runs that need the same unit
share it. How the replies are scored is not part of the key, so a changed
metric reuses every unit.

Workers do not talk to each other or to a coordinator. A worker takes a unit
by creating a claim file, which only one of them can do. While it works, it
refreshes the claim. If a worker dies, its claim stops being refreshed, and
after the lease the unit is free for a new claim.
"""

import time

from tslm_eval.core.evaluation.typings import UnitState
from tslm_eval.core.storage import Store, layout
from tslm_eval.core.utils.hashing import digest

MAX_TRIES = 3
"""A unit that was started this often and never finished is given up."""

LEASE = 60.0
"""The seconds without a heartbeat after which a claimed unit counts as abandoned.

The watcher and the planner always judge a unit by this value. A worker can be
given another one, which the tests use to see a takeover without waiting.
"""


def shards(n_samples: int, size: int) -> list[tuple[int, int]]:
    """Cuts a number of samples into consecutive ranges.

    Args:
        n_samples: The number of samples.
        size: The largest number of samples of a range.

    Returns:
        The ranges as pairs of the first index and the index after the last.
    """
    return [(start, min(start + size, n_samples)) for start in range(0, n_samples, size)]


def unit_key(model_id: str, dataset: str, split: str, start: int, stop: int) -> str:
    """Computes the key of a unit from what the unit computes.

    Args:
        model_id: The identifier of the checkpoint.
        dataset: The reference of the dataset version.
        split: The split of the dataset.
        start: The index of the first sample.
        stop: The index after the last sample.

    Returns:
        The key of the unit.
    """
    return digest(
        {"model_id": model_id, "dataset": dataset, "split": split, "start": start, "stop": stop}
    )


def unit_state(store: Store, key: str, lease: float | None = None) -> UnitState:
    """Reads the state of a unit from its files.

    Every attempt to run a unit leaves a numbered claim file. The newest one
    decides: if it was refreshed within the lease, a worker is on it. If not,
    the unit is free again, unless it has been started `MAX_TRIES` times.

    Args:
        store: The store that holds the unit.
        key: The key of the unit.
        lease: The seconds after which a silent claim counts as abandoned.
            Defaults to `LEASE`.

    Returns:
        The state of the unit.
    """
    state, _ = _inspect(store, key, lease)
    return state


def claim(store: Store, key: str, worker: str, lease: float | None = None) -> str | None:
    """Tries to become the one worker that runs a unit.

    A claim is a numbered file, `claim-000.json` for the first attempt.
    Creating a file that must not exist yet succeeds for exactly one process,
    so two workers can never hold the same claim. A claim is never passed on.
    If its owner stops refreshing it for longer than the lease, the unit is
    free again, and the next attempt is the next number, which again only one
    worker can create.

    Args:
        store: The store that holds the unit.
        key: The key of the unit.
        worker: The name of the worker that wants the unit.
        lease: The seconds after which a silent claim counts as abandoned.
            Defaults to `LEASE`.

    Returns:
        The name of the claim file if this worker got the unit, else `None`.
    """
    state, claims = _inspect(store, key, lease)
    if state != "waiting":
        return None

    attempt = layout.claim_attempt(claims[-1]) + 1 if claims else 0
    mine = layout.claim_name(attempt)
    created = store.create_exclusive({"worker": worker, "at": time.time()}, layout.UNITS, key, mine)
    return mine if created else None


def reset(store: Store, key: str) -> None:
    """Gives a unit a fresh start by removing the claims and the error of its earlier attempts.

    Args:
        store: The store that holds the unit.
        key: The key of the unit.
    """
    for name in store.names(layout.UNITS, key):
        if name.startswith(layout.CLAIM_PREFIX) or name == layout.ERROR:
            store.remove(layout.UNITS, key, name)


def reopen(store: Store, key: str) -> None:
    """Makes a finished unit a waiting one again, because its result cannot be used.

    Args:
        store: The store that holds the unit.
        key: The key of the unit.
    """
    store.remove(layout.UNITS, key, layout.DONE)
    reset(store, key)


def _inspect(store: Store, key: str, lease: float | None) -> tuple[UnitState, list[str]]:
    """Reads the state and the claim files of a unit from one listing of its folder.

    The state and the claims have to come from the same listing. A worker that
    decided on one listing and numbered its claim from a later one could take
    a unit that another worker took in between.
    """
    lease = LEASE if lease is None else lease
    names = store.names(layout.UNITS, key)
    claims = [name for name in names if name.startswith(layout.CLAIM_PREFIX)]
    if layout.DONE in names:
        return "done", claims

    if claims:
        age = store.age(layout.UNITS, key, claims[-1])
        if age is not None and age <= lease:
            return "running", claims
        if len(claims) >= MAX_TRIES:
            return "failed", claims

    return "waiting", claims
