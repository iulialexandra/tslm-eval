"""Tests of the units of work and of the claims on them."""

from multiprocessing import Pool
from multiprocessing.pool import Pool as ProcessPool

import pytest

from tests.tslm_eval import _utils
from tslm_eval.core.evaluation import units
from tslm_eval.core.metrics import scoring
from tslm_eval.core.storage import Store, layout

N_WORKERS = 8
"""The number of processes that race for the same unit."""

N_TRIALS = 25
"""The number of abandoned units that the processes race for."""


def _try_claim(arguments: tuple[str, str, str]) -> bool:
    """Tries to claim a unit from another process."""
    root, key, worker = arguments
    return units.claim(Store(root), key, worker, lease=60.0) is not None


def _race(store: Store, key: str, pool: ProcessPool) -> int:
    """Lets all processes of a pool try to claim the same unit at once.

    Returns:
        The number of processes that got the unit.
    """
    arguments = [(str(store.root), key, f"worker-{index}") for index in range(N_WORKERS)]
    return sum(pool.map(_try_claim, arguments))


def test_shards_cut_the_samples_into_consecutive_ranges() -> None:
    """Tests that the ranges cover every sample once and that the last one may be short."""
    assert units.shards(120, 50) == [(0, 50), (50, 100), (100, 120)]
    assert units.shards(0, 50) == []


def test_unit_key_depends_on_everything_the_unit_computes() -> None:
    """Tests that a change of the model, the data or the range changes the key."""
    key = units.unit_key("model", "synth/anomaly@1.0.0", "test", 0, 50)
    assert key == units.unit_key("model", "synth/anomaly@1.0.0", "test", 0, 50)
    assert key != units.unit_key("other", "synth/anomaly@1.0.0", "test", 0, 50)
    assert key != units.unit_key("model", "synth/anomaly@1.1.0", "test", 0, 50)
    assert key != units.unit_key("model", "synth/anomaly@1.0.0", "test", 50, 100)


def test_unit_key_with_a_new_scorer_version_stays_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that the replies of a model are found again after the scoring code has changed."""
    before = units.unit_key("model", "synth/anomaly@1.0.0", "test", 0, 50)
    monkeypatch.setattr(scoring, "SCORER_VERSION", "2")
    assert units.unit_key("model", "synth/anomaly@1.0.0", "test", 0, 50) == before


def test_claim_when_a_unit_is_free_succeeds_for_one_worker(store: Store) -> None:
    """Tests that of many workers that want a free unit exactly one gets it."""
    with Pool(N_WORKERS) as pool:
        assert _race(store, "free", pool) == 1


def test_claim_when_the_owner_is_silent_past_the_lease_takes_the_next_number(
    store: Store,
) -> None:
    """Tests that a unit is free again once its claim has not been refreshed for the lease."""
    assert units.claim(store, "unit", "first", lease=60.0) == "claim-000.json"
    assert units.claim(store, "unit", "second", lease=60.0) is None

    _utils.age_file(store, 120, layout.UNITS, "unit", "claim-000.json")
    assert units.claim(store, "unit", "second", lease=60.0) == "claim-001.json"
    assert units.unit_state(store, "unit") == "running"


def test_claim_when_a_unit_is_abandoned_succeeds_for_one_worker(store: Store) -> None:
    """Tests that of many workers that want an abandoned unit exactly one gets it."""
    with Pool(N_WORKERS) as pool:
        for trial in range(N_TRIALS):
            key = f"abandoned-{trial}"
            assert units.claim(store, key, "dead", lease=60.0)
            _utils.age_file(store, 120, layout.UNITS, key, "claim-000.json")
            winners = _race(store, key, pool)
            assert winners == 1, f"trial {trial}: {winners} workers took the same unit"


def test_claim_with_a_rival_between_the_listing_and_the_creation_fails(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that a claim that is numbered from an outdated listing cannot take a unit twice.

    The slow worker lists the folder of the unit, a rival claims the unit, and
    only then the slow worker creates its own claim. Both saw the same
    abandoned claim, so both want the same next number, and a file can be
    created only once.
    """
    assert units.claim(store, "unit", "dead", lease=60.0)
    _utils.age_file(store, 120, layout.UNITS, "unit", "claim-000.json")
    list_names = Store.names
    rival_claims: list[str | None] = []

    def names_then_a_rival(self: Store, *parts: str) -> list[str]:
        names = list_names(self, *parts)
        if not rival_claims:
            rival_claims.append(None)
            rival_claims[0] = units.claim(self, "unit", "rival", lease=60.0)
        return names

    monkeypatch.setattr(Store, "names", names_then_a_rival)

    assert units.claim(store, "unit", "slow", lease=60.0) is None
    assert rival_claims == ["claim-001.json"]


def test_unit_state_after_the_maximum_number_of_attempts_is_failed(store: Store) -> None:
    """Tests that a unit is given up after it was started three times without a result."""
    for attempt in range(units.MAX_TRIES):
        mine = units.claim(store, "unit", f"worker-{attempt}", lease=60.0)
        assert mine is not None
        assert mine == layout.claim_name(attempt)
        store.expire(layout.UNITS, "unit", mine)

    assert units.claim(store, "unit", "another", lease=60.0) is None
    assert units.unit_state(store, "unit") == "failed"


def test_reset_gives_a_failed_unit_a_fresh_start(store: Store) -> None:
    """Tests that a unit that was given up can be claimed again after a reset."""
    for attempt in range(units.MAX_TRIES):
        mine = units.claim(store, "unit", f"worker-{attempt}", lease=60.0)
        assert mine is not None
        store.expire(layout.UNITS, "unit", mine)

    units.reset(store, "unit")
    assert units.unit_state(store, "unit") == "waiting"
    assert units.claim(store, "unit", "again", lease=60.0) == "claim-000.json"


def test_unit_state_when_done_ignores_the_claims(store: Store) -> None:
    """Tests that a finished unit is done, whatever its claims look like."""
    assert units.claim(store, "unit", "worker", lease=60.0)
    store.write_json({}, layout.UNITS, "unit", layout.DONE)
    assert units.unit_state(store, "unit") == "done"
    assert units.claim(store, "unit", "other", lease=60.0) is None


def test_reopen_makes_a_finished_unit_wait_again(store: Store) -> None:
    """Tests that a unit whose result cannot be used starts again from its first attempt."""
    assert units.claim(store, "unit", "worker", lease=60.0)
    store.write_json({}, layout.UNITS, "unit", layout.DONE)

    units.reopen(store, "unit")
    assert units.unit_state(store, "unit") == "waiting"
    assert units.claim(store, "unit", "again", lease=60.0) == "claim-000.json"
