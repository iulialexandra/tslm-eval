"""Shared configuration and fixtures for unit tests."""

from pathlib import Path

import pytest

from tests.tslm_eval import _utils
from tslm_eval.core.evaluation import Planner
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store
from tslm_eval.timeseries import Baseline


@pytest.fixture
def empty_store(tmp_path: Path) -> Store:
    """Provides a store that holds nothing yet."""
    return Store(tmp_path / "store")


@pytest.fixture
def store(empty_store: Store) -> Store:
    """Provides a store that holds a small version of every benchmark dataset."""
    _utils.write_datasets(empty_store)
    return empty_store


@pytest.fixture
def registry(store: Store) -> ModelRegistry:
    """Provides the model registry of the test store."""
    return ModelRegistry(store)


@pytest.fixture
def planner(store: Store, registry: ModelRegistry) -> Planner:
    """Provides the planner of the test store."""
    return Planner(store, registry)


@pytest.fixture
def baseline_id(registry: ModelRegistry) -> str:
    """Registers the baseline model and provides its identifier."""
    return registry.register("baseline", 0, Baseline())
