"""Tests of the registry for classes and callables."""

import pytest

from tslm_eval.core.utils.registry import Registry


def test_register_as_a_decorator_returns_the_item_and_stores_it() -> None:
    """Tests that a registered class is handed back unchanged and can be looked up."""
    registry: Registry[type] = Registry()

    @registry.register("first")
    class First:
        pass

    assert registry.get("first") is First
    assert registry.entries() == ["first"]


def test_register_with_a_key_that_is_taken_raises() -> None:
    """Tests that a key can be registered only once."""
    registry: Registry[int] = Registry()
    registry.register("one")(1)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("one")(2)


def test_get_with_an_unknown_key_raises_and_names_the_entries() -> None:
    """Tests that the error of an unknown key lists what is registered."""
    registry: Registry[int] = Registry()
    registry.register("one")(1)
    with pytest.raises(LookupError, match="one"):
        registry.get("two")
