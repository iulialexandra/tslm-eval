"""Registry for classes and callables."""

from typing import Callable, Generic, TypeVar, cast

ItemType = TypeVar("ItemType")
"""The type of the items a registry holds."""

DecoratedType = TypeVar("DecoratedType")
"""The exact type of an item that the decorator registers and hands back."""


class Registry(Generic[ItemType]):
    """A registry to store and access items by a unique key.

    The core package looks things up by name, for example the scorer of the
    task type `forecasting`. The packages that provide those classes register
    them here, so the core never has to import them.
    """

    def __init__(self) -> None:
        """Initializes an empty registry."""
        self._items: dict[str, ItemType] = {}

    def register(self, key: str, /) -> Callable[[DecoratedType], DecoratedType]:
        """A decorator to register an item under a unique key.

        The decorator hands the item back with its exact type, so a decorated
        class keeps its own methods for the type checker.

        Args:
            key: The key to register the item under.

        Returns:
            A decorator that registers the item and returns it unchanged.
        """

        def wrapper(item: DecoratedType) -> DecoratedType:
            if key in self._items:
                raise ValueError(f"Entry {key!r} is already registered.")

            self._items[key] = cast(ItemType, item)
            return item

        return wrapper

    def get(self, key: str) -> ItemType:
        """Gets the item that is registered under a key.

        Args:
            key: The key of the item.

        Returns:
            The registered item.

        Raises:
            LookupError: If nothing is registered under the key.
        """
        if key not in self._items:
            raise LookupError(
                f"{key!r} is not registered; the registered entries are {self.entries()}"
            )

        return self._items[key]

    def entries(self) -> list[str]:
        """Lists the registered keys in the order of their registration."""
        return list(self._items)
