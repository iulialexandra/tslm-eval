"""Base class for the backends that run workers."""

import abc
from typing import ClassVar

from tslm_eval.core.storage import Store


class BackendError(RuntimeError):
    """Raised when a backend cannot count or start workers right now."""


class Backend(abc.ABC):
    """Base class of a backend, which decides where the workers run.

    A backend says how many workers fit, how many it has running, and starts
    more. The watcher needs nothing else from it. A backend is described in a
    configuration file, by its class path and its arguments.
    """

    name: ClassVar[str]
    """The name of the backend, as the watcher prints it."""

    slots: int
    """The number of workers that fit on the backend at once."""

    @abc.abstractmethod
    def active(self) -> int:
        """Counts the workers that are pending or running.

        Returns:
            The number of workers.

        Raises:
            BackendError: If the workers cannot be counted right now.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def start(self, n_workers: int, store: Store) -> None:
        """Starts more workers.

        Args:
            n_workers: The number of workers to start.
            store: The store the workers take their units from.

        Raises:
            BackendError: If the workers cannot be started right now.
        """
        raise NotImplementedError
