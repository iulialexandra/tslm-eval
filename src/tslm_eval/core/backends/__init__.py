"""Backends API.

The SkyPilot backend is left out on purpose. It needs SkyPilot, which only the
machine that runs the watcher has to install.
"""

from tslm_eval.core.backends.base import Backend, BackendError
from tslm_eval.core.backends.local import LocalBackend

__all__ = ["Backend", "BackendError", "LocalBackend"]
