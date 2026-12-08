"""Registry of the scorers."""

from tslm_eval.core.metrics.base import Scorer
from tslm_eval.core.utils.registry import Registry

scorer_registry: Registry[type[Scorer]] = Registry()
"""The scorer classes by task type. A sample is scored by the scorer of its task."""
