"""Model wrappers API."""

from tslm_eval.core.models.wrappers._utils import dump_model_weights, load_model_weights
from tslm_eval.core.models.wrappers.base import BaseModel

__all__ = ["BaseModel", "dump_model_weights", "load_model_weights"]
