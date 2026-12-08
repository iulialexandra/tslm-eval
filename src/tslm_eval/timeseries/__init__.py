"""tslm-eval time-series API.

Importing this package registers its scorers with the core package, which
looks them up by task type.
"""

from tslm_eval.timeseries import constants, data, metrics, models, training
from tslm_eval.timeseries.data import SYNTHETIC_DATASETS
from tslm_eval.timeseries.models import Baseline, ToyTSLM
from tslm_eval.timeseries.training import ToyTrainer

__all__ = [
    "Baseline",
    "SYNTHETIC_DATASETS",
    "ToyTSLM",
    "ToyTrainer",
    "constants",
    "data",
    "metrics",
    "models",
    "training",
]
