"""Time-series datasets API."""

from tslm_eval.timeseries.data.datasets.anomaly import AnomalyDataset
from tslm_eval.timeseries.data.datasets.base import SyntheticDataset
from tslm_eval.timeseries.data.datasets.forecast import ForecastDataset
from tslm_eval.timeseries.data.datasets.localize import LocalizeDataset
from tslm_eval.timeseries.data.datasets.shapes import ShapesDataset
from tslm_eval.timeseries.data.datasets.signal_qa import SignalQADataset

SYNTHETIC_DATASETS: tuple[type[SyntheticDataset], ...] = (
    ForecastDataset,
    ShapesDataset,
    AnomalyDataset,
    LocalizeDataset,
    SignalQADataset,
)
"""The classes of the generated benchmark datasets, one per task type."""

__all__ = [
    "AnomalyDataset",
    "ForecastDataset",
    "LocalizeDataset",
    "ShapesDataset",
    "SignalQADataset",
    "SYNTHETIC_DATASETS",
    "SyntheticDataset",
]
