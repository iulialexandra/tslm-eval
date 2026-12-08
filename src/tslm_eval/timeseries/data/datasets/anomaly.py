"""Anomaly detection dataset: is there a spike, a dip or a level shift?"""

import numpy as np
from typing_extensions import override

from tslm_eval.core.data.segments import series, text
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.data.datasets.base import SampleParts, SyntheticDataset, seasonal_wave

KINDS = ["none", "none", "none", "spike", "dip", "level shift"]
"""The kinds of anomaly to draw from. Half of the samples have none."""

JUMPS = {"small": 1.0, "large": 3.0}
"""The height of an anomaly of every size."""

MARGIN = 10
"""The number of values at each end of a series that stay free of anomalies."""


class AnomalyDataset(SyntheticDataset):
    """Asks whether a signal holds an anomaly, with a yes or a no as the answer."""

    name = "synth/anomaly"
    task = constants.ANOMALY_DETECTION

    @override
    def _sample(self, rng: np.random.Generator) -> SampleParts:
        kind = str(rng.choice(KINDS))
        size = str(rng.choice(["small", "large"]))
        values = seasonal_wave(rng, constants.LENGTH, 0.15)
        jump = JUMPS[size]
        position = int(rng.integers(MARGIN, constants.LENGTH - MARGIN))
        if kind == "spike":
            values[position] += jump
        elif kind == "dip":
            values[position] -= jump
        elif kind == "level shift":
            values[position:] += jump

        prompt = [
            text("Vibration of a pump, one value per second:"),
            series(values),
            text("Is there an anomaly in this signal? Answer yes or no."),
        ]
        answer = "no" if kind == "none" else "yes"
        meta = {"kind": kind, "size": size if kind != "none" else "-"}
        return prompt, {"text": answer}, meta
