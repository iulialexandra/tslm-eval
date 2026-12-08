"""Temporal localization dataset: where is the unusual stretch?"""

import numpy as np
from typing_extensions import override

from tslm_eval.core.data.segments import series, text
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.data.datasets.base import SampleParts, SyntheticDataset, seasonal_wave

MARGIN = 8
"""The number of values at each end of a series that stay free of the stretch."""

WIDE_FROM = 16
"""The number of values from which a stretch is tagged as wide."""


class LocalizeDataset(SyntheticDataset):
    """Asks for the first and the last index of an unusual stretch.

    The stretch is either a burst of strong noise or a plateau, the frozen
    value of a stuck sensor.
    """

    name = "synth/localize"
    task = constants.LOCALIZATION

    @override
    def _sample(self, rng: np.random.Generator) -> SampleParts:
        kind = str(rng.choice(["burst", "plateau"]))
        width = int(rng.integers(8, 25))
        start = int(rng.integers(MARGIN, constants.LENGTH - width - MARGIN))
        values = seasonal_wave(rng, constants.LENGTH, 0.1)
        if kind == "burst":
            values[start : start + width] += rng.normal(0, 0.9, width)
        else:
            values[start : start + width] = values[start]

        prompt = [
            text("Reading of a temperature probe:"),
            series(values),
            text("Where is the anomalous region? Give the first and the last index."),
        ]
        meta = {"kind": kind, "width": "wide" if width >= WIDE_FROM else "narrow"}
        return prompt, {"interval": [start, start + width - 1]}, meta
