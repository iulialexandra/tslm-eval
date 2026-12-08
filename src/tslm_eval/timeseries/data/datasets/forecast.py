"""Forecasting dataset: a seasonal series with an optional trend."""

import numpy as np
from typing_extensions import override

from tslm_eval.core.data.segments import series, text
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.data.datasets.base import SampleParts, SyntheticDataset

SLOPES = {"rising": 0.03, "falling": -0.03, "flat": 0.0}
"""The change per time step that goes with every trend."""


class ForecastDataset(SyntheticDataset):
    """Asks for a forecast of the next values and for the trend in one word."""

    name = "synth/forecast"
    task = constants.FORECASTING

    @override
    def _sample(self, rng: np.random.Generator) -> SampleParts:
        period = int(rng.choice([12, 24, 48]))
        trend = str(rng.choice(constants.TRENDS))
        noise = float(rng.choice([0.05, 0.25]))
        steps = np.arange(constants.CONTEXT + constants.HORIZON)
        values = (
            rng.uniform(5, 50)
            + rng.uniform(0.5, 2.0) * np.sin(2 * np.pi * steps / period + rng.uniform(0, 6.28))
            + SLOPES[trend] * steps
            + rng.normal(0, noise, len(steps))
        )

        prompt = [
            text("This is the hourly load of a substation:"),
            series(values[: constants.CONTEXT]),
            text(
                f"Forecast the next {constants.HORIZON} values and say whether "
                "the level is rising, falling or flat."
            ),
        ]
        future = [round(float(value), 4) for value in values[constants.CONTEXT :]]
        meta = {"period": period, "trend": trend, "noise": "high" if noise > 0.1 else "low"}
        return prompt, {"series": future, "text": trend}, meta
