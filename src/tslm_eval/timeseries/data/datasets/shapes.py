"""Classification dataset: which of five shapes is this signal?"""

import numpy as np
from typing_extensions import override

from tslm_eval.core.data.segments import series, text
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.data.datasets.base import SampleParts, SyntheticDataset


class ShapesDataset(SyntheticDataset):
    """Asks for the shape of a noisy signal, out of five options."""

    name = "synth/shapes"
    task = constants.CLASSIFICATION

    @override
    def _sample(self, rng: np.random.Generator) -> SampleParts:
        shape = str(rng.choice(constants.SHAPES))
        noise = float(rng.choice([0.1, 0.6]))
        period = int(rng.choice([16, 24, 32]))
        phase = ((np.arange(constants.LENGTH) + rng.uniform(0, period)) % period) / period
        # Every shape is drawn for every sample. The random numbers a sample uses
        # then do not depend on its shape, which keeps the samples independent.
        clean = {
            "sine": np.sin(2 * np.pi * phase),
            "square": np.sign(np.sin(2 * np.pi * phase)),
            "sawtooth": 2 * phase - 1,
            "random walk": np.cumsum(rng.normal(0, 0.3, constants.LENGTH)),
            "noise": rng.normal(0, 1, constants.LENGTH),
        }[shape]
        values = rng.uniform(-5, 5) + rng.uniform(0.5, 3.0) * (
            clean + rng.normal(0, noise, constants.LENGTH)
        )

        options = ", ".join(constants.SHAPES)
        prompt = [
            text("Sensor trace:"),
            series(values),
            text(f"Classify the shape of this signal. Options: {options}."),
        ]
        meta = {"shape": shape, "noise": "high" if noise > 0.3 else "low"}
        return prompt, {"text": shape}, meta
