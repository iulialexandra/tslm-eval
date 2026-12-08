"""Question answering dataset: one question about two series."""

import numpy as np
from typing_extensions import override

from tslm_eval.core.data.segments import series, text
from tslm_eval.timeseries import constants
from tslm_eval.timeseries.data.datasets.base import SampleParts, SyntheticDataset

N_VALUES = 64
"""The number of values of each of the two series."""

QUESTIONS = {
    "higher average": "Which series has the higher average, the first or the second?",
    "noisier": "Which series is noisier, the first or the second?",
    "direction": "Do the two series move together or in opposite directions?",
}
"""The kinds of question and the sentence that asks each of them."""


class SignalQADataset(SyntheticDataset):
    """Asks which of two series has the higher average, which is noisier, or how they move.

    The reference answer is measured on what was drawn for the sample, and not
    taken from the settings it was drawn with. The average and the direction
    are measured on the two series as they are shown, and the noise on the
    noise that was added to each of them. A small gap can therefore go either
    way, and the answer still agrees with the data.
    """

    name = "synth/signal-qa"
    task = constants.QUESTION_ANSWERING

    @override
    def _sample(self, rng: np.random.Generator) -> SampleParts:
        question = str(rng.choice(list(QUESTIONS)))
        gap = str(rng.choice(["small", "large"]))
        base = np.sin(2 * np.pi * np.arange(N_VALUES) / rng.choice([16, 32]) + rng.uniform(0, 6.28))
        favoured = 0 if bool(rng.integers(0, 2)) else 1
        level, noise, sign = [0.0, 0.0], [0.15, 0.15], 1.0
        if question == "higher average":
            level[favoured] = 0.04 if gap == "small" else 1.5
        elif question == "noisier":
            noise[favoured] = 0.19 if gap == "small" else 0.8
        else:
            sign = 1.0 if favoured == 0 else -1.0
            noise = [1.5, 1.5] if gap == "small" else [0.15, 0.15]

        noise_a, noise_b = rng.normal(0, noise[0], N_VALUES), rng.normal(0, noise[1], N_VALUES)
        first = np.round(level[0] + base + noise_a, 4)
        second = np.round(level[1] + sign * base + noise_b, 4)

        if question == "higher average":
            answer = "first" if first.mean() > second.mean() else "second"
        elif question == "noisier":
            answer = "first" if noise_a.std() > noise_b.std() else "second"
        else:
            answer = "together" if np.corrcoef(first, second)[0, 1] > 0 else "opposite"

        prompt = [
            text("First series:"),
            series(first),
            text("Second series:"),
            series(second),
            text(QUESTIONS[question]),
        ]
        return prompt, {"text": answer}, {"question": question, "gap": gap}
