"""Reading the instruction of a prompt.

A real time-series language model understands the sentence that asks the
question. The stand-in models look for a keyword in it instead.
"""

from typing import Sequence

from tslm_eval.core.data.segments import Segment
from tslm_eval.timeseries import constants

TASK_KEYWORDS = {
    "forecast": constants.FORECASTING,
    "classify": constants.CLASSIFICATION,
    "is there an anomaly": constants.ANOMALY_DETECTION,
    "where": constants.LOCALIZATION,
}
"""The keyword of an instruction that gives away its task, checked in this order."""

QUESTION_KEYWORDS = ["average", "noisier", "together"]
"""The keyword that gives away each kind of question about two series."""

DIRECTION_QUESTION = 2
"""The index of the question whether two series move together."""


def read_task(prompt: Sequence[Segment]) -> str:
    """Finds out which task the instruction of a prompt asks for.

    Args:
        prompt: The segments of the prompt.

    Returns:
        The task type. A prompt without a known keyword is a question about series.
    """
    instruction = _instruction(prompt)
    for keyword, task in TASK_KEYWORDS.items():
        if keyword in instruction:
            return task
    return constants.QUESTION_ANSWERING


def read_question(prompt: Sequence[Segment]) -> int:
    """Finds out which kind of question about two series a prompt asks.

    Args:
        prompt: The segments of the prompt.

    Returns:
        The index of the question in `QUESTION_KEYWORDS`. A prompt without a
        known keyword counts as the question about the direction.
    """
    instruction = _instruction(prompt)
    for index, keyword in enumerate(QUESTION_KEYWORDS):
        if keyword in instruction:
            return index
    return DIRECTION_QUESTION


def answer_words(question: int) -> tuple[str, str]:
    """Names the two possible answers to a kind of question about two series.

    Args:
        question: The index of the question in `QUESTION_KEYWORDS`.

    Returns:
        The answer for the first series or for moving together, and the
        answer for the second series or for moving in opposite directions.
    """
    if question == DIRECTION_QUESTION:
        return ("together", "opposite")
    return ("first", "second")


def _instruction(prompt: Sequence[Segment]) -> str:
    """Returns the last piece of text of a prompt, in lower case."""
    texts = [segment["text"] for segment in prompt if segment["type"] == "text"]
    return texts[-1].lower()
