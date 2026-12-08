"""Extraction of the final answer from a reply."""

import re
from typing import Sequence

from tslm_eval.core.data.segments import Segment, all_text

ANSWER_PATTERN = r"answer:\s*([^\n.]*)"
"""Matches what follows an `Answer:` marker, up to the end of the sentence or line."""


def extract_answer(reply: Sequence[Segment]) -> str | None:
    """Extracts the text after the last `Answer:` marker of a reply.

    OpenTSLM's own evaluation code finds the final answer in the same way
    (`extract_answer` in `evaluation/opentslm/parse_predictions.py`), so a
    reply may reason at length before it answers.

    Args:
        reply: The segments of the reply.

    Returns:
        The answer in lower case, or `None` if the reply has no marker.

    Examples:
        >>> extract_answer([{"type": "text", "text": "It has flat tops. Answer: Square"}])
        'square'
    """
    found = re.findall(ANSWER_PATTERN, all_text(reply), flags=re.IGNORECASE)
    return found[-1].strip().lower() if found else None
