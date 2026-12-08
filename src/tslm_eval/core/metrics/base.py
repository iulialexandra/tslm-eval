"""Base class for scorers."""

import abc
from typing import Any, ClassVar, Mapping, Sequence

from tslm_eval.core.data.datasets.typings import Sample
from tslm_eval.core.data.segments import Segment
from tslm_eval.core.metrics.typings import Record, Score


class Scorer(abc.ABC):
    """Base class of a scorer: one reply in, one score between 0 and 1 out.

    There is one scorer per task type. It also knows the extra numbers that
    make sense for a group of records of its task, such as a hit rate, and how
    an answer of its task is best shown in one cell of a report.
    """

    extra_names: ClassVar[tuple[str, ...]] = ()
    """The names of the extra numbers of the task, in the order a report shows them."""

    @abc.abstractmethod
    def score(self, sample: Sample, reply: Sequence[Segment]) -> Score:
        """Scores one well-formed reply against the reference answer of its sample.

        Args:
            sample: The sample, with its prompt and its reference answer.
            reply: The reply of the model, which is a valid sequence of segments.

        Returns:
            The score of the reply.
        """
        raise NotImplementedError

    def extras(self, records: Sequence[Record]) -> dict[str, Any]:
        """Computes the extra numbers for a non-empty group of records of this task.

        An unreadable reply counts as a miss in a number that is a share of
        the records, such as an accuracy. A number that only exists for a
        readable reply, such as an error, is averaged over the readable ones.

        Args:
            records: The records of the group.

        Returns:
            The extra numbers by the names in `extra_names`. Empty unless a
            subclass defines some.
        """
        return {}

    def describe_target(self, target: Mapping[str, Any]) -> str:
        """Describes a reference answer in a few words, for one cell of a report.

        Args:
            target: The reference answer of a sample.

        Returns:
            The expected short answer, unless a subclass shows something else.
        """
        return str(target.get("text", ""))

    def describe_prediction(self, record: Record) -> str:
        """Describes the answer of the model in a few words, for one cell of a report.

        Args:
            record: The record of a reply that could be read.

        Returns:
            The short answer that was read out of the reply, unless a subclass
            shows something else.
        """
        predicted = record["predicted"] or {}
        return str(predicted.get("text", ""))


def unreadable() -> Score:
    """Creates the score of a reply that could not be read.

    A reply that cannot be read is not skipped. It scores 0, because a
    language model that answers in the wrong format has failed the task.

    Returns:
        A score of 0 that is marked as not readable.
    """
    return {"score": 0.0, "ok": False, "detail": {}, "predicted": None}


def share(records: Sequence[Record], field: str) -> float:
    """Computes the share of records whose detail field is set to one.

    Args:
        records: The records of the group, which must not be empty.
        field: The name of a 0/1 field in the detail of a score.

    Returns:
        The mean of the field over all records, rounded to four decimals.
        A record without the field, such as an unreadable reply, counts as 0.
    """
    return round(sum(record["detail"].get(field, 0) for record in records) / len(records), 4)
