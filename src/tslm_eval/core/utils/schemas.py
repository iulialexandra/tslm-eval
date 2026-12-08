"""Base class of the records that are stored as JSON files."""

import dataclasses
from typing import Any, Mapping

from typing_extensions import Self


@dataclasses.dataclass(frozen=True)
class Schema:
    """A record that goes to a JSON file and back.

    A file holds exactly the fields of its record. An optional field that is
    not set is left out of the file, so a file only says what is known.
    """

    def to_dict(self) -> dict[str, Any]:
        """Converts the record into a JSON-serialisable dictionary.

        Returns:
            The fields of the record, without the optional fields that are `None`.
        """
        return {key: value for key, value in dataclasses.asdict(self).items() if value is not None}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Creates the record from the content of its JSON file.

        Args:
            data: The fields of the record. Keys that the record does not have are ignored.

        Returns:
            The record.
        """
        names = {field.name for field in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in names})
