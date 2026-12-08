"""Tests of the base class of the stored records."""

import dataclasses

from tslm_eval.core.utils.schemas import Schema


@dataclasses.dataclass(frozen=True)
class _Example(Schema):
    """A record with one required and one optional field."""

    name: str
    note: str | None = None


def test_to_dict_with_an_unset_optional_field_leaves_it_out() -> None:
    """Tests that a file only says what is known."""
    assert _Example(name="a").to_dict() == {"name": "a"}
    assert _Example(name="a", note="b").to_dict() == {"name": "a", "note": "b"}


def test_from_dict_with_unknown_keys_ignores_them() -> None:
    """Tests that a record can be read from a file that holds more than its fields."""
    assert _Example.from_dict({"name": "a", "other": 1}) == _Example(name="a")
