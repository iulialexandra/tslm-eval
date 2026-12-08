"""Tests of the fingerprints."""

from tslm_eval.core.utils.hashing import DIGEST_LENGTH, digest


def test_digest_with_reordered_keys_gives_the_same_fingerprint() -> None:
    """Tests that the order of the keys of a mapping does not matter."""
    assert digest({"a": 1, "b": [1, 2]}) == digest({"b": [1, 2], "a": 1})


def test_digest_with_different_content_gives_a_different_fingerprint() -> None:
    """Tests that a change of a value changes the fingerprint."""
    assert digest({"a": 1}) != digest({"a": 2})


def test_digest_with_a_length_keeps_that_many_characters() -> None:
    """Tests the default and a custom length of the fingerprint."""
    assert len(digest("x")) == DIGEST_LENGTH
    assert digest("x", 8) == digest("x")[:8]
