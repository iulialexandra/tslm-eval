"""Stable fingerprints of JSON-serialisable objects."""

import hashlib
import json
from typing import Any

DIGEST_LENGTH = 16
"""The default number of hexadecimal characters of a fingerprint."""


def digest(obj: Any, length: int = DIGEST_LENGTH) -> str:
    """Computes a short, stable fingerprint of a JSON-serialisable object.

    The object is written as canonical JSON, with sorted keys and without
    whitespace. Two objects with the same content therefore always get the
    same fingerprint, in any process and on any machine.

    Args:
        obj: The object to fingerprint.
        length: The number of hexadecimal characters to keep.

    Returns:
        The first `length` characters of the SHA-256 of the canonical JSON.
    """
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:length]
