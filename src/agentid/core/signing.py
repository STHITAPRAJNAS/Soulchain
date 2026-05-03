"""HMAC-SHA256 signing helpers for behavioral fingerprints.

Signatures are computed over canonical JSON: keys sorted, no whitespace,
ASCII-safe escapes. Verification uses :func:`hmac.compare_digest` to
defend against timing attacks. Constant-time comparison is the only
hardening we apply here — the security boundary is the secret key, not
the algorithm choice.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any


def _canonical_json(payload: dict[str, Any]) -> bytes:
    """Deterministic JSON encoding suitable for signing.

    ``sort_keys=True`` and ``separators=(",", ":")`` ensure two
    semantically equivalent payloads always serialise to identical
    bytes, regardless of insertion order or whitespace.
    """

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,  # datetime / UUID fall through to ISO strings
    ).encode("utf-8")


def sign_fingerprint(payload: dict[str, Any], key: str) -> str:
    """Return a hex HMAC-SHA256 signature over ``payload``."""

    mac = hmac.new(key.encode("utf-8"), _canonical_json(payload), hashlib.sha256)
    return mac.hexdigest()


def verify_fingerprint(payload: dict[str, Any], key: str, signature: str) -> bool:
    """Constant-time signature verification."""

    expected = sign_fingerprint(payload, key)
    return hmac.compare_digest(expected, signature)


__all__ = ["sign_fingerprint", "verify_fingerprint"]
