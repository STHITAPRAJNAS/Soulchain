"""Tests for the HMAC signing helpers."""

from __future__ import annotations

import inspect

from agentid.core import signing
from agentid.core.signing import sign_fingerprint, verify_fingerprint


def test_sign_then_verify_roundtrip():
    payload = {"a": 1, "b": "two", "c": [1, 2, 3]}
    sig = sign_fingerprint(payload, "k")
    assert verify_fingerprint(payload, "k", sig)


def test_tampered_payload_fails_verification():
    payload = {"a": 1, "b": "two"}
    sig = sign_fingerprint(payload, "k")
    payload["a"] = 2
    assert not verify_fingerprint(payload, "k", sig)


def test_uses_compare_digest():
    """Source must use hmac.compare_digest for constant-time comparison."""

    src = inspect.getsource(signing)
    assert "compare_digest" in src


def test_canonical_json_sorts_keys():
    payload_a = {"b": 2, "a": 1}
    payload_b = {"a": 1, "b": 2}
    assert sign_fingerprint(payload_a, "k") == sign_fingerprint(payload_b, "k")
