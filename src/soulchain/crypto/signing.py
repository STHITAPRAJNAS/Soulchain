"""Signing backends for certificates and attestation records.

Two backends with one interface:

* :class:`Ed25519Signer` — asymmetric, the production choice. The private
  key stays with the operator; auditors verify with the public key alone,
  so verification never requires a shared secret.
* :class:`HmacSigner` — symmetric fallback for environments without key
  management. Verification requires the same secret, so it proves
  integrity to the operator but not to a third party. Use Ed25519 for
  anything audit-facing.

Signatures are always computed over :func:`canonical_json` of a payload
dict, never over ad-hoc string concatenations.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Any, Protocol, runtime_checkable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from soulchain.crypto.canonical import canonical_json


@runtime_checkable
class Signer(Protocol):
    """Anything that can sign a payload dict and identify its key."""

    @property
    def algorithm(self) -> str: ...

    @property
    def key_id(self) -> str: ...

    def sign(self, payload: dict[str, Any]) -> str: ...

    def verify(self, payload: dict[str, Any], signature: str) -> bool: ...


class Ed25519Signer:
    """Ed25519 signer; ``key_id`` is the SHA-256 of the public key bytes."""

    algorithm = "ed25519"

    def __init__(self, private_key: Ed25519PrivateKey):
        self._private = private_key
        self._public = private_key.public_key()

    @classmethod
    def generate(cls) -> Ed25519Signer:
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_private_bytes(cls, raw: bytes) -> Ed25519Signer:
        return cls(Ed25519PrivateKey.from_private_bytes(raw))

    def private_bytes(self) -> bytes:
        from cryptography.hazmat.primitives.serialization import (
            Encoding,
            NoEncryption,
            PrivateFormat,
        )

        return self._private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())

    def public_bytes(self) -> bytes:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        return self._public.public_bytes(Encoding.Raw, PublicFormat.Raw)

    @property
    def key_id(self) -> str:
        return hashlib.sha256(self.public_bytes()).hexdigest()

    def sign(self, payload: dict[str, Any]) -> str:
        return self._private.sign(canonical_json(payload)).hex()

    def verify(self, payload: dict[str, Any], signature: str) -> bool:
        return verify_ed25519(self.public_bytes(), payload, signature)


def verify_ed25519(public_key_bytes: bytes, payload: dict[str, Any], signature: str) -> bool:
    """Standalone Ed25519 verification — all an auditor needs."""

    try:
        public = Ed25519PublicKey.from_public_bytes(public_key_bytes)
        public.verify(bytes.fromhex(signature), canonical_json(payload))
        return True
    except (InvalidSignature, ValueError):
        return False


class HmacSigner:
    """HMAC-SHA256 signer over canonical JSON (symmetric fallback)."""

    algorithm = "hmac-sha256"

    def __init__(self, secret: str):
        self._secret = secret.encode("utf-8")

    @property
    def key_id(self) -> str:
        return hashlib.sha256(self._secret).hexdigest()[:16]

    def sign(self, payload: dict[str, Any]) -> str:
        return hmac.new(self._secret, canonical_json(payload), hashlib.sha256).hexdigest()

    def verify(self, payload: dict[str, Any], signature: str) -> bool:
        return hmac.compare_digest(self.sign(payload), signature)


__all__ = ["Signer", "Ed25519Signer", "HmacSigner", "verify_ed25519"]
