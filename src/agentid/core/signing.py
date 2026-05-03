"""Pluggable signing layer for behavioral fingerprints.

Signatures are computed over canonical JSON: keys sorted, no whitespace,
ASCII-safe escapes. The default :class:`HMACSigner` uses HMAC-SHA256 and
constant-time comparison; :class:`Ed25519Signer` uses asymmetric Ed25519
so the public key alone is sufficient to verify a fingerprint anywhere.

Choosing between them
---------------------
* **HMACSigner** — fast, symmetric. Anyone with the key can both sign
  and verify. Use for internal pipelines where the verifier is the
  same trust domain as the signer.
* **Ed25519Signer** — asymmetric. Sign with the private key; distribute
  the public key freely. Use for regulatory anchoring where verifiers
  (auditors, regulators) must not be able to forge new signatures.

Backwards compatibility
-----------------------
The module-level :func:`sign_fingerprint` / :func:`verify_fingerprint`
functions remain HMAC-only and are kept for callers from agentid 0.1.0.
New code should construct a :class:`Signer` and pass it to
``FingerprintBuilder.build(signer=...)``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from abc import ABC, abstractmethod
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
    load_pem_private_key,
    load_pem_public_key,
)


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


# ----------------------------------------------------------------------
# Signer protocol
# ----------------------------------------------------------------------


class Signer(ABC):
    """Pluggable signing strategy.

    Subclasses declare ``algorithm`` (a stable string identifier
    persisted on the fingerprint so verifiers know which Signer to
    construct) and ``key_id`` (an opaque public identifier — fingerprint
    hex of the public material, or a user-supplied label).
    """

    algorithm: str = ""

    def __init__(self, key_id: str | None = None) -> None:
        self.key_id = key_id or self._default_key_id()

    @abstractmethod
    def sign(self, payload: dict[str, Any]) -> str: ...

    @abstractmethod
    def verify(self, payload: dict[str, Any], signature: str) -> bool: ...

    def _default_key_id(self) -> str:
        return ""


# ----------------------------------------------------------------------
# HMAC-SHA256
# ----------------------------------------------------------------------


class HMACSigner(Signer):
    """HMAC-SHA256 signer. Symmetric — anyone with the key can verify."""

    algorithm = "hmac-sha256"

    def __init__(self, key: str, key_id: str | None = None) -> None:
        if not key:
            raise ValueError("HMACSigner requires a non-empty key.")
        self._key = key.encode("utf-8")
        super().__init__(key_id=key_id or self._fingerprint_key())

    def _fingerprint_key(self) -> str:
        # SHA-256 of the key, truncated to 16 hex chars. Short, stable,
        # not reversible to the key.
        return hashlib.sha256(self._key).hexdigest()[:16]

    def sign(self, payload: dict[str, Any]) -> str:
        mac = hmac.new(self._key, _canonical_json(payload), hashlib.sha256)
        return mac.hexdigest()

    def verify(self, payload: dict[str, Any], signature: str) -> bool:
        if not signature:
            return False
        return hmac.compare_digest(self.sign(payload), signature)


# ----------------------------------------------------------------------
# Ed25519
# ----------------------------------------------------------------------


class Ed25519Signer(Signer):
    """Asymmetric Ed25519 signer.

    Construct with either a PEM-encoded private key (signs + verifies)
    or a PEM-encoded public key (verify only). Use
    :meth:`generate_keypair` to mint a fresh keypair.
    """

    algorithm = "ed25519"

    def __init__(
        self,
        private_key_pem: str | bytes | None = None,
        public_key_pem: str | bytes | None = None,
        key_id: str | None = None,
    ) -> None:
        if private_key_pem is None and public_key_pem is None:
            raise ValueError(
                "Ed25519Signer requires either private_key_pem or public_key_pem."
            )

        self._private: Ed25519PrivateKey | None = None
        self._public: Ed25519PublicKey

        if private_key_pem is not None:
            pem_bytes = (
                private_key_pem.encode("utf-8")
                if isinstance(private_key_pem, str)
                else private_key_pem
            )
            loaded = load_pem_private_key(pem_bytes, password=None)
            if not isinstance(loaded, Ed25519PrivateKey):
                raise ValueError("Provided PEM is not an Ed25519 private key.")
            self._private = loaded
            self._public = loaded.public_key()
        else:
            assert public_key_pem is not None
            pem_bytes = (
                public_key_pem.encode("utf-8")
                if isinstance(public_key_pem, str)
                else public_key_pem
            )
            loaded_pub = load_pem_public_key(pem_bytes)
            if not isinstance(loaded_pub, Ed25519PublicKey):
                raise ValueError("Provided PEM is not an Ed25519 public key.")
            self._public = loaded_pub

        super().__init__(key_id=key_id or self._fingerprint_pubkey())

    def _fingerprint_pubkey(self) -> str:
        raw = self._public.public_bytes(
            encoding=Encoding.Raw, format=PublicFormat.Raw
        )
        return hashlib.sha256(raw).hexdigest()[:16]

    def sign(self, payload: dict[str, Any]) -> str:
        if self._private is None:
            raise RuntimeError(
                "Ed25519Signer was constructed verify-only (no private key)."
            )
        sig = self._private.sign(_canonical_json(payload))
        return sig.hex()

    def verify(self, payload: dict[str, Any], signature: str) -> bool:
        if not signature:
            return False
        try:
            self._public.verify(bytes.fromhex(signature), _canonical_json(payload))
        except (InvalidSignature, ValueError):
            return False
        return True

    # ----- helpers -----

    @classmethod
    def generate_keypair(cls) -> tuple[bytes, bytes]:
        """Mint a fresh Ed25519 keypair.

        Returns ``(private_pem, public_pem)`` — use the private PEM to
        construct a signing-capable Signer; distribute the public PEM
        to verifiers.
        """

        priv = Ed25519PrivateKey.generate()
        priv_pem = priv.private_bytes(
            encoding=Encoding.PEM,
            format=PrivateFormat.PKCS8,
            encryption_algorithm=NoEncryption(),
        )
        pub_pem = priv.public_key().public_bytes(
            encoding=Encoding.PEM,
            format=PublicFormat.SubjectPublicKeyInfo,
        )
        return priv_pem, pub_pem


# ----------------------------------------------------------------------
# Backwards-compatible module functions
# ----------------------------------------------------------------------


def sign_fingerprint(payload: dict[str, Any], key: str) -> str:
    """HMAC-SHA256 hex digest. Kept for agentid 0.1.0 callers."""

    return HMACSigner(key).sign(payload)


def verify_fingerprint(payload: dict[str, Any], key: str, signature: str) -> bool:
    """HMAC-SHA256 verification. Kept for agentid 0.1.0 callers."""

    return HMACSigner(key).verify(payload, signature)


# ----------------------------------------------------------------------
# Resolution helper
# ----------------------------------------------------------------------


def resolve_signer(
    signer: Signer | None, signing_key: str | None
) -> Signer | None:
    """Pick a Signer from explicit args.

    Precedence: ``signer`` > ``signing_key`` (interpreted as HMAC) > None.
    """

    if signer is not None:
        return signer
    if signing_key:
        return HMACSigner(signing_key)
    return None


__all__ = [
    "Ed25519Signer",
    "HMACSigner",
    "Signer",
    "resolve_signer",
    "sign_fingerprint",
    "verify_fingerprint",
]
