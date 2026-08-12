"""Signed, hash-chained attestation records — the soulchain.

Every closed observation window becomes one :class:`AttestationRecord`:
a Merkle commitment to the window's interactions, the drift verdict
against the baseline, a pointer to the previous record's hash, and a
signature. The chain's genesis anchor is the baseline certificate's
content hash, so the entire monitoring history is cryptographically
welded to the specific identity it claims to verify.

Properties this buys (given an honest signing key):

* append-only tamper evidence — editing or dropping any historical epoch
  breaks every subsequent ``prev_hash``;
* non-repudiation of verdicts — the operator cannot later claim a drift
  epoch never happened, nor backdate an "aligned" verdict;
* replay verifiability — an auditor holding the raw logs can recompute
  every window's Merkle root and drift scores and compare them to what
  was signed at the time.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from soulchain.crypto.canonical import canonical_sha256
from soulchain.crypto.signing import Signer, verify_ed25519

ATTESTATION_SCHEMA_VERSION = "1.0"


class WindowCommitment(BaseModel):
    model_config = ConfigDict(frozen=True)

    start_timestamp: datetime
    end_timestamp: datetime
    observation_count: int
    merkle_root: str


class AttestationRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = ATTESTATION_SCHEMA_VERSION
    agent_id: str
    epoch_index: int
    created_at: datetime
    baseline_hash: str
    window: WindowCommitment
    drift: dict[str, Any]  # WindowVerdict.drift_summary()

    prev_hash: str
    signer_algorithm: str
    signer_key_id: str
    content_hash: str
    signature: str

    def payload(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data.pop("content_hash")
        data.pop("signature")
        return data

    def verify_hash(self) -> bool:
        return canonical_sha256(self.payload()) == self.content_hash

    def verify_signature(
        self, signer: Signer | None = None, public_key: bytes | None = None
    ) -> bool:
        if signer is not None:
            return signer.verify(self.payload(), self.signature)
        if public_key is not None:
            return verify_ed25519(public_key, self.payload(), self.signature)
        return False

    @staticmethod
    def seal(unsigned: dict[str, Any], signer: Signer) -> AttestationRecord:
        unsigned = dict(unsigned)
        unsigned["signer_algorithm"] = signer.algorithm
        unsigned["signer_key_id"] = signer.key_id
        interim = AttestationRecord.model_validate(
            {**unsigned, "content_hash": "0" * 64, "signature": ""}
        )
        payload = interim.payload()
        content_hash = canonical_sha256(payload)
        signature = signer.sign(payload)
        return AttestationRecord.model_validate(
            {**unsigned, "content_hash": content_hash, "signature": signature}
        )


__all__ = ["AttestationRecord", "WindowCommitment", "ATTESTATION_SCHEMA_VERSION"]
