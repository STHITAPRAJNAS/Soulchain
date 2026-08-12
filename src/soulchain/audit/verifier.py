"""Third-party verification of a certificate + attestation chain.

Two verification tiers, matching what evidence the auditor holds:

* **Integrity verification** (certificate + ledger + public key): every
  hash recomputed from content, every signature checked, every
  ``prev_hash`` link followed back to the certificate's content hash,
  epoch indices contiguous. Proves the record is authentic, complete,
  and unaltered — without any access to interaction content.

* **Replay verification** (additionally: the raw interaction logs): the
  auditor re-runs feature extraction and drift scoring over the logs and
  checks that the recomputed Merkle roots and drift verdicts match what
  was signed at the time. Proves the *verdicts themselves* were honestly
  computed from the data the operator committed to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from soulchain.baseline.certificate import BaselineCertificate
from soulchain.chain.attestation import AttestationRecord
from soulchain.crypto.canonical import canonical_json
from soulchain.crypto.merkle import MerkleTree
from soulchain.crypto.signing import HmacSigner, verify_ed25519
from soulchain.drift.engine import DriftMonitor, MonitorConfig
from soulchain.features import FeaturePipeline
from soulchain.schemas import InteractionRecord


@dataclass
class VerificationResult:
    valid: bool
    checked_records: int
    errors: list[str] = field(default_factory=list)


def _verify_signature(
    algorithm: str,
    payload: dict[str, Any],
    signature: str,
    public_key: bytes | None,
    hmac_secret: str | None,
) -> str | None:
    """Check one signature; return an error string, or None if it verified.

    Every algorithm must resolve to an explicit pass or fail — there is no
    silent "not checked" outcome, since a signature nobody checked is
    indistinguishable from a forged one to a verifier that trusts the
    overall result.
    """

    if algorithm == "ed25519":
        if public_key is None:
            return "no Ed25519 public key available for signature check"
        if not verify_ed25519(public_key, payload, signature):
            return "Ed25519 signature invalid"
        return None
    if algorithm == "hmac-sha256":
        if hmac_secret is None:
            return (
                "hmac-sha256 signature cannot be verified without the shared secret "
                "(pass hmac_secret) — HMAC signing does not support unattended "
                "third-party verification"
            )
        if not HmacSigner(hmac_secret).verify(payload, signature):
            return "HMAC signature invalid"
        return None
    return f"unknown signer algorithm {algorithm!r} — signature not verified"


def verify_certificate(
    certificate: BaselineCertificate,
    public_key: bytes | None = None,
    hmac_secret: str | None = None,
) -> VerificationResult:
    errors: list[str] = []
    if not certificate.verify_hash():
        errors.append("certificate content hash does not match canonical payload")
    key = public_key or (
        bytes.fromhex(certificate.signer_public_key) if certificate.signer_public_key else None
    )
    sig_error = _verify_signature(
        certificate.signer_algorithm, certificate.payload(), certificate.signature, key, hmac_secret
    )
    if sig_error:
        errors.append(f"certificate: {sig_error}")
    if not certificate.stability.admissible:
        errors.append(
            f"certificate marked inadmissible at enrollment "
            f"(max split PSI {certificate.stability.max_split_psi:.3f})"
        )
    return VerificationResult(valid=not errors, checked_records=1, errors=errors)


def verify_chain(
    certificate: BaselineCertificate,
    records: list[AttestationRecord],
    public_key: bytes | None = None,
    hmac_secret: str | None = None,
) -> VerificationResult:
    """Integrity-tier verification of the full attestation chain."""

    errors: list[str] = []
    cert_result = verify_certificate(certificate, public_key, hmac_secret)
    errors.extend(cert_result.errors)

    key = public_key or (
        bytes.fromhex(certificate.signer_public_key) if certificate.signer_public_key else None
    )
    prev_hash = certificate.content_hash
    for i, record in enumerate(records):
        where = f"epoch {record.epoch_index} (position {i})"
        if record.epoch_index != i:
            errors.append(f"{where}: non-contiguous epoch index, expected {i}")
        if record.baseline_hash != certificate.content_hash:
            errors.append(f"{where}: baseline hash does not match certificate")
        if record.prev_hash != prev_hash:
            errors.append(f"{where}: chain link broken (prev_hash mismatch)")
        if not record.verify_hash():
            errors.append(f"{where}: content hash does not match payload")
        sig_error = _verify_signature(
            record.signer_algorithm, record.payload(), record.signature, key, hmac_secret
        )
        if sig_error:
            errors.append(f"{where}: {sig_error}")
        prev_hash = record.content_hash

    return VerificationResult(valid=not errors, checked_records=len(records), errors=errors)


def replay_verify(
    certificate: BaselineCertificate,
    records: list[AttestationRecord],
    interactions: list[InteractionRecord],
    pipeline: FeaturePipeline | None = None,
    config: MonitorConfig | None = None,
    public_key: bytes | None = None,
    hmac_secret: str | None = None,
) -> VerificationResult:
    """Replay-tier verification: recompute everything from raw logs.

    ``interactions`` must be the monitored interactions in original
    order. Each window's Merkle root and drift verdict are recomputed
    and compared against the signed attestations.
    """

    result = verify_chain(certificate, records, public_key, hmac_secret)
    errors = list(result.errors)

    monitor = DriftMonitor(certificate, config=config, pipeline=pipeline)
    epoch = 0
    for interaction in interactions:
        verdict = monitor.observe(interaction)
        if verdict is None:
            continue
        if epoch >= len(records):
            errors.append(f"replay produced epoch {epoch} beyond the signed chain")
            break
        signed = records[epoch]
        root = MerkleTree(monitor.last_window_leaves).root
        if root != signed.window.merkle_root:
            errors.append(f"epoch {epoch}: recomputed Merkle root differs from signed root")
        if verdict.drift_summary() != signed.drift:
            errors.append(f"epoch {epoch}: recomputed drift verdict differs from signed verdict")
        epoch += 1
    if epoch < len(records):
        errors.append(
            f"raw logs cover only {epoch} of {len(records)} signed epochs — logs incomplete"
        )

    return VerificationResult(valid=not errors, checked_records=len(records), errors=errors)


def window_leaves(interactions: list[InteractionRecord]) -> list[bytes]:
    """Merkle leaves for a set of interactions, as the monitor computes them."""

    return [canonical_json(r.digest_view()) for r in interactions]


__all__ = [
    "VerificationResult",
    "verify_certificate",
    "verify_chain",
    "replay_verify",
    "window_leaves",
]
