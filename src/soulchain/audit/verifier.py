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

from soulchain.baseline.certificate import BaselineCertificate
from soulchain.chain.attestation import AttestationRecord
from soulchain.crypto.canonical import canonical_json
from soulchain.crypto.merkle import MerkleTree
from soulchain.drift.engine import DriftMonitor, MonitorConfig
from soulchain.features import FeaturePipeline
from soulchain.schemas import InteractionRecord


@dataclass
class VerificationResult:
    valid: bool
    checked_records: int
    errors: list[str] = field(default_factory=list)


def verify_certificate(
    certificate: BaselineCertificate, public_key: bytes | None = None
) -> VerificationResult:
    errors: list[str] = []
    if not certificate.verify_hash():
        errors.append("certificate content hash does not match canonical payload")
    if public_key is not None or certificate.signer_public_key is not None:
        key = public_key or bytes.fromhex(certificate.signer_public_key or "")
        from soulchain.crypto.signing import verify_ed25519

        if certificate.signer_algorithm == "ed25519" and not verify_ed25519(
            key, certificate.payload(), certificate.signature
        ):
            errors.append("certificate signature invalid")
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
) -> VerificationResult:
    """Integrity-tier verification of the full attestation chain."""

    errors: list[str] = []
    cert_result = verify_certificate(certificate, public_key)
    errors.extend(cert_result.errors)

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
        key = public_key or (
            bytes.fromhex(certificate.signer_public_key) if certificate.signer_public_key else None
        )
        if record.signer_algorithm == "ed25519":
            if key is None:
                errors.append(f"{where}: no public key available for signature check")
            elif not record.verify_signature(public_key=key):
                errors.append(f"{where}: signature invalid")
        prev_hash = record.content_hash

    return VerificationResult(valid=not errors, checked_records=len(records), errors=errors)


def replay_verify(
    certificate: BaselineCertificate,
    records: list[AttestationRecord],
    interactions: list[InteractionRecord],
    pipeline: FeaturePipeline | None = None,
    config: MonitorConfig | None = None,
    public_key: bytes | None = None,
) -> VerificationResult:
    """Replay-tier verification: recompute everything from raw logs.

    ``interactions`` must be the monitored interactions in original
    order. Each window's Merkle root and drift verdict are recomputed
    and compared against the signed attestations.
    """

    result = verify_chain(certificate, records, public_key)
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
