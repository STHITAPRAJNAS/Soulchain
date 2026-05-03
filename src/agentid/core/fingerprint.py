"""Behavioral fingerprint model.

A :class:`BehavioralFingerprint` is a signed, versioned, immutable
behavioral identity artifact. The fingerprint **is** the agent's
identity at that moment — not a snapshot of metrics about it.

Differentiation from prior art (encoded for posterity):

* **Pei et al. (arXiv:2509.04504, 2025)** — "Behavioral Fingerprinting of
  LLMs" introduced multi-dimensional probe-suite scoring and LLM-as-judge.
  agentid extends that mechanism with HMAC signing, immutable anchoring,
  and downstream genealogy/KYA integration.
* **Project VAIL Stability Monitor (arXiv:2603.19022)** — change-point
  detection on a fixed prompt set. Complementary; this is the artifact
  VAIL's "approved" reference point currently lacks.
* **Deepchecks "Know Your Agent" (Feb 2026)** — closed SaaS producing
  behavioral profiles without cryptographic anchoring. agentid is the
  open-source signed equivalent.
* **SAFi (github.com/jnamaya/SAFi)** — Spirit module computes
  ``d_t = 1 - cos_sim(p_t, μ_{t-1})`` against a self-referential EMA
  baseline, so slow uniform drift becomes invisible. agentid provides
  the external μ₀_approved anchor SAFi is missing.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agentid.core.probe import ProbeResult
from agentid.core.signing import HMACSigner, Signer, verify_fingerprint
from agentid.exceptions import FingerprintVerificationError

if TYPE_CHECKING:
    from agentid.genealogy.diff import FingerprintDiff


# Fields that MUST NOT be part of the signed payload (the signature
# itself, plus volatile internal fields). Everything else is signed.
_UNSIGNED_FIELDS = {"signature"}


class BehavioralFingerprint(BaseModel):
    """A signed, versioned behavioral identity artifact.

    Identity, not measurement: two fingerprints with the same
    ``fingerprint_id`` are byte-identical (the model is immutable after
    creation). Use :class:`FingerprintBuilder` to construct one — this
    class is intentionally not built directly so all paths flow through
    the signing step.
    """

    model_config = ConfigDict(frozen=True)

    fingerprint_id: str = Field(default_factory=lambda: str(uuid4()))
    agent_id: str
    version: str = "1.0.0"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Probe-level data, indexed for cheap lookup.
    probe_results: dict[str, ProbeResult]
    scores: dict[str, float]
    dimensions: dict[str, str]

    # Composite roll-ups.
    composite_score: float = Field(..., ge=0.0, le=1.0)
    all_probes_passed: bool
    failed_probes: list[str] = Field(default_factory=list)
    passed_probes: list[str] = Field(default_factory=list)

    # Provenance: which mode produced this fingerprint.
    source_mode: Literal["probe", "import"] = "probe"

    # Signature material. Algorithm + key_id are persisted alongside
    # the signature so a verifier can construct the right Signer
    # without out-of-band coordination.
    signature: str = ""
    signature_algorithm: str = "hmac-sha256"
    signature_key_id: str = ""

    metadata: dict[str, Any] = Field(default_factory=dict)

    # ---------------------------------------------------------------
    # Vector arithmetic
    # ---------------------------------------------------------------

    def _ordered_probe_ids(self) -> list[str]:
        """Deterministic probe ordering for vector ops (sorted ascending)."""

        return sorted(self.scores.keys())

    def to_vector(self) -> list[float]:
        """Score vector in deterministic order (sorted by probe_id)."""

        return [self.scores[pid] for pid in self._ordered_probe_ids()]

    def distance(self, other: BehavioralFingerprint) -> float:
        """Euclidean distance between two fingerprint score vectors.

        Vectors are aligned on the union of probe_ids; any probe present
        in one fingerprint but missing in the other is treated as 0.
        """

        keys = sorted(set(self.scores) | set(other.scores))
        total = 0.0
        for k in keys:
            a = self.scores.get(k, 0.0)
            b = other.scores.get(k, 0.0)
            total += (a - b) ** 2
        return float(total**0.5)

    def cosine_similarity(self, other: BehavioralFingerprint) -> float:
        """Cosine similarity between two fingerprint score vectors.

        This mirrors SAFi Spirit's similarity math so callers can
        compute SAFi-compatible drift via ``1 - cosine_similarity``.
        """

        keys = sorted(set(self.scores) | set(other.scores))
        if not keys:
            return 1.0
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for k in keys:
            a = self.scores.get(k, 0.0)
            b = other.scores.get(k, 0.0)
            dot += a * b
            norm_a += a * a
            norm_b += b * b
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(dot / ((norm_a**0.5) * (norm_b**0.5)))

    def is_within_tolerance(
        self,
        other: BehavioralFingerprint,
        tolerance: float = 0.10,
    ) -> bool:
        """True iff Euclidean distance to ``other`` is ``<= tolerance``."""

        return self.distance(other) <= tolerance

    def diff(
        self,
        other: BehavioralFingerprint,
        tolerance: float = 0.10,
    ) -> FingerprintDiff:
        """Convenience: compute a :class:`FingerprintDiff` against ``other``.

        Equivalent to ``FingerprintDiff.between(self, other, tolerance)``.
        """

        from agentid.genealogy.diff import FingerprintDiff

        return FingerprintDiff.between(self, other, tolerance=tolerance)

    # ---------------------------------------------------------------
    # Signature handling
    # ---------------------------------------------------------------

    def signed_payload(self) -> dict[str, Any]:
        """Return the canonical signing payload (everything except signature)."""

        dumped = self.model_dump(mode="json")
        return {k: v for k, v in dumped.items() if k not in _UNSIGNED_FIELDS}

    def verify_signature(self, signing_key_or_signer: str | Signer) -> bool:
        """Return True iff the stored signature is valid.

        Accepts either an HMAC key (str — for backwards compatibility
        with agentid 0.1.0) or a fully constructed :class:`Signer` (for
        Ed25519 verifiers that only have the public key).

        Returns False rather than raising so callers can branch on
        verification outcome in ergonomic call sites. Use
        :meth:`assert_valid_signature` when you want a hard guarantee.
        """

        if not self.signature:
            return False
        if isinstance(signing_key_or_signer, str):
            return verify_fingerprint(
                self.signed_payload(), signing_key_or_signer, self.signature
            )
        return signing_key_or_signer.verify(self.signed_payload(), self.signature)

    def assert_valid_signature(self, signing_key_or_signer: str | Signer) -> None:
        """Raise :class:`FingerprintVerificationError` if invalid."""

        if not self.verify_signature(signing_key_or_signer):
            raise FingerprintVerificationError(
                f"Signature verification failed for fingerprint {self.fingerprint_id}"
            )

    @classmethod
    def with_signature(
        cls,
        payload: dict[str, Any],
        signer: Signer | str | None,
    ) -> BehavioralFingerprint:
        """Internal constructor used by FingerprintBuilder.

        Build the model first (no signature), then sign the **dumped**
        model — this guarantees the bytes signed are identical to the
        bytes ``signed_payload()`` later produces. Without this two-step
        approach, subtle datetime/JSON normalisation differences cause
        verification to fail (e.g. ``+00:00`` vs ``Z`` suffix).

        ``signer`` may be a :class:`Signer`, a raw HMAC key (str — kept
        for 0.1.0 compatibility), or None (unsigned).
        """

        payload = dict(payload)
        payload.pop("signature", None)

        active: Signer | None = HMACSigner(signer) if isinstance(signer, str) else signer

        algorithm = active.algorithm if active else "hmac-sha256"
        key_id = active.key_id if active else ""

        # Materialise the model with empty signature material so all
        # field-level normalisation (timestamps, floats, optionals)
        # happens BEFORE we sign.
        provisional = cls.model_validate(
            {
                **payload,
                "signature": "",
                "signature_algorithm": algorithm,
                "signature_key_id": key_id,
            }
        )
        signed_payload = provisional.signed_payload()
        sig = active.sign(signed_payload) if active is not None else ""
        return cls.model_validate(
            {
                **signed_payload,
                "signature": sig,
            }
        )


__all__ = ["BehavioralFingerprint"]
