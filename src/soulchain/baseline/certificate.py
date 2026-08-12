"""The behavioral baseline certificate — the agent's committed identity.

A :class:`BaselineCertificate` is the frozen statistical portrait of an
agent's observed behavior over an enrollment period, made tamper-evident
and third-party verifiable:

* every feature's baseline distribution (quantile grids, histogram bins,
  categorical frequencies, signature centroids) — enough to rerun every
  drift detector without the raw data;
* a multivariate calibration (covariance of window profiles and the
  empirical Mahalanobis-distance distribution of the enrollment windows
  themselves) so alarm thresholds are self-calibrated, not guessed;
* an RFC 6962-style Merkle root committing to the exact observation set
  the baseline was computed from;
* a content hash and digital signature over the canonical serialization.

The certificate stores only statistics and digests — no prompt or
response text ever enters it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from soulchain.crypto.canonical import canonical_sha256
from soulchain.crypto.signing import Signer, verify_ed25519

CERTIFICATE_SCHEMA_VERSION = "1.0"


class ScalarStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    count: int
    mean: float
    std: float
    min: float
    max: float
    quantile_ps: tuple[float, ...]
    quantile_vs: tuple[float, ...]
    bin_edges: tuple[float, ...]  # interior edges: k edges -> k+1 bins, open outer bins
    bin_probs: tuple[float, ...]


class CategoricalStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    total: int
    probs: dict[str, float]


class VectorStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    dim: int
    centroid: tuple[float, ...]
    # Cosine distances of enrollment *window centroids* to the global
    # centroid — the natural scale for judging a live window's distance.
    window_dist_p50: float
    window_dist_p95: float
    window_dist_p99: float
    window_dist_max: float


class MultivariateStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    feature_order: tuple[str, ...]
    mean: tuple[float, ...]  # mean of per-window feature means
    std: tuple[float, ...]  # std of per-window feature means (standardization scale)
    covariance: tuple[tuple[float, ...], ...]  # of standardized window profiles, shrunk
    shrinkage: float
    d2_mean: float
    d2_std: float
    d2_p50: float
    d2_p90: float
    d2_p95: float
    d2_p99: float
    d2_max: float


class StabilityCheck(BaseModel):
    """Baseline admissibility: was the enrollment period itself stable?

    Each feature's first enrollment half is compared against its second
    half with PSI. A baseline captured *during* a behavior change is not
    an identity — ``admissible`` is False and the certificate should not
    be approved.
    """

    model_config = ConfigDict(frozen=True)

    split_psi: dict[str, float]
    max_split_psi: float
    admissible: bool


class EnrollmentInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    observation_count: int
    window_size: int
    window_count: int
    first_timestamp: datetime
    last_timestamp: datetime


class BaselineCertificate(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = CERTIFICATE_SCHEMA_VERSION
    feature_schema_version: str
    agent_id: str
    created_at: datetime
    enrollment: EnrollmentInfo

    scalars: dict[str, ScalarStats]
    categoricals: dict[str, CategoricalStats]
    vectors: dict[str, VectorStats]
    multivariate: MultivariateStats
    stability: StabilityCheck

    merkle_root: str
    merkle_size: int

    signer_algorithm: str
    signer_key_id: str
    signer_public_key: str | None  # hex Ed25519 public key; None for HMAC
    content_hash: str
    signature: str

    def payload(self) -> dict[str, Any]:
        """The signed portion: everything except hash and signature."""

        data = self.model_dump(mode="json")
        data.pop("content_hash")
        data.pop("signature")
        return data

    def verify_hash(self) -> bool:
        return canonical_sha256(self.payload()) == self.content_hash

    def verify_signature(self, signer: Signer | None = None) -> bool:
        """Verify with an explicit signer, or self-contained via the embedded
        Ed25519 public key when the certificate carries one."""

        if signer is not None:
            return signer.verify(self.payload(), self.signature)
        if self.signer_public_key is None:
            return False
        return verify_ed25519(bytes.fromhex(self.signer_public_key), self.payload(), self.signature)

    @staticmethod
    def seal(unsigned: dict[str, Any], signer: Signer) -> BaselineCertificate:
        """Attach signer identity, content hash, and signature to a payload."""

        unsigned = dict(unsigned)
        unsigned["signer_algorithm"] = signer.algorithm
        unsigned["signer_key_id"] = signer.key_id
        public = getattr(signer, "public_bytes", None)
        unsigned["signer_public_key"] = public().hex() if callable(public) else None
        interim = BaselineCertificate.model_validate(
            {**unsigned, "content_hash": "0" * 64, "signature": ""}
        )
        payload = interim.payload()
        content_hash = canonical_sha256(payload)
        signature = signer.sign(payload)
        return BaselineCertificate.model_validate(
            {**unsigned, "content_hash": content_hash, "signature": signature}
        )


__all__ = [
    "BaselineCertificate",
    "ScalarStats",
    "CategoricalStats",
    "VectorStats",
    "MultivariateStats",
    "StabilityCheck",
    "EnrollmentInfo",
    "CERTIFICATE_SCHEMA_VERSION",
]
