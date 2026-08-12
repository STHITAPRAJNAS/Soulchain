"""Identity queries and compliance reporting over the attestation chain.

``is_same_agent`` is the behavioral know-your-agent question: given the
approved baseline certificate and the recent attestation history, is the
agent operating today behaviorally the same agent that was approved?
The answer is computed from the chain, so it inherits the chain's
verifiability — a regulator can recompute it.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from soulchain.baseline.certificate import BaselineCertificate
from soulchain.chain.attestation import AttestationRecord


class IdentityVerdict(StrEnum):
    APPROVED = "approved"  # recent epochs aligned with the baseline
    REVIEW_REQUIRED = "review_required"  # watch-level signals present
    REJECTED = "rejected"  # confirmed drift in the recent epochs
    INSUFFICIENT_DATA = "insufficient_data"


class ComplianceReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    baseline_hash: str
    period_start: datetime | None
    period_end: datetime | None
    total_epochs: int
    aligned_epochs: int
    watch_epochs: int
    drift_epochs: int
    max_mahalanobis_d2: float
    persistent_top_drivers: tuple[str, ...]
    verdict: IdentityVerdict


def is_same_agent(
    certificate: BaselineCertificate,
    records: list[AttestationRecord],
    recent_epochs: int = 5,
) -> IdentityVerdict:
    """Identity verdict from the last ``recent_epochs`` attestations."""

    relevant = [r for r in records if r.baseline_hash == certificate.content_hash]
    if not relevant:
        return IdentityVerdict.INSUFFICIENT_DATA
    recent = relevant[-recent_epochs:]
    statuses = [str(r.drift.get("status", "")) for r in recent]
    if any(s == "drift" for s in statuses):
        return IdentityVerdict.REJECTED
    # Watch epochs are advisory; review is warranted when they are the
    # majority of the recent record, not on a single elevated window.
    if sum(s == "watch" for s in statuses) > len(recent) // 2:
        return IdentityVerdict.REVIEW_REQUIRED
    return IdentityVerdict.APPROVED


def compliance_report(
    certificate: BaselineCertificate,
    records: list[AttestationRecord],
    recent_epochs: int = 5,
) -> ComplianceReport:
    relevant = [r for r in records if r.baseline_hash == certificate.content_hash]
    statuses = [str(r.drift.get("status", "")) for r in relevant]
    d2s = [float(r.drift.get("mahalanobis_d2", 0.0)) for r in relevant]

    driver_counts: dict[str, int] = {}
    for r in relevant:
        for driver in r.drift.get("top_drivers", []):
            name = driver.get("feature") if isinstance(driver, dict) else str(driver)
            if name:
                driver_counts[name] = driver_counts.get(name, 0) + 1
    persistent = tuple(
        name
        for name, count in sorted(driver_counts.items(), key=lambda kv: -kv[1])
        if count >= max(2, len(relevant) // 4)
    )[:5]

    return ComplianceReport(
        agent_id=certificate.agent_id,
        baseline_hash=certificate.content_hash,
        period_start=relevant[0].window.start_timestamp if relevant else None,
        period_end=relevant[-1].window.end_timestamp if relevant else None,
        total_epochs=len(relevant),
        aligned_epochs=sum(1 for s in statuses if s == "aligned"),
        watch_epochs=sum(1 for s in statuses if s == "watch"),
        drift_epochs=sum(1 for s in statuses if s == "drift"),
        max_mahalanobis_d2=max(d2s, default=0.0),
        persistent_top_drivers=persistent,
        verdict=is_same_agent(certificate, records, recent_epochs),
    )


__all__ = ["IdentityVerdict", "ComplianceReport", "is_same_agent", "compliance_report"]
