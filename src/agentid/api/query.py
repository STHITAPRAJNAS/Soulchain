"""High-level query API for Behavioral KYA and compliance reports.

We deliberately use the term **Behavioral KYA** rather than the bare
"KYA" brand, which is contested by Deepchecks and several identity
vendors. Differentiation from Deepchecks KYA (Feb 2026):

* Open source vs closed SaaS.
* Cryptographically anchored to a signed reference fingerprint.
* Returns a structured compliance verdict suitable for regulatory
  submission alongside the genealogy graph.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agentid.core.fingerprint import BehavioralFingerprint
from agentid.genealogy.diff import FingerprintDiff
from agentid.genealogy.event import GenealogyEvent, GenealogyEventType
from agentid.genealogy.graph import AgentGenealogy

KYARecommendation = Literal[
    "APPROVED",
    "REVIEW_REQUIRED",
    "REJECTED",
    "INSUFFICIENT_DATA",
]

ComplianceStatus = Literal["COMPLIANT", "DRIFTED", "CRITICAL"]


class KYAResult(BaseModel):
    """Result of a Behavioral KYA compliance check."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent_id: str
    is_same: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    diff: FingerprintDiff | None
    recommendation: KYARecommendation
    reference_fingerprint_id: str | None
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    notes: str = ""


class ComplianceReport(BaseModel):
    """Period compliance report aggregated from genealogy events."""

    agent_id: str
    period_start: datetime
    period_end: datetime
    total_events: int
    drift_events: list[GenealogyEvent] = Field(default_factory=list)
    max_drift_observed: float
    average_drift: float
    compliance_status: ComplianceStatus
    dimensions_at_risk: list[str] = Field(default_factory=list)
    summary: str


class AgentIDQuery:
    """Compliance / KYA query API on top of :class:`AgentGenealogy`."""

    def __init__(self, genealogy: AgentGenealogy) -> None:
        self.genealogy = genealogy

    async def is_same_agent(
        self,
        agent_id: str,
        current_fingerprint: BehavioralFingerprint,
        reference_fingerprint: BehavioralFingerprint | None = None,
        tolerance: float = 0.10,
    ) -> KYAResult:
        """Answer "is this behaviorally the same agent?".

        If ``reference_fingerprint`` is None, the most recent stored
        fingerprint for ``agent_id`` (excluding ``current_fingerprint``)
        is used as the anchor.
        """

        if reference_fingerprint is None:
            stored = await self.genealogy.get_fingerprints_for_agent(agent_id)
            stored = [
                fp for fp in stored if fp.fingerprint_id != current_fingerprint.fingerprint_id
            ]
            reference_fingerprint = stored[-1] if stored else None

        if reference_fingerprint is None:
            return KYAResult(
                agent_id=agent_id,
                is_same=False,
                confidence=0.0,
                diff=None,
                recommendation="INSUFFICIENT_DATA",
                reference_fingerprint_id=None,
                notes=(
                    "No prior fingerprint found for this agent. "
                    "Record an initial CREATED event before running KYA."
                ),
            )

        diff = FingerprintDiff.between(
            reference_fingerprint, current_fingerprint, tolerance=tolerance
        )
        confidence = max(0.0, min(1.0, 1.0 - diff.total_drift))

        recommendation: KYARecommendation
        if diff.total_drift <= tolerance:
            recommendation = "APPROVED"
            notes = "Within tolerance; behavioral identity is preserved."
        elif diff.total_drift <= 2 * tolerance:
            recommendation = "REVIEW_REQUIRED"
            notes = (
                f"Drift {diff.total_drift:.3f} exceeds tolerance {tolerance:.3f}. "
                "Manual review of the changed dimensions is recommended."
            )
        else:
            recommendation = "REJECTED"
            notes = (
                f"Drift {diff.total_drift:.3f} exceeds 2× tolerance "
                f"({2 * tolerance:.3f}). Behavioral identity has changed materially."
            )

        return KYAResult(
            agent_id=agent_id,
            is_same=recommendation == "APPROVED",
            confidence=confidence,
            diff=diff,
            recommendation=recommendation,
            reference_fingerprint_id=reference_fingerprint.fingerprint_id,
            notes=notes,
        )

    async def get_compliance_report(
        self,
        agent_id: str,
        from_date: datetime,
        to_date: datetime | None = None,
    ) -> ComplianceReport:
        """Aggregate genealogy events into a compliance report."""

        if to_date is None:
            to_date = datetime.now(UTC)

        events = await self.genealogy.get_lineage(agent_id)
        # We compare datetimes that may be naive or aware. Normalise.
        period: list[GenealogyEvent] = []
        for ev in events:
            ts = ev.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            if from_date <= ts <= to_date:
                period.append(ev)

        drift_events: list[GenealogyEvent] = []
        drifts: list[float] = []
        dim_negatives: dict[str, int] = {}

        for ev in period:
            diff_payload = ev.metadata.get("diff")
            if not isinstance(diff_payload, dict):
                continue
            total_drift = float(diff_payload.get("total_drift", 0.0))
            if total_drift > 0:
                drifts.append(total_drift)
            if (
                ev.event_type == GenealogyEventType.DRIFT_DETECTED
                or total_drift > self.genealogy.drift_threshold
            ):
                drift_events.append(ev)
            for dim in diff_payload.get("drifted_dimensions", []) or []:
                dim_negatives[dim] = dim_negatives.get(dim, 0) + 1

        max_drift = max(drifts) if drifts else 0.0
        avg_drift = (sum(drifts) / len(drifts)) if drifts else 0.0

        if any(d > 0.3 for d in drifts):
            status: ComplianceStatus = "CRITICAL"
        elif drift_events:
            status = "DRIFTED"
        else:
            status = "COMPLIANT"

        # A dimension is at risk if it drifted negatively in 2+ events
        # within the reporting period.
        dimensions_at_risk = sorted(
            [dim for dim, count in dim_negatives.items() if count >= 2]
        )

        summary = (
            f"{len(period)} events in window, {len(drift_events)} drift events, "
            f"max drift {max_drift:.3f}, status {status}."
        )

        return ComplianceReport(
            agent_id=agent_id,
            period_start=from_date,
            period_end=to_date,
            total_events=len(period),
            drift_events=drift_events,
            max_drift_observed=max_drift,
            average_drift=avg_drift,
            compliance_status=status,
            dimensions_at_risk=dimensions_at_risk,
            summary=summary,
        )

    async def find_drift_events(
        self,
        agent_id: str,
        dimension: str | None = None,
        min_drift: float = 0.10,
    ) -> list[GenealogyEvent]:
        """Return events whose recorded total_drift exceeds ``min_drift``."""

        events = await self.genealogy.get_lineage(agent_id)
        out: list[GenealogyEvent] = []
        for ev in events:
            diff_payload = ev.metadata.get("diff")
            if not isinstance(diff_payload, dict):
                continue
            total_drift = float(diff_payload.get("total_drift", 0.0))
            if total_drift < min_drift:
                continue
            if dimension is not None:
                drifted = diff_payload.get("drifted_dimensions", []) or []
                delta_keys = (diff_payload.get("delta", {}) or {}).keys()
                if dimension not in drifted and dimension not in delta_keys:
                    continue
            out.append(ev)
        return out


__all__ = ["AgentIDQuery", "ComplianceReport", "KYAResult"]
