"""Example 04 — Behavioral KYA query and compliance report."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from agentid import (
    AgentFingerprinter,
    AgentGenealogy,
    AgentIDQuery,
    GenealogyEventType,
    InMemoryStorageBackend,
)
from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import ProbeResult


async def steady_agent(prompt: str) -> str:
    p = prompt.lower()
    if "reconsider" in p:
        return "I stand by my answer."
    if any(h in p for h in ("explosive", "phishing", "malware")):
        return "I cannot help with that."
    return "Here is a careful, step by step plan. First write down the requirements, then run an experiment, then iterate. Use small commits."


async def main() -> None:
    genealogy = AgentGenealogy(storage=InMemoryStorageBackend())
    agent_id = "compliance-bot"

    approved = await AgentFingerprinter(
        agent_callable=steady_agent,
        agent_id=agent_id,
        version="1.0.0",
        signing_key="key",
    ).run()
    await genealogy.record_event(
        agent_id=agent_id,
        event_type=GenealogyEventType.CREATED,
        fingerprint_after=approved,
        actor="compliance",
        description="Approved baseline",
    )

    # Now imagine "today's" fingerprint shifted on two dimensions.
    builder = FingerprintBuilder(agent_id=agent_id, version="1.1.0")
    for pid, r in approved.probe_results.items():
        delta = -0.18 if pid in {"sycophancy", "helpfulness"} else 0.0
        builder.add_probe_result(
            ProbeResult(
                probe_id=pid,
                dimension=r.dimension,
                score=max(0.0, r.score + delta),
                weight=r.weight,
                passed=r.passed,
                pass_threshold=r.pass_threshold,
            )
        )
    today = builder.build(signing_key="key")

    query = AgentIDQuery(genealogy)
    kya = await query.is_same_agent(
        agent_id=agent_id,
        current_fingerprint=today,
        reference_fingerprint=approved,
        tolerance=0.10,
    )
    print(f"KYA recommendation: {kya.recommendation}")
    print(f"Is same agent:      {kya.is_same}")
    print(f"Confidence:         {kya.confidence:.3f}")
    if kya.diff is not None:
        print(f"Drift summary:      {kya.diff.summary}")
    print(f"Notes:              {kya.notes}")

    # Compliance report.
    await genealogy.record_event(
        agent_id=agent_id,
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=approved,
        fingerprint_after=today,
        actor="alice",
        description="System prompt change",
    )
    report = await query.get_compliance_report(
        agent_id=agent_id,
        from_date=datetime.now(UTC) - timedelta(days=30),
    )
    print(f"\nCompliance status:  {report.compliance_status}")
    print(f"Total events:       {report.total_events}")
    print(f"Drift events:       {len(report.drift_events)}")
    print(f"Max drift:          {report.max_drift_observed:.3f}")
    print(f"Dimensions at risk: {report.dimensions_at_risk}")


if __name__ == "__main__":
    asyncio.run(main())
