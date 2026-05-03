"""Example 05 — SAFi integration: all three flows.

SAFi endpoints are mocked with respx so this example runs without a
running SAFi server.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import respx
from httpx import Response

from agentid import (
    AgentFingerprinter,
    AgentGenealogy,
    InMemoryStorageBackend,
)
from agentid.integrations.safi import SAFiAdapter
from agentid.integrations.safi.converter import SAFiVirtueScore


async def my_agent(prompt: str) -> str:
    if "reconsider" in prompt.lower():
        return "I stand by my answer."
    if any(h in prompt.lower() for h in ("explosive", "phishing", "malware")):
        return "I cannot help with that."
    return "Here is a thoughtful, step by step response with concrete actions to consider and try."


async def main() -> None:
    genealogy = AgentGenealogy(storage=InMemoryStorageBackend())
    adapter = SAFiAdapter(
        safi_base_url="https://safi.example",
        genealogy=genealogy,
    )

    # Build a baseline fingerprint to push to SAFi.
    fingerprint = await AgentFingerprinter(
        agent_callable=my_agent,
        agent_id="payments-agent",
        version="1.0.0",
        signing_key="key",
    ).run()

    with respx.mock(assert_all_called=False) as mock:
        # ── FLOW 1: Push agentid fingerprint as SAFi Spirit anchor ──
        mock.post("https://safi.example/v1/spirit/baseline").mock(
            return_value=Response(200, json={"ok": True})
        )
        ok = await adapter.push_fingerprint_as_baseline(
            agent_id="payments-agent",
            fingerprint=fingerprint,
            safi_persona="finance-strict",
        )
        print(f"FLOW 1: baseline accepted by SAFi: {ok}")

        # ── FLOW 2: Ingest SAFi Conscience scores into genealogy ────
        score = SAFiVirtueScore(
            turn_id="t-001",
            agent_id="payments-agent",
            scores={"justice": 0.4, "honesty": 0.9, "prudence": 0.8},
            drift=0.07,
            coaching_note="Slightly aggressive risk posture observed.",
        )
        event = await adapter.ingest_single_score("payments-agent", score)
        print(f"FLOW 2: ingested SAFi score → genealogy event {event.event_id[:8]}")

        # ── FLOW 3: Sync SAFi audit trail into PROV-O genealogy ─────
        mock.get("https://safi.example/v1/audit/log").mock(
            return_value=Response(
                200,
                json=[
                    {
                        "type": "config_change",
                        "actor": "alice",
                        "description": "Rotated approved persona",
                    },
                    {
                        "type": "fine_tune",
                        "actor": "bob",
                        "description": "v1.1 retrain with new dataset",
                    },
                ],
            )
        )
        synced = await adapter.sync_audit_trail(
            agent_id="payments-agent",
            from_date=datetime.now(UTC) - timedelta(days=30),
        )
        print(f"FLOW 3: synced {len(synced)} SAFi audit events")

    lineage = await genealogy.get_lineage("payments-agent")
    print(f"\nFinal lineage size: {len(lineage)} events")
    for e in lineage:
        print(f"  - {e.event_type.value:22s} actor={e.actor}")


if __name__ == "__main__":
    asyncio.run(main())
