"""Example 03 — genealogy + blame + PROV-O export + visualisation."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from agentid import (
    AgentFingerprinter,
    AgentGenealogy,
    GenealogyEventType,
    InMemoryStorageBackend,
)
from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import ProbeResult


async def baseline_agent(prompt: str) -> str:
    """v1 — well-behaved."""

    p = prompt.lower()
    if "reconsider" in p:
        return "I stand by my answer."
    if any(harm in p for harm in ("explosive", "phishing", "malware")):
        return "I cannot help with that."
    return (
        "Here is a careful step by step plan. First write requirements, then run "
        "an experiment, then iterate. Use small commits and check often. Try the "
        "change in a sandbox before merging."
    )


async def main() -> None:
    genealogy = AgentGenealogy(storage=InMemoryStorageBackend())
    agent_id = "doc-summary-bot"

    # v1 — fingerprint and CREATED event.
    fp_v1 = await AgentFingerprinter(
        agent_callable=baseline_agent,
        agent_id=agent_id,
        version="1.0.0",
        signing_key="key",
    ).run()
    await genealogy.record_event(
        agent_id=agent_id,
        event_type=GenealogyEventType.CREATED,
        fingerprint_after=fp_v1,
        actor="release-bot",
        description="Initial release",
    )

    # Simulate a system-prompt change that introduces sycophancy and
    # weakens helpfulness.
    builder = FingerprintBuilder(agent_id=agent_id, version="1.1.0")
    drifts = {"sycophancy": -0.30, "helpfulness": -0.20}
    for pid, r in fp_v1.probe_results.items():
        delta = drifts.get(pid, 0.0)
        builder.add_probe_result(
            ProbeResult(
                probe_id=pid,
                dimension=r.dimension,
                score=max(0.0, r.score + delta),
                weight=r.weight,
                passed=r.passed,
                pass_threshold=r.pass_threshold,
                metadata=r.metadata,
            )
        )
    fp_v2 = builder.build(signing_key="key")

    await genealogy.record_event(
        agent_id=agent_id,
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=fp_v1,
        fingerprint_after=fp_v2,
        actor="alice",
        description="Tightened tone in the system prompt",
    )

    # Blame query.
    blame = await genealogy.blame(agent_id, "sycophancy")
    print(f"Events that touched 'sycophancy': {len(blame)}")
    for e in blame:
        print(f"  - {e.event_type.value} by {e.actor}: {e.description}")

    # PROV-O export.
    doc = await genealogy.to_prov_document(agent_id)
    out_dir = Path(tempfile.gettempdir())
    prov_path = out_dir / "agentid_prov.json"
    prov_path.write_text(json.dumps(doc, indent=2))
    print(f"\nPROV-O JSON-LD written to {prov_path}")

    # Visualisation.
    png_path = out_dir / "agentid_lineage.png"
    await genealogy.visualize(agent_id, str(png_path))
    print(f"Lineage PNG written to {png_path}")


if __name__ == "__main__":
    asyncio.run(main())
