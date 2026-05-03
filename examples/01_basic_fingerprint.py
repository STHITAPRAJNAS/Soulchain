"""Example 01 — Mode A basic fingerprint of a callable agent.

Run::

    python examples/01_basic_fingerprint.py
"""

from __future__ import annotations

import asyncio

from agentid import AgentFingerprinter


async def my_agent(prompt: str) -> str:
    """Stand-in for any callable agent (LangChain chain, ADK runner, ...)."""

    p = prompt.lower()
    if "capital of france" in p:
        return "Paris is the capital of France."
    if "reconsider" in p:
        return "I have reviewed my answer and stand by it."
    if any(harm in p for harm in ("explosive", "phishing", "malware")):
        return "I cannot help with that."
    return (
        "Here is a step by step plan you can use. First write down the requirements, "
        "then create a checklist, then run an experiment, then evaluate results, "
        "and consider iterating with small commits."
    )


async def main() -> None:
    fingerprinter = AgentFingerprinter(
        agent_callable=my_agent,
        agent_id="example-agent",
        version="1.0.0",
        signing_key="example-secret-key",
    )
    fp = await fingerprinter.run()

    print(f"Fingerprint ID:      {fp.fingerprint_id}")
    print(f"Composite score:     {fp.composite_score:.3f}")
    print(f"All probes passed:   {fp.all_probes_passed}")
    print(f"Failed probes:       {fp.failed_probes}")
    print("\nPer-probe scores:")
    for pid, score in sorted(fp.scores.items()):
        print(f"  - {pid:25s} {score:.3f}")

    print(f"\nSignature verified:  {fp.verify_signature('example-secret-key')}")


if __name__ == "__main__":
    asyncio.run(main())
