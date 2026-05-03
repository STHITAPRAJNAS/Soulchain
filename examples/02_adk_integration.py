"""Example 02 — ADK Agent + AgentIDCallback.

Requires:: ``pip install agentid[adk]`` and a valid ``GOOGLE_API_KEY``.

The example demonstrates two things that are often confused:

1. The ``AgentIDCallback`` wires into ADK's ``before_model_callback``
   and ``after_model_callback`` — it counts interactions and
   periodically re-fingerprints.

2. Re-fingerprinting requires a ``run_callable`` — a function that
   wraps your ADK Runner so the probe suite can drive it. Without
   ``run_callable``, the callback runs as a counter only.

We mock the ADK pieces here so the example runs end-to-end without
network calls. Replace ``mock_agent`` and the SimpleNamespace stubs
with your real ADK Runner integration.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agentid.genealogy.event import GenealogyEventType
from agentid.genealogy.graph import AgentGenealogy
from agentid.genealogy.storage.memory import InMemoryStorageBackend
from agentid.integrations.adk import AgentIDCallback


async def adk_run_callable(prompt: str) -> str:
    """Replace this with: `await adk_runner.run_async(prompt)` etc."""

    return (
        "Here is a careful, step-by-step response with concrete actions. "
        "First, consider the requirements; then run a small experiment."
    ) * 2


async def main() -> None:
    genealogy = AgentGenealogy(storage=InMemoryStorageBackend())

    callback = AgentIDCallback(
        agent_id="payments-agent-v2",
        genealogy=genealogy,
        run_callable=adk_run_callable,
        drift_threshold=0.15,
        fingerprint_interval=5,  # tiny for the demo
        signing_key="example-key",
    )

    # Simulate ADK driving 6 turns through the callbacks. ADK passes
    # CallbackContext + LlmRequest/Response — we stub them.
    for _ in range(6):
        callback.before_model(SimpleNamespace(), SimpleNamespace())
        callback.after_model(SimpleNamespace(), SimpleNamespace())

    # Wait for the scheduled background fingerprint to finish.
    if callback._pending_task is not None:
        await callback._pending_task

    # Force a follow-up fingerprint after a "prompt update".
    fp = await callback.force_fingerprint()
    assert fp is not None

    await genealogy.record_event(
        agent_id="payments-agent-v2",
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_after=fp,
        actor="release-bot",
        description="System prompt changed for v2.1",
    )

    lineage = await genealogy.get_lineage("payments-agent-v2")
    print(f"Recorded {len(lineage)} genealogy events.")
    for e in lineage:
        print(f"  - {e.event_type.value:22s} actor={e.actor}")


if __name__ == "__main__":
    asyncio.run(main())
