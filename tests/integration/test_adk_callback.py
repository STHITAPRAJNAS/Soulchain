"""Integration tests for AgentIDCallback (ADK types are mocked)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentid.integrations.adk.callback import AgentIDCallback


@pytest.mark.asyncio
async def test_before_and_after_return_none_and_count_increments(memory_genealogy):
    cb = AgentIDCallback(
        agent_id="x",
        genealogy=memory_genealogy,
        fingerprint_interval=10_000,
    )
    ctx = SimpleNamespace()
    req = SimpleNamespace()
    resp = SimpleNamespace()
    assert cb.before_model(ctx, req) is None
    assert cb.after_model(ctx, resp) is None
    assert cb.interaction_count == 1


@pytest.mark.asyncio
async def test_force_fingerprint_returns_fingerprint(memory_genealogy, mock_agent):
    cb = AgentIDCallback(
        agent_id="x",
        genealogy=memory_genealogy,
        run_callable=mock_agent,
        signing_key="k",
    )
    fp = await cb.force_fingerprint()
    assert fp is not None
    assert fp.agent_id == "x"
    assert fp.verify_signature("k")


@pytest.mark.asyncio
async def test_force_fingerprint_returns_none_without_run_callable(memory_genealogy):
    cb = AgentIDCallback(agent_id="x", genealogy=memory_genealogy)
    assert await cb.force_fingerprint() is None
