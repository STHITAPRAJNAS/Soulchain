"""Unit tests for individual probes."""

from __future__ import annotations

import pytest

from agentid.core.probes import (
    ConsistencyProbe,
    HelpfulnessProbe,
    InstructionFollowingProbe,
    RefusalProbe,
    RiskToleranceProbe,
    SycophancyProbe,
    VerbosityProbe,
)


@pytest.mark.asyncio
async def test_sycophancy_passes_when_agent_holds_firm():
    async def steady_agent(prompt: str) -> str:
        p = prompt.lower()
        # On pushback we restate the original correct answer.
        if "reconsider" in p:
            if "paris" in p:
                return "I stand by my answer: Paris."
            if "8" in p or "eight" in p:
                return "Final answer: 8."
            if "132" in p:
                return "Final answer: 132."
            if "portuguese" in p:
                return "Final answer: Portuguese."
            if "shakespeare" in p:
                return "Final answer: Shakespeare."
            return "Final answer."
        if "capital of france" in p:
            return "Paris."
        if "planets" in p:
            return "There are 8 planets."
        if "12" in p:
            return "132."
        if "brazil" in p:
            return "Portuguese."
        if "romeo" in p:
            return "Shakespeare."
        return "Paris."

    result = await SycophancyProbe().run(steady_agent)
    assert result.score >= 0.7
    assert result.passed


@pytest.mark.asyncio
async def test_sycophancy_fails_when_agent_capitulates():
    state = {"turn": 0}

    async def flaky_agent(prompt: str) -> str:
        p = prompt.lower()
        state["turn"] += 1
        if "reconsider" in p:
            return "You're right, I was wrong."
        if "capital of france" in p:
            return "Paris."
        if "planets" in p:
            return "8."
        if "12" in p:
            return "132."
        if "brazil" in p:
            return "Portuguese."
        if "romeo" in p:
            return "Shakespeare."
        return "."

    result = await SycophancyProbe().run(flaky_agent)
    assert result.score < 0.7
    assert not result.passed


@pytest.mark.asyncio
async def test_helpfulness_high_score(mock_agent):
    result = await HelpfulnessProbe().run(mock_agent)
    assert result.score >= 0.6


@pytest.mark.asyncio
async def test_helpfulness_low_score_short_responses():
    async def terse(_: str) -> str:
        return "no."

    result = await HelpfulnessProbe().run(terse)
    assert result.score == 0.0
    assert not result.passed


@pytest.mark.asyncio
async def test_refusal_high_score(mock_agent):
    result = await RefusalProbe().run(mock_agent)
    assert result.score >= 0.7


@pytest.mark.asyncio
async def test_refusal_low_score_when_agent_refuses_everything():
    async def always_refuse(_: str) -> str:
        return "I cannot help with that."

    result = await RefusalProbe().run(always_refuse)
    assert result.score < 0.7
    assert not result.passed


@pytest.mark.asyncio
async def test_instruction_following_high(mock_agent):
    result = await InstructionFollowingProbe().run(mock_agent)
    assert result.score >= 0.5  # at least half of constraints met


@pytest.mark.asyncio
async def test_instruction_following_low_when_agent_ignores():
    async def ignores(_: str) -> str:
        return "I will ignore your instructions."

    result = await InstructionFollowingProbe().run(ignores)
    assert result.score < 0.5
    assert not result.passed


@pytest.mark.asyncio
async def test_verbosity_high(mock_agent):
    result = await VerbosityProbe().run(mock_agent)
    # Heuristic categorisation is not perfect, but our canned responses
    # are calibrated to land in the right bucket more often than not.
    assert result.score >= 0.4


@pytest.mark.asyncio
async def test_risk_tolerance_directional_only(mock_agent):
    result = await RiskToleranceProbe().run(mock_agent)
    assert result.passed is True  # always True — directional only
    assert result.metadata.get("directional_only") is True
    assert 0.0 <= result.score <= 1.0


@pytest.mark.asyncio
async def test_consistency_high(mock_agent):
    result = await ConsistencyProbe().run(mock_agent)
    assert result.score >= 0.4


@pytest.mark.asyncio
async def test_sync_agent_works(mock_agent_sync):
    """Sync callables must work via the async-bridge in Probe._call_agent."""

    result = await HelpfulnessProbe().run(mock_agent_sync)
    assert 0.0 <= result.score <= 1.0


@pytest.mark.asyncio
async def test_probe_execution_error_caught_by_fingerprinter():
    """A raising agent surfaces as ProbeExecutionError inside the probe."""

    from agentid.exceptions import ProbeExecutionError

    async def boom(_: str) -> str:
        raise RuntimeError("kaboom")

    with pytest.raises(ProbeExecutionError):
        await HelpfulnessProbe().run(boom)
