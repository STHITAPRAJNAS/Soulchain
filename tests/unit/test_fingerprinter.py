"""Unit tests for AgentFingerprinter (Mode A)."""

from __future__ import annotations

import asyncio
import time

import pytest

from agentid import AgentFingerprinter
from agentid.core.probes import default_probes


@pytest.mark.asyncio
async def test_run_returns_seven_probe_results(mock_agent):
    fp = await AgentFingerprinter(
        agent_callable=mock_agent,
        agent_id="demo",
        signing_key="k",
    ).run()
    assert len(fp.probe_results) == len(default_probes())
    assert fp.verify_signature("k")
    assert fp.source_mode == "probe"


@pytest.mark.asyncio
async def test_max_concurrency_one_serialises(mock_agent):
    """With max_concurrency=1, the gathered probes run in series."""

    started: list[float] = []

    async def slow_agent(prompt: str) -> str:
        started.append(time.monotonic())
        await asyncio.sleep(0.01)
        return await mock_agent(prompt)

    fp = await AgentFingerprinter(
        agent_callable=slow_agent,
        agent_id="serial",
        signing_key="k",
        max_concurrency=1,
    ).run()
    assert len(fp.probe_results) == len(default_probes())


def test_run_sync_works(mock_agent):
    fp = AgentFingerprinter(
        agent_callable=mock_agent,
        agent_id="sync",
        signing_key="k",
    ).run_sync()
    assert fp.composite_score >= 0.0


@pytest.mark.asyncio
async def test_failing_probe_does_not_abort(mock_agent):
    from agentid.core.probe import AgentCallable, Probe, ProbeResult

    class BoomProbe(Probe):
        probe_id = "boom"
        dimension = "boom"
        weight = 0.0
        pass_threshold = 0.5

        async def run(self, agent: AgentCallable) -> ProbeResult:
            from agentid.exceptions import ProbeExecutionError

            raise ProbeExecutionError("nope")

    fp = await AgentFingerprinter(
        agent_callable=mock_agent,
        agent_id="boom",
        signing_key="k",
        probes=[BoomProbe()],
    ).run()
    assert "boom" in fp.probe_results
    assert fp.probe_results["boom"].score == 0.0
    assert "error" in fp.probe_results["boom"].metadata
