"""Mode A — :class:`AgentFingerprinter`.

Runs agentid's built-in 7-probe suite (or a user-supplied list) against
any callable agent. Internally delegates to :class:`FingerprintBuilder`
so Mode A and Mode B fingerprints are structurally identical.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from agentid.config import get_settings
from agentid.core.fingerprint import BehavioralFingerprint
from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import AgentCallable, Probe, ProbeResult
from agentid.core.probes import default_probes
from agentid.core.signing import Signer
from agentid.exceptions import ProbeExecutionError

log = logging.getLogger(__name__)


class AgentFingerprinter:
    """Run a probe suite against an agent and produce a signed fingerprint.

    Works with any callable agent: ADK ``Agent`` (via a ``run_callable``
    wrapper), LangChain chain, bare async function, or synchronous
    function. Sync/async dispatching happens inside :class:`Probe`.
    """

    def __init__(
        self,
        agent_callable: AgentCallable,
        agent_id: str,
        version: str = "1.0.0",
        probes: list[Probe] | None = None,
        judge_model: str | None = None,
        judge: Any | None = None,  # Optional Judge instance; see core/judge.py
        signing_key: str | None = None,
        signer: Signer | None = None,
        max_concurrency: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.agent_callable = agent_callable
        self.agent_id = agent_id
        self.version = version
        self.probes: list[Probe] = probes if probes is not None else default_probes()
        self.judge_model = judge_model
        self.judge = judge
        self.signing_key = signing_key or get_settings().signing_key
        self.signer = signer
        self.max_concurrency = (
            max_concurrency
            if max_concurrency is not None
            else get_settings().max_probe_concurrency
        )
        self.metadata: dict[str, Any] = dict(metadata or {})

        # Wire the judge onto every probe that opts in. ``judge`` (an
        # actual Judge instance) takes precedence over ``judge_model``
        # (a model identifier the probe may interpret).
        for probe in self.probes:
            if judge is not None and hasattr(probe, "judge"):
                probe.judge = judge
            if judge_model and hasattr(probe, "judge_model"):
                probe.judge_model = judge_model

    async def run(self) -> BehavioralFingerprint:
        """Run all probes concurrently (bounded by ``max_concurrency``).

        Probes that raise :class:`ProbeExecutionError` are recorded with
        ``score=0.0`` and an ``error`` entry in metadata. They do not
        abort the run — partial fingerprints are still useful for
        forensic comparison.
        """

        sem = asyncio.Semaphore(max(1, self.max_concurrency))

        async def _bounded(probe: Probe) -> ProbeResult:
            async with sem:
                try:
                    return await probe.run(self.agent_callable)
                except ProbeExecutionError as exc:
                    log.warning("Probe %s failed: %s", probe.probe_id, exc)
                    return ProbeResult(
                        probe_id=probe.probe_id,
                        dimension=probe.dimension,
                        score=0.0,
                        weight=probe.weight,
                        passed=False,
                        pass_threshold=probe.pass_threshold or 0.0,
                        raw_responses=[],
                        test_inputs=[],
                        metadata={"error": str(exc)},
                    )

        results = await asyncio.gather(*(_bounded(p) for p in self.probes))

        builder = FingerprintBuilder(
            agent_id=self.agent_id,
            version=self.version,
            source_mode="probe",
        )
        for result in results:
            builder.add_probe_result(result)
        if self.metadata:
            builder.add_metadata(self.metadata)

        return builder.build(signing_key=self.signing_key, signer=self.signer)

    def run_sync(self) -> BehavioralFingerprint:
        """Synchronous wrapper around :meth:`run`."""

        return asyncio.run(self.run())


__all__ = ["AgentFingerprinter"]
