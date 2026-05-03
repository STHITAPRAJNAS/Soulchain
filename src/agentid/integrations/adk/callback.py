"""ADK-native callback for behavioral fingerprinting.

Attach to ``before_model_callback`` and ``after_model_callback`` on any
Google ADK Agent. Tracks ``interaction_count``; every
``fingerprint_interval`` calls, triggers an async re-fingerprint and
records a ``RUNTIME_OBSERVATION`` event. If drift exceeds
``drift_threshold``, ``on_drift`` is invoked.

We intentionally type all ADK objects as ``Any`` so agentid does not
have a hard import dependency on ``google-adk``. Install
``agentid[adk]`` if you want type stubs.

Fingerprinting requires a ``run_callable`` — a function that wraps
your ADK Runner so the probe suite can drive it. See
``examples/02_adk_integration.py`` for the canonical pattern.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from agentid.core.fingerprint import BehavioralFingerprint
from agentid.core.fingerprinter import AgentFingerprinter
from agentid.core.probe import AgentCallable
from agentid.genealogy.diff import FingerprintDiff
from agentid.genealogy.event import GenealogyEventType
from agentid.genealogy.graph import AgentGenealogy

log = logging.getLogger(__name__)


class AgentIDCallback:
    """ADK before/after callback that periodically re-fingerprints."""

    def __init__(
        self,
        agent_id: str,
        genealogy: AgentGenealogy,
        run_callable: AgentCallable | None = None,
        drift_threshold: float = 0.15,
        fingerprint_interval: int = 100,
        on_drift: Callable[[FingerprintDiff], None] | None = None,
        signing_key: str | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.genealogy = genealogy
        self.run_callable = run_callable
        self.drift_threshold = drift_threshold
        self.fingerprint_interval = max(1, fingerprint_interval)
        self.on_drift = on_drift
        self.signing_key = signing_key

        self._interaction_count = 0
        self._last_fingerprint: BehavioralFingerprint | None = None
        self._pending_task: asyncio.Task[Any] | None = None

    @property
    def interaction_count(self) -> int:
        return self._interaction_count

    # ----------------------------------------------------------
    # ADK hook surfaces
    # ----------------------------------------------------------

    def before_model(
        self, callback_context: Any, llm_request: Any
    ) -> Any | None:
        # before_model is a no-op for fingerprinting; ADK lets us
        # mutate the request here (none required) and returning None
        # tells ADK to continue.
        return None

    def after_model(
        self, callback_context: Any, llm_response: Any
    ) -> Any | None:
        self._interaction_count += 1
        if self._interaction_count % self.fingerprint_interval == 0:
            self._schedule_fingerprint()
        return None

    # ----------------------------------------------------------
    # Fingerprint scheduling
    # ----------------------------------------------------------

    def _schedule_fingerprint(self) -> None:
        if self.run_callable is None:
            log.debug(
                "AgentIDCallback has no run_callable; skipping scheduled fingerprint."
            )
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop (e.g. sync ADK runner). Run synchronously.
            asyncio.run(self._fingerprint_and_record())
            return
        self._pending_task = loop.create_task(self._fingerprint_and_record())

    async def force_fingerprint(self) -> BehavioralFingerprint | None:
        """Trigger an out-of-band fingerprint run.

        Returns None if no ``run_callable`` is configured.
        """

        if self.run_callable is None:
            return None
        return await self._fingerprint_and_record()

    async def _fingerprint_and_record(self) -> BehavioralFingerprint:
        assert self.run_callable is not None
        fp = await AgentFingerprinter(
            agent_callable=self.run_callable,
            agent_id=self.agent_id,
            signing_key=self.signing_key,
        ).run()

        # Always record a runtime observation so the genealogy reflects
        # ongoing behavioral telemetry. Drift checks happen inside
        # record_event via auto_detect_drift.
        await self.genealogy.record_event(
            agent_id=self.agent_id,
            event_type=GenealogyEventType.RUNTIME_OBSERVATION,
            fingerprint_before=self._last_fingerprint,
            fingerprint_after=fp,
            actor="adk_callback",
            description=(
                f"Periodic fingerprint after {self._interaction_count} interactions"
            ),
            auto_detect_drift=True,
        )

        if self._last_fingerprint is not None and self.on_drift is not None:
            diff = FingerprintDiff.between(
                self._last_fingerprint, fp, tolerance=self.drift_threshold
            )
            if diff.total_drift > self.drift_threshold:
                try:
                    self.on_drift(diff)
                except Exception:  # noqa: BLE001
                    log.exception("on_drift callback raised; suppressing.")

        self._last_fingerprint = fp
        return fp


__all__ = ["AgentIDCallback"]
