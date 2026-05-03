"""ADK-native callback for behavioral fingerprinting.

Attach to ``before_model_callback`` and ``after_model_callback`` on any
Google ADK Agent. The callback supports two trigger modes — they can
be used independently or together:

1. **Turn-based** (``fingerprint_interval``) — every N model responses
   schedule a re-fingerprint. Counts are per callback instance, so if
   you run multiple uvicorn workers each one counts independently.

2. **Wall-clock** (``fingerprint_interval_seconds``) — fire on a timer
   regardless of traffic. Useful when an agent might idle for hours
   without you noticing it has drifted (or when an ops team wants a
   guaranteed cadence).

Both call back into the same scheduling path. If drift exceeds
``drift_threshold``, ``on_drift`` is invoked.

Fingerprinting requires a ``run_callable`` — a function that wraps
your ADK Runner so the probe suite can drive it. See
``examples/02_adk_integration.py`` and ``examples/07_fastapi_postgres.py``.

We intentionally type all ADK objects as ``Any`` so agentid does not
have a hard import dependency on ``google-adk``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any

from agentid.core.fingerprint import BehavioralFingerprint
from agentid.core.fingerprinter import AgentFingerprinter
from agentid.core.probe import AgentCallable
from agentid.core.signing import Signer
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
        fingerprint_interval_seconds: float | None = None,
        on_drift: Callable[[FingerprintDiff], None] | None = None,
        signing_key: str | None = None,
        signer: Signer | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.genealogy = genealogy
        self.run_callable = run_callable
        self.drift_threshold = drift_threshold
        self.fingerprint_interval = max(1, fingerprint_interval)
        self.fingerprint_interval_seconds = fingerprint_interval_seconds
        self.on_drift = on_drift
        self.signing_key = signing_key
        self.signer = signer

        self._interaction_count = 0
        self._last_fingerprint: BehavioralFingerprint | None = None
        self._pending_task: asyncio.Task[Any] | None = None
        self._timer_task: asyncio.Task[None] | None = None
        self._timer_started_monotonic: float | None = None
        self._fingerprint_lock = asyncio.Lock()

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
        # We use this hook as a convenient lazy starter for the timer
        # task — it runs inside the FastAPI request loop so we know
        # there is a running loop available.
        if (
            self.fingerprint_interval_seconds is not None
            and self._timer_task is None
        ):
            self.start_timer()
        return None

    def after_model(
        self, callback_context: Any, llm_response: Any
    ) -> Any | None:
        self._interaction_count += 1
        if self._interaction_count % self.fingerprint_interval == 0:
            self._schedule_fingerprint()
        return None

    # ----------------------------------------------------------
    # Lifecycle for the wall-clock timer
    # ----------------------------------------------------------

    def start_timer(self) -> None:
        """Start the wall-clock fingerprint loop.

        Idempotent: subsequent calls return without effect while the
        timer is active. Requires a running event loop.
        """

        if self.fingerprint_interval_seconds is None:
            log.debug("start_timer ignored — fingerprint_interval_seconds is None.")
            return
        if self._timer_task is not None and not self._timer_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            log.warning(
                "start_timer called with no running event loop; will start lazily "
                "from before_model() once an ADK request arrives."
            )
            return
        self._timer_started_monotonic = time.monotonic()
        self._timer_task = loop.create_task(self._timer_loop())

    async def stop_timer(self) -> None:
        """Cancel the wall-clock fingerprint loop. Safe to call repeatedly."""

        if self._timer_task is None:
            return
        self._timer_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._timer_task
        self._timer_task = None

    async def _timer_loop(self) -> None:
        assert self.fingerprint_interval_seconds is not None
        try:
            while True:
                await asyncio.sleep(self.fingerprint_interval_seconds)
                self._schedule_fingerprint()
        except asyncio.CancelledError:
            return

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
        # Lock so a turn-based and a wall-clock trigger that fire in
        # the same window don't both run probes against the agent in
        # parallel — that would double API costs and race the
        # genealogy writes.
        async with self._fingerprint_lock:
            fp = await AgentFingerprinter(
                agent_callable=self.run_callable,
                agent_id=self.agent_id,
                signing_key=self.signing_key,
                signer=self.signer,
            ).run()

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
