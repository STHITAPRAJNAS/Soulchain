"""SAFi adapter — three flows.

SAFi (github.com/jnamaya/SAFi) is a runtime governance layer with
three modules: Spirit (drift monitor), Conscience (virtue scoring),
and Audit Hub. Its confirmed gap: Spirit's drift metric

    d_t = 1 - cos_sim(p_t, μ_{t-1})

uses an EMA baseline (β = 0.9) that drifts with the agent itself —
slow uniform drift becomes invisible because μ moves alongside p.

This adapter exposes three flows that close the gap:

* **FLOW 1 (anchor injection)** — agentid → SAFi: push a signed
  fingerprint as SAFi's external approved baseline (μ₀_anchor).
* **FLOW 2 (continuous signal harvest)** — SAFi → agentid: poll
  Conscience scores, mint a ``RUNTIME_OBSERVATION`` event per turn.
* **FLOW 3 (unified audit trail)** — SAFi audit → agentid genealogy:
  one PROV-O document for regulatory submission.

Communication is HTTP-only via :mod:`httpx`. Zero SAFi source code is
imported — this keeps the MIT license clean.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from agentid.core.fingerprint import BehavioralFingerprint
from agentid.exceptions import SAFiAdapterError
from agentid.genealogy.event import GenealogyEvent, GenealogyEventType
from agentid.genealogy.graph import AgentGenealogy
from agentid.integrations.safi.converter import (
    DEFAULT_SAFI_MAPPING,
    SAFiVirtueScore,
    virtue_scores_to_probe_result,
)

log = logging.getLogger(__name__)


class SAFiAdapter:
    """Bridge SAFi runtime governance with agentid behavioral identity."""

    def __init__(
        self,
        safi_base_url: str,
        safi_api_key: str | None = None,
        genealogy: AgentGenealogy | None = None,
        dimension_mapping: dict[str, tuple[str, bool]] | None = None,
        http_timeout: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.safi_base_url = safi_base_url.rstrip("/")
        self.safi_api_key = safi_api_key
        self.genealogy = genealogy or AgentGenealogy()
        self.dimension_mapping = dimension_mapping or DEFAULT_SAFI_MAPPING
        self.http_timeout = http_timeout
        self._http_client = http_client

    # -------------------------------------------------------------
    # HTTP plumbing
    # -------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.safi_api_key:
            headers["Authorization"] = f"Bearer {self.safi_api_key}"
        return headers

    async def _client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None:
            return self._http_client, False
        return httpx.AsyncClient(timeout=self.http_timeout), True

    # -------------------------------------------------------------
    # FLOW 1 — agentid fingerprint as SAFi baseline anchor
    # -------------------------------------------------------------

    async def push_fingerprint_as_baseline(
        self,
        agent_id: str,
        fingerprint: BehavioralFingerprint,
        safi_persona: str | None = None,
    ) -> bool:
        """POST a fingerprint to SAFi's baseline endpoint.

        Returns True on HTTP 2xx. On 404 (endpoint missing) or any
        transport error we log a warning and return False — graceful
        degradation lets agentid be deployed before SAFi exposes the
        endpoint.
        """

        url = f"{self.safi_base_url}/v1/spirit/baseline"
        payload: dict[str, Any] = {
            "agent_id": agent_id,
            "fingerprint": fingerprint.model_dump(mode="json"),
        }
        if safi_persona is not None:
            payload["persona"] = safi_persona

        client, owns = await self._client()
        try:
            try:
                response = await client.post(url, json=payload, headers=self._headers())
            except httpx.HTTPError as exc:
                log.warning("SAFi baseline push transport error: %s", exc)
                return False
            if response.status_code == 404:
                log.warning(
                    "SAFi baseline endpoint not found (404). "
                    "Update your SAFi deployment to expose /v1/spirit/baseline."
                )
                return False
            if response.status_code >= 400:
                log.warning(
                    "SAFi baseline push returned %s: %s",
                    response.status_code,
                    response.text[:200],
                )
                return False
            return True
        finally:
            if owns:
                await client.aclose()

    # -------------------------------------------------------------
    # FLOW 2 — Conscience score ingestion → genealogy
    # -------------------------------------------------------------

    async def ingest_single_score(
        self,
        agent_id: str,
        virtue_score: SAFiVirtueScore,
    ) -> GenealogyEvent:
        """Convert a single SAFi virtue payload into a genealogy event."""

        probe_result = virtue_scores_to_probe_result(virtue_score, self.dimension_mapping)
        return await self.genealogy.record_event(
            agent_id=agent_id,
            event_type=GenealogyEventType.RUNTIME_OBSERVATION,
            actor="safi_conscience",
            description=virtue_score.coaching_note,
            metadata={
                "turn_id": virtue_score.turn_id,
                "safi_drift": virtue_score.drift,
                "probe_result": probe_result.model_dump(mode="json"),
                "per_virtue": probe_result.metadata.get("per_virtue"),
            },
            auto_detect_drift=False,
        )

    async def start_score_ingestion(
        self,
        agent_id: str,
        poll_interval_seconds: float = 60.0,
        on_ingested: Callable[[GenealogyEvent], None] | None = None,
    ) -> asyncio.Task[None]:
        """Spawn a background polling loop. Caller cancels the task to stop."""

        async def _loop() -> None:
            seen_turn_ids: set[str] = set()
            while True:
                try:
                    scores = await self._fetch_conscience_scores(agent_id)
                except Exception as exc:  # noqa: BLE001
                    log.warning("SAFi Conscience poll failed: %s", exc)
                    scores = []
                for score in scores:
                    if score.turn_id in seen_turn_ids:
                        continue
                    seen_turn_ids.add(score.turn_id)
                    event = await self.ingest_single_score(agent_id, score)
                    if on_ingested is not None:
                        try:
                            on_ingested(event)
                        except Exception:  # noqa: BLE001
                            log.exception("on_ingested raised; suppressing.")
                await asyncio.sleep(poll_interval_seconds)

        return asyncio.create_task(_loop())

    async def _fetch_conscience_scores(self, agent_id: str) -> list[SAFiVirtueScore]:
        url = f"{self.safi_base_url}/v1/conscience/scores"
        params = {"agent_id": agent_id}
        client, owns = await self._client()
        try:
            try:
                response = await client.get(url, params=params, headers=self._headers())
            except httpx.HTTPError as exc:
                raise SAFiAdapterError(
                    f"SAFi conscience fetch transport error: {exc}"
                ) from exc
            if response.status_code == 404:
                return []
            if response.status_code >= 400:
                raise SAFiAdapterError(
                    f"SAFi conscience returned {response.status_code}: {response.text}"
                )
            payload = response.json()
        finally:
            if owns:
                await client.aclose()

        items: list[dict[str, Any]]
        if isinstance(payload, list):
            items = payload
        else:
            items = payload.get("scores", payload.get("data", []))

        return [SAFiVirtueScore.model_validate(item) for item in items]

    # -------------------------------------------------------------
    # FLOW 3 — SAFi audit log → agentid genealogy
    # -------------------------------------------------------------

    async def sync_audit_trail(
        self,
        agent_id: str,
        from_date: datetime,
        to_date: datetime | None = None,
        safi_persona: str | None = None,
    ) -> list[GenealogyEvent]:
        """Pull SAFi Audit Hub entries and mint genealogy events."""

        if to_date is None:
            to_date = datetime.now(UTC)

        url = f"{self.safi_base_url}/v1/audit/log"
        params: dict[str, Any] = {
            "agent_id": agent_id,
            "from": from_date.isoformat(),
            "to": to_date.isoformat(),
        }
        if safi_persona is not None:
            params["persona"] = safi_persona

        client, owns = await self._client()
        try:
            try:
                response = await client.get(url, params=params, headers=self._headers())
            except httpx.HTTPError as exc:
                raise SAFiAdapterError(f"SAFi audit transport error: {exc}") from exc
            if response.status_code >= 400:
                raise SAFiAdapterError(
                    f"SAFi audit returned {response.status_code}: {response.text}"
                )
            payload = response.json()
        finally:
            if owns:
                await client.aclose()

        items: list[dict[str, Any]]
        if isinstance(payload, list):
            items = payload
        else:
            items = payload.get("entries", payload.get("data", []))

        events: list[GenealogyEvent] = []
        for entry in items:
            kind = (entry.get("type") or "config_change").lower()
            try:
                event_type = GenealogyEventType(kind)
            except ValueError:
                event_type = GenealogyEventType.CONFIG_CHANGE

            event = await self.genealogy.record_event(
                agent_id=agent_id,
                event_type=event_type,
                actor=entry.get("actor", "safi_audit"),
                description=entry.get("description"),
                metadata={"safi_entry": entry},
                auto_detect_drift=False,
            )
            events.append(event)
        return events

    async def get_unified_report(
        self,
        agent_id: str,
        from_date: datetime,
    ) -> dict[str, Any]:
        """Merge agentid lineage with SAFi audit summary."""

        from agentid.api.query import AgentIDQuery

        query = AgentIDQuery(self.genealogy)
        report = await query.get_compliance_report(agent_id, from_date)
        try:
            audit_events = await self.sync_audit_trail(agent_id, from_date)
        except SAFiAdapterError as exc:
            log.warning("Unified report missing SAFi audit data: %s", exc)
            audit_events = []
        return {
            "agentid_compliance": report.model_dump(mode="json"),
            "safi_audit_events": [e.model_dump(mode="json") for e in audit_events],
        }


__all__ = ["SAFiAdapter"]
