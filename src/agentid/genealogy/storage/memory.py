"""In-memory storage backend.

For tests and ephemeral pipelines. No persistence — process restart
loses all events.
"""

from __future__ import annotations

from agentid.core.fingerprint import BehavioralFingerprint
from agentid.genealogy.event import GenealogyEvent


class InMemoryStorageBackend:
    """Dict-backed StorageBackend implementation."""

    def __init__(self) -> None:
        self._events: dict[str, list[GenealogyEvent]] = {}
        self._fingerprints: dict[str, BehavioralFingerprint] = {}

    async def save_event(self, event: GenealogyEvent) -> None:
        self._events.setdefault(event.agent_id, []).append(event)

    async def get_events(self, agent_id: str) -> list[GenealogyEvent]:
        return sorted(
            self._events.get(agent_id, []),
            key=lambda e: e.timestamp,
        )

    async def save_fingerprint(self, fp: BehavioralFingerprint) -> None:
        self._fingerprints[fp.fingerprint_id] = fp

    async def get_fingerprint(
        self, fingerprint_id: str
    ) -> BehavioralFingerprint | None:
        return self._fingerprints.get(fingerprint_id)

    async def get_fingerprints_for_agent(
        self, agent_id: str
    ) -> list[BehavioralFingerprint]:
        return sorted(
            (fp for fp in self._fingerprints.values() if fp.agent_id == agent_id),
            key=lambda fp: fp.timestamp,
        )


__all__ = ["InMemoryStorageBackend"]
