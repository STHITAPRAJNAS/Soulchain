"""Storage backend protocol for AgentGenealogy."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agentid.core.fingerprint import BehavioralFingerprint
from agentid.genealogy.event import GenealogyEvent


@runtime_checkable
class StorageBackend(Protocol):
    """Protocol all genealogy storage backends implement."""

    async def save_event(self, event: GenealogyEvent) -> None: ...

    async def get_events(self, agent_id: str) -> list[GenealogyEvent]: ...

    async def save_fingerprint(self, fp: BehavioralFingerprint) -> None: ...

    async def get_fingerprint(
        self, fingerprint_id: str
    ) -> BehavioralFingerprint | None: ...

    async def get_fingerprints_for_agent(
        self, agent_id: str
    ) -> list[BehavioralFingerprint]: ...


__all__ = ["StorageBackend"]
