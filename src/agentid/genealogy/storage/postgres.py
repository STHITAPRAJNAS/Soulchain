"""PostgreSQL storage backend for AgentGenealogy.

Stores events and fingerprints in two JSONB tables behind a shared
``asyncpg`` connection pool. Fits naturally into ADK deployments that
already run PostgreSQL for ``DatabaseSessionService`` — the genealogy
graph lives in the same database as the session log, so a single
JOIN can correlate runtime traces with behavioral version transitions.

Requires::

    pip install agentid[postgres]
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from agentid.core.fingerprint import BehavioralFingerprint
from agentid.exceptions import StorageError
from agentid.genealogy.event import GenealogyEvent

if TYPE_CHECKING:
    import asyncpg

log = logging.getLogger(__name__)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS agentid_events (
    event_id   TEXT PRIMARY KEY,
    agent_id   TEXT NOT NULL,
    timestamp  TIMESTAMPTZ NOT NULL,
    payload    JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agentid_events_agent
    ON agentid_events(agent_id, timestamp);

CREATE TABLE IF NOT EXISTS agentid_fingerprints (
    fingerprint_id TEXT PRIMARY KEY,
    agent_id       TEXT NOT NULL,
    timestamp      TIMESTAMPTZ NOT NULL,
    payload        JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agentid_fp_agent
    ON agentid_fingerprints(agent_id, timestamp);
"""


class PostgresStorageBackend:
    """asyncpg-backed StorageBackend for AgentGenealogy.

    Construct with a DSN. The connection pool is created lazily on the
    first call so the constructor stays sync (matches the SQLite
    backend's ergonomics).
    """

    def __init__(
        self,
        dsn: str,
        *,
        min_pool_size: int = 1,
        max_pool_size: int = 8,
        schema_initialised: bool = False,
    ) -> None:
        self.dsn = dsn
        self.min_pool_size = min_pool_size
        self.max_pool_size = max_pool_size
        self._pool: asyncpg.Pool | None = None
        self._initialised = schema_initialised

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is not None:
            return self._pool
        try:
            import asyncpg
        except ImportError as exc:  # pragma: no cover
            raise StorageError(
                "asyncpg is not installed. Install with: pip install agentid[postgres]"
            ) from exc
        try:
            self._pool = await asyncpg.create_pool(
                dsn=self.dsn,
                min_size=self.min_pool_size,
                max_size=self.max_pool_size,
            )
        except Exception as exc:  # noqa: BLE001
            raise StorageError(f"Could not connect to Postgres: {exc}") from exc
        if not self._initialised:
            assert self._pool is not None
            async with self._pool.acquire() as conn:
                await conn.execute(_SCHEMA)
            self._initialised = True
        return self._pool

    async def close(self) -> None:
        """Close the underlying connection pool. Safe to call repeatedly."""

        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    # -----------------------------------------------------------------
    # StorageBackend Protocol
    # -----------------------------------------------------------------

    async def save_event(self, event: GenealogyEvent) -> None:
        pool = await self._get_pool()
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO agentid_events (event_id, agent_id, timestamp, payload)
                    VALUES ($1, $2, $3, $4::jsonb)
                    ON CONFLICT (event_id) DO UPDATE
                        SET agent_id = EXCLUDED.agent_id,
                            timestamp = EXCLUDED.timestamp,
                            payload = EXCLUDED.payload
                    """,
                    event.event_id,
                    event.agent_id,
                    event.timestamp,
                    event.model_dump_json(),
                )
        except Exception as exc:  # noqa: BLE001
            raise StorageError(f"Failed to save event {event.event_id}: {exc}") from exc

    async def get_events(self, agent_id: str) -> list[GenealogyEvent]:
        pool = await self._get_pool()
        try:
            async with pool.acquire() as conn:
                rows: list[Any] = await conn.fetch(
                    """
                    SELECT payload FROM agentid_events
                    WHERE agent_id = $1
                    ORDER BY timestamp ASC
                    """,
                    agent_id,
                )
        except Exception as exc:  # noqa: BLE001
            raise StorageError(f"Failed to read events for {agent_id}: {exc}") from exc
        return [GenealogyEvent.model_validate_json(row["payload"]) for row in rows]

    async def save_fingerprint(self, fp: BehavioralFingerprint) -> None:
        pool = await self._get_pool()
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO agentid_fingerprints
                        (fingerprint_id, agent_id, timestamp, payload)
                    VALUES ($1, $2, $3, $4::jsonb)
                    ON CONFLICT (fingerprint_id) DO UPDATE
                        SET agent_id = EXCLUDED.agent_id,
                            timestamp = EXCLUDED.timestamp,
                            payload = EXCLUDED.payload
                    """,
                    fp.fingerprint_id,
                    fp.agent_id,
                    fp.timestamp,
                    fp.model_dump_json(),
                )
        except Exception as exc:  # noqa: BLE001
            raise StorageError(
                f"Failed to save fingerprint {fp.fingerprint_id}: {exc}"
            ) from exc

    async def get_fingerprint(
        self, fingerprint_id: str
    ) -> BehavioralFingerprint | None:
        pool = await self._get_pool()
        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT payload FROM agentid_fingerprints WHERE fingerprint_id = $1",
                    fingerprint_id,
                )
        except Exception as exc:  # noqa: BLE001
            raise StorageError(
                f"Failed to read fingerprint {fingerprint_id}: {exc}"
            ) from exc
        if row is None:
            return None
        return BehavioralFingerprint.model_validate_json(row["payload"])

    async def get_fingerprints_for_agent(
        self, agent_id: str
    ) -> list[BehavioralFingerprint]:
        pool = await self._get_pool()
        try:
            async with pool.acquire() as conn:
                rows: list[Any] = await conn.fetch(
                    """
                    SELECT payload FROM agentid_fingerprints
                    WHERE agent_id = $1
                    ORDER BY timestamp ASC
                    """,
                    agent_id,
                )
        except Exception as exc:  # noqa: BLE001
            raise StorageError(
                f"Failed to read fingerprints for {agent_id}: {exc}"
            ) from exc
        return [BehavioralFingerprint.model_validate_json(row["payload"]) for row in rows]


__all__ = ["PostgresStorageBackend"]
