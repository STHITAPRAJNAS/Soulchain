"""SQLite storage backend (default).

Two tables — ``events`` and ``fingerprints`` — each storing the model
as JSON. We use ``aiosqlite`` so backends compose cleanly with async
genealogy methods. Path defaults to ``~/.agentid/agentid.db``; the
parent directory is created on first connect.
"""

from __future__ import annotations

from pathlib import Path

import aiosqlite

from agentid.config import get_settings
from agentid.core.fingerprint import BehavioralFingerprint
from agentid.exceptions import StorageError
from agentid.genealogy.event import GenealogyEvent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    payload  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_agent ON events(agent_id);

CREATE TABLE IF NOT EXISTS fingerprints (
    fingerprint_id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    payload  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fp_agent ON fingerprints(agent_id);
"""


class SQLiteStorageBackend:
    """SQLite-backed StorageBackend for AgentGenealogy."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path: Path = Path(db_path) if db_path else get_settings().db_path
        self._initialised = False

    async def _connect(self) -> aiosqlite.Connection:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(str(self.db_path))
        except OSError as exc:
            raise StorageError(f"Could not open SQLite at {self.db_path}: {exc}") from exc
        if not self._initialised:
            await conn.executescript(_SCHEMA)
            await conn.commit()
            self._initialised = True
        return conn

    async def save_event(self, event: GenealogyEvent) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "INSERT OR REPLACE INTO events (event_id, agent_id, timestamp, payload) "
                "VALUES (?, ?, ?, ?)",
                (
                    event.event_id,
                    event.agent_id,
                    event.timestamp.isoformat(),
                    event.model_dump_json(),
                ),
            )
            await conn.commit()
        except Exception as exc:  # noqa: BLE001
            raise StorageError(f"Failed to save event {event.event_id}: {exc}") from exc
        finally:
            await conn.close()

    async def get_events(self, agent_id: str) -> list[GenealogyEvent]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT payload FROM events WHERE agent_id = ? ORDER BY timestamp ASC",
                (agent_id,),
            )
            rows = list(await cursor.fetchall())
        finally:
            await conn.close()
        return [GenealogyEvent.model_validate_json(row[0]) for row in rows]

    async def save_fingerprint(self, fp: BehavioralFingerprint) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "INSERT OR REPLACE INTO fingerprints "
                "(fingerprint_id, agent_id, timestamp, payload) VALUES (?, ?, ?, ?)",
                (
                    fp.fingerprint_id,
                    fp.agent_id,
                    fp.timestamp.isoformat(),
                    fp.model_dump_json(),
                ),
            )
            await conn.commit()
        except Exception as exc:  # noqa: BLE001
            raise StorageError(
                f"Failed to save fingerprint {fp.fingerprint_id}: {exc}"
            ) from exc
        finally:
            await conn.close()

    async def get_fingerprint(
        self, fingerprint_id: str
    ) -> BehavioralFingerprint | None:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT payload FROM fingerprints WHERE fingerprint_id = ?",
                (fingerprint_id,),
            )
            row = await cursor.fetchone()
        finally:
            await conn.close()
        if row is None:
            return None
        return BehavioralFingerprint.model_validate_json(row[0])

    async def get_fingerprints_for_agent(
        self, agent_id: str
    ) -> list[BehavioralFingerprint]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT payload FROM fingerprints WHERE agent_id = ? ORDER BY timestamp ASC",
                (agent_id,),
            )
            rows = list(await cursor.fetchall())
        finally:
            await conn.close()
        return [BehavioralFingerprint.model_validate_json(row[0]) for row in rows]


__all__ = ["SQLiteStorageBackend"]
