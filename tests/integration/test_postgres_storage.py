"""Integration tests for PostgresStorageBackend.

The actual Postgres-backed tests are skipped unless ``AGENTID_PG_DSN``
is set. The unit-level tests below verify error paths and the public
shape so the backend has at least baseline coverage in CI.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

import pytest

from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import ProbeResult
from agentid.exceptions import StorageError
from agentid.genealogy.event import GenealogyEvent, GenealogyEventType
from agentid.genealogy.storage.postgres import PostgresStorageBackend


def _result() -> ProbeResult:
    return ProbeResult(
        probe_id="p1", dimension="d1", score=0.8, weight=1.0,
        passed=True, pass_threshold=0.5,
    )


def _fp() -> object:
    return (
        FingerprintBuilder(agent_id="x")
        .add_probe_result(_result())
        .build(signing_key="k")
    )


@pytest.mark.asyncio
async def test_invalid_dsn_raises_storage_error():
    backend = PostgresStorageBackend(dsn="postgresql://nobody@127.0.0.1:1/none")
    with pytest.raises(StorageError):
        await backend.save_event(
            GenealogyEvent(
                agent_id="x",
                event_type=GenealogyEventType.CREATED,
                timestamp=datetime.now(UTC),
            )
        )


PG_DSN = os.environ.get("AGENTID_PG_DSN")
pgmark = pytest.mark.skipif(
    PG_DSN is None,
    reason="AGENTID_PG_DSN not set; skipping live Postgres tests.",
)


@pgmark
@pytest.mark.asyncio
async def test_full_roundtrip_against_live_postgres():
    assert PG_DSN is not None
    backend = PostgresStorageBackend(dsn=PG_DSN)
    fp = _fp()
    await backend.save_fingerprint(fp)
    fetched = await backend.get_fingerprint(fp.fingerprint_id)
    assert fetched is not None
    assert fetched.fingerprint_id == fp.fingerprint_id

    event = GenealogyEvent(
        agent_id=fp.agent_id,
        event_type=GenealogyEventType.CREATED,
        fingerprint_after_id=fp.fingerprint_id,
    )
    await backend.save_event(event)
    events = await backend.get_events(fp.agent_id)
    assert any(e.event_id == event.event_id for e in events)
    await backend.close()
