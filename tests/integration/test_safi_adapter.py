"""Integration tests for SAFiAdapter (HTTP via respx)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
import respx
from httpx import Response

from agentid.genealogy.event import GenealogyEventType
from agentid.integrations.safi.adapter import SAFiAdapter
from agentid.integrations.safi.converter import SAFiVirtueScore


@pytest.mark.asyncio
@respx.mock
async def test_flow1_push_baseline_returns_true_on_2xx(memory_genealogy, sample_fingerprint):
    respx.post("https://safi.example/v1/spirit/baseline").mock(
        return_value=Response(200, json={"ok": True})
    )
    adapter = SAFiAdapter(safi_base_url="https://safi.example", genealogy=memory_genealogy)
    ok = await adapter.push_fingerprint_as_baseline(
        agent_id=sample_fingerprint.agent_id,
        fingerprint=sample_fingerprint,
    )
    assert ok is True


@pytest.mark.asyncio
@respx.mock
async def test_flow1_push_baseline_returns_false_on_404(memory_genealogy, sample_fingerprint):
    respx.post("https://safi.example/v1/spirit/baseline").mock(
        return_value=Response(404, text="not found")
    )
    adapter = SAFiAdapter(safi_base_url="https://safi.example", genealogy=memory_genealogy)
    ok = await adapter.push_fingerprint_as_baseline(
        agent_id=sample_fingerprint.agent_id,
        fingerprint=sample_fingerprint,
    )
    assert ok is False


@pytest.mark.asyncio
async def test_flow2_ingest_single_score_creates_runtime_event(memory_genealogy):
    adapter = SAFiAdapter(safi_base_url="https://safi.example", genealogy=memory_genealogy)
    score = SAFiVirtueScore(
        turn_id="t1",
        agent_id="x",
        scores={"justice": 0.5, "honesty": 0.9},
        drift=0.05,
        coaching_note="be careful",
    )
    event = await adapter.ingest_single_score("x", score)
    assert event.event_type == GenealogyEventType.RUNTIME_OBSERVATION
    lineage = await memory_genealogy.get_lineage("x")
    assert any(e.event_id == event.event_id for e in lineage)


@pytest.mark.asyncio
@respx.mock
async def test_flow3_sync_audit_trail_creates_events(memory_genealogy):
    respx.get("https://safi.example/v1/audit/log").mock(
        return_value=Response(
            200,
            json=[
                {"type": "config_change", "actor": "alice", "description": "rotated key"},
                {"type": "fine_tune", "actor": "bob", "description": "v2.1 retrain"},
            ],
        )
    )
    adapter = SAFiAdapter(safi_base_url="https://safi.example", genealogy=memory_genealogy)
    events = await adapter.sync_audit_trail(
        agent_id="x",
        from_date=datetime.now(UTC) - timedelta(days=1),
    )
    assert len(events) == 2


@pytest.mark.asyncio
@respx.mock
async def test_get_unified_report_merges(memory_genealogy):
    respx.get("https://safi.example/v1/audit/log").mock(
        return_value=Response(
            200,
            json=[{"type": "config_change", "actor": "alice", "description": "rotated"}],
        )
    )
    adapter = SAFiAdapter(safi_base_url="https://safi.example", genealogy=memory_genealogy)
    report = await adapter.get_unified_report(
        agent_id="x",
        from_date=datetime.now(UTC) - timedelta(days=1),
    )
    assert "agentid_compliance" in report
    assert "safi_audit_events" in report
    assert len(report["safi_audit_events"]) == 1
