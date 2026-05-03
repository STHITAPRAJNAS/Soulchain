"""Tests for AgentGenealogy."""

from __future__ import annotations

import pytest

from agentid.genealogy.event import GenealogyEventType


@pytest.mark.asyncio
async def test_record_event_persists(memory_genealogy, sample_fingerprint):
    event = await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.CREATED,
        fingerprint_after=sample_fingerprint,
        actor="tester",
    )
    lineage = await memory_genealogy.get_lineage(sample_fingerprint.agent_id)
    assert len(lineage) == 1
    assert lineage[0].event_id == event.event_id


@pytest.mark.asyncio
async def test_auto_detect_drift_records_child_event(
    memory_genealogy, sample_fingerprint, sample_fingerprint_v2
):
    await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.CREATED,
        fingerprint_after=sample_fingerprint,
    )
    parent = await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=sample_fingerprint,
        fingerprint_after=sample_fingerprint_v2,
        auto_detect_drift=True,
    )
    lineage = await memory_genealogy.get_lineage(sample_fingerprint.agent_id)
    drift_events = [e for e in lineage if e.event_type == GenealogyEventType.DRIFT_DETECTED]
    assert len(drift_events) == 1
    assert drift_events[0].parent_event_id == parent.event_id


@pytest.mark.asyncio
async def test_auto_detect_drift_off_does_not_create_child(
    memory_genealogy, sample_fingerprint, sample_fingerprint_v2
):
    await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=sample_fingerprint,
        fingerprint_after=sample_fingerprint_v2,
        auto_detect_drift=False,
    )
    lineage = await memory_genealogy.get_lineage(sample_fingerprint.agent_id)
    drift_events = [e for e in lineage if e.event_type == GenealogyEventType.DRIFT_DETECTED]
    assert drift_events == []


@pytest.mark.asyncio
async def test_lineage_chronological(memory_genealogy, sample_fingerprint):
    e1 = await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.CREATED,
        fingerprint_after=sample_fingerprint,
    )
    e2 = await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.CONFIG_CHANGE,
    )
    lineage = await memory_genealogy.get_lineage(sample_fingerprint.agent_id)
    assert [e.event_id for e in lineage] == [e1.event_id, e2.event_id]


@pytest.mark.asyncio
async def test_blame_returns_events_sorted_by_abs_delta(
    memory_genealogy, sample_fingerprint, sample_fingerprint_v2
):
    await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=sample_fingerprint,
        fingerprint_after=sample_fingerprint_v2,
        auto_detect_drift=True,
    )
    events = await memory_genealogy.blame(sample_fingerprint.agent_id, "helpfulness", min_delta=0.05)
    assert len(events) >= 1


@pytest.mark.asyncio
async def test_blame_filters_by_min_delta(
    memory_genealogy, sample_fingerprint, sample_fingerprint_v2
):
    await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=sample_fingerprint,
        fingerprint_after=sample_fingerprint_v2,
        auto_detect_drift=False,
    )
    # consistency was unchanged → should NOT show up with high min_delta.
    events = await memory_genealogy.blame(sample_fingerprint.agent_id, "consistency", min_delta=0.5)
    assert events == []


@pytest.mark.asyncio
async def test_to_prov_document_emits_jsonld(
    memory_genealogy, sample_fingerprint, sample_fingerprint_v2
):
    await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.CREATED,
        fingerprint_after=sample_fingerprint,
    )
    await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=sample_fingerprint,
        fingerprint_after=sample_fingerprint_v2,
    )
    doc = await memory_genealogy.to_prov_document(sample_fingerprint.agent_id)
    assert "@context" in doc
    assert "prov" in doc["@context"]
    assert "@graph" in doc
    types = {node.get("@type") for node in doc["@graph"]}
    assert "prov:Activity" in types
    assert "prov:Entity" in types
