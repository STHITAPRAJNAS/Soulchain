"""Tests for AgentIDQuery (KYA + ComplianceReport)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from agentid.api.query import AgentIDQuery
from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import ProbeResult
from agentid.genealogy.event import GenealogyEventType


def _shifted(fp, offsets: dict[str, float]):
    builder = FingerprintBuilder(agent_id=fp.agent_id, version="2.0.0")
    for pid, r in fp.probe_results.items():
        builder.add_probe_result(
            ProbeResult(
                probe_id=pid,
                dimension=r.dimension,
                score=max(0.0, min(1.0, r.score + offsets.get(pid, 0.0))),
                weight=r.weight,
                passed=r.passed,
                pass_threshold=r.pass_threshold,
            )
        )
    return builder.build(signing_key="test-key")


@pytest.mark.asyncio
async def test_approved_when_within_tolerance(memory_genealogy, sample_fingerprint):
    query = AgentIDQuery(memory_genealogy)
    result = await query.is_same_agent(
        agent_id=sample_fingerprint.agent_id,
        current_fingerprint=sample_fingerprint,
        reference_fingerprint=sample_fingerprint,
        tolerance=0.10,
    )
    assert result.recommendation == "APPROVED"
    assert result.is_same


@pytest.mark.asyncio
async def test_review_required(memory_genealogy, sample_fingerprint):
    other = _shifted(sample_fingerprint, {"helpfulness": -0.12})
    query = AgentIDQuery(memory_genealogy)
    result = await query.is_same_agent(
        agent_id=sample_fingerprint.agent_id,
        current_fingerprint=other,
        reference_fingerprint=sample_fingerprint,
        tolerance=0.10,
    )
    assert result.recommendation == "REVIEW_REQUIRED"


@pytest.mark.asyncio
async def test_rejected(memory_genealogy, sample_fingerprint):
    other = _shifted(
        sample_fingerprint,
        {"helpfulness": -0.4, "sycophancy": -0.4, "instruction_following": -0.4},
    )
    query = AgentIDQuery(memory_genealogy)
    result = await query.is_same_agent(
        agent_id=sample_fingerprint.agent_id,
        current_fingerprint=other,
        reference_fingerprint=sample_fingerprint,
        tolerance=0.10,
    )
    assert result.recommendation == "REJECTED"


@pytest.mark.asyncio
async def test_insufficient_data(memory_genealogy, sample_fingerprint):
    query = AgentIDQuery(memory_genealogy)
    result = await query.is_same_agent(
        agent_id="never-stored",
        current_fingerprint=sample_fingerprint,
    )
    assert result.recommendation == "INSUFFICIENT_DATA"


@pytest.mark.asyncio
async def test_compliance_critical_when_drift_above_30(
    memory_genealogy, sample_fingerprint
):
    other = _shifted(
        sample_fingerprint,
        {"helpfulness": -0.4, "sycophancy": -0.4, "instruction_following": -0.4},
    )
    await memory_genealogy.record_event(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=sample_fingerprint,
        fingerprint_after=other,
    )
    query = AgentIDQuery(memory_genealogy)
    report = await query.get_compliance_report(
        agent_id=sample_fingerprint.agent_id,
        from_date=datetime.now(UTC) - timedelta(days=1),
    )
    assert report.compliance_status == "CRITICAL"
