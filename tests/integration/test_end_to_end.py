"""End-to-end integration tests covering Mode A and Mode B flows."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from agentid import AgentFingerprinter, AgentIDQuery, FingerprintBuilder
from agentid.core.eval_import import EvalDimensionMapping, EvalRecord
from agentid.core.probe import ProbeResult
from agentid.genealogy.event import GenealogyEventType
from agentid.integrations.evals.custom import CustomEvalAdapter


@pytest.mark.asyncio
async def test_mode_a_end_to_end(memory_genealogy, mock_agent):
    fp_v1 = await AgentFingerprinter(
        agent_callable=mock_agent,
        agent_id="end-to-end",
        version="1.0.0",
        signing_key="k",
    ).run()
    await memory_genealogy.record_event(
        agent_id="end-to-end",
        event_type=GenealogyEventType.CREATED,
        fingerprint_after=fp_v1,
        actor="ci",
    )

    # Simulate a prompt-update by hand-crafting a v2 with shifted scores.
    builder = FingerprintBuilder(agent_id="end-to-end", version="2.0.0")
    for pid, r in fp_v1.probe_results.items():
        delta = -0.20 if pid == "helpfulness" else 0.0
        builder.add_probe_result(
            ProbeResult(
                probe_id=pid,
                dimension=r.dimension,
                score=max(0.0, r.score + delta),
                weight=r.weight,
                passed=r.passed,
                pass_threshold=r.pass_threshold,
                metadata=r.metadata,
            )
        )
    fp_v2 = builder.build(signing_key="k")
    await memory_genealogy.record_event(
        agent_id="end-to-end",
        event_type=GenealogyEventType.PROMPT_UPDATE,
        fingerprint_before=fp_v1,
        fingerprint_after=fp_v2,
        actor="alice",
    )

    query = AgentIDQuery(memory_genealogy)
    result = await query.is_same_agent(
        agent_id="end-to-end",
        current_fingerprint=fp_v2,
        reference_fingerprint=fp_v1,
        tolerance=0.10,
    )
    assert result.recommendation in {"REVIEW_REQUIRED", "REJECTED"}

    report = await query.get_compliance_report(
        agent_id="end-to-end",
        from_date=datetime.now(UTC) - timedelta(hours=1),
    )
    assert report.total_events >= 2


@pytest.mark.asyncio
async def test_mode_b_end_to_end(memory_genealogy):
    adapter = CustomEvalAdapter(
        agent_id="mode-b",
        version="1.0.0",
        signing_key="k",
        dimension_mappings=[
            EvalDimensionMapping(
                eval_name="acc",
                dimension="helpfulness",
                probe_id="helpfulness",
                weight=1.0,
                pass_threshold=0.5,
            )
        ],
    )
    fp = adapter.from_records([EvalRecord(eval_name="acc", score=0.85)])
    await memory_genealogy.record_event(
        agent_id="mode-b",
        event_type=GenealogyEventType.CREATED,
        fingerprint_after=fp,
        actor="ci",
    )

    query = AgentIDQuery(memory_genealogy)
    same = await query.is_same_agent(
        agent_id="mode-b",
        current_fingerprint=fp,
        reference_fingerprint=fp,
    )
    assert same.recommendation == "APPROVED"


def test_modes_a_and_b_produce_same_pydantic_model(sample_fingerprint):
    adapter = CustomEvalAdapter(
        agent_id="x",
        version="1.0.0",
        signing_key="k",
        dimension_mappings=[
            EvalDimensionMapping(
                eval_name="acc",
                dimension="helpfulness",
                probe_id="helpfulness",
                weight=1.0,
                pass_threshold=0.5,
            )
        ],
    )
    fp = adapter.from_records([EvalRecord(eval_name="acc", score=0.7)])
    assert type(fp) is type(sample_fingerprint)
