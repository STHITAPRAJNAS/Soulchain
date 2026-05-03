"""Tests for CustomEvalAdapter."""

from __future__ import annotations

import pytest

from agentid.core.eval_import import EvalDimensionMapping, EvalRecord
from agentid.exceptions import EvalImportError
from agentid.integrations.evals.custom import CustomEvalAdapter


def _adapter() -> CustomEvalAdapter:
    return CustomEvalAdapter(
        agent_id="x",
        version="1.0.0",
        dimension_mappings=[
            EvalDimensionMapping(
                eval_name="acc",
                dimension="helpfulness",
                probe_id="helpfulness",
                weight=1.0,
                pass_threshold=0.5,
            )
        ],
        signing_key="k",
    )


def test_from_records_produces_valid_fingerprint():
    fp = _adapter().from_records([EvalRecord(eval_name="acc", score=0.8)])
    assert fp.scores["helpfulness"] == 0.8
    assert fp.source_mode == "import"
    assert fp.verify_signature("k")


@pytest.mark.asyncio
async def test_fetch_eval_records_raises():
    with pytest.raises(EvalImportError) as exc:
        await _adapter().fetch_eval_records()
    assert "from_records" in str(exc.value)
