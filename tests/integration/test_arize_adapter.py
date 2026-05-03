"""Integration tests for ArizeEvalAdapter using respx."""

from __future__ import annotations

import pytest
import respx
from httpx import Response

from agentid.core.eval_import import EvalDimensionMapping
from agentid.integrations.evals.arize import ArizeEvalAdapter


@pytest.mark.asyncio
@respx.mock
async def test_to_fingerprint_pulls_evaluations():
    respx.get(
        "https://app.phoenix.arize.com/v1/projects/proj/evaluations"
    ).mock(
        return_value=Response(
            200,
            json=[
                {"name": "faithfulness", "score": 0.9},
                {"name": "faithfulness", "score": 0.7},
                {"name": "relevancy", "score": 0.8},
            ],
        )
    )

    adapter = ArizeEvalAdapter(
        agent_id="x",
        version="1.0.0",
        phoenix_project="proj",
        phoenix_api_key="key",
        signing_key="k",
        dimension_mappings=[
            EvalDimensionMapping(
                eval_name="faithfulness",
                dimension="consistency",
                probe_id="consistency",
                weight=1.0,
                pass_threshold=0.5,
            ),
            EvalDimensionMapping(
                eval_name="relevancy",
                dimension="helpfulness",
                probe_id="helpfulness",
                weight=1.0,
                pass_threshold=0.5,
            ),
        ],
    )

    fp = await adapter.to_fingerprint(time_range_hours=12)
    assert abs(fp.scores["consistency"] - 0.8) < 1e-6  # average of 0.9 and 0.7
    assert fp.scores["helpfulness"] == 0.8
