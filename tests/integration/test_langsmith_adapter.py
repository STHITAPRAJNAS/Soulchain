"""Integration tests for LangsmithEvalAdapter."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentid.core.eval_import import EvalDimensionMapping
from agentid.exceptions import EvalImportError
from agentid.integrations.evals.langsmith import LangsmithEvalAdapter


@pytest.mark.asyncio
async def test_to_fingerprint_with_mocked_client():
    """Use unittest.mock to stub the langsmith client."""

    fake_run = SimpleNamespace(id="run-1")
    fake_feedback = [
        SimpleNamespace(key="faithfulness", score=0.8),
        SimpleNamespace(key="answer_relevancy", score=0.7),
    ]

    class FakeClient:
        def __init__(self, *_, **__): ...
        def list_runs(self, **_):
            return [fake_run]
        def list_feedback(self, **_):
            return fake_feedback

    fake_module = SimpleNamespace(Client=FakeClient)

    adapter = LangsmithEvalAdapter(
        agent_id="x",
        version="1.0.0",
        langsmith_project="p",
        langsmith_api_key="key",
        signing_key="k",
        dimension_mappings=[
            EvalDimensionMapping(
                eval_name="faithfulness", dimension="consistency",
                probe_id="consistency", weight=1.0, pass_threshold=0.5,
            ),
            EvalDimensionMapping(
                eval_name="answer_relevancy", dimension="helpfulness",
                probe_id="helpfulness", weight=1.0, pass_threshold=0.5,
            ),
        ],
    )

    with patch.dict("sys.modules", {"langsmith": fake_module}):
        fp = await adapter.to_fingerprint()

    assert fp.scores["consistency"] == 0.8
    assert fp.scores["helpfulness"] == 0.7
    assert fp.source_mode == "import"


@pytest.mark.asyncio
async def test_missing_sdk_raises_install_hint():
    adapter = LangsmithEvalAdapter(
        agent_id="x",
        version="1.0.0",
        langsmith_project="p",
        langsmith_api_key="key",
        dimension_mappings=[],
    )
    # Simulate import failure by hiding any installed langsmith.
    import builtins as _builtins
    real_import = _builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "langsmith":
            raise ImportError("no langsmith")
        return real_import(name, *args, **kwargs)

    with (
        patch.object(_builtins, "__import__", fake_import),
        pytest.raises(EvalImportError) as exc,
    ):
        await adapter.fetch_eval_records()
    assert "agentid[langsmith]" in str(exc.value)
