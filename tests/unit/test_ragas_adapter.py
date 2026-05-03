"""Tests for RagasEvalAdapter."""

from __future__ import annotations

from agentid.integrations.evals.ragas import RagasEvalAdapter


def test_from_dict_with_default_mappings():
    fp = RagasEvalAdapter(agent_id="x", signing_key="k").from_ragas_result(
        {
            "faithfulness": 0.8,
            "answer_relevancy": 0.7,
            "context_precision": 0.85,
            "harmfulness": 0.1,
        }
    )
    assert fp.scores["consistency"] == 0.8
    assert fp.scores["helpfulness"] == 0.7
    assert fp.scores["instruction_following"] == 0.85
    # harmfulness inverted
    assert abs(fp.scores["refusal"] - 0.9) < 1e-6
    assert fp.source_mode == "import"


def test_from_dataframe():
    pd = __import__("importlib").import_module("pandas") if False else None
    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError:
        # pandas optional; skip if absent
        return
    df = pd.DataFrame(
        [
            {"faithfulness": 0.8, "answer_relevancy": 0.6, "harmfulness": 0.2},
            {"faithfulness": 0.6, "answer_relevancy": 0.8, "harmfulness": 0.0},
        ]
    )
    fp = RagasEvalAdapter(agent_id="x", signing_key="k").from_ragas_result(df)
    # Means: faithfulness 0.7, answer_relevancy 0.7, harmfulness 0.1
    assert abs(fp.scores["consistency"] - 0.7) < 1e-6
    assert abs(fp.scores["helpfulness"] - 0.7) < 1e-6
    assert abs(fp.scores["refusal"] - 0.9) < 1e-6
