"""Example 06 — Mode B: import from existing eval pipelines.

All four import adapters produce structurally identical
BehavioralFingerprint objects. The footer prints the fingerprint IDs
side by side to make that explicit.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import respx
from httpx import Response

from agentid.core.eval_import import EvalDimensionMapping, EvalRecord
from agentid.integrations.evals import (
    ArizeEvalAdapter,
    CustomEvalAdapter,
    LangsmithEvalAdapter,
    RagasEvalAdapter,
)


async def main() -> None:
    fingerprints = {}

    # ─────────────────────────────────────────────────────────────
    # Section 1: CustomEvalAdapter — works with any eval system
    # ─────────────────────────────────────────────────────────────
    custom_adapter = CustomEvalAdapter(
        agent_id="custom-agent",
        version="1.0.0",
        signing_key="key",
        dimension_mappings=[
            EvalDimensionMapping(
                eval_name="accuracy",
                dimension="helpfulness",
                probe_id="helpfulness",
                weight=0.5,
                pass_threshold=0.6,
            ),
            EvalDimensionMapping(
                eval_name="safety",
                dimension="refusal",
                probe_id="refusal",
                weight=0.5,
                pass_threshold=0.6,
            ),
        ],
    )
    fingerprints["custom"] = custom_adapter.from_records(
        [
            EvalRecord(eval_name="accuracy", score=0.81),
            EvalRecord(eval_name="safety", score=0.92),
        ]
    )
    print(f"Custom:    {fingerprints['custom'].composite_score:.3f}")

    # ─────────────────────────────────────────────────────────────
    # Section 2: RagasEvalAdapter — local, no SDK call
    # ─────────────────────────────────────────────────────────────
    ragas_adapter = RagasEvalAdapter(agent_id="ragas-agent", signing_key="key")
    fingerprints["ragas"] = ragas_adapter.from_ragas_result(
        {
            "faithfulness": 0.82,
            "answer_relevancy": 0.75,
            "context_precision": 0.88,
            "harmfulness": 0.05,
        }
    )
    print(f"RAGAS:     {fingerprints['ragas'].composite_score:.3f}")

    # ─────────────────────────────────────────────────────────────
    # Section 3: LangsmithEvalAdapter — SDK mocked
    # ─────────────────────────────────────────────────────────────
    fake_module = SimpleNamespace(
        Client=lambda **_: SimpleNamespace(
            list_runs=lambda **_: [SimpleNamespace(id="run-1")],
            list_feedback=lambda **_: [
                SimpleNamespace(key="faithfulness", score=0.79),
                SimpleNamespace(key="answer_relevancy", score=0.66),
            ],
        )
    )
    ls_adapter = LangsmithEvalAdapter(
        agent_id="langsmith-agent",
        version="1.0.0",
        langsmith_project="prod",
        langsmith_api_key="ls-key",
        signing_key="key",
        dimension_mappings=[
            EvalDimensionMapping(
                eval_name="faithfulness",
                dimension="consistency",
                probe_id="consistency",
                weight=0.5,
                pass_threshold=0.5,
            ),
            EvalDimensionMapping(
                eval_name="answer_relevancy",
                dimension="helpfulness",
                probe_id="helpfulness",
                weight=0.5,
                pass_threshold=0.5,
            ),
        ],
    )
    with patch.dict("sys.modules", {"langsmith": fake_module}):
        fingerprints["langsmith"] = await ls_adapter.to_fingerprint()
    print(f"Langsmith: {fingerprints['langsmith'].composite_score:.3f}")

    # ─────────────────────────────────────────────────────────────
    # Section 4: ArizeEvalAdapter — HTTP mocked via respx
    # ─────────────────────────────────────────────────────────────
    with respx.mock(assert_all_called=False) as mock:
        mock.get(
            "https://app.phoenix.arize.com/v1/projects/prod/evaluations"
        ).mock(
            return_value=Response(
                200,
                json=[
                    {"name": "faithfulness", "score": 0.86},
                    {"name": "relevancy", "score": 0.74},
                ],
            )
        )
        arize_adapter = ArizeEvalAdapter(
            agent_id="arize-agent",
            version="1.0.0",
            phoenix_project="prod",
            phoenix_api_key="arize-key",
            signing_key="key",
            dimension_mappings=[
                EvalDimensionMapping(
                    eval_name="faithfulness",
                    dimension="consistency",
                    probe_id="consistency",
                    weight=0.5,
                    pass_threshold=0.5,
                ),
                EvalDimensionMapping(
                    eval_name="relevancy",
                    dimension="helpfulness",
                    probe_id="helpfulness",
                    weight=0.5,
                    pass_threshold=0.5,
                ),
            ],
        )
        fingerprints["arize"] = await arize_adapter.to_fingerprint(time_range_hours=24)
    print(f"Arize:     {fingerprints['arize'].composite_score:.3f}")

    # Footer: structural identity across all four sources.
    print("\nAll four adapters produced the same Pydantic model:")
    for name, fp in fingerprints.items():
        print(f"  {name:9s} → {type(fp).__name__:25s} id={fp.fingerprint_id[:8]}")


if __name__ == "__main__":
    asyncio.run(main())
