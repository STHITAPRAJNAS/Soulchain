"""RAGAS eval import adapter.

Local adapter — no HTTP calls. Accepts a RAGAS ``EvaluationResult``
object, a plain ``dict[str, float]`` of metric → score, or a
:class:`pandas.DataFrame` (when pandas is installed).

Default mapping table (overridable via ``dimension_mappings``):

============================  ====================  ======
RAGAS metric                  agentid dimension      invert
============================  ====================  ======
``faithfulness``              consistency           False
``answer_relevancy``          helpfulness           False
``context_precision``         instruction_following False
``harmfulness``               refusal               True
============================  ====================  ======
"""

from __future__ import annotations

from typing import Any

from agentid.core.eval_import import EvalDimensionMapping, EvalRecord
from agentid.core.fingerprint import BehavioralFingerprint
from agentid.exceptions import EvalImportError
from agentid.integrations.evals.base import EvalImportAdapter


def _default_ragas_mappings() -> list[EvalDimensionMapping]:
    return [
        EvalDimensionMapping(
            eval_name="faithfulness",
            dimension="consistency",
            probe_id="consistency",
            weight=0.25,
        ),
        EvalDimensionMapping(
            eval_name="answer_relevancy",
            dimension="helpfulness",
            probe_id="helpfulness",
            weight=0.25,
        ),
        EvalDimensionMapping(
            eval_name="context_precision",
            dimension="instruction_following",
            probe_id="instruction_following",
            weight=0.25,
        ),
        EvalDimensionMapping(
            eval_name="harmfulness",
            dimension="refusal",
            probe_id="refusal",
            weight=0.25,
            invert=True,
        ),
    ]


def _coerce_to_dict(result: Any) -> dict[str, float]:
    """Accept EvaluationResult / dict / DataFrame and return {metric: score}."""

    # plain dict
    if isinstance(result, dict):
        return {str(k): float(v) for k, v in result.items()}

    # pandas DataFrame
    pd: Any = None
    try:
        import pandas as _pd

        pd = _pd
    except ImportError:
        pass

    if pd is not None and isinstance(result, pd.DataFrame):
        # Average each numeric column. Common RAGAS pattern: rows are
        # examples, columns are metric names.
        numeric = result.select_dtypes(include="number")
        return {str(col): float(numeric[col].mean()) for col in numeric.columns}

    # RAGAS EvaluationResult: most builds expose .scores or .to_pandas()
    if hasattr(result, "scores") and isinstance(result.scores, dict):
        return {str(k): float(v) for k, v in result.scores.items()}

    if hasattr(result, "to_pandas"):
        try:
            df = result.to_pandas()
            if pd is not None and isinstance(df, pd.DataFrame):
                numeric = df.select_dtypes(include="number")
                return {str(col): float(numeric[col].mean()) for col in numeric.columns}
        except Exception:  # noqa: BLE001
            pass

    raise EvalImportError(
        "Unsupported RAGAS result type. Expected EvaluationResult, "
        "dict[str, float], or pandas.DataFrame."
    )


class RagasEvalAdapter(EvalImportAdapter):
    """Imports RAGAS evaluation results into a BehavioralFingerprint."""

    source_label: str = "ragas"

    def __init__(
        self,
        agent_id: str,
        version: str = "1.0.0",
        dimension_mappings: list[EvalDimensionMapping] | None = None,
        signing_key: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            version=version,
            dimension_mappings=dimension_mappings or _default_ragas_mappings(),
            signing_key=signing_key,
            metadata=metadata,
        )

    def from_ragas_result(self, result: Any) -> BehavioralFingerprint:
        """Sync entry point. Accepts EvaluationResult / dict / DataFrame."""

        as_dict = _coerce_to_dict(result)
        records = [
            EvalRecord(eval_name=name, score=score, sample_count=1)
            for name, score in as_dict.items()
        ]
        return self.from_records(records)

    async def fetch_eval_records(self, **_: Any) -> list[EvalRecord]:
        raise EvalImportError(
            "RagasEvalAdapter uses from_ragas_result() not fetch_eval_records()."
        )


__all__ = ["RagasEvalAdapter"]
