"""Langsmith eval import adapter.

Fetches per-evaluator aggregate scores from a Langsmith project run
and maps them to agentid dimensions.

Requires::

    pip install agentid[langsmith]

If the ``langsmith`` SDK is not installed, the adapter raises
:class:`EvalImportError` at construction time with a helpful install
hint, so failures surface early rather than mid-fetch.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

from agentid.core.eval_import import EvalDimensionMapping, EvalRecord
from agentid.exceptions import EvalImportError
from agentid.integrations.evals.base import EvalImportAdapter


class LangsmithEvalAdapter(EvalImportAdapter):
    """Imports eval scores from a Langsmith project."""

    source_label: str = "langsmith"

    def __init__(
        self,
        agent_id: str,
        version: str,
        langsmith_project: str,
        dimension_mappings: list[EvalDimensionMapping],
        langsmith_api_key: str | None = None,
        signing_key: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            version=version,
            dimension_mappings=dimension_mappings,
            signing_key=signing_key,
            metadata=metadata,
        )
        self.langsmith_project = langsmith_project
        self.langsmith_api_key = langsmith_api_key or os.getenv("LANGCHAIN_API_KEY")

    async def fetch_eval_records(
        self,
        run_id: str | None = None,
        dataset_name: str | None = None,
        **_: Any,
    ) -> list[EvalRecord]:
        try:
            from langsmith import Client
        except ImportError as exc:  # pragma: no cover — exercised via import failure
            raise EvalImportError(
                "langsmith is not installed. Install with: pip install agentid[langsmith]"
            ) from exc

        client = Client(api_key=self.langsmith_api_key)

        # Fetch the runs we care about. We aggregate feedback scores
        # across all runs in the (run_id-or-most-recent) project run.
        # Langsmith's API surface varies by version; we deliberately
        # use only the stable public methods (list_runs, list_feedback).
        try:
            if run_id is not None:
                runs_iter = [client.read_run(run_id)]
            else:
                runs_iter = list(
                    client.list_runs(
                        project_name=self.langsmith_project,
                        execution_order=1,
                        limit=100,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            raise EvalImportError(f"Failed to list Langsmith runs: {exc}") from exc

        if not runs_iter:
            return []

        # Aggregate feedback per evaluator key.
        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for run in runs_iter:
            try:
                feedback_list = client.list_feedback(run_ids=[str(run.id)])
            except Exception as exc:  # noqa: BLE001
                raise EvalImportError(
                    f"Failed to list feedback for run {run.id}: {exc}"
                ) from exc
            for fb in feedback_list:
                if fb.score is None:
                    continue
                sums[fb.key] += float(fb.score)
                counts[fb.key] += 1

        records: list[EvalRecord] = []
        for key, total in sums.items():
            n = counts[key]
            records.append(
                EvalRecord(
                    eval_name=key,
                    score=total / n if n else 0.0,
                    sample_count=n,
                    metadata={
                        "project": self.langsmith_project,
                        "dataset_name": dataset_name,
                    },
                )
            )

        if dataset_name is not None:
            for r in records:
                r.metadata["dataset_name"] = dataset_name
        return records


__all__ = ["LangsmithEvalAdapter"]
