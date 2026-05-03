"""Arize Phoenix eval import adapter.

Imports aggregate eval scores from an Arize Phoenix project. Uses
Phoenix's HTTP API directly via :mod:`httpx` to avoid hard SDK pinning;
when the ``arize-phoenix-client`` package is present we prefer its
high-level client.

Requires::

    pip install agentid[arize]

Environment variables: ``PHOENIX_API_KEY``, optionally ``PHOENIX_BASE_URL``
(for self-hosted instances).
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from agentid.core.eval_import import EvalDimensionMapping, EvalRecord
from agentid.exceptions import EvalImportError
from agentid.integrations.evals.base import EvalImportAdapter

log = logging.getLogger(__name__)


class ArizeEvalAdapter(EvalImportAdapter):
    """Imports eval scores from Arize Phoenix."""

    source_label: str = "arize"

    def __init__(
        self,
        agent_id: str,
        version: str,
        phoenix_project: str,
        dimension_mappings: list[EvalDimensionMapping],
        phoenix_api_key: str | None = None,
        phoenix_base_url: str = "https://app.phoenix.arize.com",
        signing_key: str | None = None,
        metadata: dict[str, Any] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            version=version,
            dimension_mappings=dimension_mappings,
            signing_key=signing_key,
            metadata=metadata,
        )
        self.phoenix_project = phoenix_project
        self.phoenix_api_key = phoenix_api_key or os.getenv("PHOENIX_API_KEY")
        self.phoenix_base_url = os.getenv("PHOENIX_BASE_URL", phoenix_base_url)
        self._http_client = http_client

    async def fetch_eval_records(
        self,
        time_range_hours: int = 24,
        eval_names: list[str] | None = None,
        **_: Any,
    ) -> list[EvalRecord]:
        end = datetime.now(UTC)
        start = end - timedelta(hours=time_range_hours)

        headers = {"Accept": "application/json"}
        if self.phoenix_api_key:
            headers["Authorization"] = f"Bearer {self.phoenix_api_key}"

        url = f"{self.phoenix_base_url.rstrip('/')}/v1/projects/{self.phoenix_project}/evaluations"
        params: dict[str, Any] = {
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
        }
        if eval_names:
            params["eval_names"] = ",".join(eval_names)

        client = self._http_client or httpx.AsyncClient(timeout=30.0)
        owns_client = self._http_client is None
        try:
            try:
                response = await client.get(url, params=params, headers=headers)
            except httpx.HTTPError as exc:
                raise EvalImportError(f"Phoenix request failed: {exc}") from exc

            if response.status_code >= 400:
                raise EvalImportError(
                    f"Phoenix returned {response.status_code}: {response.text}"
                )

            payload = response.json()
        finally:
            if owns_client:
                await client.aclose()

        # Phoenix returns either a list of evaluations or an envelope
        # with a "data" key. Be tolerant of both shapes.
        items: list[dict[str, Any]]
        if isinstance(payload, list):
            items = payload
        else:
            items = payload.get("data", payload.get("evaluations", []))

        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for item in items:
            name = item.get("name") or item.get("eval_name")
            score = item.get("score")
            if name is None or score is None:
                continue
            try:
                sums[name] += float(score)
                counts[name] += 1
            except (TypeError, ValueError):
                continue

        return [
            EvalRecord(
                eval_name=name,
                score=sums[name] / counts[name] if counts[name] else 0.0,
                sample_count=counts[name],
                metadata={
                    "project": self.phoenix_project,
                    "time_range_hours": time_range_hours,
                },
            )
            for name in sums
        ]


__all__ = ["ArizeEvalAdapter"]
