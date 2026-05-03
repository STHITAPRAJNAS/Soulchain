"""Generic eval-import adapter — works with any eval system.

Caller assembles :class:`EvalRecord` objects from their own data
source (pytest results, CSV exports, internal scoring scripts) and
calls :meth:`from_records`. No external SDK required. This is the
escape hatch that makes agentid usable with internal enterprise
pipelines.
"""

from __future__ import annotations

from typing import Any

from agentid.core.eval_import import EvalRecord
from agentid.exceptions import EvalImportError
from agentid.integrations.evals.base import EvalImportAdapter


class CustomEvalAdapter(EvalImportAdapter):
    """Adapter for any eval system — no SDK required."""

    source_label: str = "custom"

    async def fetch_eval_records(self, **kwargs: Any) -> list[EvalRecord]:
        # Custom adapters intentionally do not fetch — the caller is
        # the source of truth. Any call here is a programming error.
        raise EvalImportError(
            "CustomEvalAdapter does not support fetch_eval_records(). "
            "Use from_records() with your own EvalRecord list instead."
        )


__all__ = ["CustomEvalAdapter"]
