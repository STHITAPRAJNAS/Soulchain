"""Shared models and helpers for Mode B (eval import).

:class:`EvalDimensionMapping` describes how a single source-system
eval name (e.g. RAGAS ``faithfulness``) maps to an agentid dimension
(e.g. ``consistency``). :class:`EvalRecord` is the lightweight
intermediate format every adapter produces.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EvalDimensionMapping(BaseModel):
    """Map a single source eval to an agentid behavioral dimension."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    eval_name: str
    dimension: str
    probe_id: str | None = None
    # weight=0.0 signals "auto-normalise" — the adapter will distribute
    # weights evenly across all mappings whose weight is 0.
    weight: float = 0.0
    invert: bool = False
    # score_transform: optional callable applied AFTER inversion.
    score_transform: Callable[[float], float] | None = None
    pass_threshold: float = 0.60


class EvalRecord(BaseModel):
    """A single eval result fetched from any external system."""

    eval_name: str
    score: float
    sample_count: int = 1
    raw_samples: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


__all__ = ["EvalDimensionMapping", "EvalRecord"]
