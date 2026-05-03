"""Genealogy event model.

A :class:`GenealogyEvent` is a node in the behavioral genealogy graph.
It records *what* happened (event_type), *who* did it (actor), and the
fingerprints before and after.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class GenealogyEventType(str, Enum):  # noqa: UP042 — str+Enum kept for dict-key/JSON parity
    """Vocabulary of recordable behavioral-version transitions."""

    CREATED = "created"
    PROMPT_UPDATE = "prompt_update"
    MODEL_UPGRADE = "model_upgrade"
    CONFIG_CHANGE = "config_change"
    FINE_TUNE = "fine_tune"
    MERGED = "merged"
    DEPRECATED = "deprecated"
    RUNTIME_OBSERVATION = "runtime_observation"
    DRIFT_DETECTED = "drift_detected"


class GenealogyEvent(BaseModel):
    """A single node in the behavioral genealogy graph."""

    model_config = ConfigDict(use_enum_values=False)

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    agent_id: str
    event_type: GenealogyEventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    parent_event_id: str | None = None
    fingerprint_before_id: str | None = None
    fingerprint_after_id: str | None = None
    actor: str | None = None
    description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


__all__ = ["GenealogyEvent", "GenealogyEventType"]
