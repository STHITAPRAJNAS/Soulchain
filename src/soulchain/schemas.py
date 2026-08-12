"""Canonical interaction schema.

Every trace source (OpenTelemetry GenAI spans, OpenInference spans, raw
JSONL logs) is normalized into :class:`InteractionRecord` before any
feature extraction happens. This is the narrow waist of the system: the
baseline, the drift engine, and the attestation chain never see
vendor-specific telemetry.

Privacy boundary: raw request/response text lives on the record only for
in-process feature extraction. Everything that is persisted, hashed, or
signed uses :meth:`InteractionRecord.digest_view` — content digests plus
structural metadata — never the raw text.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolCallStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    UNKNOWN = "unknown"


class ToolCall(BaseModel):
    """A single tool/function invocation observed inside an interaction."""

    model_config = ConfigDict(frozen=True)

    name: str
    status: ToolCallStatus = ToolCallStatus.UNKNOWN
    latency_ms: float | None = None
    arguments_digest: str | None = Field(
        default=None,
        description="SHA-256 hex digest of the canonical tool arguments; raw arguments are never stored.",
    )


class InteractionRecord(BaseModel):
    """One normalized agent interaction (request -> reasoning -> tools -> response)."""

    model_config = ConfigDict(frozen=True)

    interaction_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    session_id: str | None = None
    agent_id: str | None = None

    request_text: str = ""
    response_text: str = ""
    reasoning_text: str | None = Field(
        default=None,
        description="Intermediate reasoning/plan text when the trace exposes it; optional.",
    )

    tool_calls: tuple[ToolCall, ...] = ()

    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    latency_ms: float | None = None
    error: bool = False

    model_name: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    def request_digest(self) -> str:
        return hashlib.sha256(self.request_text.encode("utf-8")).hexdigest()

    def response_digest(self) -> str:
        return hashlib.sha256(self.response_text.encode("utf-8")).hexdigest()

    def digest_view(self) -> dict[str, Any]:
        """Content-free projection of the record, safe to commit to.

        Contains digests of the texts plus structural metadata. Anyone who
        holds the raw logs can recompute this view and verify Merkle
        inclusion; anyone who holds only the commitments learns nothing
        about the content.
        """

        return {
            "interaction_id": self.interaction_id,
            "timestamp": self.timestamp.isoformat(),
            "session_id": self.session_id,
            "request_digest": self.request_digest(),
            "response_digest": self.response_digest(),
            "reasoning_digest": (
                hashlib.sha256(self.reasoning_text.encode("utf-8")).hexdigest()
                if self.reasoning_text is not None
                else None
            ),
            "tool_calls": [
                {
                    "name": tc.name,
                    "status": tc.status.value,
                    "arguments_digest": tc.arguments_digest,
                }
                for tc in self.tool_calls
            ],
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "model_name": self.model_name,
        }


__all__ = ["InteractionRecord", "ToolCall", "ToolCallStatus"]
