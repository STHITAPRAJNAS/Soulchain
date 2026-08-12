"""OpenTelemetry GenAI semantic-convention adapter.

Consumes span dictionaries carrying the ``gen_ai.*`` attribute namespace
defined by the OpenTelemetry GenAI semantic conventions (inference spans
with ``gen_ai.operation.name`` of ``chat`` / ``text_completion`` /
``generate_content``, tool-execution spans with ``execute_tool``), plus
the content fields that different convention versions and vendors have
used (``gen_ai.input.messages`` / ``gen_ai.output.messages``,
``gen_ai.prompt`` / ``gen_ai.completion``). The conventions are still
marked experimental upstream, so the adapter is deliberately tolerant:
it reads every known spelling and degrades gracefully when content
capture is disabled (structural features still work; text features skip).

Grouping model: spans sharing a ``trace_id`` form one logical agent
invocation. Each inference span becomes one interaction; tool spans are
attached to the interaction they belong to by parent-child relationship
when available, else by time containment.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from soulchain.ingest.base import attributes_to_dict, coerce_int
from soulchain.schemas import InteractionRecord, ToolCall, ToolCallStatus

_INFERENCE_OPS = {"chat", "text_completion", "generate_content", "invoke_agent"}
_TOOL_OPS = {"execute_tool"}


def _messages_text(value: Any, roles: set[str]) -> str:
    """Flatten a gen_ai messages structure (list or JSON string) to text."""

    if value is None:
        return ""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    parts: list[str] = []
    if isinstance(value, list):
        for message in value:
            if not isinstance(message, dict):
                parts.append(str(message))
                continue
            if roles and str(message.get("role", "")).lower() not in roles:
                continue
            content = message.get("content", message.get("parts", ""))
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        parts.append(str(part.get("content", part.get("text", ""))))
                    else:
                        parts.append(str(part))
            elif content:
                parts.append(str(content))
    return "\n".join(p for p in parts if p)


def _span_time(span: dict[str, Any], key: str) -> datetime | None:
    raw = span.get(key) or span.get(f"{key}_unix_nano") or span.get(f"{key}UnixNano")
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw
    try:
        nanos = int(raw)
        return datetime.fromtimestamp(nanos / 1e9, tz=UTC)
    except (TypeError, ValueError, OSError):
        return None


class OTelGenAIAdapter:
    """Normalize OTel GenAI spans into interaction records."""

    def records(self, source: Iterable[dict[str, Any]]) -> list[InteractionRecord]:
        normalized = (self._normalize_span(s) for s in source)
        spans = [s for s in normalized if s is not None]

        by_trace: dict[str, list[dict[str, Any]]] = {}
        for span in spans:
            by_trace.setdefault(span["trace_id"], []).append(span)

        records: list[InteractionRecord] = []
        for trace_spans in by_trace.values():
            trace_spans.sort(key=lambda s: s["start"] or datetime.min.replace(tzinfo=UTC))
            inferences = [s for s in trace_spans if s["kind"] == "inference"]
            tools = [s for s in trace_spans if s["kind"] == "tool"]
            for i, inf in enumerate(inferences):
                records.append(self._build_record(inf, i, inferences, tools))
        records.sort(key=lambda r: r.timestamp)
        return records

    def _normalize_span(self, span: dict[str, Any]) -> dict[str, Any] | None:
        attrs = attributes_to_dict(span.get("attributes", {}))
        op = str(attrs.get("gen_ai.operation.name", "")).lower()
        if op in _INFERENCE_OPS:
            kind = "inference"
        elif op in _TOOL_OPS or "gen_ai.tool.name" in attrs:
            kind = "tool"
        else:
            return None
        return {
            "kind": kind,
            "trace_id": str(span.get("trace_id", span.get("traceId", ""))),
            "span_id": str(span.get("span_id", span.get("spanId", ""))),
            "parent_span_id": str(span.get("parent_span_id", span.get("parentSpanId", ""))),
            "start": _span_time(span, "start_time"),
            "end": _span_time(span, "end_time"),
            "status_code": str(
                (span.get("status") or {}).get("code", "")
                if isinstance(span.get("status"), dict)
                else span.get("status", "")
            ).upper(),
            "attrs": attrs,
        }

    def _build_record(
        self,
        inf: dict[str, Any],
        index: int,
        inferences: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> InteractionRecord:
        attrs = inf["attrs"]

        request_text = _messages_text(
            attrs.get("gen_ai.input.messages", attrs.get("gen_ai.prompt")),
            roles={"user", "human"},
        )
        if not request_text:
            request_text = _messages_text(attrs.get("gen_ai.input.messages"), roles=set())
        response_text = _messages_text(
            attrs.get("gen_ai.output.messages", attrs.get("gen_ai.completion")), roles=set()
        )

        window_start = inf["start"]
        next_start = inferences[index + 1]["start"] if index + 1 < len(inferences) else None
        my_tools = []
        for tool in tools:
            if tool["parent_span_id"] and tool["parent_span_id"] == inf["span_id"]:
                mine = True
            elif tool["parent_span_id"] and any(
                tool["parent_span_id"] == other["span_id"] for other in inferences
            ):
                mine = False
            else:
                start = tool["start"]
                mine = (
                    start is not None
                    and window_start is not None
                    and start >= window_start
                    and (next_start is None or start < next_start)
                )
            if mine:
                my_tools.append(tool)

        tool_calls = tuple(
            ToolCall(
                name=str(t["attrs"].get("gen_ai.tool.name", "unknown_tool")),
                status=(
                    ToolCallStatus.ERROR
                    if t["status_code"] in ("ERROR", "STATUS_CODE_ERROR", "2")
                    else ToolCallStatus.OK
                ),
                latency_ms=(
                    (t["end"] - t["start"]).total_seconds() * 1000.0
                    if t["start"] and t["end"]
                    else None
                ),
            )
            for t in my_tools
        )

        start, end = inf["start"], inf["end"]
        timestamp = start or datetime.now(UTC)
        return InteractionRecord(
            interaction_id=f"{inf['trace_id']}:{inf['span_id'] or index}",
            timestamp=timestamp,
            session_id=str(attrs.get("gen_ai.conversation.id", "")) or inf["trace_id"],
            agent_id=str(attrs.get("gen_ai.agent.name", "")) or None,
            request_text=request_text,
            response_text=response_text,
            tool_calls=tool_calls,
            input_tokens=coerce_int(attrs.get("gen_ai.usage.input_tokens")),
            output_tokens=coerce_int(attrs.get("gen_ai.usage.output_tokens")),
            latency_ms=((end - start).total_seconds() * 1000.0 if start and end else None),
            error=inf["status_code"] in ("ERROR", "STATUS_CODE_ERROR", "2"),
            model_name=str(
                attrs.get("gen_ai.response.model", attrs.get("gen_ai.request.model", ""))
            )
            or None,
        )


__all__ = ["OTelGenAIAdapter"]
