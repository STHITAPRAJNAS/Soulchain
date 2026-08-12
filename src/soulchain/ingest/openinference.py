"""OpenInference span adapter.

OpenInference (the convention used by Arize Phoenix and compatible
tracers) marks spans with ``openinference.span.kind`` — ``LLM``,
``TOOL``, ``AGENT``, ``CHAIN`` — and carries content in ``input.value``
/ ``output.value`` plus structured ``llm.input_messages.*`` /
``llm.output_messages.*`` flattened attributes. Token counts live under
``llm.token_count.prompt`` / ``llm.token_count.completion``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from soulchain.ingest.base import attributes_to_dict, coerce_int
from soulchain.schemas import InteractionRecord, ToolCall, ToolCallStatus

_MSG_CONTENT_RE = re.compile(r"^llm\.(input|output)_messages\.(\d+)\.message\.content$")


def _flattened_messages(attrs: dict[str, Any], direction: str) -> str:
    indexed: list[tuple[int, str]] = []
    for key, value in attrs.items():
        m = _MSG_CONTENT_RE.match(key)
        if m and m.group(1) == direction and value:
            indexed.append((int(m.group(2)), str(value)))
    return "\n".join(v for _, v in sorted(indexed))


class OpenInferenceAdapter:
    def records(self, source: Iterable[dict[str, Any]]) -> list[InteractionRecord]:
        llm_spans: list[dict[str, Any]] = []
        tool_spans: list[dict[str, Any]] = []
        for span in source:
            attrs = attributes_to_dict(span.get("attributes", {}))
            kind = str(attrs.get("openinference.span.kind", span.get("span_kind", ""))).upper()
            entry = {"span": span, "attrs": attrs}
            if kind == "LLM":
                llm_spans.append(entry)
            elif kind == "TOOL":
                tool_spans.append(entry)

        records: list[InteractionRecord] = []
        for i, entry in enumerate(llm_spans):
            span, attrs = entry["span"], entry["attrs"]
            trace_id = str(span.get("trace_id", span.get("context", {}).get("trace_id", "")))
            span_id = str(span.get("span_id", span.get("context", {}).get("span_id", i)))

            request_text = _flattened_messages(attrs, "input") or str(attrs.get("input.value", ""))
            response_text = _flattened_messages(attrs, "output") or str(
                attrs.get("output.value", "")
            )

            calls = tuple(
                ToolCall(
                    name=str(t["attrs"].get("tool.name", "unknown_tool")),
                    status=(
                        ToolCallStatus.ERROR
                        if str(t["span"].get("status_code", "")).upper() == "ERROR"
                        else ToolCallStatus.OK
                    ),
                )
                for t in tool_spans
                if str(t["span"].get("parent_id", t["span"].get("parent_span_id", ""))) == span_id
            )

            start = span.get("start_time")
            end = span.get("end_time")
            timestamp = start if isinstance(start, datetime) else datetime.now(UTC)
            latency = None
            if isinstance(start, datetime) and isinstance(end, datetime):
                latency = (end - start).total_seconds() * 1000.0

            records.append(
                InteractionRecord(
                    interaction_id=f"{trace_id}:{span_id}",
                    timestamp=timestamp,
                    session_id=str(attrs.get("session.id", "")) or trace_id or None,
                    request_text=request_text,
                    response_text=response_text,
                    tool_calls=calls,
                    input_tokens=coerce_int(attrs.get("llm.token_count.prompt")),
                    output_tokens=coerce_int(attrs.get("llm.token_count.completion")),
                    latency_ms=latency,
                    error=str(span.get("status_code", "")).upper() == "ERROR",
                    model_name=str(attrs.get("llm.model_name", "")) or None,
                )
            )
        records.sort(key=lambda r: r.timestamp)
        return records


__all__ = ["OpenInferenceAdapter"]
