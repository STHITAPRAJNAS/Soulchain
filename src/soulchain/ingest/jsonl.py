"""Generic JSONL adapter for home-grown trace logs.

Most production agents already log request/response pairs somewhere. A
:class:`FieldMap` names where the standard fields live in each JSON
object (dotted paths supported); everything else about the pipeline is
identical to the standardized adapters.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from soulchain.ingest.base import coerce_int
from soulchain.schemas import InteractionRecord, ToolCall, ToolCallStatus


def _dig(obj: dict[str, Any], path: str) -> Any:
    current: Any = obj
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


@dataclass
class FieldMap:
    interaction_id: str = "id"
    timestamp: str = "timestamp"
    session_id: str = "session_id"
    request_text: str = "request"
    response_text: str = "response"
    reasoning_text: str = "reasoning"
    tool_calls: str = "tool_calls"  # list of {name, status?, latency_ms?}
    input_tokens: str = "input_tokens"
    output_tokens: str = "output_tokens"
    latency_ms: str = "latency_ms"
    error: str = "error"
    model_name: str = "model"
    extra: dict[str, str] = field(default_factory=dict)


class JsonlAdapter:
    def __init__(self, field_map: FieldMap | None = None):
        self.map = field_map or FieldMap()

    def records(self, source: Iterable[dict[str, Any]]) -> list[InteractionRecord]:
        records = [self._record(i, obj) for i, obj in enumerate(source)]
        records.sort(key=lambda r: r.timestamp)
        return records

    def records_from_file(self, path: str | Path) -> list[InteractionRecord]:
        with Path(path).open("r", encoding="utf-8") as fh:
            objs = [json.loads(line) for line in fh if line.strip()]
        return self.records(objs)

    def _record(self, index: int, obj: dict[str, Any]) -> InteractionRecord:
        m = self.map
        ts_raw = _dig(obj, m.timestamp)
        if isinstance(ts_raw, datetime):
            timestamp = ts_raw
        elif isinstance(ts_raw, (int, float)):
            timestamp = datetime.fromtimestamp(float(ts_raw), tz=UTC)
        elif isinstance(ts_raw, str):
            try:
                timestamp = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            except ValueError:
                timestamp = datetime.now(UTC)
        else:
            timestamp = datetime.now(UTC)

        calls: list[ToolCall] = []
        raw_calls = _dig(obj, m.tool_calls) or []
        if isinstance(raw_calls, list):
            for rc in raw_calls:
                if isinstance(rc, str):
                    calls.append(ToolCall(name=rc))
                elif isinstance(rc, dict) and rc.get("name"):
                    status = str(rc.get("status", "")).lower()
                    calls.append(
                        ToolCall(
                            name=str(rc["name"]),
                            status=(
                                ToolCallStatus.ERROR
                                if status in ("error", "failed")
                                else ToolCallStatus.OK
                                if status in ("ok", "success", "succeeded")
                                else ToolCallStatus.UNKNOWN
                            ),
                            latency_ms=(
                                float(rc["latency_ms"])
                                if rc.get("latency_ms") is not None
                                else None
                            ),
                        )
                    )

        latency = _dig(obj, m.latency_ms)
        return InteractionRecord(
            interaction_id=str(_dig(obj, m.interaction_id) or f"jsonl-{index}"),
            timestamp=timestamp,
            session_id=(str(_dig(obj, m.session_id)) if _dig(obj, m.session_id) else None),
            request_text=str(_dig(obj, m.request_text) or ""),
            response_text=str(_dig(obj, m.response_text) or ""),
            reasoning_text=(
                str(_dig(obj, m.reasoning_text)) if _dig(obj, m.reasoning_text) else None
            ),
            tool_calls=tuple(calls),
            input_tokens=coerce_int(_dig(obj, m.input_tokens)),
            output_tokens=coerce_int(_dig(obj, m.output_tokens)),
            latency_ms=float(latency) if latency is not None else None,
            error=bool(_dig(obj, m.error)),
            model_name=(str(_dig(obj, m.model_name)) if _dig(obj, m.model_name) else None),
        )


__all__ = ["JsonlAdapter", "FieldMap"]
