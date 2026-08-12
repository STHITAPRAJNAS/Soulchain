"""Trace adapter protocol.

An adapter's only job is normalization: vendor telemetry in,
:class:`~soulchain.schemas.InteractionRecord` out. Adapters must be
deterministic and side-effect free — they run again, years later, during
replay verification, and must produce identical records from identical
input.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol, runtime_checkable

from soulchain.schemas import InteractionRecord


@runtime_checkable
class TraceAdapter(Protocol):
    def records(self, source: Iterable[dict[str, Any]]) -> list[InteractionRecord]: ...


def attributes_to_dict(attributes: Any) -> dict[str, Any]:
    """Normalize span attributes: plain dicts pass through; OTLP-JSON
    key/value lists (``[{"key": ..., "value": {"stringValue": ...}}]``)
    are flattened."""

    if isinstance(attributes, dict):
        return attributes
    result: dict[str, Any] = {}
    if isinstance(attributes, list):
        for entry in attributes:
            if not isinstance(entry, dict) or "key" not in entry:
                continue
            value = entry.get("value")
            if isinstance(value, dict):
                for typed in (
                    "stringValue",
                    "intValue",
                    "doubleValue",
                    "boolValue",
                    "arrayValue",
                ):
                    if typed in value:
                        value = value[typed]
                        break
            result[str(entry["key"])] = value
    return result


def coerce_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


__all__ = ["TraceAdapter", "attributes_to_dict", "coerce_int"]
