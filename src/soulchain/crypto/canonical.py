"""Deterministic canonical serialization for hashing and signing.

Certificates and attestation records must hash to the same bytes on any
platform, in any process, at any time. Two things threaten that:

1. dict ordering / whitespace — solved by sorted keys and fixed separators;
2. floating-point noise — feature statistics come out of numpy and can
   differ in the last few bits across BLAS builds. All floats are rounded
   to 10 significant decimal digits before serialization, which is far
   below any behaviorally meaningful precision and far above accumulated
   FP error.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def _normalize(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"non-finite float {value!r} cannot be canonically serialized")
        rounded = float(f"{value:.10g}")
        # -0.0 and 0.0 serialize differently in JSON; collapse them.
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    # datetimes, UUIDs, enums, numpy scalars: fall through to str/float
    if hasattr(value, "item"):  # numpy scalar
        return _normalize(value.item())
    return str(value)


def canonical_json(payload: Any) -> bytes:
    """Serialize ``payload`` to deterministic UTF-8 JSON bytes."""

    return json.dumps(
        _normalize(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    """SHA-256 hex digest of the canonical serialization of ``payload``."""

    return hashlib.sha256(canonical_json(payload)).hexdigest()


__all__ = ["canonical_json", "canonical_sha256"]
