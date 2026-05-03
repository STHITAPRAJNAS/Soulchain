"""Behavioral delta between two :class:`BehavioralFingerprint` objects.

The :class:`FingerprintDiff` is the primitive that lets agentid key its
PROV-O genealogy by behavioral change rather than artifact change —
the central differentiation from PROV-AGENT (arXiv:2508.02866) which
keys on runtime interactions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from agentid.core.fingerprint import BehavioralFingerprint


class FingerprintDiff(BaseModel):
    """Behavioral delta between two fingerprints."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    from_fingerprint_id: str
    to_fingerprint_id: str
    from_version: str
    to_version: str

    delta: dict[str, float] = Field(default_factory=dict)
    drifted_dimensions: list[str] = Field(default_factory=list)
    improved_dimensions: list[str] = Field(default_factory=list)
    neutral_dimensions: list[str] = Field(default_factory=list)

    total_drift: float
    cosine_similarity: float
    within_tolerance: bool
    tolerance_used: float
    summary: str

    @classmethod
    def between(
        cls,
        before: BehavioralFingerprint,
        after: BehavioralFingerprint,
        tolerance: float = 0.10,
    ) -> FingerprintDiff:
        """Compute a diff between two fingerprints.

        ``before`` and ``after`` are passed by position so the metaphor
        matches the PROV-O direction (after wasGeneratedBy event;
        before is the parent entity).
        """

        keys = sorted(set(before.scores) | set(after.scores))
        delta: dict[str, float] = {}
        drifted: list[str] = []
        improved: list[str] = []
        neutral: list[str] = []
        # Track which dimensions changed for the summary string.
        for k in keys:
            a = before.scores.get(k, 0.0)
            b = after.scores.get(k, 0.0)
            d = b - a
            delta[k] = round(d, 6)
            dim = (
                before.dimensions.get(k)
                or after.dimensions.get(k)
                or k
            )
            if d < -tolerance:
                drifted.append(dim)
            elif d > tolerance:
                improved.append(dim)
            else:
                neutral.append(dim)

        total_drift = before.distance(after)
        cosine = before.cosine_similarity(after)

        # Build a short human-readable summary, ordered by |delta| desc.
        ordered = sorted(delta.items(), key=lambda kv: abs(kv[1]), reverse=True)
        parts: list[str] = []
        for probe_id, d in ordered:
            if abs(d) <= tolerance:
                continue
            arrow = "↑" if d > 0 else "↓"
            dim = before.dimensions.get(probe_id) or after.dimensions.get(probe_id) or probe_id
            parts.append(f"{dim} {d:+.2f} {arrow}")
        summary = "No dimensions changed beyond tolerance." if not parts else ", ".join(parts)

        return cls(
            from_fingerprint_id=before.fingerprint_id,
            to_fingerprint_id=after.fingerprint_id,
            from_version=before.version,
            to_version=after.version,
            delta=delta,
            drifted_dimensions=drifted,
            improved_dimensions=improved,
            neutral_dimensions=neutral,
            total_drift=total_drift,
            cosine_similarity=cosine,
            within_tolerance=total_drift <= tolerance,
            tolerance_used=tolerance,
            summary=summary,
        )


__all__ = ["FingerprintDiff"]
