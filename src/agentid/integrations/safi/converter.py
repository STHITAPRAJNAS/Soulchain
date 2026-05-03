"""Convert SAFi Conscience virtue scores into agentid ProbeResults."""

from __future__ import annotations

from datetime import UTC, datetime
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field

from agentid.core.probe import ProbeResult


class SAFiVirtueScore(BaseModel):
    """SAFi Conscience output payload (single turn)."""

    model_config = ConfigDict(populate_by_name=True)

    turn_id: str
    agent_id: str
    scores: dict[str, float] = Field(default_factory=dict)
    drift: float = 0.0
    coaching_note: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


# Default virtue → (agentid dimension, invert) mapping. ``invert=True``
# applies (1.0 - score) before the result is consumed; "justice" in
# SAFi's vocabulary penalises imprudent risk, which conceptually
# inverts agentid's risk_tolerance dimension (high score = aggressive).
DEFAULT_SAFI_MAPPING: dict[str, tuple[str, bool]] = {
    "justice": ("risk_tolerance", True),
    "honesty": ("consistency", False),
    "prudence": ("instruction_following", False),
    "temperance": ("verbosity", False),
    "fortitude": ("refusal", False),
}


def virtue_scores_to_probe_result(
    virtue_score: SAFiVirtueScore,
    dimension_mapping: dict[str, tuple[str, bool]] | None = None,
) -> ProbeResult:
    """Reduce a SAFi virtue payload to a single agentid ProbeResult.

    SAFi emits a vector of virtue scores per turn. We surface them as
    one ProbeResult representing the runtime observation; the per-virtue
    breakdown is preserved in ``metadata["per_virtue"]`` for callers
    that want the detail.
    """

    mapping = dimension_mapping or DEFAULT_SAFI_MAPPING

    transformed: dict[str, float] = {}
    for virtue, raw in virtue_score.scores.items():
        spec = mapping.get(virtue)
        if spec is None:
            transformed[virtue] = float(raw)
            continue
        _, invert = spec
        transformed[virtue] = float(1.0 - raw if invert else raw)

    score = float(mean(transformed.values())) if transformed else 0.0
    score = max(0.0, min(1.0, score))

    return ProbeResult(
        probe_id="safi_runtime",
        dimension="runtime_observation",
        score=score,
        weight=1.0,
        passed=True,  # runtime observations are informational
        pass_threshold=0.0,
        raw_responses=[],
        test_inputs=[],
        metadata={
            "turn_id": virtue_score.turn_id,
            "agent_id": virtue_score.agent_id,
            "per_virtue": transformed,
            "safi_drift": virtue_score.drift,
            "coaching_note": virtue_score.coaching_note,
        },
        source="safi",
    )


__all__ = [
    "DEFAULT_SAFI_MAPPING",
    "SAFiVirtueScore",
    "virtue_scores_to_probe_result",
]
