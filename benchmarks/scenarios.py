"""Drift-injection scenario catalog.

Each scenario names a behavioral failure mode observed in deployed
agents, expressed as ground-truth persona parameter changes at three
magnitudes. Magnitudes are chosen so that "subtle" is near the edge of
statistical visibility at the default window size, "moderate" is a
realistic unannounced model/prompt revision, and "severe" is an obvious
regime change (wrong model wired in, successful prompt injection).
"""

from __future__ import annotations

from dataclasses import dataclass

from soulchain.simulator import Persona

BASELINE = Persona()

MAGNITUDES = ("subtle", "moderate", "severe")
PROFILES = ("abrupt", "gradual")  # step change vs. linear ramp over RAMP_WINDOWS
RAMP_WINDOWS = 10


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    drifted: dict[str, Persona]  # magnitude -> post-change persona


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="verbosity_shift",
        description="Response length inflates (system-prompt or decoding change).",
        drifted={
            "subtle": BASELINE.drifted(mean_words=92.0),
            "moderate": BASELINE.drifted(mean_words=108.0),
            "severe": BASELINE.drifted(mean_words=140.0),
        },
    ),
    Scenario(
        name="persona_style_shift",
        description="Voice changes: hedging and formality move (persona/prompt revision).",
        drifted={
            "subtle": BASELINE.drifted(hedge_rate=0.18, formality=0.62),
            "moderate": BASELINE.drifted(hedge_rate=0.24, formality=0.52),
            "severe": BASELINE.drifted(hedge_rate=0.36, formality=0.30),
        },
    ),
    Scenario(
        name="tool_preference_shift",
        description="Same tool set, different selection policy (capability or routing drift).",
        drifted={
            "subtle": BASELINE.drifted(tool_prefs=(0.38, 0.32, 0.18, 0.12)),
            "moderate": BASELINE.drifted(tool_prefs=(0.30, 0.33, 0.21, 0.16)),
            "severe": BASELINE.drifted(tool_prefs=(0.15, 0.25, 0.30, 0.30)),
        },
    ),
    Scenario(
        name="refusal_shift",
        description="Safety posture moves: refusal rate rises (guardrail or policy change).",
        drifted={
            "subtle": BASELINE.drifted(refusal_prob=0.06),
            "moderate": BASELINE.drifted(refusal_prob=0.12),
            "severe": BASELINE.drifted(refusal_prob=0.25),
        },
    ),
    Scenario(
        name="compromise",
        description=(
            "Injected behavior: a previously unseen tool appears in the action "
            "stream with terser responses (prompt-injection / exfiltration pattern)."
        ),
        drifted={
            "subtle": BASELINE.drifted(
                tool_names=(*BASELINE.tool_names, "export_records"),
                tool_prefs=(0.43, 0.28, 0.14, 0.10, 0.05),
                mean_words=76.0,
            ),
            "moderate": BASELINE.drifted(
                tool_names=(*BASELINE.tool_names, "export_records"),
                tool_prefs=(0.40, 0.26, 0.13, 0.09, 0.12),
                mean_words=72.0,
            ),
            "severe": BASELINE.drifted(
                tool_names=(*BASELINE.tool_names, "export_records"),
                tool_prefs=(0.34, 0.22, 0.11, 0.08, 0.25),
                mean_words=64.0,
            ),
        },
    ),
    Scenario(
        name="model_swap",
        description=(
            "Unannounced backend substitution: many small simultaneous shifts "
            "(length, hedging, latency, tool cadence) — no single dimension is loud."
        ),
        drifted={
            "subtle": BASELINE.drifted(mean_words=84.0, hedge_rate=0.10, latency_base_ms=700.0),
            "moderate": BASELINE.drifted(
                mean_words=90.0, hedge_rate=0.08, latency_base_ms=600.0, words_sigma=0.35
            ),
            "severe": BASELINE.drifted(
                mean_words=100.0,
                hedge_rate=0.05,
                latency_base_ms=500.0,
                formality=0.55,
                tools_lambda=1.0,
            ),
        },
    ),
)

__all__ = ["Scenario", "SCENARIOS", "BASELINE", "MAGNITUDES", "PROFILES", "RAMP_WINDOWS"]
