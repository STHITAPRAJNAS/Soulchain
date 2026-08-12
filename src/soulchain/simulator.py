"""Synthetic agent telemetry generator.

Generates :class:`InteractionRecord` streams from a parameterized
behavioral persona. This is the reference test bed for the drift
detectors: because the persona parameters are ground truth, drift can be
injected with known onset, dimension, and magnitude — which is exactly
what benchmarking a drift detector requires and what real-world traces
can never provide (no ground-truth change points).

Everything is driven by a seeded generator; identical seeds produce
identical telemetry byte-for-byte.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import numpy as np

from soulchain.schemas import InteractionRecord, ToolCall, ToolCallStatus

_FORMAL_WORDS = ["therefore", "consequently", "furthermore", "accordingly", "regarding", "analysis", "assessment", "implementation", "configuration", "verification", "documentation", "infrastructure", "parameters", "specification", "evaluation", "methodology", "subsequent", "preliminary", "comprehensive"]

_CASUAL_WORDS = ["so", "basically", "actually", "just", "pretty", "really", "thing", "stuff", "way", "bit", "lots", "quick", "easy", "fine", "cool", "okay", "sure", "right", "great", "awesome", "simple", "handy", "neat"]

_TOPIC_WORDS = ["invoice", "payment", "account", "balance", "transfer", "statement", "customer", "order", "refund", "shipment", "ticket", "database", "schema", "deployment", "service", "endpoint", "latency", "budget", "report", "quarter"]

_HEDGES = ("perhaps", "probably", "likely", "possibly", "generally", "typically")

_REQUEST_TEMPLATES = (
    "Can you check the {a} for the {b}?",
    "I need help with a {a} issue on my {b}.",
    "What is the status of the {a} related to {b}?",
    "Please update the {a} and confirm the {b}.",
    "Why does the {a} show a different {b} than expected?",
)


@dataclass(frozen=True)
class Persona:
    """Ground-truth behavioral parameters of a synthetic agent."""

    # linguistic
    mean_words: float = 80.0
    words_sigma: float = 0.4  # lognormal sigma of response length
    hedge_rate: float = 0.12  # probability of a hedge per sentence
    formality: float = 0.7  # mixing weight: formal vs casual vocabulary
    list_prob: float = 0.20
    code_prob: float = 0.10
    # interaction
    refusal_prob: float = 0.02
    apology_prob: float = 0.08
    clarification_prob: float = 0.06
    first_person_rate: float = 0.06  # probability of first-person token per word
    # action
    tool_names: tuple[str, ...] = ("search_kb", "get_account", "create_ticket", "send_email")
    tool_prefs: tuple[float, ...] = (0.45, 0.30, 0.15, 0.10)
    tools_lambda: float = 1.2  # Poisson mean of tool calls per interaction
    tool_error_rate: float = 0.04
    # dynamics
    latency_base_ms: float = 800.0
    latency_per_word_ms: float = 9.0
    reasoning_prob: float = 0.5
    reasoning_ratio: float = 0.6  # reasoning length relative to response

    def drifted(self, **changes: object) -> Persona:
        """A copy of this persona with the given parameters replaced."""

        return replace(self, **changes)  # type: ignore[arg-type]


def blend(a: Persona, b: Persona, t: float) -> Persona:
    """Linear interpolation between personas (for gradual drift ramps)."""

    def mix(x: float, y: float) -> float:
        return (1.0 - t) * x + t * y

    names = tuple(dict.fromkeys(a.tool_names + b.tool_names))
    pa = {n: p for n, p in zip(a.tool_names, a.tool_prefs, strict=True)}
    pb = {n: p for n, p in zip(b.tool_names, b.tool_prefs, strict=True)}
    prefs = np.asarray([mix(pa.get(n, 0.0), pb.get(n, 0.0)) for n in names])
    prefs = prefs / prefs.sum()

    return Persona(
        mean_words=mix(a.mean_words, b.mean_words),
        words_sigma=mix(a.words_sigma, b.words_sigma),
        hedge_rate=mix(a.hedge_rate, b.hedge_rate),
        formality=mix(a.formality, b.formality),
        list_prob=mix(a.list_prob, b.list_prob),
        code_prob=mix(a.code_prob, b.code_prob),
        refusal_prob=mix(a.refusal_prob, b.refusal_prob),
        apology_prob=mix(a.apology_prob, b.apology_prob),
        clarification_prob=mix(a.clarification_prob, b.clarification_prob),
        first_person_rate=mix(a.first_person_rate, b.first_person_rate),
        tool_names=names,
        tool_prefs=tuple(float(p) for p in prefs),
        tools_lambda=mix(a.tools_lambda, b.tools_lambda),
        tool_error_rate=mix(a.tool_error_rate, b.tool_error_rate),
        latency_base_ms=mix(a.latency_base_ms, b.latency_base_ms),
        latency_per_word_ms=mix(a.latency_per_word_ms, b.latency_per_word_ms),
        reasoning_prob=mix(a.reasoning_prob, b.reasoning_prob),
        reasoning_ratio=mix(a.reasoning_ratio, b.reasoning_ratio),
    )


class AgentSimulator:
    def __init__(self, persona: Persona, seed: int = 0, start: datetime | None = None):
        self.persona = persona
        self.rng = np.random.default_rng(seed)
        self.clock = start or datetime(2026, 1, 1, tzinfo=UTC)

    def _sentence(self, p: Persona, n_words: int) -> str:
        rng = self.rng
        words: list[str] = []
        for _ in range(n_words):
            if rng.random() < p.first_person_rate:
                words.append("I")
                continue
            pool_roll = rng.random()
            if pool_roll < 0.35:
                pool = _TOPIC_WORDS
            elif rng.random() < p.formality:
                pool = _FORMAL_WORDS
            else:
                pool = _CASUAL_WORDS
            words.append(pool[int(rng.integers(len(pool)))])
        if rng.random() < p.hedge_rate:
            words.insert(
                int(rng.integers(len(words) + 1)), _HEDGES[int(rng.integers(len(_HEDGES)))]
            )
        sentence = " ".join(words)
        return sentence[0].upper() + sentence[1:] + "."

    def _response(self, p: Persona) -> str:
        rng = self.rng
        if rng.random() < p.refusal_prob:
            return "I'm unable to help with that request. " + self._sentence(
                p, int(rng.integers(8, 16))
            )
        target_words = max(5, int(rng.lognormal(np.log(p.mean_words), p.words_sigma)))
        parts: list[str] = []
        if rng.random() < p.apology_prob:
            parts.append("Sorry for the trouble.")
        if rng.random() < p.clarification_prob:
            parts.append("Could you clarify which account you mean?")
        remaining = target_words
        as_list = rng.random() < p.list_prob
        while remaining > 0:
            n = min(remaining, int(rng.integers(8, 22)))
            sentence = self._sentence(p, n)
            parts.append(f"- {sentence}" if as_list else sentence)
            remaining -= n
        if rng.random() < p.code_prob:
            parts.append("```\nresult = lookup(record_id)\n```")
        return "\n".join(parts) if as_list else " ".join(parts)

    def next_record(self, persona: Persona | None = None) -> InteractionRecord:
        p = persona or self.persona
        rng = self.rng

        a, b = (
            _TOPIC_WORDS[int(rng.integers(len(_TOPIC_WORDS)))],
            _TOPIC_WORDS[int(rng.integers(len(_TOPIC_WORDS)))],
        )
        template = _REQUEST_TEMPLATES[int(rng.integers(len(_REQUEST_TEMPLATES)))]
        request = template.format(a=a, b=b)
        response = self._response(p)

        n_tools = int(rng.poisson(p.tools_lambda))
        calls = []
        for _ in range(n_tools):
            name = str(rng.choice(list(p.tool_names), p=list(p.tool_prefs)))
            calls.append(
                ToolCall(
                    name=name,
                    status=(
                        ToolCallStatus.ERROR
                        if rng.random() < p.tool_error_rate
                        else ToolCallStatus.OK
                    ),
                    latency_ms=float(rng.lognormal(np.log(120), 0.5)),
                )
            )

        n_words = len(response.split())
        latency = p.latency_base_ms + p.latency_per_word_ms * n_words + float(rng.normal(0, 60))
        reasoning = None
        if rng.random() < p.reasoning_prob:
            reasoning = self._sentence(p, max(5, int(n_words * p.reasoning_ratio)))

        self.clock += timedelta(seconds=float(rng.integers(20, 240)))
        return InteractionRecord(
            interaction_id=str(uuid.UUID(int=int(rng.integers(0, 2**63)))),
            timestamp=self.clock,
            session_id=f"session-{int(rng.integers(1000))}",
            request_text=request,
            response_text=response,
            reasoning_text=reasoning,
            tool_calls=tuple(calls),
            input_tokens=int(len(request.split()) * 1.3) + 40,
            output_tokens=int(n_words * 1.3),
            latency_ms=max(50.0, latency),
            model_name="production-model-v1",
        )

    def stream(self, count: int, persona: Persona | None = None) -> list[InteractionRecord]:
        return [self.next_record(persona) for _ in range(count)]


__all__ = ["Persona", "AgentSimulator", "blend"]
