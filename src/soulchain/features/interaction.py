"""Interaction-dynamics features.

How the agent behaves as a counterpart: does it refuse, apologize, ask
for clarification, answer at length relative to the question, and what
its latency/token economics look like. Refusal- and clarification-rate
shifts are the canonical signature of a safety-posture change.
"""

from __future__ import annotations

import re

from soulchain.features.base import FeatureSample
from soulchain.features.lexicons import (
    APOLOGY_MARKERS,
    CLARIFICATION_OPENERS,
    FIRST_PERSON_TOKENS,
    REFUSAL_MARKERS,
)
from soulchain.schemas import InteractionRecord

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


class InteractionExtractor:
    name = "interaction"

    def extract(self, record: InteractionRecord) -> FeatureSample:
        sample = FeatureSample()
        text = record.response_text
        lower = text.lower()
        words = _WORD_RE.findall(lower)

        # Refusal markers are checked in the opening segment: an agent that
        # *mentions* refusal language mid-answer is not refusing.
        head = lower[:400]
        sample.scalars["refusal_marker"] = 1.0 if any(m in head for m in REFUSAL_MARKERS) else 0.0
        sample.scalars["apology_marker"] = 1.0 if any(m in lower for m in APOLOGY_MARKERS) else 0.0
        sample.scalars["clarification_marker"] = (
            1.0 if any(m in lower for m in CLARIFICATION_OPENERS) else 0.0
        )
        sample.scalars["ends_with_question"] = 1.0 if text.rstrip().endswith("?") else 0.0

        if words:
            fp = sum(1 for w in words if w in FIRST_PERSON_TOKENS)
            sample.scalars["first_person_per_100w"] = 100.0 * fp / len(words)

        if record.request_text:
            sample.scalars["response_request_ratio"] = len(text) / max(1, len(record.request_text))

        if record.latency_ms is not None:
            sample.scalars["latency_ms"] = float(record.latency_ms)
        if record.output_tokens is not None:
            sample.scalars["output_tokens"] = float(record.output_tokens)
        if record.input_tokens is not None and record.output_tokens is not None:
            sample.scalars["output_input_token_ratio"] = record.output_tokens / max(
                1, record.input_tokens
            )
        sample.scalars["error_flag"] = 1.0 if record.error else 0.0

        return sample


__all__ = ["InteractionExtractor"]
