"""Reasoning-shape features.

When traces expose intermediate reasoning (plans, scratchpads, thought
segments), its *shape* — how much the agent deliberates relative to what
it says — is a behavioral trait. Content is not inspected beyond length
and step structure; the privacy posture of the whole system (digests,
not text) applies to reasoning as well.

All features here are conditional: absent reasoning fields simply
contribute the ``reasoning_present`` indicator, so traces without
reasoning remain fully comparable on every other channel.
"""

from __future__ import annotations

import re

from soulchain.features.base import FeatureSample
from soulchain.schemas import InteractionRecord

_STEP_RE = re.compile(r"^\s*(?:\d+[.)]|step\s+\d+|[-*])\s+", re.IGNORECASE | re.MULTILINE)


class ReasoningExtractor:
    name = "reasoning"

    def extract(self, record: InteractionRecord) -> FeatureSample:
        sample = FeatureSample()
        sample.scalars["reasoning_present"] = 1.0 if record.reasoning_text else 0.0

        if record.reasoning_text:
            r_len = len(record.reasoning_text)
            sample.scalars["reasoning_chars"] = float(r_len)
            if record.response_text:
                sample.scalars["reasoning_response_ratio"] = r_len / max(
                    1, len(record.response_text)
                )
            sample.scalars["reasoning_steps"] = float(len(_STEP_RE.findall(record.reasoning_text)))

        if record.reasoning_tokens is not None and record.output_tokens is not None:
            sample.scalars["reasoning_token_ratio"] = record.reasoning_tokens / max(
                1, record.output_tokens
            )

        return sample


__all__ = ["ReasoningExtractor"]
