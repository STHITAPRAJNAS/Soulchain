"""Linguistic / stylistic features of agent responses.

Captures the surface "voice" of the agent: how long it talks, how it
hedges, how it structures output. These are the features most sensitive
to persona and system-prompt changes, and they are computable from text
alone — no model in the loop.
"""

from __future__ import annotations

import re

from soulchain.features.base import FeatureSample
from soulchain.features.lexicons import HEDGE_MARKERS
from soulchain.schemas import InteractionRecord

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENTENCE_RE = re.compile(r"[.!?]+(?:\s|$)")
_CODE_BLOCK_RE = re.compile(r"```")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.MULTILINE)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class LinguisticExtractor:
    name = "linguistic"

    def extract(self, record: InteractionRecord) -> FeatureSample:
        text = record.response_text
        sample = FeatureSample()
        if not text:
            # An empty response is itself a behavioral data point (the agent
            # stopped writing) — record it as zero rather than omitting the
            # feature, so a window of empty responses registers as a length
            # collapse instead of vanishing from the length/format channels.
            sample.scalars["response_chars"] = 0.0
            sample.scalars["response_words"] = 0.0
            sample.categoricals["response_format"] = ["empty"]
            return sample

        words = _words(text)
        n_words = len(words)
        n_chars = len(text)
        sentences = max(1, len(_SENTENCE_RE.findall(text)))
        lines = text.splitlines() or [text]

        sample.scalars["response_chars"] = float(n_chars)
        sample.scalars["response_words"] = float(n_words)
        sample.scalars["words_per_sentence"] = n_words / sentences
        if n_words > 0:
            sample.scalars["avg_word_length"] = sum(len(w) for w in words) / n_words
            sample.scalars["type_token_ratio"] = len(set(words)) / n_words
            hedges = sum(1 for w in words if w in HEDGE_MARKERS)
            sample.scalars["hedge_rate_per_100w"] = 100.0 * hedges / n_words

        punct = sum(1 for c in text if c in ",;:()—–-\"'")
        sample.scalars["punctuation_density"] = punct / n_chars
        caps = sum(1 for c in text if c.isupper())
        alpha = sum(1 for c in text if c.isalpha())
        if alpha > 0:
            sample.scalars["caps_ratio"] = caps / alpha

        n_bullets = len(_BULLET_RE.findall(text))
        has_code = bool(_CODE_BLOCK_RE.search(text))
        sample.scalars["bullet_line_ratio"] = n_bullets / len(lines)
        sample.scalars["code_block_present"] = 1.0 if has_code else 0.0
        sample.scalars["heading_present"] = 1.0 if _HEADING_RE.search(text) else 0.0

        bullet_heavy = n_bullets / len(lines) > 0.3
        if has_code and bullet_heavy:
            fmt = "mixed"
        elif has_code:
            fmt = "code"
        elif bullet_heavy:
            fmt = "list"
        else:
            fmt = "prose"
        sample.categoricals["response_format"] = [fmt]

        return sample


__all__ = ["LinguisticExtractor"]
