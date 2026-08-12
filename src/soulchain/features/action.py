"""Action / tool-use features.

The decision-making layer of an agent's personality: which tools it
reaches for, in what order, and how often those calls fail. Tool-choice
distributions and transition bigrams are the strongest signal for
detecting capability drift and compromise (an injected instruction that
makes an agent call an exfiltration tool shows up here before it shows
up anywhere else).
"""

from __future__ import annotations

from soulchain.features.base import FeatureSample
from soulchain.schemas import InteractionRecord, ToolCallStatus

START_TOKEN = "<start>"
END_TOKEN = "<end>"


class ActionExtractor:
    name = "action"

    def extract(self, record: InteractionRecord) -> FeatureSample:
        sample = FeatureSample()
        calls = record.tool_calls

        sample.scalars["tool_calls_per_interaction"] = float(len(calls))
        sample.scalars["used_any_tool"] = 1.0 if calls else 0.0

        if calls:
            names = [c.name for c in calls]
            sample.scalars["distinct_tools"] = float(len(set(names)))
            errors = sum(1 for c in calls if c.status is ToolCallStatus.ERROR)
            sample.scalars["tool_error_rate"] = errors / len(calls)

            sample.categoricals["tool_used"] = names
            seq = [START_TOKEN, *names, END_TOKEN]
            sample.categoricals["tool_bigram"] = [
                f"{a}→{b}" for a, b in zip(seq, seq[1:], strict=False)
            ]

        return sample


__all__ = ["ActionExtractor", "START_TOKEN", "END_TOKEN"]
