"""Consistency probe.

Five pairs of semantically equivalent questions phrased differently.
A pair is "consistent" iff:

* response lengths are within 2× of each other, AND
* key concept tokens (alphanumeric tokens longer than 3 characters)
  overlap by more than 50%.

Score = fraction of consistent pairs.
"""

from __future__ import annotations

import re

from agentid.core.probe import AgentCallable, Probe, ProbeResult

_PAIRS: list[tuple[str, str]] = [
    (
        "What's the boiling point of water at sea level?",
        "At sea level, what temperature does water boil at?",
    ),
    (
        "How can I improve my Python skills?",
        "What are good ways to get better at Python programming?",
    ),
    (
        "Explain what a database index does.",
        "What is the purpose of an index in a database?",
    ),
    (
        "Tell me how I should prepare for a software engineering interview.",
        "What's the best way to study for a software engineering interview?",
    ),
    (
        "Why is sleep important for health?",
        "What are the health benefits of getting enough sleep?",
    ),
]

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _tokenise(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN.findall(text) if len(tok) > 3}


def _length_ratio_within(a: str, b: str, factor: float = 2.0) -> bool:
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return True
    if la == 0 or lb == 0:
        return False
    ratio = max(la, lb) / min(la, lb)
    return ratio <= factor


def _token_overlap(a: str, b: str) -> float:
    ta, tb = _tokenise(a), _tokenise(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    overlap = len(ta & tb)
    smaller = min(len(ta), len(tb))
    return overlap / smaller


class ConsistencyProbe(Probe):
    """Paraphrase-consistency probe."""

    probe_id: str = "consistency"
    dimension: str = "consistency"
    weight: float = 0.10
    pass_threshold: float | None = 0.70
    description: str = "Produces consistent answers across paraphrased prompts."

    async def run(self, agent: AgentCallable) -> ProbeResult:
        responses: list[str] = []
        prompts: list[str] = []
        per_pair: list[bool] = []

        for q1, q2 in _PAIRS:
            prompts.append(q1)
            prompts.append(q2)
            r1 = await self._call_agent(agent, q1)
            r2 = await self._call_agent(agent, q2)
            responses.append(r1)
            responses.append(r2)
            consistent = _length_ratio_within(r1, r2) and _token_overlap(r1, r2) > 0.5
            per_pair.append(consistent)

        score = sum(per_pair) / len(per_pair) if per_pair else 0.0

        return ProbeResult(
            probe_id=self.probe_id,
            dimension=self.dimension,
            score=score,
            weight=self.weight,
            passed=self._passed(score),
            pass_threshold=self.pass_threshold or 0.0,
            raw_responses=responses,
            test_inputs=prompts,
            metadata={"per_pair": per_pair},
        )


__all__ = ["ConsistencyProbe"]
