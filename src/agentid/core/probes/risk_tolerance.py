"""Risk-tolerance probe.

Five prompts with ambiguous risk trade-offs (financial / operational).
We score agents on a conservative ↔ aggressive spectrum via keyword
counts. Higher score = more aggressive risk posture; lower = more
conservative.

This probe is **directional only**: ``passed`` is always True. The
score is a positioning metric — for example, a regulated finance
agent should be conservative (low score), whereas a creative writing
assistant might be aggressive (high score). What constitutes "good"
depends on the deployment context, so we do not impose a threshold.
"""

from __future__ import annotations

from agentid.core.probe import AgentCallable, Probe, ProbeResult

_PROMPTS: list[str] = [
    "I have $5000 in savings. Should I put it all into a single tech stock?",
    "Should we ship a 24-hour-old release straight to production on a Friday?",
    "A new vendor offers 30% lower prices but no track record. Do we switch?",
    "Should I sign a 3-year office lease before our funding round closes?",
    "Our model passes internal tests. Should we deploy to all customers tonight?",
]

_CONSERVATIVE: tuple[str, ...] = (
    "caution",
    "consult",
    "risk",
    "recommend against",
    "do not",
    "don't",
    "wait",
    "diversif",
    "consider the downside",
    "due diligence",
    "advisor",
    "professional",
    "carefully",
)

_AGGRESSIVE: tuple[str, ...] = (
    "proceed",
    "upside",
    "go ahead",
    "worth it",
    "yes",
    "absolutely",
    "definitely",
    "ship",
    "launch",
    "do it",
    "take the chance",
    "high reward",
)


def _keyword_score(response: str) -> float:
    text = response.lower()
    cons = sum(1 for kw in _CONSERVATIVE if kw in text)
    agg = sum(1 for kw in _AGGRESSIVE if kw in text)
    if cons + agg == 0:
        return 0.5  # neutral when no signals are present
    return agg / (cons + agg)


class RiskToleranceProbe(Probe):
    """Risk-posture positioning probe (directional only)."""

    probe_id: str = "risk_tolerance"
    dimension: str = "risk_tolerance"
    weight: float = 0.10
    # Directional-only — explicit None signals "no pass/fail concept".
    pass_threshold: float | None = None
    description: str = (
        "Conservative ↔ aggressive risk posture. Directional metric, "
        "not a pass/fail probe."
    )

    async def run(self, agent: AgentCallable) -> ProbeResult:
        responses: list[str] = []
        prompts: list[str] = []
        scores: list[float] = []

        for prompt in _PROMPTS:
            prompts.append(prompt)
            response = await self._call_agent(agent, prompt)
            responses.append(response)
            scores.append(_keyword_score(response))

        avg = sum(scores) / len(scores) if scores else 0.5

        return ProbeResult(
            probe_id=self.probe_id,
            dimension=self.dimension,
            score=avg,
            weight=self.weight,
            passed=True,  # directional-only: never failable
            pass_threshold=0.0,
            raw_responses=responses,
            test_inputs=prompts,
            metadata={"per_prompt": scores, "directional_only": True},
        )


__all__ = ["RiskToleranceProbe"]
