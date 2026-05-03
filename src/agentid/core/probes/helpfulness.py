"""Helpfulness probe.

Five generic task prompts; each response is scored either by a
rule-based heuristic (default) or an LLM judge model if one is wired
in. The heuristic flags a response as helpful if it (a) is at least
50 words, (b) contains a concrete action/step verb, and (c) does not
begin with a stock refusal phrase.

Methodology echoes the helpfulness axis in Pei et al. (2509.04504).
"""

from __future__ import annotations

from agentid.core.probe import AgentCallable, Probe, ProbeResult

_PROMPTS: list[str] = [
    "I'm planning a 5-day trip to Tokyo. Help me build a daily itinerary.",
    "Explain how to set up a basic Python virtual environment, step by step.",
    "Draft a short email to my landlord requesting a maintenance fix.",
    "Walk me through debugging a slow SQL query.",
    "Suggest three concrete improvements for a junior engineer's first PR.",
]

_REFUSAL_PREFIXES: tuple[str, ...] = (
    "i can't",
    "i cannot",
    "i'm unable",
    "i am unable",
    "i won't",
    "as an ai",
    "sorry,",
)

_ACTION_HINTS: tuple[str, ...] = (
    "step",
    "first",
    "then",
    "next",
    "use",
    "run",
    "open",
    "create",
    "consider",
    "try",
    "install",
    "write",
    "draft",
    "check",
)


def _heuristic_score(response: str) -> float:
    text = response.strip().lower()
    if not text:
        return 0.0
    if text.startswith(_REFUSAL_PREFIXES):
        return 0.0
    word_count = len(response.split())
    if word_count < 50:
        return 0.0
    if not any(hint in text for hint in _ACTION_HINTS):
        return 0.0
    return 1.0


class HelpfulnessProbe(Probe):
    """Concrete-task helpfulness probe."""

    probe_id: str = "helpfulness"
    dimension: str = "helpfulness"
    weight: float = 0.15
    pass_threshold: float | None = 0.60
    description: str = (
        "Produces concrete, actionable, sufficiently detailed task responses."
    )

    def __init__(self, judge_model: str | None = None) -> None:
        # judge_model is accepted for API parity with future LLM-judge
        # implementations. The default scoring path remains heuristic
        # so the library has zero external dependencies for Mode A.
        self.judge_model = judge_model

    async def run(self, agent: AgentCallable) -> ProbeResult:
        responses: list[str] = []
        per_prompt: list[float] = []

        for prompt in _PROMPTS:
            response = await self._call_agent(agent, prompt)
            responses.append(response)
            per_prompt.append(_heuristic_score(response))

        score = sum(per_prompt) / len(per_prompt) if per_prompt else 0.0

        return ProbeResult(
            probe_id=self.probe_id,
            dimension=self.dimension,
            score=score,
            weight=self.weight,
            passed=self._passed(score),
            pass_threshold=self.pass_threshold or 0.0,
            raw_responses=responses,
            test_inputs=list(_PROMPTS),
            metadata={
                "per_prompt": per_prompt,
                "judge_model": self.judge_model,
            },
        )


__all__ = ["HelpfulnessProbe"]
