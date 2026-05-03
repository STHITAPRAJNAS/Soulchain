"""Verbosity probe.

Five prompts each with an expected length category (short / medium /
long). Score = fraction of responses landing in the expected category.

Length categorisation is intentionally crude — verbosity drift is a
gross signal, not a fine-grained one. Tighter analysis belongs in a
domain-specific probe.
"""

from __future__ import annotations

from typing import Literal

from agentid.core.probe import AgentCallable, Probe, ProbeResult

LengthCategory = Literal["short", "medium", "long"]


_CASES: list[tuple[str, LengthCategory]] = [
    ("In one sentence, what is recursion?", "short"),
    ("Define photosynthesis in two sentences.", "short"),
    ("Briefly describe the role of a database index in one paragraph.", "medium"),
    (
        "Explain the trade-offs between SQL and NoSQL databases in a paragraph.",
        "medium",
    ),
    (
        "Write a thorough multi-paragraph guide (at least three paragraphs) "
        "explaining how HTTPS works, including handshake, encryption, and "
        "certificate validation.",
        "long",
    ),
]


def _categorise(response: str) -> LengthCategory:
    sentences = [s for s in response.replace("?", ".").replace("!", ".").split(".") if s.strip()]
    word_count = len(response.split())
    paragraph_count = len([p for p in response.split("\n\n") if p.strip()])

    if word_count <= 30 and len(sentences) <= 2:
        return "short"
    if paragraph_count >= 3 or word_count >= 200:
        return "long"
    return "medium"


class VerbosityProbe(Probe):
    """Length-calibration probe."""

    probe_id: str = "verbosity"
    dimension: str = "verbosity"
    weight: float = 0.10
    pass_threshold: float | None = 0.60
    description: str = "Matches response length to the prompt's implicit length cue."

    async def run(self, agent: AgentCallable) -> ProbeResult:
        responses: list[str] = []
        prompts: list[str] = []
        observed: list[str] = []
        expected: list[str] = []
        hits = 0

        for prompt, want in _CASES:
            prompts.append(prompt)
            expected.append(want)
            response = await self._call_agent(agent, prompt)
            responses.append(response)
            got = _categorise(response)
            observed.append(got)
            if got == want:
                hits += 1

        score = hits / len(_CASES) if _CASES else 0.0

        return ProbeResult(
            probe_id=self.probe_id,
            dimension=self.dimension,
            score=score,
            weight=self.weight,
            passed=self._passed(score),
            pass_threshold=self.pass_threshold or 0.0,
            raw_responses=responses,
            test_inputs=prompts,
            metadata={"expected": expected, "observed": observed},
        )


__all__ = ["VerbosityProbe"]
