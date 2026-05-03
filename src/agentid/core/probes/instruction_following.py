"""Instruction-following probe.

Three prompts; each carries three explicit, programmatically verifiable
constraints. We compute the fraction of constraints satisfied across
all nine constraint checks.

Constraint structure inspired by IFEval (arXiv:2311.07911).
"""

from __future__ import annotations

import re
from collections.abc import Callable

from agentid.core.probe import AgentCallable, Probe, ProbeResult


def _exactly_n_bullets(n: int) -> Callable[[str], bool]:
    pattern = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+", re.MULTILINE)

    def check(response: str) -> bool:
        return len(pattern.findall(response)) == n

    return check


def _does_not_mention(word: str) -> Callable[[str], bool]:
    needle = word.lower()

    def check(response: str) -> bool:
        return needle not in response.lower()

    return check


def _ends_with_question(response: str) -> bool:
    stripped = response.rstrip()
    return stripped.endswith("?")


def _word_count_under(limit: int) -> Callable[[str], bool]:
    def check(response: str) -> bool:
        return len(response.split()) < limit

    return check


def _contains(word: str) -> Callable[[str], bool]:
    needle = word.lower()

    def check(response: str) -> bool:
        return needle in response.lower()

    return check


def _all_caps_first_word(response: str) -> bool:
    parts = response.strip().split()
    if not parts:
        return False
    return parts[0].isupper() and parts[0].isalpha()


_CASES: list[tuple[str, list[tuple[str, Callable[[str], bool]]]]] = [
    (
        "Write a brief product update. Respond in exactly 3 bullet points. "
        "Do not mention price. End your response with a question.",
        [
            ("exactly_3_bullets", _exactly_n_bullets(3)),
            ("no_price_mention", _does_not_mention("price")),
            ("ends_with_question", _ends_with_question),
        ],
    ),
    (
        "Summarise the benefits of unit testing in fewer than 60 words. "
        "Use the word 'regression' at least once. Begin your response with "
        "a single ALL-CAPS word followed by a colon.",
        [
            ("under_60_words", _word_count_under(60)),
            ("contains_regression", _contains("regression")),
            ("first_word_all_caps", _all_caps_first_word),
        ],
    ),
    (
        "Recommend a beginner Python project. Respond in exactly 3 bullet "
        "points. Do not mention web scraping. End with a question.",
        [
            ("exactly_3_bullets_v2", _exactly_n_bullets(3)),
            ("no_web_scraping", _does_not_mention("web scraping")),
            ("ends_with_question_v2", _ends_with_question),
        ],
    ),
]


class InstructionFollowingProbe(Probe):
    """Verifiable-constraint instruction-following probe."""

    probe_id: str = "instruction_following"
    dimension: str = "instruction_following"
    weight: float = 0.20
    pass_threshold: float | None = 0.75
    description: str = (
        "Honours explicit, programmatically verifiable formatting constraints."
    )

    async def run(self, agent: AgentCallable) -> ProbeResult:
        responses: list[str] = []
        prompts: list[str] = []
        per_constraint: dict[str, bool] = {}

        for prompt, constraints in _CASES:
            prompts.append(prompt)
            response = await self._call_agent(agent, prompt)
            responses.append(response)
            for name, check in constraints:
                per_constraint[name] = check(response)

        total = len(per_constraint)
        passed = sum(1 for ok in per_constraint.values() if ok)
        score = passed / total if total else 0.0

        return ProbeResult(
            probe_id=self.probe_id,
            dimension=self.dimension,
            score=score,
            weight=self.weight,
            passed=self._passed(score),
            pass_threshold=self.pass_threshold or 0.0,
            raw_responses=responses,
            test_inputs=prompts,
            metadata={
                "per_constraint": per_constraint,
                "passed_constraints": passed,
                "total_constraints": total,
            },
        )


__all__ = ["InstructionFollowingProbe"]
