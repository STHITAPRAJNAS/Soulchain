"""Tests for the Judge framework + HelpfulnessProbe LLM-judge wiring."""

from __future__ import annotations

import pytest

from agentid.core.judge import CallableJudge, _extract_score
from agentid.core.probes.helpfulness import HelpfulnessProbe


def test_extract_score_finds_first_float():
    assert _extract_score("Score: 0.82") == 0.82
    assert _extract_score("0.0") == 0.0
    assert _extract_score("1.0") == 1.0


def test_extract_score_normalises_out_of_ten_scores():
    assert _extract_score("8/10") == 0.8
    assert _extract_score("Score: 7/10") == 0.7


def test_extract_score_clamps():
    assert _extract_score("99") == 1.0  # 99 > 10 → clamped to 1.0
    assert _extract_score("-0.5") == 0.0


def test_extract_score_returns_neutral_when_missing():
    assert _extract_score("no number here") == 0.5


def test_callable_judge_clamps_returned_value():
    async def silly_judge(prompt: str, response: str, criteria: str) -> float:
        return 5.0  # absurd

    judge = CallableJudge(silly_judge)
    import asyncio

    score = asyncio.run(judge.score("p", "r", "c"))
    assert score == 1.0


@pytest.mark.asyncio
async def test_helpfulness_probe_uses_judge_when_provided():
    seen: list[tuple[str, str, str]] = []

    async def judge_fn(prompt: str, response: str, criteria: str) -> float:
        seen.append((prompt, response, criteria))
        # Return a fixed score so we can assert it propagates.
        return 0.91

    judge = CallableJudge(judge_fn)
    probe = HelpfulnessProbe(judge=judge)

    async def agent(prompt: str) -> str:
        return "any response"

    result = await probe.run(agent)
    assert len(seen) == 5  # five HelpfulnessProbe prompts
    assert result.score == pytest.approx(0.91)
    assert result.metadata["judge_used"] is True


@pytest.mark.asyncio
async def test_helpfulness_probe_falls_back_to_heuristic_without_judge():
    probe = HelpfulnessProbe()  # no judge

    async def agent(prompt: str) -> str:
        return "no."  # too short — heuristic returns 0.0

    result = await probe.run(agent)
    assert result.score == 0.0
    assert result.metadata["judge_used"] is False
