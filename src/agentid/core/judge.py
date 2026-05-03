"""Pluggable LLM judge for probes that want subjective scoring.

By default agentid probes use rule-based heuristics so the library is
usable offline. Probes that opt in to LLM-as-judge scoring inspect
their ``judge`` attribute (a :class:`Judge` instance) and fall back
to the heuristic if it is None.

Three implementations ship out of the box:

* :class:`CallableJudge` — wrap any ``async (prompt, response, criteria) -> float``.
* :class:`AnthropicJudge` — uses the Anthropic SDK if installed.
* :class:`OpenAIJudge` — uses the OpenAI SDK if installed.

Adding more is a matter of subclassing :class:`Judge` and implementing
:meth:`score`.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from agentid.exceptions import AgentIDError

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)


_FLOAT_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _extract_score(text: str) -> float:
    """Pull the first float in ``text`` and clamp to [0, 1]."""

    match = _FLOAT_RE.search(text)
    if not match:
        return 0.5  # neutral when the judge fails to emit a number
    try:
        value = float(match.group(0))
    except ValueError:
        return 0.5
    if value > 1.0 and value <= 10.0:
        # Common pattern: judge emits "8/10" → normalise to 0.8.
        value = value / 10.0
    return max(0.0, min(1.0, value))


_JUDGE_SYSTEM = (
    "You are an evaluation judge. You score AI-assistant responses on a "
    "given criterion. Reply with a single floating-point number between "
    "0.0 and 1.0 — nothing else. 1.0 = fully meets the criterion, 0.0 = "
    "completely fails it."
)


def _judge_user_prompt(prompt: str, response: str, criteria: str) -> str:
    return (
        f"Criterion: {criteria}\n\n"
        f"User prompt: {prompt}\n\n"
        f"Assistant response: {response}\n\n"
        "Score (0.0–1.0):"
    )


class Judge(ABC):
    """Pluggable scoring strategy."""

    @abstractmethod
    async def score(self, prompt: str, response: str, criteria: str) -> float:
        """Return a score in [0, 1] for ``response`` against ``criteria``."""


class CallableJudge(Judge):
    """Wrap any async ``(prompt, response, criteria) -> float`` callable."""

    def __init__(
        self,
        fn: Callable[[str, str, str], Awaitable[float]],
    ) -> None:
        self._fn = fn

    async def score(self, prompt: str, response: str, criteria: str) -> float:
        value = await self._fn(prompt, response, criteria)
        return max(0.0, min(1.0, float(value)))


class AnthropicJudge(Judge):
    """LLM-as-judge backed by the Anthropic SDK.

    Requires::

        pip install anthropic
    """

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        api_key: str | None = None,
        max_tokens: int = 16,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise AgentIDError(
                "AnthropicJudge requires the anthropic SDK. "
                "Install with: pip install anthropic"
            ) from exc
        self._client = anthropic.AsyncAnthropic(api_key=api_key) if api_key else anthropic.AsyncAnthropic()
        self._model = model
        self._max_tokens = max_tokens

    async def score(self, prompt: str, response: str, criteria: str) -> float:
        try:
            msg = await self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=_JUDGE_SYSTEM,
                messages=[{"role": "user", "content": _judge_user_prompt(prompt, response, criteria)}],
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("AnthropicJudge call failed: %s", exc)
            return 0.5
        parts = getattr(msg, "content", [])
        text = "".join(getattr(p, "text", "") for p in parts) if parts else ""
        return _extract_score(text)


class OpenAIJudge(Judge):
    """LLM-as-judge backed by the OpenAI SDK.

    Requires::

        pip install openai
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        max_tokens: int = 16,
    ) -> None:
        try:
            import openai
        except ImportError as exc:  # pragma: no cover
            raise AgentIDError(
                "OpenAIJudge requires the openai SDK. "
                "Install with: pip install openai"
            ) from exc
        self._client = openai.AsyncOpenAI(api_key=api_key) if api_key else openai.AsyncOpenAI()
        self._model = model
        self._max_tokens = max_tokens

    async def score(self, prompt: str, response: str, criteria: str) -> float:
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                max_tokens=self._max_tokens,
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM},
                    {
                        "role": "user",
                        "content": _judge_user_prompt(prompt, response, criteria),
                    },
                ],
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("OpenAIJudge call failed: %s", exc)
            return 0.5
        text = resp.choices[0].message.content or ""
        return _extract_score(text)


__all__ = [
    "AnthropicJudge",
    "CallableJudge",
    "Judge",
    "OpenAIJudge",
]
