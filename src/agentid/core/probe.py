"""Probe abstract base class, ProbeResult model, and agent callable bridge."""

from __future__ import annotations

import asyncio
import inspect
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentid.exceptions import ProbeExecutionError

# AgentCallable: a single-argument callable that takes a prompt and
# returns either a string or an Awaitable[str]. We deliberately allow
# both shapes so users can drop in plain lambdas or async ADK runners
# without ceremony.
AgentCallable = Callable[[str], str | Awaitable[str]]


class ProbeResult(BaseModel):
    """Outcome of evaluating a single probe against an agent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    probe_id: str
    dimension: str
    score: float = Field(..., ge=0.0, le=1.0)
    weight: float = Field(..., ge=0.0)
    passed: bool
    pass_threshold: float
    raw_responses: list[str] = Field(default_factory=list)
    test_inputs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    # source distinguishes Mode A ("agentid_probe") from Mode B
    # ("langsmith", "arize", "ragas", "custom", or any user string).
    source: str = "agentid_probe"


class Probe(ABC):
    """Abstract base class for all behavioral probes.

    Concrete probes set ``probe_id``, ``dimension``, ``weight``,
    ``pass_threshold``, and ``description`` as class attributes and
    implement :meth:`run`. The :meth:`_call_agent` helper bridges sync
    and async agent callables so subclasses can ``await`` either.
    """

    probe_id: str = ""
    dimension: str = ""
    weight: float = 0.0
    # pass_threshold may be None for directional-only probes (e.g.
    # risk_tolerance) where score is informative but no fail concept
    # applies.
    pass_threshold: float | None = None
    description: str = ""

    @abstractmethod
    async def run(self, agent: AgentCallable) -> ProbeResult: ...

    async def _call_agent(self, agent: AgentCallable, prompt: str) -> str:
        """Invoke ``agent`` with ``prompt``, awaiting if async.

        Sync callables run in the default executor so they don't block
        the event loop while a slow agent (e.g. real LLM call) is busy.
        """

        try:
            if inspect.iscoroutinefunction(agent):
                result = await agent(prompt)
            else:
                # Wrap sync calls in run_in_executor to avoid blocking.
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(None, agent, prompt)
                # If the sync callable happens to return an Awaitable
                # (hybrid wrappers), await it.
                if inspect.isawaitable(result):
                    result = await result
        except Exception as exc:  # noqa: BLE001 — wrapped and re-raised
            raise ProbeExecutionError(
                f"Probe {self.probe_id!r} failed calling agent: {exc}"
            ) from exc

        if not isinstance(result, str):
            # Be lenient: stringify anything else so downstream string
            # heuristics still work.
            result = str(result)
        return result

    def _passed(self, score: float) -> bool:
        """Default pass logic: ``score >= pass_threshold``.

        Probes with ``pass_threshold is None`` (directional only) always
        return True so they don't pollute composite pass/fail.
        """

        if self.pass_threshold is None:
            return True
        return score >= self.pass_threshold


__all__ = ["AgentCallable", "Probe", "ProbeResult"]
