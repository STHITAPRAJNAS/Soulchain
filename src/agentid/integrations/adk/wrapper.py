"""Decorator that attaches an :class:`AgentIDCallback` to an ADK agent.

Usage::

    @with_agentid("payments-agent-v2")
    def create_agent() -> Agent:
        return Agent(name="payments", model="gemini-2.5-flash", ...)

The decorator is intentionally permissive: if the returned object does
not look like an ADK Agent (no ``before_model_callback`` attribute), we
attach the callback as an attribute and log a debug message rather
than failing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import wraps
from typing import Any

from agentid.genealogy.graph import AgentGenealogy
from agentid.integrations.adk.callback import AgentIDCallback

log = logging.getLogger(__name__)


def with_agentid(
    agent_id: str,
    genealogy: AgentGenealogy | None = None,
    drift_threshold: float = 0.15,
    auto_fingerprint: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorate an ADK Agent factory."""

    if genealogy is None:
        genealogy = AgentGenealogy()  # default = SQLite at ~/.agentid/agentid.db

    def decorator(factory: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(factory)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            agent = factory(*args, **kwargs)
            callback = AgentIDCallback(
                agent_id=agent_id,
                genealogy=genealogy,
                drift_threshold=drift_threshold,
            )
            if auto_fingerprint:
                # Attach to ADK Agent if the hook attributes exist.
                if hasattr(agent, "before_model_callback"):
                    agent.before_model_callback = callback.before_model
                if hasattr(agent, "after_model_callback"):
                    agent.after_model_callback = callback.after_model
            # Always make the callback discoverable on the agent.
            agent._agentid_callback = callback
            return agent

        return wrapper

    return decorator


__all__ = ["with_agentid"]
