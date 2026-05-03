"""Custom exception hierarchy for agentid.

All agentid exceptions inherit from :class:`AgentIDError` so that callers
can install a single ``except AgentIDError`` block at integration points.
"""

from __future__ import annotations


class AgentIDError(Exception):
    """Base exception for all agentid errors."""


class FingerprintVerificationError(AgentIDError):
    """Raised when HMAC signature verification fails."""


class StorageError(AgentIDError):
    """Raised when a storage backend operation fails."""


class ProbeExecutionError(AgentIDError):
    """Raised when a probe fails to execute against an agent."""


class SAFiAdapterError(AgentIDError):
    """Raised when SAFi HTTP integration fails."""


class EvalImportError(AgentIDError):
    """Raised when an eval import adapter fails or its SDK is missing."""


__all__ = [
    "AgentIDError",
    "FingerprintVerificationError",
    "StorageError",
    "ProbeExecutionError",
    "SAFiAdapterError",
    "EvalImportError",
]
