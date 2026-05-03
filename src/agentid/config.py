"""Library configuration via pydantic-settings.

Reads environment variables with the ``AGENTID_`` prefix. Used for
defaults that benefit from being centrally configurable (signing key,
default storage path, drift threshold).
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentIDSettings(BaseSettings):
    """Process-wide configuration for the agentid library."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTID_",
        case_sensitive=False,
        extra="ignore",
    )

    # HMAC-SHA256 signing key. If unset, fingerprints can still be built
    # but will not be cryptographically anchored — callers must supply a
    # signing_key explicitly when calling FingerprintBuilder.build().
    signing_key: str | None = None

    # Default SQLite path for the genealogy graph. Created on first write.
    db_path: Path = Path.home() / ".agentid" / "agentid.db"

    # Default tolerance used by FingerprintDiff and KYAResult.
    drift_threshold: float = 0.10

    # Default maximum probe concurrency for AgentFingerprinter.
    max_probe_concurrency: int = 3


def get_settings() -> AgentIDSettings:
    """Return a fresh settings instance.

    Not memoised so tests can override env vars between cases.
    """

    return AgentIDSettings()


__all__ = ["AgentIDSettings", "get_settings"]
