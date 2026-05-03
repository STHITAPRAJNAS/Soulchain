"""Source-agnostic builder for :class:`BehavioralFingerprint`.

Both Mode A (AgentFingerprinter running probes) and Mode B (eval import
adapters fetching scores from Langsmith / Arize / RAGAS / custom) flow
through this builder. That guarantees BehavioralFingerprint objects are
structurally identical regardless of how the underlying scores were
obtained.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from agentid.config import get_settings
from agentid.core.fingerprint import BehavioralFingerprint
from agentid.core.probe import ProbeResult
from agentid.core.signing import Signer, resolve_signer
from agentid.exceptions import AgentIDError


class FingerprintBuilder:
    """Chainable assembler for behavioral fingerprints.

    Example
    -------
    .. code-block:: python

        fp = (
            FingerprintBuilder(agent_id="my-agent", version="1.0.0")
            .add_probe_result(result_1)
            .add_probe_result(result_2)
            .add_metadata({"source": "langsmith"})
            .build(signing_key=os.getenv("AGENTID_SIGNING_KEY"))
        )
    """

    def __init__(
        self,
        agent_id: str,
        version: str = "1.0.0",
        source_mode: Literal["probe", "import"] = "probe",
    ) -> None:
        self.agent_id = agent_id
        self.version = version
        self.source_mode: Literal["probe", "import"] = source_mode
        self._results: dict[str, ProbeResult] = {}
        self._metadata: dict[str, Any] = {}

    def add_probe_result(self, result: ProbeResult) -> FingerprintBuilder:
        """Add or overwrite a probe result. Chainable."""

        self._results[result.probe_id] = result
        return self

    def add_metadata(self, metadata: dict[str, Any]) -> FingerprintBuilder:
        """Merge metadata into the builder. Chainable."""

        self._metadata.update(metadata)
        return self

    def build(
        self,
        signing_key: str | None = None,
        signer: Signer | None = None,
    ) -> BehavioralFingerprint:
        """Assemble, normalise weights, sign, and return the fingerprint.

        Parameters
        ----------
        signing_key
            HMAC-SHA256 key (kept for agentid 0.1.0 ergonomics). If
            None, falls back to ``AGENTID_SIGNING_KEY`` from the
            environment. Ignored when ``signer`` is supplied.
        signer
            Explicit :class:`agentid.core.signing.Signer` instance.
            Takes precedence over ``signing_key``. Use this for
            Ed25519 anchoring or any custom signing strategy.

        If neither is set the fingerprint is built unsigned and
        ``verify_signature`` will return False.
        """

        if not self._results:
            raise AgentIDError("Cannot build fingerprint with no probe results.")

        # Resolve signer: explicit Signer > explicit key > env var > unsigned.
        if signer is None and signing_key is None:
            signing_key = get_settings().signing_key
        active_signer = resolve_signer(signer, signing_key)

        # Pass/fail: directional-only probes (pass_threshold None on the
        # source Probe, surfaced via metadata) are excluded from the
        # all_probes_passed roll-up. We honour two signals:
        #   1. ProbeResult.metadata["directional_only"] == True
        #   2. ProbeResult.passed already reflects the probe's own logic
        passed_ids: list[str] = []
        failed_ids: list[str] = []
        for pid, result in self._results.items():
            if result.metadata.get("directional_only"):
                continue
            if result.passed:
                passed_ids.append(pid)
            else:
                failed_ids.append(pid)

        # Auto-normalise weights so they sum to 1.0 across the included
        # results. If every weight is 0 (degenerate), distribute evenly.
        normalised = self._normalised_weights()

        composite = sum(
            normalised[pid] * self._results[pid].score for pid in self._results
        )
        # Clamp to [0, 1] in case of floating-point excursions.
        composite = max(0.0, min(1.0, composite))

        scores = {pid: r.score for pid, r in self._results.items()}
        dimensions = {pid: r.dimension for pid, r in self._results.items()}

        # Persist normalised weights back onto the ProbeResult copies so
        # downstream consumers see the same weights the composite used.
        normalised_results: dict[str, ProbeResult] = {}
        for pid, r in self._results.items():
            normalised_results[pid] = r.model_copy(update={"weight": normalised[pid]})

        # Pre-mint the fingerprint_id and timestamp so they are part of
        # the signed payload — otherwise the model's default_factory
        # would mint them after signing and verification would fail.
        payload: dict[str, Any] = {
            "fingerprint_id": str(uuid4()),
            "agent_id": self.agent_id,
            "version": self.version,
            "timestamp": datetime.now(UTC).isoformat(),
            "probe_results": {
                pid: r.model_dump(mode="json") for pid, r in normalised_results.items()
            },
            "scores": scores,
            "dimensions": dimensions,
            "composite_score": composite,
            "all_probes_passed": len(failed_ids) == 0,
            "failed_probes": sorted(failed_ids),
            "passed_probes": sorted(passed_ids),
            "source_mode": self.source_mode,
            "metadata": dict(self._metadata),
        }

        return BehavioralFingerprint.with_signature(payload, active_signer)

    # -------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------

    def _normalised_weights(self) -> dict[str, float]:
        total = sum(r.weight for r in self._results.values())
        if total <= 0:
            even = 1.0 / len(self._results)
            return {pid: even for pid in self._results}
        return {pid: r.weight / total for pid, r in self._results.items()}


__all__ = ["FingerprintBuilder"]
