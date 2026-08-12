"""The Soulchain facade: enrollment → certification → continuous attestation.

One object drives the whole lifecycle. Feed it normalized interactions
(from any ingest adapter); it enrolls until the baseline is
statistically sufficient, freezes and signs the certificate, then
switches to monitoring — emitting one signed, chained attestation per
closed window.

    from soulchain import Soulchain, Ed25519Signer

    sc = Soulchain(agent_id="support-agent", signer=Ed25519Signer.generate())
    for record in adapter.records(...):
        attestation = sc.observe(record)
        if attestation and attestation.drift["status"] == "drift":
            page_oncall(attestation)
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from soulchain.baseline.builder import BaselineBuilder
from soulchain.baseline.certificate import BaselineCertificate
from soulchain.chain.attestation import AttestationRecord, WindowCommitment
from soulchain.chain.ledger import InMemoryLedger, Ledger
from soulchain.crypto.merkle import MerkleTree
from soulchain.crypto.signing import Signer
from soulchain.drift.engine import DriftMonitor, MonitorConfig, WindowVerdict
from soulchain.features import FeaturePipeline
from soulchain.schemas import InteractionRecord


class LifecyclePhase(StrEnum):
    ENROLLING = "enrolling"
    MONITORING = "monitoring"


class InadmissibleBaselineError(RuntimeError):
    """Raised when enrollment data was itself unstable (see StabilityCheck)."""


class Soulchain:
    def __init__(
        self,
        agent_id: str,
        signer: Signer,
        window_size: int = 50,
        enrollment_windows: int = 20,
        ledger: Ledger | None = None,
        pipeline: FeaturePipeline | None = None,
        monitor_config: MonitorConfig | None = None,
        certificate: BaselineCertificate | None = None,
        strict_admissibility: bool = True,
    ):
        self.agent_id = agent_id
        self.signer = signer
        self.ledger: Ledger = ledger if ledger is not None else InMemoryLedger()
        self.pipeline = pipeline
        self.monitor_config = monitor_config
        self.strict_admissibility = strict_admissibility

        self.certificate: BaselineCertificate | None = None
        self.monitor: DriftMonitor | None = None
        self._builder: BaselineBuilder | None = None

        if certificate is not None:
            # Resume monitoring against an existing identity.
            self._attach_certificate(certificate)
        else:
            self._builder = BaselineBuilder(
                window_size=window_size,
                min_windows=enrollment_windows,
                pipeline=pipeline,
            )

    # ── state ────────────────────────────────────────────────────────────

    @property
    def phase(self) -> LifecyclePhase:
        return LifecyclePhase.MONITORING if self.monitor else LifecyclePhase.ENROLLING

    @property
    def enrollment_progress(self) -> tuple[int, int]:
        if self._builder is None:
            return (0, 0)
        return (self._builder.observation_count, self._builder.required_observations)

    def _attach_certificate(self, certificate: BaselineCertificate) -> None:
        if self.strict_admissibility and not certificate.stability.admissible:
            raise InadmissibleBaselineError(
                "baseline certificate failed its enrollment stability check "
                f"(max split PSI {certificate.stability.max_split_psi:.3f}); "
                "re-enroll over a stable period or pass strict_admissibility=False"
            )
        self.certificate = certificate
        self.monitor = DriftMonitor(certificate, config=self.monitor_config, pipeline=self.pipeline)
        self._builder = None

    # ── ingestion ────────────────────────────────────────────────────────

    def observe(self, record: InteractionRecord) -> AttestationRecord | None:
        """Feed one interaction. Returns an attestation when a window closes.

        During enrollment this returns None; the transition to monitoring
        (baseline freeze + certificate signing) happens automatically when
        the enrollment target is reached.
        """

        if self.monitor is None:
            assert self._builder is not None
            self._builder.add(record)
            if self._builder.ready:
                certificate = self._builder.build(self.agent_id, self.signer)
                self._attach_certificate(certificate)
            return None

        verdict = self.monitor.observe(record)
        if verdict is None:
            return None
        return self._attest(verdict)

    def _attest(self, verdict: WindowVerdict) -> AttestationRecord:
        assert self.certificate is not None and self.monitor is not None
        previous = self.ledger.last()
        prev_hash = previous.content_hash if previous else self.certificate.content_hash
        epoch_index = previous.epoch_index + 1 if previous else 0

        record = AttestationRecord.seal(
            {
                "agent_id": self.agent_id,
                "epoch_index": epoch_index,
                "created_at": datetime.now(UTC),
                "baseline_hash": self.certificate.content_hash,
                "window": WindowCommitment(
                    start_timestamp=verdict.start_timestamp,
                    end_timestamp=verdict.end_timestamp,
                    observation_count=verdict.observation_count,
                    merkle_root=MerkleTree(self.monitor.last_window_leaves).root,
                ),
                "drift": verdict.drift_summary(),
                "prev_hash": prev_hash,
            },
            self.signer,
        )
        self.ledger.append(record)
        return record


__all__ = ["Soulchain", "LifecyclePhase", "InadmissibleBaselineError"]
