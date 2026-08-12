"""soulchain — cryptographically anchored behavioral identity for AI agents.

Passively observes an agent's production telemetry (requests, responses,
tool calls, reasoning traces), enrolls a statistical behavioral baseline
— the agent's committed identity — and continuously verifies live
behavior against that frozen anchor, emitting a signed, hash-chained,
third-party-verifiable attestation per observation window.
"""

from soulchain.audit import (
    ComplianceReport,
    IdentityVerdict,
    compliance_report,
    is_same_agent,
    replay_verify,
    verify_certificate,
    verify_chain,
)
from soulchain.baseline import BaselineBuilder, BaselineCertificate
from soulchain.chain import AttestationRecord, InMemoryLedger, JsonlLedger, Ledger
from soulchain.core import InadmissibleBaselineError, LifecyclePhase, Soulchain
from soulchain.crypto import Ed25519Signer, HmacSigner, Signer
from soulchain.drift import DriftMonitor, DriftStatus, MonitorConfig, WindowVerdict
from soulchain.features import FeaturePipeline, default_pipeline
from soulchain.ingest import FieldMap, JsonlAdapter, OpenInferenceAdapter, OTelGenAIAdapter
from soulchain.schemas import InteractionRecord, ToolCall, ToolCallStatus

__version__ = "0.2.0"

__all__ = [
    "Soulchain",
    "LifecyclePhase",
    "InadmissibleBaselineError",
    "InteractionRecord",
    "ToolCall",
    "ToolCallStatus",
    "BaselineBuilder",
    "BaselineCertificate",
    "DriftMonitor",
    "MonitorConfig",
    "WindowVerdict",
    "DriftStatus",
    "AttestationRecord",
    "Ledger",
    "InMemoryLedger",
    "JsonlLedger",
    "Ed25519Signer",
    "HmacSigner",
    "Signer",
    "IdentityVerdict",
    "ComplianceReport",
    "is_same_agent",
    "compliance_report",
    "verify_certificate",
    "verify_chain",
    "replay_verify",
    "OTelGenAIAdapter",
    "OpenInferenceAdapter",
    "JsonlAdapter",
    "FieldMap",
    "FeaturePipeline",
    "default_pipeline",
    "__version__",
]
