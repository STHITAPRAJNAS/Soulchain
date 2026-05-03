"""agentid — behavioral identity and causal provenance for AI agents.

agentid is the open-source layer that:

1. Produces a **signed, immutable behavioral identity artifact** for any
   agent — fingerprinted from probes (Mode A) or imported from existing
   eval pipelines like Langsmith / Arize / RAGAS / custom (Mode B).
2. Records every change as a node in a **PROV-O-compatible genealogy
   graph** keyed by behavioral delta — git blame for agent behavior.
3. Answers **Behavioral KYA**: "is this the same agent we approved?"

See README for prior-art differentiation against Pei et al.
(arXiv:2509.04504), Project VAIL (arXiv:2603.19022), Deepchecks KYA,
PROV-AGENT (arXiv:2508.02866), SAFi, and AgentHub (arXiv:2510.03495).
"""

from __future__ import annotations

# Query / KYA
from agentid.api.query import AgentIDQuery, ComplianceReport, KYAResult

# Core — shared
from agentid.core.eval_import import EvalDimensionMapping, EvalRecord

# Core — Mode A
from agentid.core.fingerprint import BehavioralFingerprint
from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.fingerprinter import AgentFingerprinter
from agentid.core.judge import AnthropicJudge, CallableJudge, Judge, OpenAIJudge
from agentid.core.probe import AgentCallable, Probe, ProbeResult
from agentid.core.signing import Ed25519Signer, HMACSigner, Signer

# Exceptions
from agentid.exceptions import (
    AgentIDError,
    EvalImportError,
    FingerprintVerificationError,
    ProbeExecutionError,
    SAFiAdapterError,
    StorageError,
)

# Genealogy
from agentid.genealogy.diff import FingerprintDiff
from agentid.genealogy.event import GenealogyEvent, GenealogyEventType
from agentid.genealogy.graph import AgentGenealogy
from agentid.genealogy.storage.base import StorageBackend
from agentid.genealogy.storage.memory import InMemoryStorageBackend
from agentid.genealogy.storage.postgres import PostgresStorageBackend
from agentid.genealogy.storage.sqlite import SQLiteStorageBackend

__version__ = "0.1.0"

__all__ = [
    "AgentCallable",
    "AgentFingerprinter",
    "AgentGenealogy",
    "AgentIDError",
    "AgentIDQuery",
    "AnthropicJudge",
    "BehavioralFingerprint",
    "CallableJudge",
    "ComplianceReport",
    "Ed25519Signer",
    "EvalDimensionMapping",
    "EvalImportError",
    "EvalRecord",
    "FingerprintBuilder",
    "FingerprintDiff",
    "FingerprintVerificationError",
    "GenealogyEvent",
    "GenealogyEventType",
    "HMACSigner",
    "InMemoryStorageBackend",
    "Judge",
    "KYAResult",
    "OpenAIJudge",
    "PostgresStorageBackend",
    "Probe",
    "ProbeExecutionError",
    "ProbeResult",
    "SAFiAdapterError",
    "SQLiteStorageBackend",
    "Signer",
    "StorageBackend",
    "StorageError",
    "__version__",
]
