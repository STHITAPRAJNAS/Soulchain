"""Base class for all eval import adapters (Mode B).

Subclasses implement :meth:`fetch_eval_records`. The base class handles
mapping, weight normalisation, ProbeResult construction, and
FingerprintBuilder delegation. All adapters produce
BehavioralFingerprint objects structurally identical to Mode A.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import Any

from agentid.core.eval_import import EvalDimensionMapping, EvalRecord
from agentid.core.fingerprint import BehavioralFingerprint
from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import ProbeResult
from agentid.core.signing import Signer

log = logging.getLogger(__name__)


_SLUG = re.compile(r"[^a-z0-9]+")


def _slug(name: str) -> str:
    return _SLUG.sub("_", name.lower()).strip("_") or "dimension"


class EvalImportAdapter(ABC):
    """Abstract base for eval-import adapters."""

    # Subclasses set this so per-record source attribution is correct.
    source_label: str = "eval_import"

    def __init__(
        self,
        agent_id: str,
        version: str,
        dimension_mappings: list[EvalDimensionMapping],
        signing_key: str | None = None,
        signer: Signer | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.version = version
        self.dimension_mappings = dimension_mappings
        self.signing_key = signing_key
        self.signer = signer
        self.metadata: dict[str, Any] = dict(metadata or {})

    @abstractmethod
    async def fetch_eval_records(self, **kwargs: Any) -> list[EvalRecord]:
        """Return EvalRecords from the source system."""

    async def to_fingerprint(self, **kwargs: Any) -> BehavioralFingerprint:
        """Async path: fetch → map → normalise → build."""

        records = await self.fetch_eval_records(**kwargs)
        return self._build_from_records(records)

    def from_records(self, records: list[EvalRecord]) -> BehavioralFingerprint:
        """Sync path: build directly from pre-fetched records."""

        return self._build_from_records(records)

    # -------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------

    def _mapping_for(self, eval_name: str) -> EvalDimensionMapping | None:
        for mapping in self.dimension_mappings:
            if mapping.eval_name == eval_name:
                return mapping
        return None

    def _build_from_records(self, records: list[EvalRecord]) -> BehavioralFingerprint:
        builder = FingerprintBuilder(
            agent_id=self.agent_id,
            version=self.version,
            source_mode="import",
        )

        for record in records:
            mapping = self._mapping_for(record.eval_name)
            if mapping is None:
                # Unknown eval names are warnings, not errors. Production
                # eval pipelines emit transient evaluators all the time;
                # we don't want adapters to fail on them.
                log.warning(
                    "No EvalDimensionMapping for eval_name=%r; skipping.",
                    record.eval_name,
                )
                continue

            score = record.score
            if mapping.invert:
                score = 1.0 - score
            if mapping.score_transform is not None:
                score = mapping.score_transform(score)
            score = max(0.0, min(1.0, score))

            probe_id = mapping.probe_id or _slug(mapping.dimension)
            result = ProbeResult(
                probe_id=probe_id,
                dimension=mapping.dimension,
                score=score,
                weight=mapping.weight,
                passed=score >= mapping.pass_threshold,
                pass_threshold=mapping.pass_threshold,
                raw_responses=[],
                test_inputs=[],
                metadata={
                    "eval_name": record.eval_name,
                    "sample_count": record.sample_count,
                    **record.metadata,
                },
                source=self.source_label,
            )
            builder.add_probe_result(result)

        if self.metadata:
            builder.add_metadata(self.metadata)

        return builder.build(signing_key=self.signing_key, signer=self.signer)


__all__ = ["EvalImportAdapter"]
