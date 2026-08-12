"""Feature extraction protocol and per-window accumulation.

Extractors are deliberately deterministic and dependency-free: no learned
models, no network calls. Determinism is a hard requirement — an auditor
replaying raw logs must reproduce the committed feature statistics
bit-for-bit (after canonical rounding), or the audit chain is worthless.

Three feature kinds:

* scalar   — one number per interaction (e.g. response length, hedge rate);
             windows compare their sample distribution against the baseline.
* categorical — occurrences of discrete symbols (tool names, tool bigrams,
             response formats); windows compare frequency profiles.
* vector   — one embedding per interaction (deterministic lexical
             signature); windows compare centroids against the baseline
             centroid.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from soulchain.schemas import InteractionRecord


@dataclass
class FeatureSample:
    """Features extracted from a single interaction."""

    scalars: dict[str, float] = field(default_factory=dict)
    categoricals: dict[str, list[str]] = field(default_factory=dict)
    vectors: dict[str, np.ndarray] = field(default_factory=dict)


@runtime_checkable
class FeatureExtractor(Protocol):
    """One view over an interaction. Implementations must be deterministic."""

    name: str

    def extract(self, record: InteractionRecord) -> FeatureSample: ...


@dataclass
class WindowSignature:
    """Accumulated features for one observation window."""

    scalar_samples: dict[str, list[float]] = field(default_factory=dict)
    categorical_counts: dict[str, Counter[str]] = field(default_factory=dict)
    vector_samples: dict[str, list[np.ndarray]] = field(default_factory=dict)
    count: int = 0

    def add(self, sample: FeatureSample) -> None:
        for name, value in sample.scalars.items():
            self.scalar_samples.setdefault(name, []).append(float(value))
        for name, occurrences in sample.categoricals.items():
            self.categorical_counts.setdefault(name, Counter()).update(occurrences)
        for name, vec in sample.vectors.items():
            self.vector_samples.setdefault(name, []).append(vec)
        self.count += 1

    def vector_centroid(self, name: str) -> np.ndarray | None:
        vecs = self.vector_samples.get(name)
        if not vecs:
            return None
        centroid = np.mean(np.stack(vecs), axis=0)
        norm = float(np.linalg.norm(centroid))
        return centroid / norm if norm > 0 else centroid


class FeaturePipeline:
    """Runs a set of extractors over records and windows the results."""

    def __init__(self, extractors: list[FeatureExtractor]):
        names = [e.name for e in extractors]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate extractor names: {names}")
        self.extractors = list(extractors)

    def extract(self, record: InteractionRecord) -> FeatureSample:
        merged = FeatureSample()
        for extractor in self.extractors:
            sample = extractor.extract(record)
            for k, v in sample.scalars.items():
                merged.scalars[k] = v
            for k, occ in sample.categoricals.items():
                merged.categoricals.setdefault(k, []).extend(occ)
            for k, vec in sample.vectors.items():
                merged.vectors[k] = vec
        return merged


__all__ = ["FeatureSample", "FeatureExtractor", "WindowSignature", "FeaturePipeline"]
