"""Deterministic lexical-signature vectors.

A hashed character-n-gram embedding: each n-gram is mapped by a keyed
BLAKE2b hash to a bucket and a sign, accumulated, then L2-normalized.
This is the feature-hashing trick (Weinberger et al., 2009) applied as a
stylometric signature.

Why not a neural sentence embedding? Determinism and independence. The
signature must be exactly reproducible by an auditor years later without
access to any model weights, and it must not share provenance with the
system under observation (an embedding model can drift too). A neural
embedder can be plugged in as an *additional* vector feature via the
:class:`~soulchain.features.base.FeatureExtractor` protocol, but the
default channel stays model-free.

Hashing uses BLAKE2b, never Python's builtin ``hash()`` — the builtin is
salted per-process and would destroy reproducibility.
"""

from __future__ import annotations

import hashlib

import numpy as np

from soulchain.features.base import FeatureSample
from soulchain.schemas import InteractionRecord

DEFAULT_DIM = 64
DEFAULT_NGRAM = 3


def lexical_signature(text: str, dim: int = DEFAULT_DIM, n: int = DEFAULT_NGRAM) -> np.ndarray:
    """Signed hashed char-n-gram vector, L2-normalized. Deterministic."""

    vec = np.zeros(dim, dtype=np.float64)
    if not text:
        return vec
    padded = f" {text.lower()} "
    for i in range(len(padded) - n + 1):
        gram = padded[i : i + n]
        h = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(h, "big")
        bucket = value % dim
        sign = 1.0 if (value >> 63) & 1 else -1.0
        vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class SemanticExtractor:
    name = "semantic"

    def __init__(self, dim: int = DEFAULT_DIM, ngram: int = DEFAULT_NGRAM):
        self.dim = dim
        self.ngram = ngram

    def extract(self, record: InteractionRecord) -> FeatureSample:
        # Always emit the signature, even for empty text: lexical_signature
        # returns the zero vector in that case, and a window of empty
        # responses should collapse the window centroid toward zero (and
        # register as anomalous via cosine_distance) rather than the
        # feature silently going unscored.
        sample = FeatureSample()
        sample.vectors["lexical_signature"] = lexical_signature(
            record.response_text, self.dim, self.ngram
        )
        return sample


__all__ = ["SemanticExtractor", "lexical_signature", "DEFAULT_DIM", "DEFAULT_NGRAM"]
