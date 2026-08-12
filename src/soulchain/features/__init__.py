from soulchain.features.action import ActionExtractor
from soulchain.features.base import (
    FeatureExtractor,
    FeaturePipeline,
    FeatureSample,
    WindowSignature,
)
from soulchain.features.interaction import InteractionExtractor
from soulchain.features.lexicons import FEATURE_SCHEMA_VERSION
from soulchain.features.linguistic import LinguisticExtractor
from soulchain.features.reasoning import ReasoningExtractor
from soulchain.features.semantic import SemanticExtractor, lexical_signature


def default_pipeline() -> FeaturePipeline:
    """The reference extractor set; certificates record its schema version."""

    return FeaturePipeline(
        [
            LinguisticExtractor(),
            ActionExtractor(),
            InteractionExtractor(),
            SemanticExtractor(),
            ReasoningExtractor(),
        ]
    )


__all__ = [
    "FeatureExtractor",
    "FeaturePipeline",
    "FeatureSample",
    "WindowSignature",
    "LinguisticExtractor",
    "ActionExtractor",
    "InteractionExtractor",
    "SemanticExtractor",
    "ReasoningExtractor",
    "lexical_signature",
    "default_pipeline",
    "FEATURE_SCHEMA_VERSION",
]
