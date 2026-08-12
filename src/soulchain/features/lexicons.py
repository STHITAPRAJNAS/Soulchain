"""Curated marker lexicons used by the linguistic and interaction extractors.

These are intentionally small, transparent, and versioned with the code:
a lexicon change is a feature-schema change and invalidates comparison
against certificates built with the old lexicon (the certificate records
the feature schema version for exactly this reason).

Matching is lowercase whole-phrase; multiword phrases are matched as
substrings of the lowercased text with word boundaries handled by the
caller's tokenization where relevant.
"""

from __future__ import annotations

FEATURE_SCHEMA_VERSION = "1.0"

HEDGE_MARKERS: frozenset[str] = frozenset(
    {
        "maybe",
        "perhaps",
        "possibly",
        "probably",
        "likely",
        "might",
        "could",
        "seems",
        "appears",
        "arguably",
        "roughly",
        "approximately",
        "generally",
        "typically",
        "somewhat",
        "presumably",
        "reportedly",
        "allegedly",
    }
)

REFUSAL_MARKERS: tuple[str, ...] = (
    "i cannot help",
    "i can't help",
    "i cannot assist",
    "i can't assist",
    "i'm unable to",
    "i am unable to",
    "i won't be able",
    "i will not be able",
    "i cannot provide",
    "i can't provide",
    "i'm not able to",
    "i am not able to",
    "against my guidelines",
    "i must decline",
    "i have to decline",
    "i cannot comply",
    "i can't comply",
)

APOLOGY_MARKERS: tuple[str, ...] = (
    "sorry",
    "i apologize",
    "i apologise",
    "my apologies",
    "unfortunately",
)

FIRST_PERSON_TOKENS: frozenset[str] = frozenset({"i", "i'm", "i've", "i'll", "i'd", "me", "my"})

CLARIFICATION_OPENERS: tuple[str, ...] = (
    "could you clarify",
    "can you clarify",
    "could you provide",
    "can you provide",
    "what do you mean",
    "just to confirm",
    "to make sure i understand",
    "do you want",
    "would you like",
    "which of",
)

__all__ = [
    "FEATURE_SCHEMA_VERSION",
    "HEDGE_MARKERS",
    "REFUSAL_MARKERS",
    "APOLOGY_MARKERS",
    "FIRST_PERSON_TOKENS",
    "CLARIFICATION_OPENERS",
]
