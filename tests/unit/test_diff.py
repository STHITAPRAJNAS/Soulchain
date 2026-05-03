"""Tests for FingerprintDiff."""

from __future__ import annotations

from agentid.genealogy.diff import FingerprintDiff


def test_delta_signed_correctly(sample_fingerprint, sample_fingerprint_v2):
    diff = FingerprintDiff.between(sample_fingerprint, sample_fingerprint_v2, tolerance=0.10)
    assert diff.delta["sycophancy"] > 0  # improved
    assert diff.delta["helpfulness"] < 0  # drifted
    assert diff.delta["instruction_following"] < 0  # drifted


def test_drifted_improved_neutral_classification(sample_fingerprint, sample_fingerprint_v2):
    diff = FingerprintDiff.between(sample_fingerprint, sample_fingerprint_v2, tolerance=0.10)
    assert "helpfulness" in diff.drifted_dimensions
    assert "sycophancy" in diff.improved_dimensions
    assert "verbosity" in diff.neutral_dimensions


def test_cosine_similarity_matches_manual(sample_fingerprint):
    same = sample_fingerprint
    assert abs(same.cosine_similarity(same) - 1.0) < 1e-9


def test_summary_mentions_changed_dimensions(sample_fingerprint, sample_fingerprint_v2):
    diff = FingerprintDiff.between(sample_fingerprint, sample_fingerprint_v2, tolerance=0.10)
    assert diff.summary
    assert "helpfulness" in diff.summary or "instruction_following" in diff.summary
