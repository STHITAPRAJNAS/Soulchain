"""Tests for the BehavioralFingerprint model."""

from __future__ import annotations

import pytest

from agentid.exceptions import FingerprintVerificationError


def test_to_vector_length_matches_scores(sample_fingerprint):
    assert len(sample_fingerprint.to_vector()) == len(sample_fingerprint.scores)


def test_self_distance_is_zero(sample_fingerprint):
    assert sample_fingerprint.distance(sample_fingerprint) == 0.0


def test_self_cosine_similarity_is_one(sample_fingerprint):
    assert pytest.approx(sample_fingerprint.cosine_similarity(sample_fingerprint), 1e-6) == 1.0


def test_within_tolerance_at_boundary(sample_fingerprint):
    # A copy with a single score nudged exactly by 0.10 should equal
    # the boundary tolerance.
    from agentid.core.fingerprint_builder import FingerprintBuilder
    from agentid.core.probe import ProbeResult

    builder = FingerprintBuilder(agent_id=sample_fingerprint.agent_id)
    for pid, r in sample_fingerprint.probe_results.items():
        new_score = r.score - 0.10 if pid == "sycophancy" else r.score
        builder.add_probe_result(
            ProbeResult(
                probe_id=pid,
                dimension=r.dimension,
                score=max(0.0, new_score),
                weight=r.weight,
                passed=r.passed,
                pass_threshold=r.pass_threshold,
            )
        )
    other = builder.build(signing_key="test-key")
    assert sample_fingerprint.is_within_tolerance(other, tolerance=0.10)


def test_verify_signature_correct_key(sample_fingerprint):
    assert sample_fingerprint.verify_signature("test-key")


def test_verify_signature_wrong_key(sample_fingerprint):
    assert not sample_fingerprint.verify_signature("wrong")


def test_assert_valid_signature_raises_on_bad_key(sample_fingerprint):
    with pytest.raises(FingerprintVerificationError):
        sample_fingerprint.assert_valid_signature("nope")


def test_diff_between_self_and_self_has_no_drift(sample_fingerprint):
    diff = sample_fingerprint.diff(sample_fingerprint)
    assert diff.total_drift == 0.0
    assert diff.within_tolerance
