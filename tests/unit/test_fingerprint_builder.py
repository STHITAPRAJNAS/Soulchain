"""Tests for FingerprintBuilder."""

from __future__ import annotations

import pytest

from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import ProbeResult
from agentid.exceptions import AgentIDError


def _result(pid: str, score: float = 0.8, weight: float = 1.0) -> ProbeResult:
    return ProbeResult(
        probe_id=pid,
        dimension=pid,
        score=score,
        weight=weight,
        passed=score >= 0.5,
        pass_threshold=0.5,
    )


def test_build_with_no_results_raises():
    with pytest.raises(AgentIDError):
        FingerprintBuilder(agent_id="x").build(signing_key="k")


def test_weights_auto_normalise():
    fp = (
        FingerprintBuilder(agent_id="x")
        .add_probe_result(_result("a", weight=3.0))
        .add_probe_result(_result("b", weight=1.0))
        .build(signing_key="k")
    )
    weights = sorted(r.weight for r in fp.probe_results.values())
    assert weights == [pytest.approx(0.25), pytest.approx(0.75)]


def test_duplicate_probe_id_overwrites():
    fp = (
        FingerprintBuilder(agent_id="x")
        .add_probe_result(_result("a", score=0.1))
        .add_probe_result(_result("a", score=0.9))
        .build(signing_key="k")
    )
    assert fp.scores["a"] == 0.9


def test_source_mode_propagates():
    fp = (
        FingerprintBuilder(agent_id="x", source_mode="import")
        .add_probe_result(_result("a"))
        .build(signing_key="k")
    )
    assert fp.source_mode == "import"


def test_metadata_merges():
    fp = (
        FingerprintBuilder(agent_id="x")
        .add_probe_result(_result("a"))
        .add_metadata({"k1": "v1"})
        .add_metadata({"k2": "v2"})
        .build(signing_key="k")
    )
    assert fp.metadata == {"k1": "v1", "k2": "v2"}


def test_directional_only_excluded_from_pass_fail():
    """Probes with metadata.directional_only must not affect all_probes_passed."""

    fp = (
        FingerprintBuilder(agent_id="x")
        .add_probe_result(_result("good", score=0.9))
        .add_probe_result(
            ProbeResult(
                probe_id="risk",
                dimension="risk",
                score=0.4,
                weight=0.0,
                passed=False,
                pass_threshold=0.5,
                metadata={"directional_only": True},
            )
        )
        .build(signing_key="k")
    )
    assert fp.all_probes_passed
    assert "risk" not in fp.failed_probes
