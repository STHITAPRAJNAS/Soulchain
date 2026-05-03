"""Tests for Ed25519Signer and the pluggable Signer interface."""

from __future__ import annotations

import pytest

from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import ProbeResult
from agentid.core.signing import Ed25519Signer, HMACSigner, Signer, resolve_signer
from agentid.exceptions import FingerprintVerificationError


def _result(score: float = 0.8) -> ProbeResult:
    return ProbeResult(
        probe_id="p1",
        dimension="d1",
        score=score,
        weight=1.0,
        passed=score >= 0.5,
        pass_threshold=0.5,
    )


def _fp_signed_by(signer: Signer):
    return (
        FingerprintBuilder(agent_id="x")
        .add_probe_result(_result())
        .build(signer=signer)
    )


def test_ed25519_sign_then_verify_with_same_signer():
    priv, _pub = Ed25519Signer.generate_keypair()
    signer = Ed25519Signer(private_key_pem=priv)
    fp = _fp_signed_by(signer)
    assert fp.verify_signature(signer)
    assert fp.signature_algorithm == "ed25519"
    assert fp.signature_key_id == signer.key_id


def test_ed25519_verifier_only_with_public_pem():
    priv, pub = Ed25519Signer.generate_keypair()
    fp = _fp_signed_by(Ed25519Signer(private_key_pem=priv))
    verifier = Ed25519Signer(public_key_pem=pub)
    assert fp.verify_signature(verifier)


def test_ed25519_wrong_public_key_fails():
    priv1, _ = Ed25519Signer.generate_keypair()
    _, pub2 = Ed25519Signer.generate_keypair()
    fp = _fp_signed_by(Ed25519Signer(private_key_pem=priv1))
    bad_verifier = Ed25519Signer(public_key_pem=pub2)
    assert not fp.verify_signature(bad_verifier)


def test_ed25519_verify_only_signer_cannot_sign():
    _, pub = Ed25519Signer.generate_keypair()
    verify_only = Ed25519Signer(public_key_pem=pub)
    with pytest.raises(RuntimeError):
        verify_only.sign({"x": 1})


def test_ed25519_assert_valid_signature_raises_with_wrong_key():
    priv1, _ = Ed25519Signer.generate_keypair()
    _, pub2 = Ed25519Signer.generate_keypair()
    fp = _fp_signed_by(Ed25519Signer(private_key_pem=priv1))
    with pytest.raises(FingerprintVerificationError):
        fp.assert_valid_signature(Ed25519Signer(public_key_pem=pub2))


def test_hmac_signer_still_works_via_signer_interface():
    signer = HMACSigner("secret")
    fp = _fp_signed_by(signer)
    assert fp.signature_algorithm == "hmac-sha256"
    assert fp.verify_signature(signer)
    # The legacy str-key API also still verifies.
    assert fp.verify_signature("secret")


def test_resolve_signer_precedence():
    explicit = HMACSigner("a")
    assert resolve_signer(explicit, "b") is explicit
    resolved = resolve_signer(None, "b")
    assert isinstance(resolved, HMACSigner)
    assert resolve_signer(None, None) is None


def test_hmac_signer_rejects_empty_key():
    with pytest.raises(ValueError):
        HMACSigner("")


def test_ed25519_requires_at_least_one_key():
    with pytest.raises(ValueError):
        Ed25519Signer()
