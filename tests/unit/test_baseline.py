"""Baseline enrollment, certificate integrity, and admissibility."""

import pytest

from soulchain.baseline import BaselineBuilder
from soulchain.baseline.certificate import BaselineCertificate
from soulchain.crypto import Ed25519Signer
from soulchain.simulator import AgentSimulator, Persona


@pytest.fixture(scope="module")
def enrollment():
    sim = AgentSimulator(Persona(), seed=7)
    return sim.stream(600)


@pytest.fixture(scope="module")
def certificate(enrollment):
    builder = BaselineBuilder(window_size=50, min_windows=12)
    for r in enrollment:
        builder.add(r)
    return builder.build("test-agent", Ed25519Signer.generate())


class TestBuilder:
    def test_not_ready_raises(self):
        builder = BaselineBuilder(window_size=50, min_windows=12)
        with pytest.raises(ValueError, match="enrollment incomplete"):
            builder.build("x", Ed25519Signer.generate())

    def test_certificate_contents(self, certificate, enrollment):
        assert certificate.agent_id == "test-agent"
        assert certificate.enrollment.observation_count == len(enrollment)
        assert certificate.merkle_size == len(enrollment)
        assert certificate.enrollment.window_count == 12
        # Core features present across families
        assert "response_words" in certificate.scalars
        assert "tool_calls_per_interaction" in certificate.scalars
        assert "tool_used" in certificate.categoricals
        assert "lexical_signature" in certificate.vectors
        assert len(certificate.multivariate.feature_order) >= 5

    def test_stable_enrollment_is_admissible(self, certificate):
        assert certificate.stability.admissible
        assert certificate.stability.max_split_psi < 0.25

    def test_unstable_enrollment_flagged(self):
        sim = AgentSimulator(Persona(), seed=11)
        drifted = Persona().drifted(mean_words=200.0, hedge_rate=0.0, formality=0.1)
        builder = BaselineBuilder(window_size=50, min_windows=12)
        for r in sim.stream(300):
            builder.add(r)
        for r in sim.stream(300, persona=drifted):
            builder.add(r)
        cert = builder.build("unstable-agent", Ed25519Signer.generate())
        assert not cert.stability.admissible


class TestCertificateIntegrity:
    def test_hash_and_signature_verify(self, certificate):
        assert certificate.verify_hash()
        assert certificate.verify_signature()  # self-contained via embedded public key

    def test_tampered_payload_detected(self, certificate):
        data = certificate.model_dump(mode="json")
        data["agent_id"] = "impostor-agent"
        tampered = BaselineCertificate.model_validate(data)
        assert not tampered.verify_hash()
        assert not tampered.verify_signature()

    def test_tampered_statistic_detected(self, certificate):
        data = certificate.model_dump(mode="json")
        name = next(iter(data["scalars"]))
        data["scalars"][name]["mean"] += 1.0
        tampered = BaselineCertificate.model_validate(data)
        assert not tampered.verify_hash()

    def test_serialization_roundtrip_preserves_integrity(self, certificate):
        restored = BaselineCertificate.model_validate(certificate.model_dump(mode="json"))
        assert restored.verify_hash()
        assert restored.verify_signature()
        assert restored.content_hash == certificate.content_hash
