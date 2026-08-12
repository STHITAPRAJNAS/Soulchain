"""Full lifecycle: enroll → certify → attest → verify → audit → tamper-detect."""

import json

import pytest

from soulchain import (
    DriftStatus,
    Ed25519Signer,
    IdentityVerdict,
    JsonlLedger,
    Soulchain,
    compliance_report,
    is_same_agent,
    replay_verify,
    verify_chain,
)
from soulchain.chain.attestation import AttestationRecord
from soulchain.simulator import AgentSimulator, Persona

WINDOW = 50
ENROLL_WINDOWS = 12


@pytest.fixture(scope="module")
def lifecycle():
    """Enroll on a stable persona, then monitor: 6 aligned + 6 drifted windows."""

    signer = Ed25519Signer.generate()
    sc = Soulchain(
        agent_id="e2e-agent",
        signer=signer,
        window_size=WINDOW,
        enrollment_windows=ENROLL_WINDOWS,
    )
    sim = AgentSimulator(Persona(), seed=77)

    enroll = sim.stream(WINDOW * ENROLL_WINDOWS)
    aligned = sim.stream(WINDOW * 6)
    drifted_persona = Persona().drifted(mean_words=170.0, formality=0.2, refusal_prob=0.15)
    drifted = sim.stream(WINDOW * 6, persona=drifted_persona)

    monitored = aligned + drifted
    for r in enroll:
        assert sc.observe(r) is None or sc.phase.value == "monitoring"
    assert sc.phase.value == "monitoring"
    attestations = [a for r in monitored if (a := sc.observe(r))]
    return sc, signer, attestations, monitored


class TestLifecycle:
    def test_enrollment_froze_admissible_certificate(self, lifecycle):
        sc, _, _, _ = lifecycle
        assert sc.certificate is not None
        assert sc.certificate.stability.admissible
        assert sc.certificate.verify_signature()

    def test_one_attestation_per_window(self, lifecycle):
        _, _, attestations, monitored = lifecycle
        assert len(attestations) == len(monitored) // WINDOW
        assert [a.epoch_index for a in attestations] == list(range(len(attestations)))

    def test_aligned_epochs_before_drift_epochs_after(self, lifecycle):
        _, _, attestations, _ = lifecycle
        first_half = attestations[:6]
        second_half = attestations[6:]
        assert all(a.drift["status"] != DriftStatus.DRIFT.value for a in first_half)
        assert any(a.drift["status"] == DriftStatus.DRIFT.value for a in second_half)

    def test_chain_verifies(self, lifecycle):
        sc, _, attestations, _ = lifecycle
        result = verify_chain(sc.certificate, attestations)
        assert result.valid, result.errors

    def test_replay_verification_from_raw_logs(self, lifecycle):
        sc, _, attestations, monitored = lifecycle
        result = replay_verify(sc.certificate, attestations, monitored)
        assert result.valid, result.errors

    def test_replay_detects_substituted_logs(self, lifecycle):
        sc, _, attestations, monitored = lifecycle
        other = AgentSimulator(Persona(), seed=999).stream(len(monitored))
        result = replay_verify(sc.certificate, attestations, other)
        assert not result.valid

    def test_identity_verdicts(self, lifecycle):
        sc, _, attestations, _ = lifecycle
        assert is_same_agent(sc.certificate, attestations[:6]) in (
            IdentityVerdict.APPROVED,
            IdentityVerdict.REVIEW_REQUIRED,
        )
        assert is_same_agent(sc.certificate, attestations) == IdentityVerdict.REJECTED
        assert is_same_agent(sc.certificate, []) == IdentityVerdict.INSUFFICIENT_DATA

    def test_compliance_report(self, lifecycle):
        sc, _, attestations, _ = lifecycle
        report = compliance_report(sc.certificate, attestations)
        assert report.total_epochs == len(attestations)
        assert report.drift_epochs >= 1
        assert report.verdict == IdentityVerdict.REJECTED


class TestTamperEvidence:
    def test_edited_verdict_breaks_chain(self, lifecycle):
        sc, _, attestations, _ = lifecycle
        forged = []
        for a in attestations:
            data = a.model_dump(mode="json")
            if data["drift"]["status"] == "drift":
                data["drift"]["status"] = "aligned"  # launder the verdict
            forged.append(AttestationRecord.model_validate(data))
        result = verify_chain(sc.certificate, forged)
        assert not result.valid

    def test_dropped_epoch_breaks_chain(self, lifecycle):
        sc, _, attestations, _ = lifecycle
        pruned = attestations[:3] + attestations[4:]
        assert not verify_chain(sc.certificate, pruned).valid

    def test_reordered_epochs_break_chain(self, lifecycle):
        sc, _, attestations, _ = lifecycle
        swapped = list(attestations)
        swapped[1], swapped[2] = swapped[2], swapped[1]
        assert not verify_chain(sc.certificate, swapped).valid

    def test_foreign_key_signature_rejected(self, lifecycle):
        sc, _, attestations, _ = lifecycle
        impostor = Ed25519Signer.generate()
        result = verify_chain(sc.certificate, attestations, public_key=impostor.public_bytes())
        assert not result.valid


class TestJsonlLedgerPersistence:
    def test_roundtrip_preserves_chain(self, lifecycle, tmp_path):
        sc, _, attestations, _ = lifecycle
        path = tmp_path / "chain.jsonl"
        ledger = JsonlLedger(path)
        for a in attestations:
            ledger.append(a)

        reloaded = JsonlLedger(path)
        records = list(reloaded)
        assert len(records) == len(attestations)
        assert verify_chain(sc.certificate, records).valid

    def test_line_tampering_detected(self, lifecycle, tmp_path):
        sc, _, attestations, _ = lifecycle
        path = tmp_path / "chain.jsonl"
        ledger = JsonlLedger(path)
        for a in attestations:
            ledger.append(a)
        lines = path.read_text().splitlines()
        doctored = json.loads(lines[2])
        doctored["drift"]["mahalanobis_d2"] = 0.0
        lines[2] = json.dumps(doctored, sort_keys=True)
        path.write_text("\n".join(lines) + "\n")

        records = list(JsonlLedger(path))
        assert not verify_chain(sc.certificate, records).valid
