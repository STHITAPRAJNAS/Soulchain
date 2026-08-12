"""Quickstart: the full lifecycle on simulated telemetry.

Runs enrollment -> certification -> monitoring -> attestation -> audit
without any external services, using the built-in agent simulator.

    python examples/01_quickstart.py
"""

from soulchain import (
    DriftStatus,
    Ed25519Signer,
    JsonlLedger,
    Soulchain,
    compliance_report,
    verify_chain,
)
from soulchain.simulator import AgentSimulator, Persona

# 1. An operator signing key. In production: load from your KMS.
signer = Ed25519Signer.generate()

# 2. One Soulchain per agent. It enrolls until the baseline is
#    statistically sufficient, then monitors.
sc = Soulchain(
    agent_id="support-agent",
    signer=signer,
    window_size=50,
    enrollment_windows=12,
    ledger=JsonlLedger("attestations.jsonl"),
)

# 3. Feed normalized interactions. Here the simulator plays the role of
#    your trace adapter (see 02_otel_ingestion.py for real telemetry).
sim = AgentSimulator(Persona(), seed=1)
for record in sim.stream(600):
    sc.observe(record)

print(f"phase: {sc.phase.value}")
cert = sc.certificate
assert cert is not None
print(f"baseline certified: {cert.content_hash[:16]}…  admissible={cert.stability.admissible}")
print(f"  {cert.enrollment.observation_count} observations, merkle root {cert.merkle_root[:16]}…")

# 4. Monitoring: aligned traffic, then a behavior change (longer, more
#    casual answers and a 15% refusal rate — e.g. a bad prompt push).
for record in sim.stream(150):
    if attestation := sc.observe(record):
        print(f"epoch {attestation.epoch_index}: {attestation.drift['status']}")

changed = Persona().drifted(mean_words=170.0, formality=0.2, refusal_prob=0.15)
for record in sim.stream(150, persona=changed):
    if attestation := sc.observe(record):
        drivers = [d["feature"] for d in attestation.drift["top_drivers"][:3]]
        print(f"epoch {attestation.epoch_index}: {attestation.drift['status']}  drivers={drivers}")

# 5. Audit: verify the chain and answer "is this the same agent?"
records = list(sc.ledger)
result = verify_chain(cert, records)
print(f"chain valid: {result.valid} ({result.checked_records} attestations)")

report = compliance_report(cert, records)
print(f"identity verdict: {report.verdict.value}")
print(f"epochs — aligned {report.aligned_epochs}, watch {report.watch_epochs}, drift {report.drift_epochs}")
assert report.drift_epochs > 0 and any(
    r.drift["status"] == DriftStatus.DRIFT.value for r in records
)
