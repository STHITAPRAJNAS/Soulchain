"""Third-party audit: verify an agent's behavioral record without trusting it.

The auditor receives three artifacts from the operator:
  1. the baseline certificate (JSON),
  2. the attestation chain (JSONL),
  3. optionally, the raw interaction logs for the audited period.

With 1+2 the auditor proves integrity (nothing edited, dropped,
reordered, or backdated). With 3 as well, the auditor replays the entire
pipeline and proves the signed drift verdicts were honestly computed.

    python examples/03_third_party_audit.py
"""

from soulchain import (
    Ed25519Signer,
    InMemoryLedger,
    Soulchain,
    is_same_agent,
    replay_verify,
    verify_chain,
)
from soulchain.baseline.certificate import BaselineCertificate
from soulchain.chain.attestation import AttestationRecord
from soulchain.simulator import AgentSimulator, Persona

# ── Operator side ────────────────────────────────────────────────────────
signer = Ed25519Signer.generate()
sc = Soulchain(
    agent_id="audited-agent",
    signer=signer,
    window_size=50,
    enrollment_windows=12,
    ledger=InMemoryLedger(),
)
sim = AgentSimulator(Persona(), seed=42)
for r in sim.stream(600):
    sc.observe(r)
monitored = sim.stream(300)
for r in monitored:
    sc.observe(r)

# The operator exports the three artifacts:
cert_json = sc.certificate.model_dump(mode="json")
chain_json = [a.model_dump(mode="json") for a in sc.ledger]
raw_logs = monitored  # in production: the archived interaction records

# ── Auditor side (no shared secrets — the certificate embeds the public key)
cert = BaselineCertificate.model_validate(cert_json)
chain = [AttestationRecord.model_validate(a) for a in chain_json]

integrity = verify_chain(cert, chain)
print(f"tier 1 — integrity: valid={integrity.valid}")

replay = replay_verify(cert, chain, raw_logs)
print(f"tier 2 — replay:    valid={replay.valid}")

verdict = is_same_agent(cert, chain)
print(f"identity verdict:   {verdict.value}")

# Tampering is caught: flip one verdict and re-verify.
doctored = chain_json[2] | {"drift": {**chain_json[2]["drift"], "status": "aligned"}}
bad_chain = [
    AttestationRecord.model_validate(doctored if i == 2 else a)
    for i, a in enumerate(chain_json)
]
print(f"tampered chain:     valid={verify_chain(cert, bad_chain).valid}")
