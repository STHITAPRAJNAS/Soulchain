# soulchain

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**Cryptographically anchored behavioral identity for AI agents, derived from
production telemetry.**

soulchain passively observes an agent's LLM traces — requests, responses,
tool calls, reasoning steps, latencies — and:

1. **enrolls** a statistical behavioral baseline (the agent's *soul*: its
   linguistic voice, tool-use habits, refusal posture, semantic signature)
   once enough observations exist, and freezes it as a **signed baseline
   certificate** with a Merkle commitment to the exact observations it came
   from;
2. **continuously verifies** live behavior against that *frozen* anchor
   with calibrated statistical detectors (PSI, Jensen–Shannon, KS,
   Wasserstein, Mahalanobis, CUSUM), attributing any drift to the
   behavioral dimensions that moved;
3. **attests** every observation window as a signed, hash-chained record —
   a tamper-evident ledger a third-party auditor can verify to prove the
   agent's behavior remained consistent with its approved baseline over
   any period, without ever seeing raw prompt or response content.

No eval suites, no probe prompts, no model in the loop: identity comes from
what the agent actually did in production, and the audit trail is
cryptography, not screenshots.

```
telemetry (OTel GenAI / OpenInference / JSONL)
      │ normalize
      ▼
InteractionRecord ──► feature extraction (5 views, ~30 features)
      │                        │
      │ enrollment             │ monitoring
      ▼                        ▼
BaselineCertificate ◄──── DriftMonitor ──► WindowVerdict
 (signed, Merkle-           (frozen-anchor       │
  committed identity)        comparison)         ▼
      ▲                                   AttestationRecord
      └────────── hash chain ──────────── (signed, chained)
                                                 │
                                                 ▼
                            verify_chain / replay_verify / is_same_agent
```

## Install

```bash
pip install -e .            # from a checkout
```

Dependencies: `pydantic`, `numpy`, `cryptography`. Python ≥ 3.11.

## Sixty seconds to a verified identity

```python
from soulchain import Ed25519Signer, JsonlLedger, Soulchain, verify_chain

sc = Soulchain(
    agent_id="support-agent",
    signer=Ed25519Signer.generate(),          # production: key from your KMS
    window_size=50,                            # interactions per window
    enrollment_windows=20,                     # 20 × 50 = 1000 obs to enroll
    ledger=JsonlLedger("attestations.jsonl"),
)

for record in my_trace_adapter.records(spans):   # OTelGenAIAdapter, etc.
    attestation = sc.observe(record)
    if attestation and attestation.drift["status"] == "drift":
        alert(attestation.drift["top_drivers"])  # which dimensions moved

# Later, anyone with the certificate + chain (no secrets needed):
result = verify_chain(sc.certificate, list(sc.ledger))
assert result.valid
```

Runnable end-to-end demos: [`examples/`](examples/) — quickstart on
simulated telemetry, OpenTelemetry ingestion, and a full third-party audit
including tamper detection.

## What makes this different

| | Observability platforms | Eval / probe fingerprinting | soulchain |
|---|---|---|---|
| Signal source | production traces | injected test prompts | production traces |
| Persistent identity object | ✗ (dashboards, mutable rows) | sometimes | **signed, frozen certificate** |
| Baseline | often moving averages | per-run | **fixed anchor** (slow drift stays visible) |
| Third-party verifiable | ✗ | ✗ | **hash chain + Merkle commitments + signatures** |
| Content exposure | stores raw traces | stores prompts | **digests only** in all signed artifacts |
| Detects | performance/data drift | score changes between runs | behavioral identity drift, attributed by dimension |

Details, prior-art analysis, and formal claims: see the
[whitepaper](whitepaper/WHITEPAPER.md) and [docs/PRIOR_ART.md](docs/PRIOR_ART.md).

## The lifecycle

**Enroll.** `BaselineBuilder` accumulates normalized interactions and
extracts ~30 deterministic features across five views: linguistic style,
tool-use patterns (including call-sequence bigrams), interaction dynamics
(refusal/clarification/latency/tokens), a model-free hashed lexical
signature, and reasoning shape. At the enrollment target it freezes
per-feature distributions, a leave-one-out-calibrated multivariate profile,
and a **stability self-check** (a baseline captured while behavior was
changing is marked inadmissible). The result is sealed: canonical JSON →
SHA-256 → Ed25519.

**Verify.** `DriftMonitor` scores every window against the certificate.
Thresholds are not guessed: PSI uses the industry 0.10/0.25 conventions
*and* finite-sample null critical values (PSI ~ (1/n_e+1/n_o)·χ²(B−1)), the
multivariate distance is compared to its leave-one-out enrollment null, and
a winsorized CUSUM accumulates evidence of slow drift that no single window
would flag. Confirmation requires persistence — one hot window is
background, not drift.

**Attest.** Each closed window becomes an `AttestationRecord`: Merkle root
of the window's interaction digests, the drift verdict, the previous
record's hash, and a signature. Genesis links to the certificate hash, so
the whole monitoring history is welded to the identity it verifies.

**Audit.** `verify_chain` proves integrity (nothing edited, dropped,
reordered, backdated) from the certificate + chain + embedded public key
alone. `replay_verify` additionally recomputes every feature, score, and
Merkle root from raw logs — proving the verdicts were honestly computed.
`is_same_agent` answers the operational question with
`approved / review_required / rejected / insufficient_data`.

## Telemetry sources

| Adapter | Input |
|---|---|
| `OTelGenAIAdapter` | OpenTelemetry GenAI semantic-convention spans (`gen_ai.*`), plain dicts or OTLP-JSON |
| `OpenInferenceAdapter` | OpenInference spans (`openinference.span.kind`, `llm.*`, `tool.*`) |
| `JsonlAdapter` | any JSONL log via a declarative `FieldMap` (dotted paths) |

Adapters are ~100 lines each; the `TraceAdapter` protocol is one method.

## Benchmarks

A fully reproducible, network-free benchmark suite injects ground-truth
drift (six scenarios × three magnitudes × abrupt/gradual) into simulated
telemetry and measures per-channel AUC, confirmed-detection delay, and
false-alarm rate — see [benchmarks/README.md](benchmarks/README.md) for the
methodology and [benchmarks/results/RESULTS.md](benchmarks/results/RESULTS.md)
for current numbers.

```bash
python benchmarks/run.py --quick   # ~30 s smoke
python benchmarks/run.py           # full grid
```

## Repository layout

```
src/soulchain/
  schemas.py        canonical InteractionRecord (the narrow waist)
  ingest/           OTel GenAI, OpenInference, JSONL adapters
  features/         deterministic extractors (5 views) + lexicons
  baseline/         enrollment builder + signed certificate
  drift/            detectors, sequential tests, verification engine
  chain/            attestation records + append-only ledgers
  audit/            third-party verification + identity/compliance queries
  crypto/           canonical JSON, RFC 6962-style Merkle, Ed25519/HMAC
  simulator.py      ground-truth persona simulator (tests + benchmarks)
whitepaper/         the paper
docs/               implementation guide, prior art, invention disclosure
benchmarks/         reproducible evaluation harness + results
```

## Development

```bash
pip install -e ".[dev]"
ruff check src/ tests/ && python -m mypy src/soulchain && pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
