# Implementation guide

How to put soulchain in front of a real agent, from telemetry to audit
export. Companion to the [whitepaper](../whitepaper/WHITEPAPER.md), which
explains *why* each mechanism exists; this document is the *how*.

---

## 1. Architecture at a glance

soulchain is a passive observer. It sits beside your agent, not in its
request path — it consumes the telemetry you already emit and never calls
the model:

```
                        ┌──────────────────────────────┐
  users ──► agent ──►   │  tracing (OTel / OpenInf /   │
            │           │  your own logs)              │
            ▼           └──────────────┬───────────────┘
        tools, LLM                     │ spans / records
                                       ▼
                        ┌──────────────────────────────┐
                        │  soulchain sidecar / batch    │
                        │  adapter → Soulchain.observe  │
                        └───────┬──────────────┬───────┘
                                │              │
                     certificate.json   attestations.jsonl
                                │              │
                                └──── auditor ─┘
```

Deployment shapes that work:

- **Batch**: a cron job pulls the last N traces from your trace store,
  replays them through `Soulchain.observe` in timestamp order. Simplest;
  perfectly adequate since verdicts are per-window anyway.
- **Streaming sidecar**: subscribe to your span pipeline (OTLP collector
  export, Kafka) and observe records as they arrive.
- **In-process**: call `observe` from your agent framework's
  post-response hook. Works, but couples soulchain's availability to the
  agent's; prefer the sidecar.

Throughput is not a concern: the full observe→extract→score path runs at
thousands of interactions per second on one core (see benchmark results).

## 2. Normalizing telemetry

Everything downstream consumes `InteractionRecord`. Three adapters ship;
writing your own is a single method (`records(source) -> list[InteractionRecord]`).

### OpenTelemetry GenAI

```python
from soulchain import OTelGenAIAdapter

records = OTelGenAIAdapter().records(span_dicts)
```

The adapter reads `gen_ai.operation.name` to classify spans (inference:
`chat` / `text_completion` / `generate_content`; tools: `execute_tool` or
any span with `gen_ai.tool.name`), groups spans by `trace_id`, attaches
tool spans to their inference span by parent linkage (falling back to time
containment), and reads content from `gen_ai.input.messages` /
`gen_ai.output.messages` (or the older `gen_ai.prompt`/`gen_ai.completion`),
tokens from `gen_ai.usage.*`. Both plain-dict and OTLP-JSON key/value
attribute encodings are accepted.

If your collector has content capture disabled, records still normalize —
structural features (tools, tokens, latency, errors) keep working and text
features simply don't fire. Identity quality degrades gracefully; enable
content capture if you can (the signed artifacts never contain content —
see §6).

### OpenInference (Phoenix-compatible)

```python
from soulchain import OpenInferenceAdapter
records = OpenInferenceAdapter().records(span_dicts)
```

Reads `openinference.span.kind` (`LLM`/`TOOL`), flattened
`llm.input_messages.{i}.message.content` attributes or `input.value` /
`output.value`, `llm.token_count.*`, and `tool.name` with `parent_id`
linkage.

### Anything else: JSONL + FieldMap

```python
from soulchain import FieldMap, JsonlAdapter

adapter = JsonlAdapter(FieldMap(
    interaction_id="id",
    timestamp="ts",
    request_text="input.user_message",     # dotted paths supported
    response_text="output.text",
    tool_calls="output.tools",             # [{name, status, latency_ms}]
    latency_ms="metrics.latency_ms",
))
records = adapter.records_from_file("traces.jsonl")
```

**Adapter rules** (they matter for audit): deterministic, side-effect
free, stable ordering by timestamp. Replay verification re-runs your
adapter years later and must get identical records.

## 3. Enrollment

```python
from soulchain import Ed25519Signer, JsonlLedger, Soulchain

sc = Soulchain(
    agent_id="support-agent-v3",
    signer=Ed25519Signer.generate(),
    window_size=50,
    enrollment_windows=20,
    ledger=JsonlLedger("/var/lib/soulchain/support-agent-v3/chain.jsonl"),
)
```

Sizing guidance:

| Knob | Default | Guidance |
|---|---|---|
| `window_size` | 50 | Smaller = faster detection, noisier features. Below ~30 the finite-sample thresholds dominate and subtle drift blurs. |
| `enrollment_windows` | 20 | The multivariate null is calibrated from these windows (leave-one-out). Below ~10, calibration degrades first. |

So the default identity forms after 1000 interactions. For a low-traffic
agent, prefer a longer enrollment over smaller windows.

**Scope one Soulchain per (agent, version-you-approve).** The certificate
*is* the approval object: enroll after the release you intend to bless,
over traffic that represents normal operation.

**Admissibility.** `build` runs a first-half/second-half PSI self-check.
If behavior was still changing during enrollment, the certificate is
marked inadmissible and `Soulchain` refuses to monitor against it (pass
`strict_admissibility=False` only for experiments). Re-enroll over a
stable period instead of shipping a baseline that memorialized a
transition.

**Key management.** `Ed25519Signer.generate()` is for demos. In
production, hold the private key in your KMS/HSM, export
`signer.private_bytes()` never, and distribute the certificate (which
embeds the public key) to auditors. `HmacSigner` exists for closed-loop
setups but cannot support third-party verification — a shared secret
proves nothing to an outsider.

## 4. Monitoring and responding to verdicts

`sc.observe(record)` returns an `AttestationRecord` when a window closes.
The drift summary inside is the operational surface:

```python
att = sc.observe(record)
if att:
    match att.drift["status"]:
        case "aligned":  ...                       # nothing to do
        case "watch":    metrics.incr("soulchain.watch")   # advisory
        case "drift":    page(att.drift["top_drivers"])    # confirmed
```

Confirmation semantics (why you can page on `"drift"`): a confirmed
verdict requires either `confirm_consecutive` (default 2) consecutive
drift-level windows or a CUSUM alarm, on top of per-feature thresholds
that combine the industry PSI conventions with finite-sample null
critical values. In the benchmark's no-drift controls the confirmed
false-alarm rate is ~0 (see results); a single "watch" epoch is
expected background.

`top_drivers` is your triage: each entry names the feature and its
`excess` (multiple of its 99% null critical value). `tool_used` /
`tool_bigram` drivers point at action drift (check for injected or
rerouted tools); `refusal_marker` at safety-posture changes;
`lexical_signature` and length features at persona/prompt/model changes.

Tuning (all in `MonitorConfig`): `confirm_consecutive` up for fewer,
later alarms; `cusum_h` up if slow-drift alarms are too eager;
`d2_margin` for the multivariate threshold; `watch_min_features` for the
advisory tier.

**On a confirmed drift you accept** (e.g. an intentional new release):
re-enroll and issue a new certificate. Certificates are immutable by
design — identity changes are new identities, and the old chain remains
as the historical record of the previous one.

## 5. Audit export and verification

The operator's export is three files:

1. `certificate.json` — `cert.model_dump(mode="json")`
2. `chain.jsonl` — the ledger file, as-is
3. optionally, raw interaction logs for the audited period

Auditor side (no shared secrets; the certificate embeds the public key):

```python
from soulchain import replay_verify, verify_chain, is_same_agent
from soulchain.baseline.certificate import BaselineCertificate
from soulchain.chain.attestation import AttestationRecord

cert  = BaselineCertificate.model_validate(json.load(open("certificate.json")))
chain = [AttestationRecord.model_validate(json.loads(l)) for l in open("chain.jsonl")]

verify_chain(cert, chain)              # tier 1: integrity
replay_verify(cert, chain, raw_logs)   # tier 2: verdict recomputation
is_same_agent(cert, chain)             # approved / review_required / rejected
```

Tier 1 proves the record is authentic, complete, contiguous, and
unaltered. Tier 2 proves the verdicts were honestly *computed* — it
re-runs feature extraction and scoring over the raw logs and compares
every recomputed Merkle root and drift summary to what was signed at the
time. `compliance_report` renders the period summary regulators actually
ask for (epoch counts by status, max distance, persistent drivers,
verdict).

For stronger non-repudiation than an operator-held file, mirror each
attestation line to a WORM store or external transparency log as it is
written; the chain format is one canonical-JSON record per line
precisely so this is a `tail -f | publish` loop.

## 6. Privacy posture

Worth restating because it is the deployment unlock: **no prompt,
response, or reasoning text appears in any signed artifact.** The
certificate holds statistics; attestations hold digests, Merkle roots and
scores. Raw text is read transiently for feature extraction and can stay
inside your existing trace-retention boundary. An auditor can verify
integrity with zero content access, and full replay only requires the
content access your retention policy already grants. Merkle inclusion
proofs let you disclose a *single* interaction's membership in a
committed window without revealing any other.

## 7. Operational checklist

- [ ] Trace pipeline emits per-interaction spans with tool calls linked
- [ ] Adapter chosen/written and spot-checked against real spans
- [ ] Signing key in KMS; certificate distribution path for auditors
- [ ] Ledger path on durable storage (+ optional WORM mirror)
- [ ] Enrollment window chosen over representative, stable traffic
- [ ] Certificate admissible; approval recorded against its content hash
- [ ] Alert routing on `drift` verdicts; dashboard on `watch` rates
- [ ] Re-enrollment procedure documented for intentional releases
- [ ] Periodic `verify_chain` in CI as a canary against storage faults
