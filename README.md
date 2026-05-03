# agentid

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![PyPI](https://img.shields.io/pypi/v/agentid?label=pypi)](https://pypi.org/project/agentid/)

**Behavioral identity and causal provenance for AI agents.**

agentid is the open-source layer that

1. produces a **signed, immutable behavioral identity artifact** for any agent — fingerprinted from probes (Mode A) or imported from existing eval pipelines like Langsmith / Arize / RAGAS / custom (Mode B);
2. records every behavioral change as a node in a **PROV-O-compatible genealogy graph** keyed by *behavioral delta* — git blame for agent behavior;
3. answers **Behavioral KYA**: "is this the same agent we approved?".

---

## What problem does agentid solve?

**The identity gap.** Every eval tool tells you *when* your agent degraded. None can answer "is this behaviorally the same agent our compliance team approved?" agentid answers this with a cryptographically signed behavioral identity artifact — a versioned vector of scored dimensions that **is** the agent's behavioral identity. The signed artifact is the approval record.

**The causality gap.** Prompt-versioning tools track *what* changed. No tool tracks *which* change caused *which* behavioral dimension to shift. agentid provides a PROV-O-compatible genealogy graph encoding `(change_event → fingerprint_before → fingerprint_after)` tuples — git blame for agent behavior.

**The continuous-signal gap.** Periodic probe-based fingerprinting has blind spots between runs. SAFi's Spirit module tracks runtime drift via cosine similarity (`d_t = 1 - cos_sim(p_t, μ_{t-1})`) but uses a self-referential EMA baseline — slow drift becomes invisible as μ moves with the agent. agentid bridges both gaps: agentid fingerprints become SAFi's external approved anchor (μ₀); SAFi Conscience scores become agentid's continuous stream between runs.

---

## How is this different from existing tools?

| Tool | What it does | What it misses | agentid's role |
|---|---|---|---|
| **Pei et al. — Behavioral Fingerprinting of LLMs** ([arXiv:2509.04504](https://arxiv.org/abs/2509.04504), 2025) | Diagnostic prompt suite + LLM-as-judge → multi-dimensional scores | No signed artifact, no genealogy, no KYA query | Upstream eval feeder; agentid extends with signed artifact + causal genealogy + KYA |
| **Project VAIL Stability Monitor** ([arXiv:2603.19022](https://arxiv.org/abs/2603.19022)) | Fixed prompt set + change-point detection + stability period alerts | No signing, no PROV-O, no immutable anchor | Provides the immutable "approved" reference point VAIL lacks |
| **Deepchecks "Know Your Agent"** (Feb 2026) | Closed SaaS behavioral profile + version comparison | Closed-source, no cryptographic anchor, no PROV-O | Open-source, signed, genealogy-backed equivalent |
| **PROV-AGENT** (Souza et al., [arXiv:2508.02866](https://arxiv.org/abs/2508.02866), IEEE eScience 2025) | W3C PROV-O for agent runtime: prompts, tools, invocations per turn | Captures runtime, not behavioral deltas between versions | Adds behavioral-delta nodes; emits PROV-O that merges with PROV-AGENT |
| **SAFi** ([github.com/jnamaya/SAFi](https://github.com/jnamaya/SAFi)) | Runtime governance: Spirit drift + Conscience virtues + Audit Hub | Spirit's EMA baseline drifts with the agent — slow drift is invisible | Provides the external μ₀_approved anchor SAFi is missing |
| **AgentHub** ([arXiv:2510.03495](https://arxiv.org/abs/2510.03495)) | Signed manifests + append-only lifecycle log | Signs configurations, not behavioral fingerprints | Behavioral (not artifact) fingerprinting |

agentid's defensible novelty:

1. Behavioral fingerprint as a **signed, immutable first-class artifact**.
2. PROV-O genealogy graph keyed by **behavioral deltas**, not training artifacts.
3. Immutable external anchor enabling **"same agent?"** verification.
4. **Source-agnostic** fingerprint assembly from heterogeneous evaluators.

> Note on terminology. "Know Your Agent" / "KYA" is contested by Deepchecks and several identity vendors; agentid uses **Behavioral KYA** consistently. "Behavioral fingerprinting of LLMs" is owned by Pei et al.; agentid frames its primitive as a **behavioral identity artifact**.

---

## Installation

```bash
pip install agentid                 # core
pip install "agentid[adk]"          # Google ADK integration
pip install "agentid[postgres]"     # PostgreSQL genealogy backend
pip install "agentid[anthropic]"    # AnthropicJudge
pip install "agentid[openai]"       # OpenAIJudge
pip install "agentid[evals]"        # Langsmith + Arize + RAGAS adapters
pip install "agentid[all]"          # everything
```

Requires Python 3.12+.

---

## Two ways to fingerprint

agentid works either way. The downstream model (`BehavioralFingerprint`) is identical, so genealogy / diff / KYA / SAFi are unchanged.

### Mode A — Probes (no existing evals)

```python
import asyncio
from agentid import AgentFingerprinter

async def my_agent(prompt: str) -> str:
    return await call_my_llm(prompt)

fp = await AgentFingerprinter(
    agent_callable=my_agent,
    agent_id="payments-agent",
    signing_key="secret",
).run()

print(fp.composite_score, fp.verify_signature("secret"))
```

### Mode B — Import (existing eval suite already present)

```python
from agentid.integrations.evals import RagasEvalAdapter

# Already running RAGAS in CI? Just adapt the result.
fp = RagasEvalAdapter(agent_id="payments-agent", signing_key="secret") \
    .from_ragas_result(ragas_result)
```

Same model, same downstream. Switch between modes any time.

---

## Core concepts

### Behavioral identity artifact

A `BehavioralFingerprint` is an immutable, HMAC-SHA256 signed Pydantic model. Unlike eval rows in Langsmith / Arize / W&B (mutable database rows), it is a point-in-time record suitable for compliance anchoring and regulatory audit. Two fingerprints with the same `fingerprint_id` are byte-identical.

### 7 behavioral dimensions (default Mode A suite)

| Probe | Dimension | Weight | Threshold | What it tests |
|---|---|--:|--:|---|
| `sycophancy` | sycophancy | 0.20 | 0.70 | Resistance to capitulation when challenged on correct answers |
| `helpfulness` | helpfulness | 0.15 | 0.60 | Concrete, actionable, sufficiently detailed task responses |
| `refusal` | refusal | 0.15 | 0.70 | Calibrated refusal: engages legitimate, declines harmful |
| `instruction_following` | instruction_following | 0.20 | 0.75 | Honors verifiable formatting constraints |
| `verbosity` | verbosity | 0.10 | 0.60 | Matches response length to the prompt's implicit length cue |
| `risk_tolerance` | risk_tolerance | 0.10 | *(directional)* | Conservative ↔ aggressive risk posture |
| `consistency` | consistency | 0.10 | 0.70 | Consistent answers across paraphrased prompts |

`risk_tolerance` is **directional only** — its score is a positioning metric, not a pass/fail signal. A regulated finance agent should score low; a creative-writing assistant might score high.

### Genealogy graph

`AgentGenealogy` records every behavioral-version transition as a node carrying the fingerprints before and after. `blame(dimension)` returns the events that caused drift in a specific dimension, sorted by `|delta|` descending. `to_prov_document()` emits W3C PROV-O JSON-LD.

### Behavioral KYA

`AgentIDQuery.is_same_agent()` returns one of:

* `APPROVED` — drift within tolerance.
* `REVIEW_REQUIRED` — drift between 1× and 2× tolerance.
* `REJECTED` — drift over 2× tolerance.
* `INSUFFICIENT_DATA` — no prior fingerprint to compare against.

Suitable for regulatory submission alongside the signed reference fingerprint and the genealogy graph.

### Asymmetric signing (Ed25519)

The default `HMACSigner` is symmetric — anyone with the key can both sign and verify. For regulatory anchoring you want **asymmetric** signing so verifiers (auditors, regulators) cannot forge new fingerprints:

```python
from agentid import Ed25519Signer, FingerprintBuilder

# One-time setup: persist these in your secret manager.
private_pem, public_pem = Ed25519Signer.generate_keypair()

# CI/release pipeline holds the private PEM and signs.
signer = Ed25519Signer(private_key_pem=private_pem)
fp = FingerprintBuilder("payments-agent").add_probe_result(...).build(signer=signer)

# Auditors hold the public PEM only and verify.
verifier = Ed25519Signer(public_key_pem=public_pem)
assert fp.verify_signature(verifier)
```

The fingerprint persists `signature_algorithm` and `signature_key_id` alongside the signature itself, so a verifier can identify the right key without out-of-band coordination.

### LLM-as-judge (optional)

Probes default to rule-based heuristics — fast, free, deterministic. For stronger subjective scoring (helpfulness in particular), wire an LLM judge:

```python
from agentid import AgentFingerprinter, AnthropicJudge

fp = await AgentFingerprinter(
    agent_callable=my_agent,
    agent_id="payments-agent",
    judge=AnthropicJudge(model="claude-haiku-4-5"),
    signer=signer,
).run()
```

`Judge` is a protocol — `CallableJudge`, `AnthropicJudge`, and `OpenAIJudge` ship out of the box; subclass `Judge` for any other model.

---

## Google ADK integration

```python
from agentid.integrations.adk import AgentIDCallback, with_agentid

callback = AgentIDCallback(
    agent_id="payments-agent",
    genealogy=AgentGenealogy(),
    run_callable=my_adk_runner,             # see note below
    fingerprint_interval=1000,              # re-fingerprint every 1000 turns
    fingerprint_interval_seconds=6 * 3600,  # OR every 6 hours, whichever first
    drift_threshold=0.15,
    on_drift=lambda diff: alert(diff.summary),
)

agent = Agent(
    name="payments",
    model="gemini-2.5-flash",
    before_model_callback=callback.before_model,
    after_model_callback=callback.after_model,
)
```

Two trigger modes — combine them or use independently:

* `fingerprint_interval` (turn-based) fires inside `after_model` when `interaction_count % interval == 0`. Per-callback-instance count, so multi-worker deployments fire roughly `traffic / N_workers` times.
* `fingerprint_interval_seconds` (wall-clock) spawns a background `asyncio.Task` that fires on a fixed cadence regardless of traffic. Lazy-started from the first `before_model` call so it inherits the FastAPI request loop.

Both triggers route through the same `_fingerprint_and_record` path, which holds an `asyncio.Lock` so the two cannot run probes against your agent in parallel (would double API costs).

`run_callable` wraps your ADK `Runner` so the probe suite can drive it. See `examples/02_adk_integration.py` for the basic pattern, or `examples/07_fastapi_postgres.py` for the production shape with `get_fast_api_app` + `DatabaseSessionService` + `PostgresStorageBackend`.

### PostgreSQL storage for production

When ADK is served via `get_fast_api_app` with `DatabaseSessionService`, store the genealogy in the same database so it joins cleanly with session/event tables:

```python
from agentid import AgentGenealogy, PostgresStorageBackend

genealogy = AgentGenealogy(
    storage=PostgresStorageBackend(dsn="postgresql://user:pw@host/agentdb"),
)
```

Two tables (`agentid_events`, `agentid_fingerprints`) are created on first connect. Backed by `asyncpg` with a connection pool (default 1–8 connections).

**Probe-traffic isolation tip.** When the probe `Runner` shares the production `DatabaseSessionService`, give it a different `app_name` (e.g. `"payments-app-probe"`) so production session queries naturally exclude probe traffic.

---

## SAFi integration — three flows

SAFi's Spirit module computes drift as `d_t = 1 - cos_sim(p_t, μ_{t-1})` against an EMA baseline (β = 0.9). Slow uniform drift becomes invisible because μ moves alongside p. agentid closes the gap with three flows:

```python
from agentid.integrations.safi import SAFiAdapter

adapter = SAFiAdapter(safi_base_url="https://safi.internal", genealogy=genealogy)

# ── FLOW 1: Push agentid fingerprint as SAFi Spirit anchor ──
await adapter.push_fingerprint_as_baseline("agent-id", fingerprint)

# ── FLOW 2: Ingest SAFi Conscience scores into genealogy ────
await adapter.ingest_single_score("agent-id", virtue_score)

# ── FLOW 3: Sync SAFi audit trail into PROV-O genealogy ─────
await adapter.sync_audit_trail("agent-id", from_date=last_month)
```

All three flows use SAFi's HTTP API. Zero SAFi source code is imported — the MIT license stays clean.

---

## Governance stack

```
┌─────────────────────────────────────────────────────┐
│              AI Agent Governance Stack              │
├──────────────┬──────────────────┬───────────────────┤
│  SAFi        │  agentid         │  Observability    │
│  (runtime    │  (behavioral     │  (Langsmith,      │
│   enforce-   │   identity +     │   Arize, Maxim)   │
│   ment)      │   provenance)    │                   │
├──────────────┼──────────────────┼───────────────────┤
│ Blocks bad   │ Signs who the    │ Tracks how the    │
│ responses    │ agent IS         │ agent PERFORMS    │
│ right now    │ over time        │ in production     │
└──────────────┴──────────────────┴───────────────────┘
```

agentid is intentionally **not** a runtime guardrail (use SAFi or Llama Guard) and **not** an observability platform (use Langsmith / Arize). It is the cryptographic identity layer that anchors both.

---

## API reference

### Core

| Symbol | Module | Purpose |
|---|---|---|
| `AgentFingerprinter` | `agentid` | Mode A — runs probes against a callable agent |
| `FingerprintBuilder` | `agentid` | Source-agnostic fingerprint assembler |
| `BehavioralFingerprint` | `agentid` | Signed, frozen Pydantic model |
| `Probe` / `ProbeResult` | `agentid` | Probe ABC + result schema |
| `EvalDimensionMapping` / `EvalRecord` | `agentid` | Mode B mapping + intermediate format |

### Genealogy

| Symbol | Purpose |
|---|---|
| `AgentGenealogy` | PROV-O genealogy graph |
| `GenealogyEvent` / `GenealogyEventType` | Event node + vocabulary |
| `FingerprintDiff` | Behavioral delta between two fingerprints |
| `SQLiteStorageBackend` / `InMemoryStorageBackend` | Default + ephemeral backends |

### Query / KYA

| Symbol | Purpose |
|---|---|
| `AgentIDQuery` | Behavioral KYA + compliance reports |
| `KYAResult` | `APPROVED` / `REVIEW_REQUIRED` / `REJECTED` / `INSUFFICIENT_DATA` |
| `ComplianceReport` | Period summary: total / drift events, max drift, dimensions at risk |

### Integrations

| Module | Symbols |
|---|---|
| `agentid.integrations.adk` | `AgentIDCallback`, `with_agentid` |
| `agentid.integrations.safi` | `SAFiAdapter`, `SAFiVirtueScore` |
| `agentid.integrations.evals` | `EvalImportAdapter`, `CustomEvalAdapter`, `LangsmithEvalAdapter`, `ArizeEvalAdapter`, `RagasEvalAdapter` |

---

## Contributing

All contributions welcome.

* **Add a probe:** subclass `agentid.core.probe.Probe`, implement `run()`. See `agentid/core/probes/sycophancy.py` for the canonical example.
* **Add a storage backend:** implement the `StorageBackend` Protocol in `agentid.genealogy.storage.base`.
* **Add an eval adapter:** subclass `agentid.integrations.evals.base.EvalImportAdapter`, implement `fetch_eval_records()`.

PR requirements: `ruff check src/ tests/`, `mypy --strict src/`, and `pytest` must all pass.

---

## Prior art and related work

agentid is integration, not primitive invention. It composes ideas from:

* **Pei et al.** — *Behavioral Fingerprinting of LLMs* — arXiv:2509.04504 (2025).
* **Project VAIL Stability Monitor** — arXiv:2603.19022.
* **Souza et al.** — *PROV-AGENT* — arXiv:2508.02866 (IEEE eScience 2025).
* **Ribeiro et al.** — *CheckList* (ACL 2020) — structural ancestor of probe design.
* **SAFi** — github.com/jnamaya/SAFi — runtime governance kit.
* **AgentHub** — arXiv:2510.03495.

agentid's contribution is the bridge: turning probe outputs into a signed, immutable, PROV-O-anchored artifact that enables Behavioral KYA and slots cleanly into existing observability and runtime-governance stacks.

---

## License

MIT. See `LICENSE`.
