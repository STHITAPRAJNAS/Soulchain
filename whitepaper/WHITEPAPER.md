# SoulChain: Cryptographically Verifiable Behavioral Identity for AI Agents from Production Telemetry

*Version 1.0 — August 2026*

---

## Abstract

Organizations approve AI agents at a point in time, but an agent's
effective behavior is a function of inputs the approval never froze:
model versions behind an API, system prompts, retrieval corpora, tool
inventories. Today there is no mechanism by which an operator can prove
to a third party that a production agent's behavior remained consistent
with its approved baseline — or detect, attribute, and evidence the
moment it did not. We present SoulChain, a system that derives a
persistent behavioral identity for an agent purely from the telemetry it
already emits (requests, responses, tool calls, reasoning traces),
freezes that identity as a signed, Merkle-committed **baseline
certificate**, and continuously verifies live behavior against the
frozen anchor using statistical drift detectors with finite-sample
calibration. Every observation window is recorded as a signed,
hash-chained **attestation**, yielding a tamper-evident behavioral
history that an auditor can verify at two tiers: integrity (no epoch
edited, dropped, reordered, or backdated — verifiable with zero access
to interaction content) and replay (every verdict recomputed from raw
logs and compared with what was signed at the time). On a reproducible
benchmark with ground-truth drift injection across six failure modes,
the system detects severe behavioral changes within 1–3 observation
windows and subtle ones within 3–17, at a confirmed false-alarm rate of
0% across control runs, processing thousands of interactions per second
on one core. We argue that behavioral identity — biometrics for agents,
anchored in cryptography rather than credentials — is a missing layer of
the AI governance stack, and we release a complete open implementation.

---

## 1. Introduction

Three properties make AI agents unlike conventional software for
governance purposes. First, their behavior is **not fixed by their
artifact**: an agent's conduct emerges from a model (often a remote API
that can change without notice), a prompt stack, retrieval state, and a
tool inventory, any of which can change independently of any versioned
release. Second, behavioral change is **continuous and often silent**:
providers revise models behind stable API names; a prompt edit that
looks cosmetic shifts refusal posture; an injected instruction reroutes
tool use. Third, the parties who need assurance about agent behavior —
compliance functions, customers, regulators — are **not the parties
operating the agent**, and the operator's own dashboards are not
evidence: they are mutable rows in the operator's database.

The result is an accountability gap with a precise shape. An
organization can say *"we approved this agent on March 3rd, and here is
the evaluation report from March 3rd."* It cannot say *"and here is
proof that the agent that served customers from March through August was
behaviorally the same agent we approved — and when it stopped being so,
here is the signed record of when, and along which dimensions."*

Existing tool families each miss this by design (§8): evaluation and
probe-based fingerprinting measure behavior only at test time on test
inputs; observability platforms watch production but keep no identity
object, compare against moving baselines that adapt to slow drift, and
produce records with no evidentiary value; credential-based agent
identity (keys, manifests, passports) binds *deployment provenance*, not
*runtime behavior* — a behavioral change under constant credentials is
invisible to it.

SoulChain closes the gap by treating behavior itself as the identity and
cryptography as the custody chain:

- **Identity from telemetry** (§4): a multi-view behavioral signature —
  linguistic voice, tool-selection and tool-sequencing habits,
  interaction dynamics, a model-free lexical signature, reasoning shape
  — extracted deterministically from the traces the agent already emits.
  No probe prompts, no test traffic, no model in the observer.
- **A frozen, committed baseline** (§5): after a statistically
  sufficient and *stability-gated* enrollment, the identity is sealed:
  canonical serialization, SHA-256, Ed25519 signature, and an RFC
  6962-style Merkle root binding the certificate to the exact
  observations that produced it — while containing no content, only
  statistics and digests.
- **Fixed-anchor verification** (§6): live windows are compared to the
  frozen baseline — never to a moving average — with detectors whose
  thresholds are calibrated to their finite-sample null distributions,
  a leave-one-out-calibrated multivariate distance, and a winsorized
  CUSUM that accumulates the small persistent deviations no single
  window would flag.
- **Chained attestation and two-tier audit** (§7): each window's verdict
  is signed and hash-chained back to the certificate. Integrity is
  verifiable by anyone with the certificate, the chain, and the public
  key; honesty of the verdicts themselves is verifiable by replaying
  retained logs through the deterministic pipeline and comparing
  recomputed Merkle roots and verdicts with the signed history.

We evaluate on a fully reproducible benchmark (§9) with ground-truth
drift injection — six scenarios modeling real failure modes (persona
revision, verbosity change, tool-preference shift, refusal-posture
change, prompt-injection compromise, silent model swap), three
magnitudes, abrupt and gradual onsets — and report per-channel AUC,
confirmed-detection delay, and false-alarm control. We then map the
system onto the governance frameworks that motivate it (§10): the EU AI
Act's record-keeping and post-market monitoring obligations, NIST AI RMF
MEASURE/MANAGE, ISO/IEC 42001, and model-risk-management practice
(SR 11-7; PSI conventions), and evaluate its evidentiary framing against
the structure of biometric identity systems (ISO/IEC 19795).

Contributions:

1. The concept of a **cryptographically anchored behavioral identity**
   for AI agents derived passively from standardized telemetry, with the
   baseline as a first-class, signed, immutable artifact.
2. A **statistical verification methodology** for that identity:
   finite-sample PSI calibration, leave-one-out multivariate nulls,
   winsorized sequential confirmation — each necessary in practice, as
   our ablation-by-incident history shows (§6.4).
3. The **attestation chain**: certificate-transparency-style evidence
   for behavioral continuity, with a two-tier (integrity/replay)
   third-party verification protocol and a privacy posture in which no
   signed artifact contains interaction content.
4. A complete **open implementation** (~3k lines, three telemetry
   adapters, 78 tests) and a **reproducible benchmark harness** with
   ground-truth drift injection, released with this paper.

## 2. Problem statement and design goals

**Setting.** An agent `A` serves production traffic. Its operator wants
(i) early, attributed detection when `A`'s behavior departs from an
approved baseline, and (ii) the ability to demonstrate to a third party
`V` (auditor, customer, regulator), possibly long after the fact, that
`A`'s behavior over a period was — or was not — consistent with that
baseline. `V` may have no access to interaction content (tier 1) or
retrospective access to retained logs (tier 2).

**Design goals.**

- **G1 — Passive**: no test traffic, no probe prompts, no calls to any
  model; observation only.
- **G2 — Fixed anchor**: comparisons must be against an immutable
  baseline, so that slow drift accumulates rather than being absorbed.
- **G3 — Verifiable**: the behavioral record must be tamper-evident and
  independently checkable; verdicts must be *recomputable*, not merely
  asserted.
- **G4 — Content-free evidence**: signed artifacts must not contain
  prompts, responses, or reasoning text.
- **G5 — Attributable**: alarms must name the behavioral dimensions that
  moved.
- **G6 — Deterministic and dependency-light**: an auditor must be able
  to reproduce every number years later without model weights, network
  access, or vendor cooperation.
- **G7 — Calibrated**: false-alarm behavior must be controlled and
  known; a monitoring system that cries wolf is disabled within weeks.

**Trust model.** The operator holds an Ed25519 signing key (ideally in a
KMS/HSM). The signed record protects `V` against *retroactive*
falsification: once an attestation exists (and is optionally mirrored to
an external log), the operator cannot edit, reorder, drop, or backdate
history without detection, and cannot later deny a recorded drift
verdict. A malicious operator could refuse to run the monitor or
withhold the chain — remedied by making the chain's existence and
continuity a contractual/regulatory expectation (gaps are themselves
evidence, since epochs are contiguous and Merkle-sized). Log
falsification at capture time is out of scope at tier 2 (as with any
audit of operator-held records) and addressed operationally by streaming
attestations to an external transparency log as they are created (§7.3).

## 3. System overview

```
        ┌────────────────────────────────────────────────────────────┐
        │                     agent runtime                          │
        │   user ↔ model ↔ tools    (untouched by SoulChain)         │
        └───────────────┬────────────────────────────────────────────┘
                        │ existing tracing (OTel GenAI / OpenInference / logs)
                        ▼
        ┌────────────────────────────────────────────────────────────┐
        │ 1. NORMALIZE   TraceAdapter → InteractionRecord            │
        │ 2. EXTRACT     5 deterministic feature views               │
        │ 3a. ENROLL     BaselineBuilder → BaselineCertificate       │
        │     (admissibility gate, Merkle commit, hash, sign)        │
        │ 3b. VERIFY     DriftMonitor: window vs frozen certificate  │
        │     (PSI/JSD/KS/W₁ + Mahalanobis + CUSUM, calibrated)      │
        │ 4. ATTEST      signed AttestationRecord, hash-chained      │
        └───────────────┬────────────────────────────────────────────┘
                        ▼
        certificate.json + chain.jsonl  ──►  auditor:
        verify_chain (integrity) · replay_verify (honesty) ·
        is_same_agent (identity verdict)
```

The lifecycle is a two-phase automaton per agent: **enrolling** until the
observation target is met, then **monitoring** forever against the frozen
certificate. Intentional behavior changes (a new approved release) are
handled by re-enrollment into a *new* certificate; certificates are
immutable, and the old chain remains the historical record of the prior
identity.

## 4. Behavioral signature

### 4.1 Canonical interaction schema

All telemetry is normalized to `InteractionRecord` — the narrow waist
that isolates identity logic from vendor conventions: request/response
text (transient, in-process only), optional reasoning text, an ordered
list of tool calls `(name, status, latency)`, token counts, latency,
error flag, model name, timestamps. Every record also projects a
**digest view** — SHA-256 digests of the texts plus the structural
metadata — which is the *only* representation that is ever hashed,
committed, or signed (G4).

Adapters ship for OpenTelemetry GenAI semantic conventions (`gen_ai.*`
attributes; inference spans grouped with their tool spans by trace and
parent linkage), OpenInference (`openinference.span.kind`, `llm.*`,
`tool.*`), and generic JSONL with declarative field mapping. Adapters
must be deterministic (G6): replay verification re-runs them.

### 4.2 Feature views

Five deterministic extractors produce ~30 features across three channel
types (scalar samples, categorical occurrences, unit vectors):

| View | Features (selection) | Drift it catches |
|---|---|---|
| Linguistic | length, words/sentence, type-token ratio, hedge rate, punctuation & caps density, bullet/code/heading structure, response format class | persona & prompt revisions, decoding changes |
| Action | tool calls/interaction, distinct tools, error rate, **tool distribution**, **tool-transition bigrams** (with start/end markers) | capability drift, routing changes, injected tools |
| Interaction | refusal/apology/clarification markers, ends-with-question, first-person rate, response/request ratio, latency, tokens, error flag | safety-posture change, service change |
| Semantic | hashed character-n-gram **lexical signature** (64-d, signed feature hashing, BLAKE2b, L2-normalized) | voice/style/model change |
| Reasoning | presence, length ratio, step count, reasoning-token ratio | deliberation-shape change |

Two deliberate choices. **Model-free**: the semantic channel is the
feature-hashing trick applied as stylometry, not a neural embedding — a
neural embedder cannot be reproduced by an auditor years later and is
itself a drifting dependency; the extractor protocol accepts a neural
embedder as an *additional* channel where those tradeoffs are acceptable.
**Lexicons are code**: hedge/refusal/apology/clarification marker lists
are small, versioned, and recorded in the certificate as a feature-schema
version; changing them is an identity-schema change, not a silent update.

### 4.3 Windowing

Features aggregate over consecutive windows of `w` interactions
(default 50): scalar channels keep their sample lists, categorical
channels their counts, vector channels their centroids. Windows are the
unit of verification, attestation, and (in the benchmark) of detection
delay.

## 5. Enrollment: freezing the identity

`BaselineBuilder` accumulates records until `w × k` observations exist
(default 50 × 20 = 1000), then computes the certificate:

- **Scalar channels**: count, moments, a 21-point quantile grid (the
  baseline CDF for KS/W₁), decile histogram edges and probabilities
  (the PSI reference). Features present in <5% of interactions are not
  certified.
- **Categorical channels**: frequency distributions with totals.
- **Vector channels**: global centroid plus the calibration
  distribution of enrollment *window* centroid distances (p50/p95/p99/max).
- **Multivariate profile** (§6.2): per-window means of scalar features
  (mean-imputed where absent; features missing in >10% of windows or
  with degenerate variance excluded), standardization statistics, a
  shrunk covariance, and the **leave-one-out** null distribution of
  Mahalanobis distances.
- **Stability self-check (admissibility)**: PSI between the first and
  second enrollment halves, per feature, binned by the certificate's own
  edges. If any feature's split PSI exceeds 0.25 the certificate is
  marked `admissible: false` — a baseline captured *during* a behavioral
  transition is not an identity, and the monitor refuses it by default.
- **Merkle commitment**: an RFC 6962-style tree (0x00/0x01 domain
  separation; odd nodes promoted, not duplicated) over the canonical
  digest views of all enrolled records, in order. The root and size
  enter the certificate; inclusion proofs later allow point disclosure
  of any single interaction's membership without revealing any other.

The assembled payload is sealed: canonical JSON (sorted keys, fixed
separators, floats rounded to 10 significant digits so BLAS-level
nondeterminism cannot fork hashes) → SHA-256 content hash → Ed25519
signature. The certificate embeds the signer's public key and key ID, so
verification is self-contained.

## 6. Continuous verification

### 6.1 Per-feature distances, honestly thresholded

Each closed window is scored against the certificate. Scalar channels:
PSI over the certified bins, Jensen–Shannon divergence (base 2), a
one-sample KS statistic against the quantile-grid CDF with asymptotic
p-value, and a Wasserstein-1 distance between quantile functions
normalized by baseline IQR (scale-free). Categorical channels: PSI and
JSD over the category union — a *previously unseen* category (a new
tool) hits an ε-smoothed zero expectation and scores loudly, which is
exactly the desired sensitivity for compromise detection. Vector
channels: cosine distance of the window centroid from the baseline
centroid, judged against the enrollment calibration quantiles.

The industry PSI conventions (<0.10 stable / 0.10–0.25 investigate /
>0.25 shifted) implicitly assume large samples. Under the null, PSI is
asymptotically `(1/n_e + 1/n_o) · χ²(B−1)` distributed (Yurdakul, 2018);
with `w = 50` and ten bins its null *expectation* alone is ≈ 0.18 —
"investigate" territory — and conditional features with ~25 samples sit
at ≈ 0.36, past the "shifted" cutoff. Uncorrected, this false-alarms
constantly (we measured exactly this in development). SoulChain
therefore computes, per feature per window, the finite-sample null
critical values at 95% and 99% (Wilson–Hilferty χ² quantiles) and takes
the decision threshold to be `max(industry cutoff, null critical
value)`. Observed counts get Jeffreys (+½) smoothing so an empty bin in
a small window — expected sampling noise — cannot dominate the
statistic, while expected-side ε-smoothing preserves loud novelty
signals. Every feature reports its `excess` — PSI as a multiple of its
99% critical value — which is the scale on which drivers are ranked and
attributed (G5).

### 6.2 Multivariate profile distance

Coordinated small shifts (the signature of a silent model swap) can stay
under every univariate threshold. Each window's profile — the vector of
its scalar feature means — is scored by Mahalanobis distance against the
enrollment windows' distribution, with two guards learned from failure:

- **Dimension-scaled shrinkage**: `Σ' = (1−λ)Σ + λI` with
  `λ = max(0.1, d/(d+n))` — with `d ≈ 25` features and `n = 20`
  windows, the raw covariance is near-singular and its inverse is
  noise.
- **Fully leave-one-out calibration**: each enrollment window is scored
  against mean, standardization, and covariance computed *without it*.
  In-sample calibration understates the null by construction (the
  window helped estimate the statistics it is scored against), and any
  such optimism converts directly into chronic false alarms once live
  windows — always out-of-sample — arrive. The certificate stores the
  LOO null's moments and quantiles; the live threshold is
  `max(margin · p99, max)`.

### 6.3 Sequential confirmation

Distributional distances answer *"is this window unusual?"*; the
operational question is *"has the process changed?"*. A one-sided CUSUM
(Page, 1954; `k = 0.5`, `h = 5`) accumulates standardized multivariate
scores, **winsorized at 3σ** so a single outlier window cannot fire the
alarm alone — persistent evidence is required by construction. The CUSUM
is what catches slow drift: a persistent +0.7σ elevation that no single
window would flag alarms within a handful of windows.

Verdicts separate evidence from decision: `window_status` (this window
alone) vs. `status` (confirmed), where confirmation requires
`confirm_consecutive` (default 2) drift-level windows in a row *or* a
CUSUM alarm. An advisory `watch` tier requires corroboration (≥3
watch-level features or multivariate p95 exceedance), and the identity
verdict (§7.2) treats watch epochs as reviewable only in majority.

### 6.4 Why each guard exists

Every calibration mechanism above corresponds to a false-alarm class we
observed during development: naive PSI thresholds flagged *identical*
personas (finite-sample bias); decile edges on indicator features merged
both sides of the indicator into one bin (fixed by left-closed binning);
in-sample multivariate calibration made every live window look hot
(fixed by LOO); un-winsorized CUSUM fired on one outlier (fixed by
winsorization). We report these because any practitioner reimplementing
"PSI + Mahalanobis + CUSUM" from textbook descriptions will hit all
four; the calibration details are the contribution.

## 7. The attestation chain

### 7.1 Records

Each closed window seals an `AttestationRecord`:

```
{ agent_id, epoch_index, created_at,
  baseline_hash,                     ← certificate content hash
  window: { start, end, n, merkle_root },   ← RFC 6962 root over digest views
  drift:  { status, window_status, mahalanobis_d2, d2_threshold,
            cusum_statistic, cusum_alarm, feature_status_counts,
            top_drivers: [{feature, psi, excess} × 5] },
  prev_hash,                         ← previous record's content hash
  content_hash, signature, signer …
}
```

Genesis sets `prev_hash = certificate.content_hash`: the monitoring
history is welded to the specific identity it verifies. Epoch indices
are contiguous. The ledger is an append-only JSONL file (one canonical
record per line — trivially mirrored to WORM storage or an external
transparency log).

### 7.2 Verification tiers and identity queries

**Tier 1 — integrity** (`verify_chain`): inputs are the certificate, the
chain, and the public key (embedded in the certificate). Checks: the
certificate hash and signature and its admissibility flag; for every
record, recomputed content hash, signature, `baseline_hash` match,
`prev_hash` linkage, and index contiguity. This proves the record is
authentic, complete, ordered, and unaltered — with zero access to
interaction content. Our test suite demonstrates detection of verdict
laundering, epoch deletion, reordering, and foreign-key substitution.

**Tier 2 — replay** (`replay_verify`): given retained raw logs, the
auditor re-runs the deterministic pipeline — adapters, extractors,
scoring — and compares every recomputed window Merkle root and drift
summary against the signed chain. This proves the verdicts were honestly
*computed*, not merely honestly stored; substituting different logs (or
having computed the verdicts wrong) is detected. Determinism (G6) is
what makes this tier possible at all.

**Identity queries**: `is_same_agent(cert, chain)` returns
`approved` / `review_required` (majority of recent epochs at watch) /
`rejected` (any confirmed drift in recent epochs) /
`insufficient_data`; `compliance_report` renders the period summary —
epoch counts by status, maximum distance, persistent drivers, verdict —
suitable for filing alongside the certificate and chain.

### 7.3 What the cryptography does and does not claim

The chain gives tamper-*evidence*, not tamper-*prevention*: it makes the
behavioral record append-only and non-repudiable relative to the signing
key, and it binds verdicts to committed observation sets. It does not
prove the operator ran the monitor on *all* traffic (mitigate: volume
reconciliation against billing/gateway logs; contiguity makes gaps
visible), nor that logs were honest at capture (mitigate: capture-side
attestation, external log mirroring — future work §11). These are the
same residual assumptions as in financial audit; the contribution is
bringing agent behavior up to that evidentiary standard, from none.

## 8. Related work

A full landscape review with rankings and links is maintained in
[docs/PRIOR_ART.md](../docs/PRIOR_ART.md); this section summarizes the
four families and the delta to each. The field is dense and fast-moving
(2024–2026); we claim the combination and the calibration mechanisms,
not the pillars.

**Behavioral measurement of LLMs and agents.** That deployed model
behavior drifts is established: Chen, Zaharia and Zou documented
substantial GPT-3.5/4 behavior change across 2023 snapshots
(arXiv:2307.09009); psychometric lines (TRAIT, PersonaLLM) show
measurable, semi-stable model "personalities"; persona-drift studies
show within-conversation identity decay. Detection against a reference
is likewise established: Model Equality Testing (arXiv:2410.20247)
frames API model substitution as a two-sample test; the Behavioral Shift
Auditing test (arXiv:2410.19406) gives anytime-valid sequential tests
against a baseline model; behavioral fingerprinting (Pei et al.,
arXiv:2509.04504) and the Stability Monitor (arXiv:2603.19022) build
multi-dimensional fingerprints and monitor endpoint identity over time.
All of these *actively probe* with curated prompts — test traffic that
costs money, misses production behavior, and is in principle detectable
and gameable by the system under test. Passive production-trace
detectors exist — Nautilus Compass (arXiv:2605.09863) scores persona
drift via embedding similarity; the Agent Stability Index
(arXiv:2601.04170) quantifies multi-dimension agent drift — but produce
metrics, not identities: no frozen baseline object, no calibration
contract, no evidentiary layer. SoulChain's delta: an identity-grade,
multi-view signature (style, tool transitions, refusal posture, semantic
dispersion, reasoning shape) derived *purely passively* from
standardized telemetry, frozen into a verifiable artifact.

**Observability and drift platforms.** Evidently, WhyLabs/LangKit,
Arize, Fiddler, Galileo, and Datadog ship PSI/JS/KS/Wasserstein drift
detection over production LLM traces — by 2026 explicitly including
agent "behavioral drift" (tool selection, decision patterns) — and
Exabeam's Agent Behavior Analytics (2026) applies UEBA-style passive
baselining to agent telemetry. These are the right instincts without the
identity or evidence layers: baselines are mutable operational
references (moving baselines adapt to slow drift; G2), thresholds are
large-sample rules of thumb (§6.1), and records are dashboards — no
signed artifact, no commitments, no third-party verification, no replay.
MI9 (arXiv:2508.03858) brings passive agent-semantic telemetry and
goal-conditioned drift detection to runtime *governance*, but as an
enforcement framework: no identity artifact, no cryptography.

**Cryptographic attestation for AI.** A rich stack attests *artifacts
and events*: Sigstore-style model signing, C2PA content provenance, TEE
inference attestation, EQTY Lab's verifiable compute, Credo.ai's
provenance for assessments (US 12,192,372), hash-chained agent event
ledgers (AgentApproved; Verifiable Interaction Ledger, arXiv:2603.14332;
CT-style logs, arXiv:2602.20214), and IBM's replayable financial-agent
episodes with OTel spans and deterministic hashes (DFAH-Bench,
arXiv:2511.07585). The commitment targets are files, outputs, events,
executions. SoulChain's delta is twofold: the committed object is a
*statistical behavioral distribution* (with a Merkle root binding the
estimate to its unstored observations), and the attested statement is a
*verdict* — "behavior remained consistent with the approved baseline" —
that tier-2 replay makes independently recomputable rather than merely
tamper-evident.

**Agent identity and the patent landscape.** Credential-based agent
identity is standardizing rapidly (W3C DIDs/VCs, agent passports,
Authenticated Delegation, Web Bot Auth, payment-network agent
attestation, A2A Agent Cards, Entra Agent ID): all bind keys and
manifests, so a behavioral change under constant credentials is
invisible by construction — the gap this work fills; conversely MARK
(arXiv:2606.20910) shows passive *adversarial* attribution of web agents
from network traces, identity-from-behavior at a different layer with
different goals. On patents, the space is no longer empty: Daon holds
granted patents on baseline-persona behavioral integrity for agents with
drift detection and tamper-evident lineage (US 12,452,035; US
12,563,045), and US 12,483,411 covers blockchain-anchored agent
lifecycle with behavior-profile authentication. We analyze the deltas —
commitment target, verdict-level recomputable attestation, strict
passivity from standardized telemetry, and the calibration stack — in
[docs/PRIOR_ART.md](../docs/PRIOR_ART.md) and
[docs/INVENTION_DISCLOSURE.md](../docs/INVENTION_DISCLOSURE.md), and
flag professional freedom-to-operate analysis as mandatory before any
filing.

## 9. Evaluation

### 9.1 Setup

Benchmarking behavioral drift detection requires ground-truth change
points — knowledge of exactly when behavior changed, along which
dimension, by how much. No public agent-trace corpus provides this, so we
follow the standard practice of the concept-drift literature (synthetic
injection, as in SEA/STAGGER-style stream benchmarks) and the structure
of biometric evaluation (known ground-truth identities, ISO/IEC 19795):
a parameterized persona simulator drives every behavioral channel the
extractors read (length/structure, hedging/formality lexicon mixtures,
refusal/apology/clarification rates, tool selection/sequencing/errors,
latency and token dynamics, reasoning shape); drift is injected by
changing persona parameters at a known window.

Six scenarios (verbosity shift, persona style shift, tool-preference
shift, refusal shift, prompt-injection compromise with an unseen tool,
multi-dimensional silent model swap) × three magnitudes (subtle: at the
edge of statistical visibility; moderate: a realistic unannounced
revision; severe: an obvious regime change) × two onsets (abrupt step;
linear ramp over 10 windows), 3 seeds each; enrollment 20×50, then 10
pre-change + 20 post-change windows. Controls: no-drift runs with
disjoint seeds. Metrics: AUC-ROC per detector channel (window scores,
pre vs post), **confirmed** detection delay in windows through the full
engine (persistence + CUSUM — the operational quantity), false-alarm
rate on controls, and single-core throughput. The harness is
deterministic and network-free: `python benchmarks/run.py` reproduces
every number below.

### 9.2 Results

Full per-scenario tables (detection rate, mean confirmed delay, best
channel, and per-channel AUC for all 36 scenario/magnitude/profile
combinations) are generated at
[benchmarks/results/RESULTS.md](../benchmarks/results/RESULTS.md).
Headline numbers:

| | |
|---|---|
| **Severe drift, abrupt** | detected 100% of runs, mean confirmed delay 1.7 windows (~83 interactions), AUC 0.94–1.00 on the best channel in every scenario |
| **Moderate drift, abrupt** | detected 89–100%, mean delay 1.7–3 windows, best-channel AUC 0.65–1.00 |
| **Subtle drift, abrupt** | detected 67–100% (lowest: `tool_preference_shift`, 67%), mean delay 1.7–9.7 windows |
| **Gradual onsets** (10-window linear ramp) | detection rates comparable to abrupt at the same magnitude, delays 2–4× longer, as expected — the engine has less signal per window until the ramp completes |
| **False-alarm control** (no drift injected) | confirmed-drift window rate **1.11%** across 3×30 windows (1 isolated false alarm in 90 windows); watch-level rate 27.8% (the *advisory* tier, expected to fire more often by design) |
| **Throughput** | ~800–900 interactions/second through the full observe→extract→score path, single core |

Best-channel AUC reaches 1.000 for `persona_style_shift` and
`verbosity_shift` at moderate/severe magnitude — the linguistic and
semantic channels are highly discriminative for voice/length changes, as
expected. `tool_preference_shift` is the hardest scenario throughout:
even at severe magnitude its non-PSI channels plateau around 0.55–0.68
AUC, because redistributing probability mass across an *unchanged* tool
set is a smaller move in the feature space than the other scenarios'
shifts; `psi_max_excess` (which directly compares categorical
frequencies) is consistently the strongest channel for it and reaches
1.000 at severe magnitude. `compromise` (an unseen tool entering the
action stream) is detected fastest of all subtle-magnitude scenarios
(2.7-window delay) because a *novel category* — not just a shifted
frequency — is exactly what the categorical PSI channel with
ε-smoothing of zero-probability bins is built to catch (§6.1).

### 9.3 Reading the results

Three things stand out. First, **CUSUM dominates at subtle/moderate
magnitude and abrupt/gradual alike** — it is the best or tied-best
channel in 14 of 36 combinations, confirming §6.3's premise: sequential
accumulation of small persistent deviations catches what a single
window's distributional distance understates. Second, **no single
channel wins everywhere** — `psi_max_excess` leads on categorical/novel-
category scenarios (`compromise`, severe `tool_preference_shift`),
`mahalanobis_d2` leads on coordinated multi-dimensional shifts (subtle
`model_swap`), which is exactly why the engine's confirmed verdict
combines per-feature thresholds, the multivariate distance, and CUSUM
rather than picking one. Third, **the false-alarm rate is controlled but
not zero** — one confirmed false alarm occurred in 90 no-drift windows
(1.11%), consistent with the calibration being a 99th-percentile cutoff
per feature times ~30 features scored per window: rare joint
coincidences are expected, and the `confirm_consecutive`/CUSUM
persistence rule is what keeps the rate this low rather than at the
naive per-feature 1% base rate compounded across features and windows.

The `tool_preference_shift` result is a genuine limitation, not a
tuning artifact: redistributing preference among an existing tool set at
subtle magnitude is, correctly, hard to distinguish from sampling noise
in a 50-interaction window — an operator wanting faster detection of
this specific failure mode should either widen the window or treat
`psi_max_excess` on the `tool_used`/`tool_bigram` features as a
dedicated early-warning signal rather than waiting for the confirmed
multivariate verdict.

## 10. The audit instrument: standards alignment

SoulChain is designed as the *mechanism* for obligations that today are
met with narrative documentation:

- **EU AI Act.** Article 12 requires high-risk systems to
  automatically record events over their lifetime, explicitly to enable
  post-market monitoring and the identification of risk-relevant
  changes; Article 19 requires providers to retain those logs; Article
  72 requires a post-market monitoring system that actively collects and
  analyzes operating data. A certificate + attestation chain is exactly
  such a record: automatic, tamper-evident, retained as two files, and —
  unlike raw logs — *conclusive*, in that it carries verdicts a third
  party can recompute.
- **NIST AI RMF.** MEASURE 2.4 (monitoring in production) and the
  MANAGE function's post-deployment tracking map to the monitor;
  GOVERN's accountability structures map to the signed approval object
  (the certificate hash *is* the thing the approval names).
- **ISO/IEC 42001** (AI management systems) requires operational
  monitoring and record-keeping controls that the chain implements
  directly.
- **Model risk management (SR 11-7 lineage).** Ongoing monitoring
  against a development baseline is the core requirement; PSI with the
  0.10/0.25 convention is the de-facto industry instrument, which
  SoulChain adopts and then repairs for small windows (§6.1).
- **Biometric framing (ISO/IEC 19795).** Enrollment / verification /
  false-match-vs-false-non-match structure transfers cleanly: the
  benchmark reports the agent-behavior analogs (false-alarm rate vs.
  detection rate and delay).

Deployment guidance, key management, and the operator checklist are in
the [implementation guide](../docs/IMPLEMENTATION_GUIDE.md).

## 11. Limitations and future work

- **Feature scope.** The default signature reads surface behavior —
  style, actions, dynamics — not deep semantics. A task-competence drift
  that leaves style and tool habits untouched is invisible to the
  default channels. The extractor protocol accepts richer (including
  neural) channels where their reproducibility cost is acceptable.
- **Adversarial mimicry.** An adversary who controls the agent *and*
  knows the feature set could try to drift while matching baseline
  statistics. The literature is explicit that purely statistical
  behavior tests can be defeated by an adversarial counterparty
  (adversarial model substitution, arXiv:2504.04715) and that behavioral
  fingerprints can be spoofed (arXiv:2606.16100). We therefore scope the
  claim precisely: SoulChain detects *cooperative and accidental* drift
  (revisions, swaps, misconfigurations, injection side-effects) and
  makes the record tamper-evident; it is not an adversarially robust
  behavioral authenticator. The multivariate channel raises the mimicry
  bar (matching ~30 marginals *and* their correlation structure while
  pursuing a different goal is hard), and combining passive identity
  with unpredictable active challenges is future work.
- **Windowing granularity.** Attribution is per-window, not
  per-interaction; an operator wanting interaction-level forensics uses
  the Merkle inclusion proofs to drill into committed windows.
- **Mixture and context shift.** A change in the *request* population
  shifts response behavior without any agent change. Certificates should
  be scoped per traffic segment where segmentation exists; a
  request-conditional baseline is future work.
- **Capture-time trust.** Tier-2 replay trusts retained logs as captured
  (§7.3). Streaming attestations to an external transparency log
  narrows the window; capture-side signing (e.g., at a gateway) or
  TEE-resident monitoring would close it and compose naturally with this
  design.
- **Real-trace validation.** Our evaluation is synthetic by necessity
  (ground truth); validating detection quality on real production traces
  with operator-confirmed incidents is the key empirical next step.

## 12. Conclusion

Agent governance today has approvals without continuity: nothing binds
the agent that was evaluated to the agent that runs. SoulChain proposes
that the missing object is a *behavioral identity* — enrolled from
production telemetry like a biometric, frozen and committed like a
certificate, verified continuously against its own calibrated null, and
recorded in a chain whose integrity anyone can check and whose verdicts
anyone with the logs can recompute. The implementation is small, the
statistics are deliberately classical, and every number in this paper is
reproducible from the repository with one command. We offer it as a
reference design for the behavioral-identity layer of the AI governance
stack.

---

## Appendix A — Certificate schema (abridged)

```
BaselineCertificate {
  schema_version, feature_schema_version, agent_id, created_at,
  enrollment: { observation_count, window_size, window_count, first/last timestamps },
  scalars:  { name → {count, mean, std, min, max, quantile grid (21pt),
                      bin_edges (deciles), bin_probs} },
  categoricals: { name → {total, probs} },
  vectors:  { name → {dim, centroid, window_dist p50/p95/p99/max} },
  multivariate: { feature_order, mean, std, covariance (shrunk, λ),
                  d2 LOO-null: mean/std/p50/p90/p95/p99/max },
  stability: { split_psi per feature, max, admissible },
  merkle_root, merkle_size,
  signer_algorithm, signer_key_id, signer_public_key,
  content_hash = SHA-256(canonical(payload)), signature = Ed25519(payload)
}
```

## Appendix B — Reproducing this paper

```bash
git clone <repository> && cd <repository>
pip install -e ".[dev]"
pytest -q                      # 78 tests incl. end-to-end tamper detection
python benchmarks/run.py       # regenerates benchmarks/results/*
python examples/03_third_party_audit.py   # the full audit protocol, live
```
