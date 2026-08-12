# Prior art and novelty assessment

*Compiled August 2026 from a structured landscape review across eight
dimensions: observability/drift platforms, cryptographic AI attestation,
agent identity standards, LLM behavioral/psychometric research, the
patent landscape, telemetry conventions, governance standards, and
benchmark methodology.*

**Honest summary up front.** Every individual pillar of this system has
close prior art, several items are very close, and two granted US
patents overlap parts of the claim space. What our review did not find
is any system that combines the full pipeline — passive multi-view
behavioral signature from standard telemetry → statistically gated
*freeze* into a signed, Merkle-committed certificate → fixed-anchor,
finite-sample-calibrated verification → hash-chained per-epoch verdict
attestations → two-tier third-party verification including full replay.
Novelty therefore rests on the combination and on specific mechanisms
(distribution-level commitment; replayable verdict attestation;
admissibility gating; the calibration stack), not on any pillar alone.
**A professional freedom-to-operate analysis is mandatory before any
filing** — see the patent section.

---

## 1. Closest prior art, ranked by threat

### Tier 1 — must be distinguished explicitly

| # | Item | What it does | Distinction |
|---|---|---|---|
| 1 | **Daon US 12,452,035** (granted 2025-10-21) + **US 12,563,045** (granted 2026-02-24) + **US 12,688,261** (2026-07, per-tool authorization) — [family press](https://www.biometricupdate.com/202607/daon-expands-ai-agent-governance-patent-portfolio) | "Baseline Persona Model" with behavioral modalities, drift detection, rollback to trusted snapshots, tamper-evident model lineage; runtime verification that an agent operates within expected behavioral parameters, HSM-signed canonical decision-object hashes on an immutable ledger | Scope is person-agent bond fidelity in identity/authorization journeys and per-decision/checkpoint integrity records; the baseline is a *retrainable* persona model with rollback, not a frozen signed certificate. No passive derivation from standardized observability telemetry; no statistical *distribution-level* baseline committed via Merkle root over observation digests; no finite-sample-calibrated PSI/LOO-Mahalanobis/CUSUM methodology; no chained, replay-recomputable statistical verdicts. **Claim charts against all three are required before filing.** |
| 2 | **US 12,483,411** (granted 2025-11-25) — [Justia](https://patents.justia.com/patent/12483411) | Blockchain-based AI-agent lifecycle management incl. behavioral authentication: runtime identity from execution patterns, deviation/anomaly scoring, chain-anchored records | Same family of ideas at the identity-authentication level. Distinctions as above: commitment target (statistical baseline vs. runtime identity), attestation semantics (recomputable statistical verdicts vs. anomaly scores), passivity, and audit tiering. **FTO review required.** |
| 3 | **Exabeam Agent Behavior Analytics** (product, 2026-01) — [exabeam.com](https://www.exabeam.com/capabilities/agent-behavior-analytics/) | UEBA extended to AI agents: passive telemetry baselining (tool invocations, tokens, request patterns), drift/anomaly detection | Public product prior art for "passive telemetry behavioral baselining of agents." It is a security-analytics product: dynamic baselines, no frozen signed identity artifact, no commitments, no third-party verification, no audit semantics. |
| 4 | **Stability Monitor — "Behavioral Fingerprints for LLM Endpoint Stability and Identity"** ([arXiv:2603.19022](https://arxiv.org/abs/2603.19022), 2026-03) | Periodic black-box fingerprinting of LLM endpoints on a fixed prompt set; energy-distance comparison over time; sequential change detection; "effective model identity" | The closest academic identity framing. Active probing on curated prompts (test traffic, gameable, cost-bounded); output-distribution single view; no agentic dimensions; no cryptographic artifact or chain. |
| 5 | **MI9 Agent Intelligence Protocol** ([arXiv:2508.03858](https://arxiv.org/abs/2508.03858), 2025-08) | Runtime governance: agent-semantic telemetry capture, goal-conditioned drift detection, conformance engines | Anticipates passive telemetry + drift for governance. Enforcement-oriented; no identity artifact, no cryptography, no third-party verification, no calibration methodology. |
| 6 | **AgentApproved** ([agentapproved.ai](https://agentapproved.ai/what-is-agent-attestation.html)) and **Workday Agent Passport** (2026) | SDK captures runtime events, SHA-256 hash chain, Ed25519-signed agent attestation certificates for auditors; enterprise agent verification + monitoring + signed standards-mapped attestations | Nearest productized attestation surface. Attests *that events occurred* and grades compliance; does not build a statistical behavioral identity, does not attest baseline-consistency verdicts, and verdicts are not recomputable from logs. Unpublished patent filings should be searched. |
| 7 | **IBM DFAH-Bench / replayable financial agents** ([arXiv:2511.07585](https://arxiv.org/abs/2511.07585) et seq.) | OTel GenAI spans + canonical argument capture + deterministic result hashes + append-only episode storage, agent drift metrics, compliance framing | Strongest anticipation of "OTel telemetry + hashing + append-only audit for agent drift." Replay-based determinism of *episodes*, not a behavioral identity; no signed baseline certificate, no chained verdict attestations, no identity queries. |

### Tier 2 — component-level anticipation

- **Behavioral Shift Auditing test** ([arXiv:2410.19406](https://arxiv.org/abs/2410.19406)): anytime-valid sequential testing of behavior vs. a baseline model, pitched at auditors — the statistical heart of our §6, via active sampling; no telemetry, no artifacts.
- **Model Equality Testing** ([arXiv:2410.20247](https://arxiv.org/abs/2410.20247), ICLR 2025) and **model-substitution auditing** ([arXiv:2504.04715](https://arxiv.org/abs/2504.04715)): statistical detection of API model changes; the latter also shows the limits of purely statistical verification against an *adversarial* provider — we cite it as a limitation, not a rebuttal.
- **Nautilus Compass** ([arXiv:2605.09863](https://arxiv.org/abs/2605.09863)): passive persona-drift detection on production agent traces — single-view embedding similarity, no baseline statistics, no cryptography.
- **Behavioral fingerprinting of LLMs** (Pei et al., [arXiv:2509.04504](https://arxiv.org/abs/2509.04504)); **LLM psychometrics** (TRAIT, PersonaLLM); **within-conversation persona drift** (Harvard et al.): establish that models have measurable, drifting "personalities" — all probe/questionnaire-based, none produce persistent verifiable identities.
- **Agent Drift / Agent Stability Index** ([arXiv:2601.04170](https://arxiv.org/abs/2601.04170)): multi-dimension agent drift quantification incl. tool-use patterns — metrics only, no identity object, no attestation.
- **Chen/Zaharia/Zou, "How Is ChatGPT's Behavior Changing Over Time?"** ([arXiv:2307.09009](https://arxiv.org/abs/2307.09009)): the canonical demonstration of the problem; two-snapshot active benchmarking.
- **GiDanc AI** (14 patents / 7 provisionals, [gidanc.ai](https://www.gidanc.ai/patents-research)): "runtime behavioral attestation + longitudinal drift + cryptographic verification of assessment records" — via *active psychometric batteries*; unpublished provisionals are a filing risk.
- **Crypto-audit systems**: EQTY Lab Verifiable Compute (patent-pending), Credo.ai US 12,192,372 (provable provenance of *assessments*), Sigstore model signing, C2PA, Verifiable Interaction Ledger ([arXiv:2603.14332](https://arxiv.org/abs/2603.14332)), CT-style logs for AI ([arXiv:2602.20214](https://arxiv.org/abs/2602.20214)). All commit to artifacts, outputs, events, or executions — none to a statistical behavioral distribution, and none attest *baseline-consistency verdicts*.
- **Langfuse's multi-convention OTel ingestion** (OSS): a shipped trace-normalization layer — our adapters are engineering, not a claimable contribution, and we say so.
- **Commodity drift stacks** (Evidently, WhyLabs/LangKit, Arize, Fiddler, Galileo, Datadog): PSI/JS/KS/Wasserstein vs. stored baselines over production LLM traces is standard practice; Galileo explicitly markets agent "behavioral drift." Mutable baselines, no artifacts, no verification semantics.
- **Agent identity standards** (W3C DIDs/VCs, KYA/MCP-I, agent passports, Authenticated Delegation, Web Bot Auth, Visa TAP / Mastercard Agent Pay, A2A Agent Cards, Entra Agent ID, NANDA, ERC-8004): all bind identity to keys/credentials/manifests — behavioral change under constant credentials is invisible to all of them. **MARK** ([arXiv:2606.20910](https://arxiv.org/abs/2606.20910)) and **"Known By Their Actions"** ([arXiv:2605.14786](https://arxiv.org/abs/2605.14786), up to 96% F1 identifying agents from passive traces) show identity *can* be read from passively observed behavior — so "first to identify agents from passive observation" is not claimable; both are attribution work, not first-party identity certification. A 2026 survey ([arXiv:2604.23280](https://arxiv.org/abs/2604.23280)) already names "declared vs. observed behavior, continuously assessed" as a research direction.
- **Adversarial counter-evidence to over-claiming**: Cai et al. ([arXiv:2504.04715](https://arxiv.org/abs/2504.04715)) show software-only statistical behavior tests fail against adversarial model substitution, and [arXiv:2606.16100](https://arxiv.org/abs/2606.16100) shows behavioral fingerprints can be spoofed. The system's scientific scope must be stated as cooperative/non-adversarial drift detection with tamper-evident record-keeping — not adversarially robust behavioral authentication.
- **Not yet retrieved, must be read before filing**: AgentBound ([arXiv:2606.30970](https://arxiv.org/abs/2606.30970)); virtuousityai (Zenodo 10.5281/zenodo.18919096, 2026-03); "Adaptive Trust Shift Detection in AI Agents Using Behavior-Based Cryptographic Fingerprints" (Jurnal Armada Informatika); Traccia ([arXiv:2607.14309](https://arxiv.org/abs/2607.14309)); unpublished Workday / AgentApproved / EQTY Lab / GiDanc filings.

### Standards context (demand side, not blocking)

EU AI Act Arts. 12/19/26/72 (automatic lifetime event logging to detect
"substantial modification"; six-month minimum retention; post-market
monitoring — high-risk obligations fully applicable 2026-08-02); NIST AI
RMF MEASURE ("baselining expected behavior so deviation is detectable");
ISO/IEC 42001 audit evidence; SR 11-7 / SS1/23 ongoing monitoring; PSI
0.10/0.25 credit-scoring convention (with Yurdakul & Naranjo's analysis
of its statistical properties, which our finite-sample calibration
implements); ISO/IEC 19795 biometric evaluation structure; RFC 6962
Merkle constructions.

## 2. What remains novel

Consistent across all eight review dimensions, the unclaimed territory is:

1. **The commitment target.** Existing cryptographic systems commit to
   artifacts (weights, files), outputs, events, or executions. Nothing
   found commits to a *statistically estimated behavioral distribution* —
   a canonically serialized, signed certificate whose Merkle root binds
   the estimate to the exact (unstored) observations beneath it.
2. **The attestation semantics.** Existing ledgers attest "these events
   occurred, untampered." Our chain attests *"behavior this epoch was /
   was not consistent with the approved baseline, and here is the
   per-dimension evidence"* — and the verdict is **recomputable** by any
   auditor holding the logs (tier-2 replay). Verdict-level, recomputable
   attestation appears nowhere in the reviewed art.
3. **Strict passivity + identity-grade signature.** Passive tools exist
   (Exabeam, Nautilus, LangKit) and identity-grade fingerprints exist
   (Stability Monitor, Pei et al., ACF) — but no found system derives an
   identity-grade, multi-view signature (style + tool transitions +
   refusal posture + semantic dispersion + reasoning shape) purely from
   standardized observability telemetry with zero probe traffic.
4. **The end-to-end unification** of the five stages; every reviewed
   item covers at most two adjacent stages.
5. **Methodological specifics** with practical necessity: enrollment
   admissibility gating (split-PSI); finite-sample PSI null critical
   values as decision thresholds; fully leave-one-out multivariate
   calibration; winsorized CUSUM confirmation — none observed in the
   reviewed agent-monitoring art.
6. **As a paper contribution**: the first benchmark for *passive* drift
   detectors on agent telemetry with controlled, ground-truth drift
   injection scored by confirmed-detection delay under a calibrated
   false-alarm regime (existing agent-drift evaluations are probe-based,
   replay-based, or judge-labeled).

## 3. What is *not* novel (do not claim)

Statistical drift detectors and their thresholds; Merkle trees, hash
chains, Ed25519 signing as such; trace normalization across telemetry
conventions; "monitor a model against a baseline" as governance
practice; behavioral fingerprinting of LLMs as a concept; hash-chained
audit logs for AI as a concept; agent behavioral analytics as a product
category (Exabeam, Galileo).

## 4. Filing guidance

- **Mandatory pre-filing work**: professional claim charts against Daon
  US 12,452,035 / US 12,563,045 / US 12,688,261, US 12,483,411 and its
  family (US 12,418,417, US 2024/0289802); full reads of the
  not-yet-retrieved items listed above; searches for unpublished filings
  by GiDanc, AgentApproved, Workday, EQTY Lab. The space is moving
  monthly — if filing is intended at all, file quickly.
- **Claim strategy**: lead with the combination (passive standardized
  telemetry → gated freeze → distribution-level Merkle-committed
  certificate → fixed-anchor calibrated verification → chained
  recomputable verdict attestations), with dependent claims on the
  mechanisms most absent from the art: replay verification, admissibility
  gating, finite-sample threshold calibration, LOO multivariate nulls,
  tool-transition-bigram identity features, digest-view privacy
  commitment.
- **Publication interplay**: publishing the whitepaper starts clocks
  (e.g., the 12-month US grace period; immediate novelty bar in most
  other jurisdictions). If filing is intended, file (at least a
  provisional) **before** making the repository or paper public.

## 5. Verdict

As a **paper**: viable as a systems + methodology contribution with the
benchmark, provided the related work above is cited and the deltas are
argued precisely (the field is moving fast; a related-work section that
missed Daon, MI9, Stability Monitor, Exabeam, or DFAH-Bench would be
rejected on awareness grounds alone).

As a **patent**: the broad idea ("baseline agent behavior, detect drift,
keep tamper-evident records") is *not* patentable — it is anticipated
piecewise and arguably combined in Daon's granted claims. A narrower
application targeting the combination and the specific mechanisms in §2
has a plausible path, contingent on the FTO analysis above. This
document is a technical review, not a legal opinion.
