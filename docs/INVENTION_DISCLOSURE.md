# Invention disclosure (draft)

> **Status**: internal draft for patent-counsel review. This document is a
> technical disclosure written by the inventors to support a potential
> filing; it is not legal advice and its claim language has not been
> reviewed by an attorney. Prior-art analysis: [PRIOR_ART.md](PRIOR_ART.md).

## Title

Method and system for cryptographically verifiable behavioral identity of
autonomous software agents derived from passive execution telemetry.

## Field

Monitoring, security, and compliance auditing of AI agents (systems in
which a machine-learned model plans actions, invokes tools, and produces
natural-language output).

## Problem

Organizations approve an AI agent at a point in time, but the agent's
effective behavior afterward is a function of mutable inputs the approval
never fixed: model versions behind an API, system prompts, retrieval
corpora, tool inventories, and accumulated context. Existing controls do
not close this gap:

1. **Evaluation/probing** measures behavior only at test time, on test
   inputs, with test-traffic cost, and is detectable/gameable by the
   system under test.
2. **Observability platforms** track quality metrics on production
   traffic but maintain no persistent identity object, typically compare
   against *moving* baselines (blind to slow drift), and their records
   are mutable database rows with no third-party evidentiary value.
3. **Credential-based agent identity** (keys, manifests, passports)
   attests *who deployed* an artifact, not *how the running system
   behaves*; a behavioral change under constant credentials is invisible.

No existing mechanism lets an operator *prove to a third party, after the
fact,* that an agent's production behavior remained consistent with an
approved baseline over a period — or pinpoint when and along which
behavioral dimensions it ceased to.

## Summary of the invention

A system that (a) passively derives a statistical behavioral identity —
a "behavioral baseline certificate" — for an agent from its production
telemetry, (b) cryptographically commits that identity to the exact
observations it was computed from, (c) continuously verifies subsequent
behavior against the frozen identity with calibrated statistical drift
detection, and (d) records each verification epoch in a signed hash
chain such that the complete behavioral history is tamper-evident and
independently re-computable from raw logs.

Key elements in combination:

1. **Passive multi-view behavioral signature.** Normalized interaction
   records (request/response digests, tool-call sequences, reasoning
   shape, timing/token dynamics) are reduced by *deterministic,
   model-free* feature extractors into scalar, categorical, and vector
   channels — including tool-selection distributions and tool-transition
   bigrams as first-class identity dimensions.
2. **Enrollment with admissibility gating.** The baseline is frozen only
   after a configured observation mass AND a split-sample stability
   self-test; a baseline captured during a behavioral transition is
   marked inadmissible and refused for monitoring.
3. **Privacy-preserving cryptographic commitment.** The certificate
   contains only statistics and a Merkle root (RFC 6962-style domain
   separation) over per-interaction *digest views*; raw content never
   enters signed artifacts, yet any single interaction's membership in
   the enrollment set can later be proven by inclusion proof.
4. **Fixed-anchor verification with finite-sample calibration.** Live
   windows are compared to the frozen baseline (never a moving average)
   using distributional distances whose decision thresholds combine
   industry conventions with per-feature finite-sample null critical
   values (PSI ~ (1/n_e + 1/n_o)·χ²(B−1)), a multivariate distance
   calibrated leave-one-out on enrollment windows, and a winsorized
   CUSUM over standardized multivariate scores for slow drift; verdicts
   require persistence across windows.
5. **Chained behavioral attestations.** Each closed window yields a
   signed record containing the window's Merkle root, the drift verdict
   with per-dimension attribution, and the hash of the previous record;
   genesis links to the certificate hash. Editing, dropping, reordering,
   or backdating any epoch breaks the chain.
6. **Two-tier third-party verification.** (i) Integrity verification
   from certificate + chain + public key alone, with zero content
   access; (ii) replay verification that recomputes features, scores,
   verdicts, and Merkle roots from raw logs and compares them with the
   signed history — proving the verdicts were honestly computed, not
   merely honestly stored.

## Representative claim sketches (for counsel)

**Independent (method).** A computer-implemented method comprising:
receiving execution telemetry of an autonomous software agent, the
telemetry comprising request and response content, tool-invocation
events, and timing metadata; normalizing the telemetry into interaction
records; extracting, by deterministic feature extractors, a multi-view
behavioral signature from the interaction records; upon satisfaction of
an enrollment criterion comprising a minimum observation count and a
split-sample stability test, generating a baseline certificate comprising
(i) statistical summaries of the behavioral signature, (ii) a Merkle
commitment over content digests of the enrolled interaction records, and
(iii) a digital signature over a canonical serialization of (i) and
(ii); thereafter, for successive observation windows, computing drift
measures between the window's behavioral signature and the *unchanged*
baseline certificate using thresholds calibrated to finite-sample null
distributions; and appending, for each window, a signed attestation
record comprising a Merkle commitment over the window's interaction
digests, the drift measures, and a hash of the immediately preceding
attestation record, wherein a first attestation record references a hash
of the baseline certificate.

**Dependent claims** (selection):

- wherein the behavioral signature comprises a tool-transition bigram
  distribution over invoked tool identifiers, including sequence start
  and end markers;
- wherein a drift threshold for a feature is the maximum of a fixed
  threshold and a quantile of (1/n_e + 1/n_o)·χ²(B−1);
- wherein a multivariate drift measure is calibrated by scoring each
  enrollment window against statistics computed with that window
  excluded (leave-one-out), and a sequential accumulator over
  standardized multivariate scores is winsorized before accumulation;
- wherein the baseline certificate is marked inadmissible when a
  population-stability measure between enrollment halves exceeds a
  threshold, and monitoring against an inadmissible certificate is
  refused;
- wherein verification by a third party comprises recomputing the
  behavioral signatures and drift measures from retained interaction
  records and comparing recomputed Merkle roots and drift verdicts with
  the signed attestation records;
- wherein an identity verdict for the agent is computed from the most
  recent attestation records as one of approved, review-required, or
  rejected;
- wherein the interaction records are derived from OpenTelemetry
  generative-AI semantic-convention spans by grouping spans by trace
  identifier and attaching tool-execution spans to inference spans by
  parent linkage or temporal containment;
- (system and computer-readable-medium counterparts of the above.)

## Advantages over prior approaches

- Zero test traffic and zero model calls; identity from real behavior.
- Slow drift remains visible (fixed anchor + CUSUM), where
  moving-average baselines provably adapt to it.
- Evidentiary quality: signed, chained, replayable — usable in
  regulatory contexts (record-keeping and post-market monitoring
  obligations), unlike dashboards or mutable eval rows.
- Privacy: verifiable without content disclosure; commitments bind to
  content without containing it.
- Detects classes credential identity cannot: silent backend model
  substitution, prompt-injection-induced tool misuse, safety-posture
  changes under constant credentials.

## Reduction to practice

Implemented in the accompanying repository (Python): full lifecycle,
three telemetry adapters, 78-test suite including end-to-end tamper
detection, and a reproducible benchmark demonstrating detection of six
injected drift classes with calibrated false-alarm control
(`benchmarks/results/`). Inventor: repository owner. Date of this
disclosure: 2026-08-11.
