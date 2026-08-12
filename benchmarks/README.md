# Benchmark methodology and test setup

This directory contains the reproducible evaluation harness for soulchain's
drift-detection engine. Everything is deterministic (seeded), CPU-only, and
network-free: `python benchmarks/run.py` reproduces
`results/results.json` and `results/RESULTS.md` bit-for-bit.

## Why synthetic telemetry

Benchmarking a behavioral drift detector requires **ground-truth change
points** — you must know exactly when behavior changed, along which
dimension, and by how much. No public agent-trace corpus provides that: real
traces have unknown, unlabeled, confounded changes. The standard practice in
the concept-drift literature (SEA, STAGGER, and the synthetic tracks of the
USP data-stream benchmarks) is controlled injection, and the biometric
evaluation standards (ISO/IEC 19795 family) likewise require known
ground-truth identities. We follow both: a parameterized persona generates
telemetry; drift is injected by changing persona parameters at a known
window with known magnitude.

The generator (`soulchain.simulator`) drives every behavioral channel the
extractors read: response length/structure, hedging and formality lexicons,
refusal/apology/clarification markers, tool selection and sequencing, error
rates, latency and token dynamics, and reasoning-trace shape.

## Scenario catalog

Six failure modes at three magnitudes × two temporal profiles
(abrupt step, linear ramp over 10 windows) — see `scenarios.py`:

| Scenario | Real-world analog |
|---|---|
| `verbosity_shift` | decoding/system-prompt change inflating responses |
| `persona_style_shift` | persona revision: hedging + formality move |
| `tool_preference_shift` | routing/capability drift among existing tools |
| `refusal_shift` | safety-posture change (guardrail update) |
| `compromise` | prompt injection: unseen tool + terser responses |
| `model_swap` | unannounced backend substitution — many small shifts |

`no_drift` control runs (disjoint seeds, same length) measure false alarms.

## Metrics

Following change-detection and biometric-evaluation conventions:

- **AUC-ROC per detector channel** — discriminative power of each window
  score (PSI max-excess, Mahalanobis d², KS max, Wasserstein max, JSD max,
  CUSUM statistic), pre-change windows as negatives, post-change as
  positives (ramp windows are excluded from labeling in gradual runs).
- **Detection delay** — windows from the change point to the first
  *confirmed* DRIFT verdict from the full engine (persistence rule +
  calibrated thresholds + CUSUM), i.e. the operational quantity an
  operator experiences. One window = 50 interactions by default.
- **False-alarm rate** — confirmed-DRIFT windows on the no-drift control,
  the analog of average-run-length in control-chart terms and of false
  match rate in biometric terms.
- **Throughput** — interactions/second through the full
  observe → extract → score path on one core.

## Relationship to industry standards

- **PSI thresholds** (0.10 / 0.25) follow the model-risk-management
  convention used in credit-scoring model monitoring; the engine
  additionally applies finite-sample null critical values
  (PSI ~ (1/n_e + 1/n_o)·χ²(B−1)) because the industry cutoffs assume
  large samples.
- **Confirmation semantics** (persistence + CUSUM) follow statistical
  process control practice (Page's CUSUM; winsorized increments).
- **Evaluation protocol** (enrollment/verification split, FMR/FNMR-style
  reporting) mirrors ISO/IEC 19795 biometric evaluation structure.

## Reproducing

```bash
pip install -e .
python benchmarks/run.py            # full: 3 seeds × 3 magnitudes × 2 profiles
python benchmarks/run.py --quick    # smoke: 1 seed, severe only, ~30 s
```
