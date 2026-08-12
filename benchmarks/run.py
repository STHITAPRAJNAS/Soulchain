"""Benchmark harness for the drift-detection engine.

Methodology (mirrors the concept-drift and biometric-evaluation
literature):

* **Ground truth by construction** — synthetic telemetry with known
  change points (see soulchain.simulator); no real-world dataset offers
  labeled behavioral change points.
* **Per-channel discriminative power** — AUC-ROC of each detector
  channel's window score, pre-change windows negative / post-change
  positive (gradual runs label post-ramp windows positive).
* **Operational detection** — detection delay in windows from the change
  point to the first *confirmed* DRIFT verdict, using the full engine
  with its persistence and CUSUM rules (not the raw channels).
* **False alarms** — confirmed-DRIFT rate per window on no-drift control
  runs of the same length, seeds disjoint from enrollment.

Run:  python benchmarks/run.py [--seeds 3] [--quick]
Emits benchmarks/results/results.json and benchmarks/results/RESULTS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from scenarios import BASELINE, MAGNITUDES, PROFILES, RAMP_WINDOWS, SCENARIOS  # noqa: E402

from soulchain import DriftStatus, Ed25519Signer, MonitorConfig  # noqa: E402
from soulchain.baseline import BaselineBuilder, BaselineCertificate  # noqa: E402
from soulchain.drift import DriftMonitor  # noqa: E402
from soulchain.simulator import AgentSimulator, blend  # noqa: E402

WINDOW = 50
ENROLL_WINDOWS = 20
PRE_WINDOWS = 10
POST_WINDOWS = 20

CHANNELS = ("psi_max_excess", "mahalanobis_d2", "ks_max", "wasserstein_max", "jsd_max", "cusum")


def enroll(seed: int) -> BaselineCertificate:
    sim = AgentSimulator(BASELINE, seed=seed)
    builder = BaselineBuilder(window_size=WINDOW, min_windows=ENROLL_WINDOWS)
    for record in sim.stream(WINDOW * ENROLL_WINDOWS):
        builder.add(record)
    return builder.build("benchmark-agent", Ed25519Signer.generate())


def channel_scores(verdict) -> dict[str, float]:
    scalars = [f for f in verdict.features if f.kind == "scalar"]
    return {
        "psi_max_excess": max((f.excess for f in verdict.features), default=0.0),
        "mahalanobis_d2": verdict.mahalanobis_d2,
        "ks_max": max((f.ks for f in scalars if f.ks is not None), default=0.0),
        "wasserstein_max": max(
            (f.wasserstein for f in scalars if f.wasserstein is not None), default=0.0
        ),
        "jsd_max": max((f.jsd for f in verdict.features if f.jsd is not None), default=0.0),
        "cusum": verdict.cusum_statistic,
    }


def auc(labels: list[int], scores: list[float]) -> float:
    """AUC-ROC via the Mann-Whitney rank statistic (tie-aware)."""

    pos = [s for label, s in zip(labels, scores, strict=True) if label == 1]
    neg = [s for label, s in zip(labels, scores, strict=True) if label == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def run_stream(certificate, records):
    monitor = DriftMonitor(certificate, config=MonitorConfig())
    verdicts = [v for r in records if (v := monitor.observe(r)) is not None]
    return verdicts


def drift_run(certificate, seed: int, drifted, profile: str):
    """Stream PRE_WINDOWS baseline + POST_WINDOWS drifted interactions."""

    sim = AgentSimulator(BASELINE, seed=10_000 + seed)
    records = sim.stream(WINDOW * PRE_WINDOWS)
    if profile == "abrupt":
        records += sim.stream(WINDOW * POST_WINDOWS, persona=drifted)
    else:
        for w in range(POST_WINDOWS):
            t = min(1.0, (w + 1) / RAMP_WINDOWS)
            records += sim.stream(WINDOW, persona=blend(BASELINE, drifted, t))
    return run_stream(certificate, records)


def evaluate(verdicts, profile: str) -> dict:
    change = PRE_WINDOWS
    effective = change + (RAMP_WINDOWS - 1 if profile == "gradual" else 0)
    labels = [0 if i < change else (1 if i >= effective else -1) for i in range(len(verdicts))]
    scores = [channel_scores(v) for v in verdicts]

    aucs = {}
    for ch in CHANNELS:
        keep = [(label, s[ch]) for label, s in zip(labels, scores, strict=True) if label >= 0]
        aucs[ch] = auc([k[0] for k in keep], [k[1] for k in keep])

    confirmed = [i for i, v in enumerate(verdicts) if i >= change and v.status is DriftStatus.DRIFT]
    delay = (confirmed[0] - change + 1) if confirmed else None
    return {"auc": aucs, "detection_delay_windows": delay, "detected": bool(confirmed)}


def control_run(certificate, seed: int):
    sim = AgentSimulator(BASELINE, seed=20_000 + seed)
    verdicts = run_stream(certificate, sim.stream(WINDOW * (PRE_WINDOWS + POST_WINDOWS)))
    n_drift = sum(1 for v in verdicts if v.status is DriftStatus.DRIFT)
    n_watch = sum(1 for v in verdicts if v.status is DriftStatus.WATCH)
    return {
        "windows": len(verdicts),
        "false_drift_windows": n_drift,
        "watch_windows": n_watch,
        "false_alarm": n_drift > 0,
    }


def throughput(certificate) -> dict:
    sim = AgentSimulator(BASELINE, seed=31_337)
    records = sim.stream(2000)
    monitor = DriftMonitor(certificate)
    t0 = time.perf_counter()
    for r in records:
        monitor.observe(r)
    dt = time.perf_counter() - t0
    return {"records": len(records), "seconds": round(dt, 3), "records_per_sec": round(len(records) / dt)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="1 seed, severe magnitude only")
    args = parser.parse_args()

    seeds = [1] if args.quick else list(range(1, args.seeds + 1))
    magnitudes = ("severe",) if args.quick else MAGNITUDES

    t_start = time.perf_counter()
    certs = {seed: enroll(seed) for seed in seeds}
    print(f"enrolled {len(certs)} baseline certificates", flush=True)

    results = {"config": {
        "window_size": WINDOW, "enrollment_windows": ENROLL_WINDOWS,
        "pre_windows": PRE_WINDOWS, "post_windows": POST_WINDOWS,
        "ramp_windows": RAMP_WINDOWS, "seeds": seeds,
    }, "scenarios": {}, "control": {}, "throughput": {}}

    for scenario in SCENARIOS:
        results["scenarios"][scenario.name] = {"description": scenario.description}
        for magnitude in magnitudes:
            for profile in PROFILES:
                runs = [
                    evaluate(
                        drift_run(certs[seed], seed, scenario.drifted[magnitude], profile),
                        profile,
                    )
                    for seed in seeds
                ]
                delays = [r["detection_delay_windows"] for r in runs if r["detection_delay_windows"]]
                agg = {
                    "detected_rate": mean(1.0 if r["detected"] else 0.0 for r in runs),
                    "mean_detection_delay_windows": round(mean(delays), 2) if delays else None,
                    "auc": {
                        ch: round(float(np.nanmean([r["auc"][ch] for r in runs])), 4)
                        for ch in CHANNELS
                    },
                }
                results["scenarios"][scenario.name][f"{magnitude}/{profile}"] = agg
                print(
                    f"{scenario.name:24s} {magnitude:8s} {profile:8s} "
                    f"detected={agg['detected_rate']:.2f} "
                    f"delay={agg['mean_detection_delay_windows']} "
                    f"best_auc={max(v for v in agg['auc'].values() if not np.isnan(v)):.3f}",
                    flush=True,
                )

    controls = [control_run(certs[seed], seed) for seed in seeds]
    results["control"] = {
        "runs": len(controls),
        "windows_per_run": controls[0]["windows"],
        "false_drift_window_rate": round(
            sum(c["false_drift_windows"] for c in controls)
            / sum(c["windows"] for c in controls),
            4,
        ),
        "watch_window_rate": round(
            sum(c["watch_windows"] for c in controls) / sum(c["windows"] for c in controls), 4
        ),
        "runs_with_false_alarm": sum(1 for c in controls if c["false_alarm"]),
    }
    print(f"control: {results['control']}", flush=True)

    results["throughput"] = throughput(certs[seeds[0]])
    results["wall_clock_seconds"] = round(time.perf_counter() - t_start, 1)

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    write_markdown(results, out_dir / "RESULTS.md")
    print(f"wrote {out_dir}/results.json and RESULTS.md ({results['wall_clock_seconds']}s)")


def write_markdown(results: dict, path: Path) -> None:
    lines = [
        "# Benchmark results",
        "",
        "Generated by `python benchmarks/run.py`. Fully deterministic (seeded);",
        "no network or model APIs involved. See `benchmarks/README.md` for methodology.",
        "",
        f"Config: window={results['config']['window_size']}, "
        f"enrollment={results['config']['enrollment_windows']} windows, "
        f"{results['config']['pre_windows']} pre / {results['config']['post_windows']} post windows, "
        f"seeds={results['config']['seeds']}.",
        "",
        "## Detection performance",
        "",
        "| Scenario | Magnitude | Profile | Detected | Mean delay (windows) | Best AUC | Best channel |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, data in results["scenarios"].items():
        for key, agg in data.items():
            if key == "description":
                continue
            magnitude, profile = key.split("/")
            valid = {ch: v for ch, v in agg["auc"].items() if not np.isnan(v)}
            best_ch = max(valid, key=valid.get)
            delay = agg["mean_detection_delay_windows"]
            lines.append(
                f"| {name} | {magnitude} | {profile} | {agg['detected_rate']:.0%} "
                f"| {delay if delay is not None else '—'} | {valid[best_ch]:.3f} | {best_ch} |"
            )
    control = results["control"]
    lines += [
        "",
        "## False-alarm control (no drift injected)",
        "",
        f"- Confirmed-drift window rate: **{control['false_drift_window_rate']:.2%}** "
        f"across {control['runs']} runs × {control['windows_per_run']} windows",
        f"- Watch-level window rate: {control['watch_window_rate']:.2%}",
        f"- Runs with ≥1 confirmed false alarm: {control['runs_with_false_alarm']}/{control['runs']}",
        "",
        "## Throughput",
        "",
        f"- {results['throughput']['records_per_sec']:,} interactions/second "
        f"through the full observe→extract→score path (single core)",
        "",
        "## AUC by channel",
        "",
        "| Scenario | Magnitude/Profile | " + " | ".join(CHANNELS) + " |",
        "|---|---|" + "---|" * len(CHANNELS),
    ]
    for name, data in results["scenarios"].items():
        for key, agg in data.items():
            if key == "description":
                continue
            row = " | ".join(
                ("—" if np.isnan(agg["auc"][ch]) else f"{agg['auc'][ch]:.3f}") for ch in CHANNELS
            )
            lines.append(f"| {name} | {key} | {row} |")
    lines.append("")
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
