"""Baseline enrollment: accumulate observations, then freeze the identity.

The builder ingests normalized interactions, extracts features, and —
once a statistically sufficient enrollment set exists — computes the
certificate statistics, runs the admissibility self-check, commits to
the observation set with a Merkle root, and seals the result with the
operator's signing key.

Enrollment sizing: the default (20 windows × 50 interactions = 1000
observations) keeps per-bin expected counts ≥ 5 for decile histograms
within each comparison window and gives the multivariate calibration 20
profile samples — the floor for a usable covariance estimate under
shrinkage. Both knobs are configurable; going below ~10 windows degrades
the Mahalanobis calibration first.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from soulchain.baseline.certificate import (
    BaselineCertificate,
    CategoricalStats,
    EnrollmentInfo,
    MultivariateStats,
    ScalarStats,
    StabilityCheck,
    VectorStats,
)
from soulchain.crypto.canonical import canonical_json
from soulchain.crypto.merkle import MerkleTree
from soulchain.crypto.signing import Signer
from soulchain.drift.detectors import cosine_distance, histogram_counts, psi
from soulchain.features import FEATURE_SCHEMA_VERSION, FeaturePipeline, default_pipeline
from soulchain.features.base import FeatureSample, WindowSignature
from soulchain.schemas import InteractionRecord

QUANTILE_GRID: tuple[float, ...] = tuple(round(p, 3) for p in np.linspace(0.0, 1.0, 21))
DECILE_PS: tuple[float, ...] = tuple(round(p, 1) for p in np.linspace(0.1, 0.9, 9))

# Scalar features must appear in at least this share of enrollment
# interactions to be certified; rarer ones are too sparse to window.
MIN_FEATURE_COVERAGE = 0.05
# ... and in at least this share of enrollment *windows* to join the
# multivariate profile (missing windows are mean-imputed).
MIN_MULTIVARIATE_WINDOW_COVERAGE = 0.9

SPLIT_PSI_ADMISSIBLE = 0.25
DEFAULT_SHRINKAGE = 0.1


class BaselineBuilder:
    def __init__(
        self,
        window_size: int = 50,
        min_windows: int = 20,
        pipeline: FeaturePipeline | None = None,
        shrinkage: float = DEFAULT_SHRINKAGE,
    ):
        if window_size < 10:
            raise ValueError("window_size must be >= 10")
        if min_windows < 4:
            raise ValueError("min_windows must be >= 4")
        self.window_size = window_size
        self.min_windows = min_windows
        self.pipeline = pipeline or default_pipeline()
        self.shrinkage = shrinkage
        self._samples: list[FeatureSample] = []
        self._leaves: list[bytes] = []
        self._timestamps: list[datetime] = []

    @property
    def observation_count(self) -> int:
        return len(self._samples)

    @property
    def required_observations(self) -> int:
        return self.window_size * self.min_windows

    @property
    def ready(self) -> bool:
        return self.observation_count >= self.required_observations

    def add(self, record: InteractionRecord) -> None:
        self._samples.append(self.pipeline.extract(record))
        self._leaves.append(canonical_json(record.digest_view()))
        self._timestamps.append(record.timestamp)

    def _windows(self) -> list[WindowSignature]:
        count = (len(self._samples) // self.window_size) * self.window_size
        windows: list[WindowSignature] = []
        for start in range(0, count, self.window_size):
            sig = WindowSignature()
            for sample in self._samples[start : start + self.window_size]:
                sig.add(sample)
            windows.append(sig)
        return windows

    def build(self, agent_id: str, signer: Signer) -> BaselineCertificate:
        if not self.ready:
            raise ValueError(
                f"enrollment incomplete: {self.observation_count}/{self.required_observations} observations"
            )

        windows = self._windows()
        n_windows = len(windows)

        # ── Scalar statistics ────────────────────────────────────────────
        all_scalars: dict[str, list[float]] = {}
        for sample in self._samples:
            for name, value in sample.scalars.items():
                all_scalars.setdefault(name, []).append(value)

        min_count = max(1, int(MIN_FEATURE_COVERAGE * len(self._samples)))
        scalar_stats: dict[str, ScalarStats] = {}
        for name, values in sorted(all_scalars.items()):
            if len(values) < min_count:
                continue
            arr = np.asarray(values, dtype=np.float64)
            qs = np.quantile(arr, QUANTILE_GRID)
            edges = sorted(set(float(v) for v in np.quantile(arr, DECILE_PS)))
            if not edges:
                edges = [float(arr[0])]
            counts = histogram_counts(values, edges)
            scalar_stats[name] = ScalarStats(
                count=len(values),
                mean=float(arr.mean()),
                std=float(arr.std()),
                min=float(arr.min()),
                max=float(arr.max()),
                quantile_ps=QUANTILE_GRID,
                quantile_vs=tuple(float(v) for v in qs),
                bin_edges=tuple(edges),
                bin_probs=tuple(float(c) for c in counts / counts.sum()),
            )

        # ── Categorical statistics ───────────────────────────────────────
        cat_totals: dict[str, dict[str, int]] = {}
        for sample in self._samples:
            for name, occurrences in sample.categoricals.items():
                bucket = cat_totals.setdefault(name, {})
                for cat in occurrences:
                    bucket[cat] = bucket.get(cat, 0) + 1
        categorical_stats: dict[str, CategoricalStats] = {}
        for name, counts_map in sorted(cat_totals.items()):
            total = sum(counts_map.values())
            if total == 0:
                continue
            categorical_stats[name] = CategoricalStats(
                total=total,
                probs={c: n / total for c, n in sorted(counts_map.items())},
            )

        # ── Vector statistics ────────────────────────────────────────────
        vector_stats: dict[str, VectorStats] = {}
        vector_names = sorted({n for s in self._samples for n in s.vectors})
        for name in vector_names:
            vecs = [s.vectors[name] for s in self._samples if name in s.vectors]
            if len(vecs) < min_count:
                continue
            centroid = np.mean(np.stack(vecs), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0:
                centroid = centroid / norm
            window_dists = []
            for w in windows:
                wc = w.vector_centroid(name)
                if wc is not None:
                    window_dists.append(cosine_distance(wc, centroid))
            dists = np.asarray(window_dists or [0.0], dtype=np.float64)
            vector_stats[name] = VectorStats(
                dim=int(centroid.shape[0]),
                centroid=tuple(float(v) for v in centroid),
                window_dist_p50=float(np.quantile(dists, 0.50)),
                window_dist_p95=float(np.quantile(dists, 0.95)),
                window_dist_p99=float(np.quantile(dists, 0.99)),
                window_dist_max=float(dists.max()),
            )

        # ── Multivariate profile calibration ─────────────────────────────
        mv_features = [
            name
            for name in sorted(scalar_stats)
            if sum(1 for w in windows if w.scalar_samples.get(name)) / n_windows
            >= MIN_MULTIVARIATE_WINDOW_COVERAGE
        ]
        profile = np.zeros((n_windows, len(mv_features)), dtype=np.float64)
        for j, name in enumerate(mv_features):
            global_mean = scalar_stats[name].mean
            for i, w in enumerate(windows):
                vals = w.scalar_samples.get(name)
                profile[i, j] = float(np.mean(vals)) if vals else global_mean

        mv_mean = profile.mean(axis=0)
        mv_std = profile.std(axis=0)
        keep = mv_std > 1e-12
        mv_features = [f for f, k in zip(mv_features, keep, strict=True) if k]
        profile = profile[:, keep]
        mv_mean = mv_mean[keep]
        mv_std = mv_std[keep]

        d = profile.shape[1]
        # Shrinkage scaled to dimension vs. sample count: with d features
        # estimated from n windows, the raw covariance is noisy (or rank
        # deficient when d >= n); shrinking toward identity keeps the
        # inverse stable and the calibration honest.
        lam = float(max(self.shrinkage, d / (d + n_windows)))

        def _shrunk_cov(rows: np.ndarray) -> np.ndarray:
            cov = np.cov(rows, rowvar=False) if d > 1 else np.ones((1, 1))
            return (1.0 - lam) * np.atleast_2d(cov) + lam * np.eye(d)

        # Fully leave-one-out calibration: each enrollment window is
        # scored against mean, std, AND covariance estimated WITHOUT it,
        # so the stored null distribution matches what live
        # (out-of-sample) windows will actually experience. Any leakage
        # of the held-out window into the reference statistics biases
        # calibration low and turns into chronic false alarms later.
        d2_list = []
        for i in range(n_windows):
            rest = np.delete(profile, i, axis=0)
            mu_i = rest.mean(axis=0)
            sd_i = rest.std(axis=0)
            sd_i = np.where(sd_i > 1e-12, sd_i, mv_std)
            z_rest = (rest - mu_i) / sd_i
            z_i = (profile[i] - mu_i) / sd_i
            inv_i = np.linalg.inv(_shrunk_cov(z_rest))
            d2_list.append(float(z_i @ inv_i @ z_i))
        d2 = np.asarray(d2_list, dtype=np.float64)
        z = (profile - mv_mean) / mv_std

        cov = _shrunk_cov(z)
        multivariate = MultivariateStats(
            feature_order=tuple(mv_features),
            mean=tuple(float(v) for v in mv_mean),
            std=tuple(float(v) for v in mv_std),
            covariance=tuple(tuple(float(x) for x in row) for row in cov),
            shrinkage=lam,
            d2_mean=float(d2.mean()),
            d2_std=float(d2.std()) if float(d2.std()) > 0 else 1.0,
            d2_p50=float(np.quantile(d2, 0.50)),
            d2_p90=float(np.quantile(d2, 0.90)),
            d2_p95=float(np.quantile(d2, 0.95)),
            d2_p99=float(np.quantile(d2, 0.99)),
            d2_max=float(d2.max()),
        )

        # ── Admissibility: first half vs second half ────────────────────
        split_psi: dict[str, float] = {}
        half = len(self._samples) // 2
        for name, stats in scalar_stats.items():
            first = [s.scalars[name] for s in self._samples[:half] if name in s.scalars]
            second = [s.scalars[name] for s in self._samples[half:] if name in s.scalars]
            if len(first) >= 10 and len(second) >= 10:
                first_counts = histogram_counts(first, list(stats.bin_edges))
                second_counts = histogram_counts(second, list(stats.bin_edges))
                first_probs = first_counts / first_counts.sum()
                split_psi[name] = psi(list(first_probs), second_counts)
        max_split = max(split_psi.values(), default=0.0)
        stability = StabilityCheck(
            split_psi={k: float(v) for k, v in sorted(split_psi.items())},
            max_split_psi=float(max_split),
            admissible=max_split < SPLIT_PSI_ADMISSIBLE,
        )

        # ── Merkle commitment & seal ─────────────────────────────────────
        tree = MerkleTree(self._leaves)

        unsigned = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "agent_id": agent_id,
            "created_at": datetime.now(UTC),
            "enrollment": EnrollmentInfo(
                observation_count=self.observation_count,
                window_size=self.window_size,
                window_count=n_windows,
                first_timestamp=min(self._timestamps),
                last_timestamp=max(self._timestamps),
            ),
            "scalars": scalar_stats,
            "categoricals": categorical_stats,
            "vectors": vector_stats,
            "multivariate": multivariate,
            "stability": stability,
            "merkle_root": tree.root,
            "merkle_size": tree.size,
        }
        return BaselineCertificate.seal(unsigned, signer)


__all__ = ["BaselineBuilder", "QUANTILE_GRID"]
