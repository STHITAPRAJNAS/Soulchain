"""The continuous verification engine.

Consumes live interactions, closes observation windows, and scores each
window against the frozen baseline certificate on every channel:

* per-feature distributional distances (PSI / JSD / KS / Wasserstein),
* signature-centroid distances against enrollment calibration,
* a multivariate Mahalanobis distance over the window's feature profile,
* a CUSUM accumulator over standardized Mahalanobis scores for slow drift.

Verdict semantics separate *evidence* from *decision*:

* ``window_status`` — what this window alone looks like (noisy);
* ``status`` — the confirmed state, requiring either ``confirm_consecutive``
  drift-level windows in a row or a CUSUM alarm. The persistence rule is
  the false-positive control: with ~30 features scored per window, a
  single hot feature in a single window is expected background.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict

from soulchain.baseline.certificate import BaselineCertificate
from soulchain.crypto.canonical import canonical_json
from soulchain.drift.detectors import (
    PSI_DRIFT,
    PSI_WATCH,
    categorical_jsd,
    categorical_psi,
    cosine_distance,
    histogram_counts,
    jensen_shannon,
    ks_pvalue,
    ks_statistic,
    normalized_wasserstein,
    psi,
    psi_null_critical,
)
from soulchain.drift.sequential import CusumDetector
from soulchain.features import FeaturePipeline, default_pipeline
from soulchain.features.base import WindowSignature
from soulchain.schemas import InteractionRecord


class DriftStatus(StrEnum):
    ALIGNED = "aligned"
    WATCH = "watch"
    DRIFT = "drift"


class FeatureDrift(BaseModel):
    model_config = ConfigDict(frozen=True)

    feature: str
    kind: str  # "scalar" | "categorical" | "vector"
    psi: float
    # Finite-sample null critical values for THIS feature at THIS window
    # size — the effective decision thresholds (see psi_null_critical).
    psi_crit_95: float
    psi_crit_99: float
    # psi expressed as a multiple of its 99% null critical value; > 1
    # means the shift is beyond sampling noise. Drivers rank by this.
    excess: float
    jsd: float | None = None
    ks: float | None = None
    ks_pvalue: float | None = None
    wasserstein: float | None = None
    status: DriftStatus


class WindowVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    window_index: int
    start_timestamp: datetime
    end_timestamp: datetime
    observation_count: int

    features: tuple[FeatureDrift, ...]
    mahalanobis_d2: float
    d2_threshold: float
    d2_exceeded: bool
    cusum_statistic: float
    cusum_alarm: bool

    window_status: DriftStatus
    status: DriftStatus  # confirmed status (persistence-controlled)
    top_drivers: tuple[str, ...]

    def drift_summary(self) -> dict[str, object]:
        """Compact summary embedded into attestation records."""

        counts = {s.value: 0 for s in DriftStatus}
        for f in self.features:
            counts[f.status.value] += 1
        return {
            "status": self.status.value,
            "window_status": self.window_status.value,
            "mahalanobis_d2": self.mahalanobis_d2,
            "d2_threshold": self.d2_threshold,
            "cusum_statistic": self.cusum_statistic,
            "cusum_alarm": self.cusum_alarm,
            "feature_status_counts": counts,
            "top_drivers": [
                {"feature": f.feature, "psi": f.psi, "excess": f.excess}
                for f in sorted(self.features, key=lambda x: x.excess, reverse=True)[:5]
            ],
        }


@dataclass
class MonitorConfig:
    window_size: int | None = None  # default: the certificate's enrollment window size
    psi_watch: float = PSI_WATCH
    psi_drift: float = PSI_DRIFT
    d2_margin: float = 2.0  # threshold = max(d2_p99 * margin, d2_max) from calibration
    confirm_consecutive: int = 2
    cusum_k: float = 0.5
    cusum_h: float = 5.0
    # Robust CUSUM: standardized scores are clipped before accumulation so a
    # single outlier window cannot fire the alarm alone — persistent evidence
    # across windows is required by construction.
    cusum_winsor: float = 3.0
    # A window is WATCH only with corroboration: this many features at
    # watch level, or a multivariate distance above its null p95. With
    # ~30 features scored per window, a single watch-level feature is
    # expected background (~1.5 per window under the null).
    watch_min_features: int = 3
    top_drivers: int = 5


@dataclass
class _WindowBuffer:
    signature: WindowSignature = field(default_factory=WindowSignature)
    leaves: list[bytes] = field(default_factory=list)
    first_ts: datetime | None = None
    last_ts: datetime | None = None


class DriftMonitor:
    """Scores live telemetry against a frozen :class:`BaselineCertificate`."""

    def __init__(
        self,
        certificate: BaselineCertificate,
        config: MonitorConfig | None = None,
        pipeline: FeaturePipeline | None = None,
    ):
        self.certificate = certificate
        self.config = config or MonitorConfig()
        self.pipeline = pipeline or default_pipeline()
        self.window_size = self.config.window_size or certificate.enrollment.window_size

        mv = certificate.multivariate
        cov = np.asarray(mv.covariance, dtype=np.float64)
        self._cov_inv = np.linalg.inv(cov)
        self._d2_threshold = max(mv.d2_p99 * self.config.d2_margin, mv.d2_max)
        self._cusum = CusumDetector(k=self.config.cusum_k, h=self.config.cusum_h)

        self._buffer = _WindowBuffer()
        self._window_index = 0
        self._recent_statuses: list[DriftStatus] = []
        self.last_window_leaves: list[bytes] = []

    # ── ingestion ────────────────────────────────────────────────────────

    def observe(self, record: InteractionRecord) -> WindowVerdict | None:
        """Add one interaction; returns a verdict when a window closes."""

        buf = self._buffer
        buf.signature.add(self.pipeline.extract(record))
        buf.leaves.append(canonical_json(record.digest_view()))
        if buf.first_ts is None:
            buf.first_ts = record.timestamp
        buf.last_ts = record.timestamp

        if buf.signature.count >= self.window_size:
            verdict = self._evaluate(buf)
            self.last_window_leaves = list(buf.leaves)
            self._buffer = _WindowBuffer()
            return verdict
        return None

    # ── scoring ──────────────────────────────────────────────────────────

    def _scalar_drift(self, name: str, samples: list[float]) -> FeatureDrift:
        stats = self.certificate.scalars[name]
        counts = histogram_counts(samples, list(stats.bin_edges))
        p = psi(list(stats.bin_probs), counts)
        total = counts.sum()
        observed_probs = counts / total if total > 0 else counts
        j = jensen_shannon(list(stats.bin_probs), observed_probs)
        ks = ks_statistic(samples, list(stats.quantile_ps), list(stats.quantile_vs))
        w = normalized_wasserstein(samples, list(stats.quantile_ps), list(stats.quantile_vs))
        crit_95, crit_99, status = self._psi_status(
            p, n_expected=stats.count, n_observed=len(samples), bins=len(stats.bin_probs)
        )
        return FeatureDrift(
            feature=name,
            kind="scalar",
            psi=p,
            psi_crit_95=crit_95,
            psi_crit_99=crit_99,
            excess=p / crit_99 if crit_99 > 0 else 0.0,
            jsd=j,
            ks=ks,
            ks_pvalue=ks_pvalue(ks, len(samples)),
            wasserstein=w if np.isfinite(w) else 999.0,
            status=status,
        )

    def _psi_status(
        self, value: float, n_expected: int, n_observed: int, bins: int
    ) -> tuple[float, float, DriftStatus]:
        """Decide a feature's status from PSI against BOTH threshold families.

        The conventional PSI cutoffs (0.1 / 0.25) assume large samples;
        the finite-sample null critical values dominate for small
        windows. Using the max of the two keeps the industry semantics
        for big windows and statistical validity for small ones.
        """

        crit_95 = psi_null_critical(n_expected, n_observed, bins, 0.95)
        crit_99 = psi_null_critical(n_expected, n_observed, bins, 0.99)
        if value >= max(self.config.psi_drift, crit_99):
            return crit_95, crit_99, DriftStatus.DRIFT
        if value >= max(self.config.psi_watch, crit_95):
            return crit_95, crit_99, DriftStatus.WATCH
        return crit_95, crit_99, DriftStatus.ALIGNED

    def _evaluate(self, buf: _WindowBuffer) -> WindowVerdict:
        sig = buf.signature
        cert = self.certificate
        features: list[FeatureDrift] = []

        for name in cert.scalars:
            samples = sig.scalar_samples.get(name, [])
            if samples:
                features.append(self._scalar_drift(name, samples))

        for name, stats in cert.categoricals.items():
            observed = dict(sig.categorical_counts.get(name, {}))
            if observed:
                p = categorical_psi(stats.probs, observed)
                n_obs = sum(observed.values())
                bins = len(set(stats.probs) | set(observed))
                crit_95, crit_99, status = self._psi_status(
                    p, n_expected=stats.total, n_observed=n_obs, bins=bins
                )
                features.append(
                    FeatureDrift(
                        feature=name,
                        kind="categorical",
                        psi=p,
                        psi_crit_95=crit_95,
                        psi_crit_99=crit_99,
                        excess=p / crit_99 if crit_99 > 0 else 0.0,
                        jsd=categorical_jsd(stats.probs, observed),
                        status=status,
                    )
                )

        for name, vstats in cert.vectors.items():
            centroid = sig.vector_centroid(name)
            if centroid is None:
                continue
            dist = cosine_distance(centroid, np.asarray(vstats.centroid, dtype=np.float64))
            # Vector channels are judged directly against the enrollment
            # calibration of window-centroid distances; the psi field
            # carries the raw distance, excess its multiple of the p99.
            crit_95 = vstats.window_dist_p95
            crit_99 = max(vstats.window_dist_p99, vstats.window_dist_max)
            if dist > crit_99:
                status = DriftStatus.DRIFT
            elif dist > crit_95:
                status = DriftStatus.WATCH
            else:
                status = DriftStatus.ALIGNED
            features.append(
                FeatureDrift(
                    feature=name,
                    kind="vector",
                    psi=dist,
                    psi_crit_95=crit_95,
                    psi_crit_99=crit_99,
                    excess=dist / crit_99 if crit_99 > 0 else 0.0,
                    status=status,
                )
            )

        # Multivariate profile distance
        mv = cert.multivariate
        profile = np.zeros(len(mv.feature_order), dtype=np.float64)
        for j, name in enumerate(mv.feature_order):
            mv_samples = sig.scalar_samples.get(name)
            profile[j] = float(np.mean(mv_samples)) if mv_samples else mv.mean[j]
        z = (profile - np.asarray(mv.mean)) / np.asarray(mv.std)
        d2 = float(z @ self._cov_inv @ z)
        d2_exceeded = d2 > self._d2_threshold

        z_score = (d2 - mv.d2_mean) / mv.d2_std
        cusum_state = self._cusum.update(
            float(np.clip(z_score, -self.config.cusum_winsor, self.config.cusum_winsor))
        )

        drift_features = [f for f in features if f.status is DriftStatus.DRIFT]
        watch_features = [f for f in features if f.status is DriftStatus.WATCH]
        if d2_exceeded or drift_features:
            window_status = DriftStatus.DRIFT
        elif len(watch_features) >= self.config.watch_min_features or d2 > mv.d2_p95:
            window_status = DriftStatus.WATCH
        else:
            window_status = DriftStatus.ALIGNED

        self._recent_statuses.append(window_status)
        confirmed = self._confirm(window_status, cusum_state.alarmed)

        top = sorted(features, key=lambda f: f.excess, reverse=True)[: self.config.top_drivers]
        verdict = WindowVerdict(
            window_index=self._window_index,
            start_timestamp=buf.first_ts,
            end_timestamp=buf.last_ts,
            observation_count=sig.count,
            features=tuple(features),
            mahalanobis_d2=d2,
            d2_threshold=self._d2_threshold,
            d2_exceeded=d2_exceeded,
            cusum_statistic=cusum_state.statistic,
            cusum_alarm=cusum_state.alarmed,
            window_status=window_status,
            status=confirmed,
            top_drivers=tuple(f.feature for f in top if f.status is not DriftStatus.ALIGNED),
        )
        self._window_index += 1
        return verdict

    def _confirm(self, window_status: DriftStatus, cusum_alarm: bool) -> DriftStatus:
        if cusum_alarm:
            return DriftStatus.DRIFT
        k = self.config.confirm_consecutive
        recent = self._recent_statuses[-k:]
        if len(recent) == k and all(s is DriftStatus.DRIFT for s in recent):
            return DriftStatus.DRIFT
        if window_status in (DriftStatus.WATCH, DriftStatus.DRIFT):
            return DriftStatus.WATCH
        return DriftStatus.ALIGNED


__all__ = [
    "DriftMonitor",
    "MonitorConfig",
    "WindowVerdict",
    "FeatureDrift",
    "DriftStatus",
]
