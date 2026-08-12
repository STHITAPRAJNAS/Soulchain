"""Distributional distance measures between a live window and the baseline.

All detectors compare against the *frozen* baseline, never against a
moving average. Self-referential baselines (EMA-style) adapt to slow
drift and therefore cannot see it; a fixed anchor can. This is the
central methodological commitment of the system.

Conventions:

* PSI (Population Stability Index) — the model-risk-management standard.
  Industry convention: < 0.1 stable, 0.1–0.25 investigate, > 0.25 shifted.
* Jensen–Shannon divergence — base 2, bounded in [0, 1].
* KS statistic — one-sample, live window vs. the baseline's empirical CDF
  represented by its stored quantile grid.
* Wasserstein-1 — computed between quantile functions, normalized by the
  baseline IQR so it is scale-free and comparable across features.
"""

from __future__ import annotations

import math

import numpy as np

SMOOTHING_EPS = 1e-4

PSI_WATCH = 0.10
PSI_DRIFT = 0.25


def _smooth(p: np.ndarray, eps: float = SMOOTHING_EPS) -> np.ndarray:
    q = p.astype(np.float64) + eps
    return q / q.sum()


def _jeffreys(counts: np.ndarray) -> np.ndarray:
    """Jeffreys (add-half) smoothing of observed counts into probabilities.

    Small windows routinely leave bins empty; with naive eps-smoothing an
    empty bin contributes a huge log-ratio term and PSI explodes under
    the null. Add-half smoothing keeps empty-bin terms proportionate.
    """

    q = counts.astype(np.float64) + 0.5
    return q / q.sum()


def chi2_quantile(df: int, p: float) -> float:
    """Chi-square quantile via the Wilson–Hilferty approximation."""

    if df <= 0:
        return 0.0
    # Standard normal quantile (Acklam-style rational approximation is
    # overkill here; the probit values we need are fixed points).
    z = {0.90: 1.2816, 0.95: 1.6449, 0.99: 2.3263, 0.999: 3.0902}.get(p)
    if z is None:
        # Beasley-Springer-Moro would be exact; a coarse fallback suffices
        # because callers only use conventional confidence levels.
        z = math.sqrt(2.0) * _erfinv(2.0 * p - 1.0)
    a = 2.0 / (9.0 * df)
    return df * (1.0 - a + z * math.sqrt(a)) ** 3


def _erfinv(x: float) -> float:
    # Winitzki's approximation — adequate for fallback quantiles.
    a = 0.147
    ln1mx2 = math.log(1.0 - x * x)
    term = 2.0 / (math.pi * a) + ln1mx2 / 2.0
    return math.copysign(math.sqrt(math.sqrt(term**2 - ln1mx2 / a) - term), x)


def psi_null_critical(n_expected: int, n_observed: int, bins: int, p: float = 0.99) -> float:
    """Critical PSI value under the no-drift null hypothesis.

    Under the null, PSI is asymptotically distributed as
    ``(1/n_e + 1/n_o) * chi2(B-1)`` (Yurdakul, 2018). The industry rules
    of thumb (0.1 / 0.25) implicitly assume both samples are large; for
    a 50-interaction window and 10 bins the null *expectation* alone is
    ~0.18, so uncorrected thresholds false-alarm constantly. Detection
    thresholds must therefore be the max of the conventional threshold
    and this finite-sample critical value.
    """

    if n_observed <= 0 or bins <= 1:
        return 0.0
    scale = 1.0 / max(1, n_expected) + 1.0 / n_observed
    return scale * chi2_quantile(bins - 1, p)


def histogram_counts(samples: list[float], bin_edges: list[float]) -> np.ndarray:
    """Bin ``samples`` into baseline-defined bins.

    ``bin_edges`` are interior edges: k edges define k+1 bins with open
    outer bins, so live values outside the baseline's observed range
    still land in a bin (and inflate PSI, as they should).
    """

    edges = np.asarray(bin_edges, dtype=np.float64)
    # side="left" implements (-inf, e1], (e1, e2], ..., (ek, inf): a value
    # equal to an edge belongs to the bin BELOW it. This matters for
    # near-constant and indicator features, where a decile edge lands
    # exactly on the dominant value — side="right" would merge both sides
    # of the indicator into one bin and blind the detector to it.
    idx = np.searchsorted(edges, np.asarray(samples, dtype=np.float64), side="left")
    return np.bincount(idx, minlength=len(edges) + 1).astype(np.float64)


def psi(expected_probs: list[float], observed_counts: np.ndarray) -> float:
    """Population Stability Index of observed counts vs. expected probabilities.

    Expected probabilities get eps-smoothing (a zero-probability baseline
    bin hit by live data is a genuine novelty signal and should score
    hot); observed counts get Jeffreys smoothing (an empty bin in a small
    window is expected sampling noise and should not).
    """

    e = _smooth(np.asarray(expected_probs, dtype=np.float64))
    total = observed_counts.sum()
    if total == 0:
        return 0.0
    o = _jeffreys(observed_counts)
    return float(np.sum((o - e) * np.log(o / e)))


def jensen_shannon(p: list[float] | np.ndarray, q: list[float] | np.ndarray) -> float:
    """Jensen–Shannon divergence, base 2, in [0, 1]."""

    a = _smooth(np.asarray(p, dtype=np.float64))
    b = _smooth(np.asarray(q, dtype=np.float64))
    m = 0.5 * (a + b)
    kl_am = float(np.sum(a * np.log2(a / m)))
    kl_bm = float(np.sum(b * np.log2(b / m)))
    return 0.5 * kl_am + 0.5 * kl_bm


def ks_statistic(samples: list[float], quantile_ps: list[float], quantile_vs: list[float]) -> float:
    """One-sample Kolmogorov–Smirnov statistic vs. a quantile-grid CDF.

    The baseline CDF is the monotone interpolation of stored quantiles
    ``(p_i, v_i)``. Returns sup |F_window − F_baseline| evaluated at the
    window's own sample points (where the ECDF jumps).
    """

    if not samples:
        return 0.0
    xs = np.sort(np.asarray(samples, dtype=np.float64))
    n = len(xs)
    ps = np.asarray(quantile_ps, dtype=np.float64)
    vs = np.asarray(quantile_vs, dtype=np.float64)
    # D+ compares the ECDF's upper step against F at each point; D- must
    # compare the lower step against F's LEFT limit — behavioral features
    # carry point masses (indicators, constants), and using F(x) instead
    # of F(x^-) at an atom overstates D- to 1.0 for a perfectly matching
    # window. np.interp over a quantile grid with repeated values is
    # right-continuous, so the left limit is F just below x.
    f_hi = np.interp(xs, vs, ps, left=0.0, right=1.0)
    f_left = np.interp(np.nextafter(xs, -np.inf), vs, ps, left=0.0, right=1.0)
    ecdf_hi = np.arange(1, n + 1) / n
    ecdf_lo = np.arange(0, n) / n
    d_plus = float(np.max(ecdf_hi - f_hi))
    d_minus = float(np.max(f_left - ecdf_lo))
    return max(0.0, d_plus, d_minus)


def ks_pvalue(statistic: float, n: int) -> float:
    """Asymptotic Kolmogorov p-value for a one-sample KS statistic."""

    if n <= 0 or statistic <= 0:
        return 1.0
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * statistic
    total = 0.0
    for k in range(1, 101):
        term = 2.0 * (-1) ** (k - 1) * math.exp(-2.0 * (lam**2) * (k**2))
        total += term
        if abs(term) < 1e-10:
            break
    return float(min(1.0, max(0.0, total)))


def normalized_wasserstein(
    samples: list[float],
    quantile_ps: list[float],
    quantile_vs: list[float],
) -> float:
    """Wasserstein-1 between window and baseline quantile functions, / baseline IQR.

    Scale-free: 0.5 means the typical value moved by half an
    interquartile range. Degenerate baselines (IQR 0) fall back to the
    baseline std embedded in the quantile spread, then to 1.0.
    """

    if not samples:
        return 0.0
    ps = np.asarray(quantile_ps, dtype=np.float64)
    vs = np.asarray(quantile_vs, dtype=np.float64)
    xs = np.asarray(samples, dtype=np.float64)
    window_q = np.quantile(xs, ps)
    w1 = float(np.mean(np.abs(window_q - vs)))
    iqr = float(np.interp(0.75, ps, vs) - np.interp(0.25, ps, vs))
    scale = iqr if iqr > 0 else float(vs[-1] - vs[0])
    return w1 / scale if scale > 0 else (0.0 if w1 == 0 else float("inf"))


def categorical_alignment(
    baseline_probs: dict[str, float],
    observed: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Align a baseline distribution and observed counts over the category union."""

    categories = sorted(set(baseline_probs) | set(observed))
    e = np.asarray([baseline_probs.get(c, 0.0) for c in categories], dtype=np.float64)
    o = np.asarray([float(observed.get(c, 0)) for c in categories], dtype=np.float64)
    return e, o


def categorical_psi(baseline_probs: dict[str, float], observed: dict[str, int]) -> float:
    e, o = categorical_alignment(baseline_probs, observed)
    return psi(list(e), o)


def categorical_jsd(baseline_probs: dict[str, float], observed: dict[str, int]) -> float:
    e, o = categorical_alignment(baseline_probs, observed)
    total = o.sum()
    if total == 0:
        return 0.0
    return jensen_shannon(e, o / total)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """1 - cosine similarity, in [0, 2].

    Cosine similarity is undefined when either vector has zero norm (a
    degenerate signature — e.g. an all-empty-response window). Treating
    that as "distance 0" would report a collapsed signature as identical
    to the baseline, which is the opposite of what a drift detector
    should do. Only two zero vectors are genuinely indistinguishable
    (distance 0); a zero vector against a non-degenerate baseline is
    reported as maximally anomalous.
    """

    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 and nb == 0:
        return 0.0
    if na == 0 or nb == 0:
        return 2.0
    return float(1.0 - np.dot(a, b) / (na * nb))


__all__ = [
    "PSI_WATCH",
    "PSI_DRIFT",
    "SMOOTHING_EPS",
    "histogram_counts",
    "psi",
    "psi_null_critical",
    "chi2_quantile",
    "jensen_shannon",
    "ks_statistic",
    "ks_pvalue",
    "normalized_wasserstein",
    "categorical_psi",
    "categorical_jsd",
    "categorical_alignment",
    "cosine_distance",
]
