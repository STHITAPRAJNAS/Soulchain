"""Statistical drift detector properties."""

import numpy as np
import pytest

from soulchain.drift import (
    CusumDetector,
    PageHinkleyDetector,
    categorical_psi,
    cosine_distance,
    histogram_counts,
    jensen_shannon,
    ks_pvalue,
    ks_statistic,
    normalized_wasserstein,
    psi,
)

RNG = np.random.default_rng(42)


def make_baseline(samples):
    arr = np.asarray(samples, dtype=np.float64)
    ps = list(np.linspace(0, 1, 21))
    vs = [float(v) for v in np.quantile(arr, ps)]
    edges = sorted(set(float(v) for v in np.quantile(arr, np.linspace(0.1, 0.9, 9))))
    counts = histogram_counts(samples, edges)
    probs = list(counts / counts.sum())
    return ps, vs, edges, probs


class TestPSI:
    def test_identical_distribution_near_zero(self):
        base = list(RNG.normal(10, 2, 2000))
        _, _, edges, probs = make_baseline(base)
        window = list(RNG.normal(10, 2, 200))
        assert psi(probs, histogram_counts(window, edges)) < 0.1

    def test_shifted_distribution_flagged(self):
        base = list(RNG.normal(10, 2, 2000))
        _, _, edges, probs = make_baseline(base)
        window = list(RNG.normal(14, 2, 200))
        assert psi(probs, histogram_counts(window, edges)) > 0.25

    def test_empty_window_is_zero(self):
        assert psi([0.5, 0.5], np.zeros(2)) == 0.0

    def test_categorical_new_symbol_detected(self):
        baseline = {"search": 0.6, "fetch": 0.4}
        drifted = {"search": 30, "fetch": 20, "exfiltrate": 50}
        assert categorical_psi(baseline, drifted) > 0.25
        aligned = {"search": 61, "fetch": 39}
        assert categorical_psi(baseline, aligned) < 0.1


class TestJSD:
    def test_bounds(self):
        assert jensen_shannon([1, 0], [0, 1]) == pytest.approx(1.0, abs=0.01)
        assert jensen_shannon([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=0.01)


class TestKS:
    def test_same_distribution_small_statistic(self):
        base = list(RNG.normal(0, 1, 5000))
        ps, vs, _, _ = make_baseline(base)
        window = list(RNG.normal(0, 1, 300))
        stat = ks_statistic(window, ps, vs)
        assert stat < 0.15
        assert ks_pvalue(stat, len(window)) > 0.01

    def test_shifted_distribution_large_statistic(self):
        base = list(RNG.normal(0, 1, 5000))
        ps, vs, _, _ = make_baseline(base)
        window = list(RNG.normal(1.5, 1, 300))
        stat = ks_statistic(window, ps, vs)
        assert stat > 0.4
        assert ks_pvalue(stat, len(window)) < 1e-6

    def test_point_mass_feature_matching_window_scores_zero(self):
        # A constant baseline feature (e.g. an indicator that never fired
        # during enrollment) must not saturate KS for a matching window.
        ps, vs, _, _ = make_baseline([0.0] * 1000)
        assert ks_statistic([0.0] * 50, ps, vs) == 0.0
        assert ks_statistic([1.0] * 50, ps, vs) == 1.0

    def test_binary_feature_shift_detected(self):
        base = [1.0] * 100 + [0.0] * 900
        ps, vs, _, _ = make_baseline(base)
        assert ks_statistic([0.0] * 45 + [1.0] * 5, ps, vs) < 0.15
        assert ks_statistic([0.0] * 20 + [1.0] * 30, ps, vs) > 0.4


class TestWasserstein:
    def test_scale_free_shift(self):
        base = list(RNG.normal(100, 10, 5000))
        ps, vs, _, _ = make_baseline(base)
        same = normalized_wasserstein(list(RNG.normal(100, 10, 300)), ps, vs)
        shifted = normalized_wasserstein(list(RNG.normal(115, 10, 300)), ps, vs)
        assert same < 0.2
        assert shifted > 0.8  # 1.5 sigma ≈ 1.1 IQR


class TestCosineDistance:
    def test_identical_vectors_zero_distance(self):
        v = np.array([1.0, 2.0, 3.0])
        assert cosine_distance(v, v) == pytest.approx(0.0, abs=1e-9)

    def test_both_zero_vectors_is_not_drift(self):
        z = np.zeros(4)
        assert cosine_distance(z, z) == 0.0

    def test_one_zero_vector_is_maximal_drift_not_zero(self):
        # A collapsed live-window signature (e.g. an all-empty-response
        # window) compared against a real baseline centroid must NOT be
        # reported as identical — that would hide the collapse from the
        # semantic drift channel entirely.
        baseline = np.array([1.0, 0.0, 0.0])
        assert cosine_distance(np.zeros(3), baseline) == 2.0
        assert cosine_distance(baseline, np.zeros(3)) == 2.0


class TestSequential:
    def test_cusum_quiet_under_null(self):
        detector = CusumDetector()
        rng = np.random.default_rng(1)
        assert not any(detector.update(float(z)).alarmed for z in rng.normal(0, 1, 200))

    def test_cusum_alarms_on_small_persistent_shift(self):
        detector = CusumDetector()
        rng = np.random.default_rng(2)
        fired_at = None
        for i, z in enumerate(rng.normal(1.0, 1.0, 100)):
            if detector.update(float(z)).alarmed:
                fired_at = i
                break
        assert fired_at is not None and fired_at < 40

    def test_page_hinkley_alarms_on_mean_increase(self):
        detector = PageHinkleyDetector(delta=0.1, threshold=8.0)
        rng = np.random.default_rng(3)
        stream = list(rng.normal(0, 1, 100)) + list(rng.normal(2.0, 1, 60))
        alarms = [i for i, v in enumerate(stream) if detector.update(float(v)).alarmed]
        assert alarms and alarms[0] > 100
