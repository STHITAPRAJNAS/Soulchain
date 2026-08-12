"""Sequential change detectors over the per-window drift score stream.

Distributional distances answer "is this window unusual?"; sequential
detectors answer "has the process changed?" by accumulating small,
persistent deviations that no single window would flag. This is what
catches slow drift — the failure mode that windowed thresholds and
self-referential baselines both miss.

Both detectors consume *standardized* scores (mean 0, std 1 under the
baseline, using the calibration stored in the certificate).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SequentialState:
    statistic: float
    alarmed: bool


class CusumDetector:
    """One-sided upper CUSUM (Page, 1954).

    ``S_t = max(0, S_{t-1} + (z_t - k))``; alarm when ``S_t > h``.
    Defaults k=0.5, h=5.0 — the textbook operating point tuned to detect
    a one-sigma shift with an in-control average run length of a few
    hundred windows.
    """

    def __init__(self, k: float = 0.5, h: float = 5.0):
        self.k = k
        self.h = h
        self.statistic = 0.0

    def update(self, z: float) -> SequentialState:
        self.statistic = max(0.0, self.statistic + (z - self.k))
        return SequentialState(statistic=self.statistic, alarmed=self.statistic > self.h)

    def reset(self) -> None:
        self.statistic = 0.0


class PageHinkleyDetector:
    """Page–Hinkley test for an increase in the mean of a score stream."""

    def __init__(self, delta: float = 0.05, threshold: float = 5.0):
        self.delta = delta
        self.threshold = threshold
        self._cumulative = 0.0
        self._minimum = 0.0
        self._count = 0
        self._mean = 0.0

    def update(self, value: float) -> SequentialState:
        self._count += 1
        self._mean += (value - self._mean) / self._count
        self._cumulative += value - self._mean - self.delta
        self._minimum = min(self._minimum, self._cumulative)
        stat = self._cumulative - self._minimum
        return SequentialState(statistic=stat, alarmed=stat > self.threshold)

    def reset(self) -> None:
        self._cumulative = 0.0
        self._minimum = 0.0
        self._count = 0
        self._mean = 0.0


__all__ = ["CusumDetector", "PageHinkleyDetector", "SequentialState"]
