"""The P-squared algorithm: one quantile from a stream in constant memory.

Five markers track the minimum, the target quantile and the maximum. Each new
observation shifts the markers and adjusts the inner heights by a parabolic
prediction, so the estimate keeps up with the distribution without storing the data.
The demo measures the error against an exact sort.
"""
from __future__ import annotations

import numpy as np


class P2Quantile:
    def __init__(self, q: float = 0.5):
        if not 0.0 < q < 1.0:
            raise ValueError("q must be strictly between 0 and 1")
        self.q = q
        self.initial: list[float] = []
        self.heights = None
        self.positions = None
        self.desired = None
        self.count = 0

    # ---------- the five-marker setup ----------
    def _initialise(self, values):
        self.heights = list(values)
        self.positions = [1.0, 2.0, 3.0, 4.0, 5.0]
        q = self.q
        self.desired = [1.0, 1.0 + 2 * q, 1.0 + 4 * q, 3.0 + 2 * q, 5.0]

    def add(self, value: float) -> "P2Quantile":
        value = float(value)
        self.count += 1
        if self.heights is None:
            self.initial.append(value)
            if len(self.initial) == 5:
                self._initialise(sorted(self.initial))
                self.initial = []
            return self
        h = self.heights
        if value < h[0]:
            h[0] = value
            k = 0
        elif value >= h[4]:
            h[4] = value
            k = 3
        else:
            k = 3
            for i in range(1, 4):
                if value < h[i]:
                    k = i - 1
                    break
        for i in range(k + 1, 5):
            self.positions[i] += 1.0
        for i in range(5):
            self.desired[i] += [0.0, self.q / 2, self.q, (1 + self.q) / 2, 1.0][i]
        for i in (1, 2, 3):
            d = self.desired[i] - self.positions[i]
            if (d >= 1 and self.positions[i + 1] - self.positions[i] > 1) or \
               (d <= -1 and self.positions[i - 1] - self.positions[i] < -1):
                d = 1.0 if d > 0 else -1.0
                candidate = self._parabolic(i, d)
                if h[i - 1] < candidate < h[i + 1]:
                    h[i] = candidate
                else:
                    h[i] = self._linear(i, d)
                self.positions[i] += d
        return self

    def _parabolic(self, i: int, d: float) -> float:
        h, n = self.heights, self.positions
        term = d / (n[i + 1] - n[i - 1])
        return h[i] + term * ((n[i] - n[i - 1] + d) * (h[i + 1] - h[i]) / (n[i + 1] - n[i])
                              + (n[i + 1] - n[i] - d) * (h[i] - h[i - 1]) / (n[i] - n[i - 1]))

    def _linear(self, i: int, d: float) -> float:
        h, n = self.heights, self.positions
        j = i + 1 if d > 0 else i - 1
        return h[i] + d * (h[j] - h[i]) / (n[j] - n[i])

    @property
    def estimate(self) -> float:
        if self.heights is not None:
            return self.heights[2]
        if not self.initial:
            raise ValueError("no observations yet")
        return float(np.quantile(self.initial, self.q))

    def __repr__(self):
        return f"P2Quantile(q={self.q}, n={self.count})"


def reservoir_quantile(values, q: float, size: int = 1000, seed: int = 0) -> float:
    """Baseline: keep a uniform random sample of fixed size and take its quantile."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be strictly between 0 and 1")
    if size < 1:
        raise ValueError("size must be at least 1")
    rng = np.random.default_rng(seed)
    kept: list[float] = []
    for i, value in enumerate(values):
        if len(kept) < size:
            kept.append(float(value))
        else:
            j = int(rng.integers(0, i + 1))
            if j < size:
                kept[j] = float(value)
    return float(np.quantile(kept, q))
