"""P-squared against the exact quantile and against a fixed-size reservoir."""
import sys
import time

import numpy as np

from qsketch import P2Quantile, reservoir_quantile

rng = np.random.default_rng(0)
streams = {
    "uniform(0,1)": rng.random(50000),
    "normal(0,1)": rng.normal(size=50000),
    "exponential(2)": rng.exponential(scale=2.0, size=50000),
}

print("absolute error of the P-squared estimate against the exact quantile")
print(f"{'stream':<16}{'q=0.10':>10}{'q=0.50':>10}{'q=0.90':>10}{'q=0.99':>10}")
for name, data in streams.items():
    errors = []
    for q in (0.10, 0.50, 0.90, 0.99):
        est = P2Quantile(q)
        for value in data:
            est.add(value)
        errors.append(abs(est.estimate - np.quantile(data, q)))
    print(f"{name:<16}" + "".join(f"{e:>10.4f}" for e in errors))

print()
print("same streams, fixed-size reservoir of 500 values, absolute error")
print(f"{'stream':<16}{'q=0.10':>10}{'q=0.50':>10}{'q=0.90':>10}{'q=0.99':>10}")
for name, data in streams.items():
    errors = []
    for q in (0.10, 0.50, 0.90, 0.99):
        errors.append(abs(reservoir_quantile(data, q, size=500, seed=1) - np.quantile(data, q)))
    print(f"{name:<16}" + "".join(f"{e:>10.4f}" for e in errors))

print()
print("memory and speed")
data = streams["normal(0,1)"]
t0 = time.perf_counter()
est = P2Quantile(0.5)
for value in data:
    est.add(value)
elapsed = time.perf_counter() - t0
print(f"  P-squared: {elapsed * 1000:.0f} ms for {len(data)} values, "
      f"{sys.getsizeof(est.heights) + sys.getsizeof(est.positions)} bytes of marker state")
t0 = time.perf_counter()
np.quantile(data, 0.5)
print(f"  exact:     {(time.perf_counter() - t0) * 1000:.0f} ms, but it needs the whole array in memory")
