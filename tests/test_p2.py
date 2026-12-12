import numpy as np
import pytest

from qsketch import P2Quantile, reservoir_quantile


def test_fewer_than_five_values_fall_back_to_exact():
    est = P2Quantile(0.5)
    for value in (5.0, 1.0, 3.0):
        est.add(value)
    assert est.estimate == pytest.approx(3.0)


def test_constant_stream_is_exact():
    est = P2Quantile(0.9)
    for _ in range(100):
        est.add(7.0)
    assert est.estimate == pytest.approx(7.0)


def test_median_of_a_uniform_stream_is_close():
    rng = np.random.default_rng(0)
    data = rng.random(10000)
    est = P2Quantile(0.5)
    for value in data:
        est.add(value)
    assert abs(est.estimate - np.quantile(data, 0.5)) < 0.02


def test_upper_quantile_tracks_a_skewed_stream():
    rng = np.random.default_rng(1)
    data = rng.exponential(scale=2.0, size=20000)
    est = P2Quantile(0.9)
    for value in data:
        est.add(value)
    exact = np.quantile(data, 0.9)
    assert abs(est.estimate - exact) / exact < 0.05


def test_estimates_are_ordered_across_quantiles():
    rng = np.random.default_rng(2)
    data = rng.normal(size=5000)
    estimates = []
    for q in (0.1, 0.5, 0.9):
        est = P2Quantile(q)
        for value in data:
            est.add(value)
        estimates.append(est.estimate)
    assert estimates == sorted(estimates)


def test_estimate_never_leaves_the_observed_range():
    rng = np.random.default_rng(3)
    data = rng.normal(10.0, 3.0, size=2000)
    est = P2Quantile(0.25)
    for value in data:
        est.add(value)
    assert data.min() <= est.estimate <= data.max()


def test_reservoir_baseline_is_in_the_same_ballpark():
    rng = np.random.default_rng(4)
    data = rng.random(20000)
    exact = np.quantile(data, 0.5)
    assert abs(reservoir_quantile(data, 0.5, size=500, seed=1) - exact) < 0.05


def test_validation():
    with pytest.raises(ValueError):
        P2Quantile(0.0)
    with pytest.raises(ValueError):
        P2Quantile(1.0)
    with pytest.raises(ValueError):
        P2Quantile(0.5).estimate
    with pytest.raises(ValueError):
        reservoir_quantile([1, 2, 3], 0.5, size=0)
    with pytest.raises(ValueError):
        reservoir_quantile([1, 2, 3], 1.5)
