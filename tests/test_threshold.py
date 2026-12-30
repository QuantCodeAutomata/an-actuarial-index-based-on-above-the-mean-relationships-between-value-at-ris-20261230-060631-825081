"""Threshold representation, ratio bounds and curvature regimes (paper Section 5)."""

import numpy as np
import pytest

from data import generate_synthetic
from src import distributions, theta, threshold

BETA = 1.0


@pytest.mark.parametrize("alpha", [0.5, -0.25])
def test_gpd_threshold_theta_equals_level_theta(alpha: float) -> None:
    model = distributions.gpd_model(alpha, BETA)
    assert model.mean() == pytest.approx(BETA)
    p = 0.95
    u = distributions.gpd_quantile(p, alpha, BETA)
    assert u == pytest.approx(model.ppf(p))
    value = threshold.theta_at_threshold(model.sf(u), alpha * u + BETA, u, BETA)
    assert value == pytest.approx(theta.theta_numeric(model, p), rel=1e-7)
    # Paper equation (12).
    assert value == pytest.approx((1 - p) * (alpha * u + BETA) / (u - BETA))


def test_decay_rate_matches_numerical_derivative() -> None:
    model = distributions.gpd_model(0.5, BETA)
    u = 5.0

    def log_theta(v: float) -> float:
        return np.log(threshold.theta_at_threshold(model.sf(v), 0.5 * v + BETA, v, BETA))

    numeric = theta.central_difference(log_theta, u, 1e-5)
    assert numeric == pytest.approx(threshold.decay_rate(0.5 * u + BETA, u, BETA), rel=1e-7)
    assert numeric < 0


@pytest.mark.parametrize("alpha", [0.5, -0.25])
def test_ratio_integral_lies_within_bounds(alpha: float) -> None:
    model = distributions.gpd_model(alpha, BETA)
    u1, u2 = model.ppf([0.90, 0.97])

    def mean_excess(u: float) -> float:
        return alpha * u + BETA

    exact = (threshold.theta_at_threshold(model.sf(u1), mean_excess(u1), u1, BETA)
             / threshold.theta_at_threshold(model.sf(u2), mean_excess(u2), u2, BETA))
    assert threshold.ratio_integral(mean_excess, BETA, u1, u2) == pytest.approx(exact)
    values = sorted([mean_excess(u1), mean_excess(u2)])
    lower, upper = threshold.ratio_bounds(u1, u2, BETA, *values)
    assert lower <= exact <= upper


def test_ratio_bounds_reject_invalid_interval() -> None:
    with pytest.raises(ValueError):
        threshold.ratio_bounds(0.5, 2.0, 1.0, 1.0, 2.0)


@pytest.mark.parametrize("alpha,regime", [(0.5, "increasing"), (-0.5, "decreasing"),
                                          (0.0, "transition")])
def test_curvature_classifies_regimes(alpha: float, regime: str) -> None:
    u = np.array([1.2, 1.5, 1.8])
    curvature = threshold.curvature(alpha * u + BETA, np.full(3, alpha), u, BETA)
    labels = threshold.classify_regime(curvature, u, BETA, 1e-6)
    assert list(labels) == [regime] * 3


def test_empirical_tail_and_mean_excess_range() -> None:
    sample = np.array([1.0, 2.0, 4.0, 7.0])
    tail = threshold.empirical_tail(sample, np.array([2.0, 7.0]))
    assert tail["count"].tolist() == [2, 0]
    assert tail["mean_excess"][0] == pytest.approx(3.5)
    assert np.isnan(tail["mean_excess"][1])
    smallest, largest = threshold.mean_excess_range(sample, 1.5, 4.5)
    grid = np.linspace(1.5, 4.5, 3001)
    values = threshold.empirical_tail(sample, grid)["mean_excess"]
    assert smallest <= values.min() + 1e-9 and largest >= values.max() - 1e-9
    assert largest == pytest.approx(values.max(), abs=2e-3)
    with pytest.raises(ValueError):
        threshold.mean_excess_range(sample, 1.5, 8.0)


def test_empirical_ratios_obey_bounds_exactly() -> None:
    sample = generate_synthetic.gpd_sample(np.random.default_rng(6), 0.25, BETA, 20_000)
    mu = sample.mean()
    u = np.quantile(sample, [0.90, 0.97])
    tail = threshold.empirical_tail(sample, u)
    values = threshold.theta_at_threshold(tail["survival"], tail["mean_excess"], u, mu)
    smallest, largest = threshold.mean_excess_range(sample, *u)
    lower, upper = threshold.ratio_bounds(*u, mu, smallest, largest)
    assert lower <= values[0] / values[1] <= upper


def test_gpd_fit_recovers_affine_mean_excess() -> None:
    sample = generate_synthetic.gpd_sample(np.random.default_rng(7), 0.25, BETA, 200_000)
    curves = threshold.gpd_curves(sample, np.array([2.0]), sample.mean())
    assert curves["mean_excess"][0] == pytest.approx(0.25 * 2.0 + BETA, rel=0.05)
    with pytest.raises(ValueError):
        threshold.fit_gpd(sample, sample.max())


def test_smoothed_derivatives_of_a_quadratic() -> None:
    x = np.arange(0.0, 10.0, 0.1)
    first, second = threshold.smoothed_derivatives(x**2, 0.1, 2.0)
    assert first == pytest.approx(2 * x, abs=1e-8)
    assert second == pytest.approx(np.full(x.size, 2.0), abs=1e-6)
    with pytest.raises(ValueError):
        threshold.smoothed_derivatives(x[:5], 0.1, 2.0)


def test_single_gpd_fit_curves_follow_threshold_stability() -> None:
    sample = generate_synthetic.gpd_sample(np.random.default_rng(5), 0.25, 1.0, 100_000)
    curves = threshold.gpd_single_fit_curves(sample, np.array([3.0, 6.0]), sample.mean(), 2.0)
    np.testing.assert_allclose(curves["mean_excess"], 0.25 * np.array([3.0, 6.0]) + 1.0,
                               rtol=0.1)
    assert np.all(curves["decay"] < 0)
    assert np.all(curves["curvature"] > (np.array([3.0, 6.0]) - sample.mean()) ** -2.0)
