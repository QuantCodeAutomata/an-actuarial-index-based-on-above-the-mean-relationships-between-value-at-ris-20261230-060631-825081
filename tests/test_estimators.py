"""Plug-in estimator, kernel smoother and Hill estimator (paper Sections 3 and 7)."""

import numpy as np
import pytest

from data import generate_synthetic
from src import distributions, estimators


def test_plugin_on_hand_computed_sample() -> None:
    sample = np.arange(1.0, 11.0)
    # n(1-p) = 2: Q_n is the third largest value 8, the exceedances are 9 and 10.
    result = estimators.plugin_profile(sample, np.array([0.8]))
    assert result["var"][0] == 8.0
    assert result["es"][0] == pytest.approx(9.5)
    assert result["theta"][0] == pytest.approx(0.2 * 1.5 / (8.0 - 5.5))


def test_exceedance_rank_is_ceiling_without_rounding_noise() -> None:
    assert estimators.exceedance_rank(100, 0.95) == 5
    assert estimators.exceedance_rank(1000, 0.99) == 10
    assert estimators.exceedance_rank(150, 0.99) == 2


def test_plugin_is_invariant_to_location_and_scale() -> None:
    sample = generate_synthetic.iid_sample(np.random.default_rng(1), "exponential", None, 2000)
    assert estimators.theta_plugin(3.0 + 2.0 * sample, 0.95) == pytest.approx(
        estimators.theta_plugin(sample, 0.95))


def test_plugin_is_consistent() -> None:
    rng = np.random.default_rng(2)
    truth = distributions.theta_closed_form("lognormal", 0.95, 0.5)
    large = generate_synthetic.iid_sample(rng, "lognormal", 0.5, 2_000_000)
    assert estimators.theta_plugin(large, 0.95) == pytest.approx(truth, rel=0.02)


def test_plugin_is_nan_outside_empirical_domain() -> None:
    assert np.isnan(estimators.theta_plugin(np.arange(10.0), 0.2))
    assert np.isnan(estimators.theta_plugin(np.ones(10), 0.9))


@pytest.mark.parametrize("sample", [np.array([]), np.array([1.0]), np.array([1.0, np.nan])])
def test_plugin_rejects_degenerate_samples(sample: np.ndarray) -> None:
    with pytest.raises(ValueError):
        estimators.theta_plugin(sample, 0.9)


def test_kernel_smoother_preserves_constants_and_ignores_missing_values() -> None:
    levels = np.linspace(0.6, 0.99, 20)
    values = np.full(20, 0.3)
    values[-1] = np.nan
    smoothed = estimators.kernel_smooth(levels, values, levels,
                                        estimators.silverman_bandwidth(levels))
    assert smoothed == pytest.approx(np.full(20, 0.3))


def test_silverman_bandwidth_rule() -> None:
    levels = np.linspace(0.5, 0.9, 32)
    assert estimators.silverman_bandwidth(levels) == pytest.approx(
        1.06 * levels.std(ddof=1) / 2.0)


def test_hill_recovers_pareto_tail_index() -> None:
    sample = np.random.default_rng(3).pareto(1.5, 200_000) + 1.0
    gamma = estimators.hill_estimator(sample, np.array([5000]))
    assert 1.0 / gamma[0] == pytest.approx(1.5, rel=0.05)
    orders = np.array([100, 400])
    lower, upper = estimators.hill_normal_band(np.array([1.5, 1.5]), orders, 0.95)
    np.testing.assert_allclose(upper - lower, 2 * 1.5 * 1.959964 / np.sqrt(orders), rtol=1e-6)


def test_hill_rejects_nonpositive_values_and_bad_orders() -> None:
    with pytest.raises(ValueError):
        estimators.hill_estimator(np.array([-1.0, 2.0, 3.0]), np.array([1]))
    with pytest.raises(ValueError):
        estimators.hill_estimator(np.array([1.0, 2.0, 3.0]), np.array([3]))


def test_hill_kth_threshold_convention() -> None:
    sample = np.exp(np.array([0.0, 1.0, 2.0, 4.0]))
    orders = np.array([2])
    assert estimators.hill_estimator(sample, orders)[0] == pytest.approx(3.0 - 1.0)
    assert estimators.hill_estimator(sample, orders, True)[0] == pytest.approx(3.0 - 2.0)
