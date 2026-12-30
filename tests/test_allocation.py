"""Euler risk contributions (paper Section 4)."""

import numpy as np
import pytest

from data import generate_synthetic
from src import allocation, lognormal_reference

SIGMAS = (0.3, 0.6, 1.0)
P = 0.95


@pytest.fixture(scope="module")
def reference() -> dict:
    return lognormal_reference.reference_contributions(SIGMAS, 0.5, P)


def test_reference_contributions_add_up(reference: dict) -> None:
    assert reference["var_j"].sum() == pytest.approx(reference["var"], rel=1e-6)
    assert reference["es_j"].sum() == pytest.approx(reference["es"], rel=1e-12)


def test_reference_agrees_with_simulation(reference: dict) -> None:
    x = generate_synthetic.lognormal_portfolio(np.random.default_rng(1), SIGMAS, 0.5, 400_000)
    ((var, es),) = allocation.tail_measures(x.sum(axis=1), (P,))
    assert var == pytest.approx(reference["var"], rel=0.01)
    assert es == pytest.approx(reference["es"], rel=0.01)


def test_fes_at_the_theta_index_equals_var(reference: dict) -> None:
    value = allocation.theta_index(reference["es"], reference["var"], reference["mean"], P)
    assert allocation.fes(reference["es"], reference["mean"], value, P) == pytest.approx(
        reference["var"])


def test_theta_contributions_sum_to_zero_and_recover_var(reference: dict) -> None:
    r = reference
    value = allocation.theta_index(r["es"], r["var"], r["mean"], P)
    parts = allocation.theta_contribution(value, r["es_j"], r["es"], r["var_j"], r["var"],
                                          r["mean_j"], r["mean"])
    directional = allocation.theta_contribution_directional(
        r["es_j"], r["es"], r["var_j"], r["var"], r["mean_j"], r["mean"], P)
    assert parts == pytest.approx(directional)
    assert parts.sum() == pytest.approx(0.0, abs=1e-8)
    recovered = allocation.var_contribution(r["es_j"], r["mean_j"], parts, value, r["var"],
                                            r["mean"], P)
    assert recovered == pytest.approx(r["var_j"], rel=1e-6)


def test_sign_of_theta_contribution_follows_remark6(reference: dict) -> None:
    r = reference
    value = allocation.theta_index(r["es"], r["var"], r["mean"], P)
    parts = allocation.theta_contribution(value, r["es_j"], r["es"], r["var_j"], r["var"],
                                          r["mean_j"], r["mean"])
    assert np.all(r["var_j"] > r["mean_j"])
    standalone = allocation.standalone_theta(r["es_j"], r["var_j"], r["mean_j"], P)
    assert np.array_equal(parts > 0, standalone > value)


def test_bound_chain_of_proposition10(reference: dict) -> None:
    alone = lognormal_reference.standalone_measures(SIGMAS, P)
    value = allocation.theta_index(reference["es"], reference["var"], reference["mean"], P)
    middle = allocation.fes(alone["es"], alone["mean"], value, P).sum()
    assert reference["var"] < middle < alone["es"].sum()


def test_tail_measures_on_small_sample() -> None:
    aggregate = np.arange(1.0, 11.0)
    ((var, es),) = allocation.tail_measures(aggregate, (0.8,))
    assert (var, es) == (8.0, 9.0)
    components = np.column_stack([aggregate * 0.25, aggregate * 0.75])
    contributions = allocation.es_contributions(components, aggregate, var)
    assert contributions == pytest.approx([0.25 * es, 0.75 * es])
    with pytest.raises(ValueError):
        allocation.tail_measures(aggregate, (0.01,))


def test_kernel_contributions_add_up_near_var() -> None:
    x = generate_synthetic.lognormal_portfolio(np.random.default_rng(5), SIGMAS, 0.0, 100_000)
    aggregate = x.sum(axis=1)
    ((var, _),) = allocation.tail_measures(aggregate, (P,))
    parts = allocation.var_contributions_kernel(x, aggregate, var, 0.01 * var, 5.0)
    assert parts.sum() == pytest.approx(var, rel=1e-10)
    comonotone = np.column_stack([0.25 * aggregate, 0.75 * aggregate])
    split = allocation.var_contributions_kernel(comonotone, aggregate, var, 0.01 * var, 5.0)
    assert split == pytest.approx([0.25 * var, 0.75 * var], rel=1e-10)
    with pytest.raises(ValueError):
        allocation.var_contributions_kernel(x, aggregate, var, 0.0, 5.0)


def test_outside_domain_is_rejected() -> None:
    with pytest.raises(ValueError):
        allocation.theta_index(2.0, 1.0, 1.5, 0.6)
    with pytest.raises(ValueError):
        generate_synthetic.lognormal_portfolio(np.random.default_rng(0), SIGMAS, -0.9, 10)
