"""Parametric theta-index formulas and properties (paper Sections 3 and 6)."""

import numpy as np
import pytest

from src import distributions, theta

LEVELS = (0.90, 0.95, 0.99)
MODELS = distributions.table1_models()


@pytest.mark.parametrize("label,family,shape", MODELS, ids=[m[0] for m in MODELS])
def test_closed_form_matches_definition(label: str, family: str, shape: float | None) -> None:
    model = distributions.make_model(family, shape)
    for p in LEVELS:
        closed = distributions.theta_closed_form(family, p, shape)
        assert closed == pytest.approx(theta.theta_numeric(model, p), rel=1e-6)
        assert closed == pytest.approx(theta.theta_from_es(model, p), rel=1e-5)


@pytest.mark.parametrize("label,family,shape", MODELS, ids=[m[0] for m in MODELS])
def test_domain_lower_end_is_where_var_equals_mean(label: str, family: str,
                                                   shape: float | None) -> None:
    model = distributions.make_model(family, shape)
    lower = distributions.domain_lower(family, shape)
    assert model.ppf(lower) == pytest.approx(model.mean(), abs=1e-7)
    with pytest.raises(ValueError):
        distributions.theta_closed_form(family, lower - 1e-3, shape)


@pytest.mark.parametrize("family,shape,p,expected", [
    ("exponential", None, 0.90, 0.0767),
    ("normal", None, 0.90, 0.0369),
    ("uniform", None, 0.90, 0.0125),
    ("student", 2.0, 0.90, 0.1250),
    ("lognormal", 1.0, 0.90, 0.1440),
    ("weibull", 0.75, 0.90, 0.1064),
    ("gamma", 0.25, 0.90, 0.1422),
    ("gev", 0.2, 0.90, 0.0998),
    ("pareto", 1.5, 0.90, 0.5655),
])
def test_table1_reference_values(family: str, shape: float | None, p: float,
                                 expected: float) -> None:
    # Table 1 truncates rather than rounds some entries, hence one unit of the fourth decimal.
    assert distributions.theta_closed_form(family, p, shape) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("family,shape", [
    ("exponential", None), ("student", 4.0), ("gev", 0.0), ("gev", -1.0), ("pareto", 2.0),
])
def test_theta_decreases_with_derivative_of_proposition4(family: str,
                                                         shape: float | None) -> None:
    model = distributions.make_model(family, shape)
    lower = distributions.domain_lower(family, shape)
    grid = np.linspace(lower + 0.02, 0.995, 25)
    values = [distributions.theta_closed_form(family, p, shape) for p in grid]
    assert np.all(np.diff(values) < 0)
    p = 0.95
    step = 1e-5
    numeric = theta.central_difference(
        lambda u: distributions.theta_closed_form(family, u, shape), p, step)
    formula = theta.theta_derivative_formula(
        model, p, distributions.theta_closed_form(family, p, shape))
    assert numeric == pytest.approx(formula, rel=1e-5)
    assert formula < 0


def test_location_scale_invariance() -> None:
    base = distributions.make_model("gamma", 2.0)
    moved = distributions.make_model("gamma", 2.0, loc=3.0, scale=2.5)
    assert theta.theta_numeric(moved, 0.95) == pytest.approx(
        theta.theta_numeric(base, 0.95), rel=1e-8)


def test_convex_transform_raises_and_concave_lowers_theta() -> None:
    model = distributions.make_model("gamma", 2.0, scale=0.25)
    base = theta.theta_numeric(model, 0.95)
    assert theta.theta_transformed(model, np.square, 0.95) > base
    assert theta.theta_transformed(model, np.sqrt, 0.95) < base
    assert theta.theta_transformed(model, lambda x: x, 0.95) == pytest.approx(base, rel=1e-7)


def test_heavier_tail_raises_theta_within_family() -> None:
    assert (distributions.theta_closed_form("pareto", 0.95, 1.5)
            > distributions.theta_closed_form("pareto", 0.95, 4.0))
    assert (distributions.theta_closed_form("student", 0.95, 2.0)
            > distributions.theta_closed_form("student", 0.95, 20.0))


def test_ordering_reversal_and_ratio_maximum_at_crossing() -> None:
    t2 = distributions.make_model("student", 2.0)
    ln1 = distributions.make_model("lognormal", 1.0)
    crossing = theta.find_crossing(
        lambda p: distributions.theta_closed_form("student", p, 2.0),
        lambda p: distributions.theta_closed_form("lognormal", p, 1.0), 0.80, 0.99)
    assert crossing == pytest.approx(0.9259, abs=5e-4)
    peak = theta.es_ratio(t2, ln1, crossing)
    assert peak == pytest.approx(1.1293, abs=5e-4)
    assert theta.es_ratio(t2, ln1, 0.85) < peak > theta.es_ratio(t2, ln1, 0.97)


def test_ratio_increases_for_ordered_lognormals() -> None:
    low = distributions.make_model("lognormal", 0.5)
    high = distributions.make_model("lognormal", 1.0)
    ratios = [theta.es_ratio(low, high, p) for p in (0.80, 0.90, 0.95, 0.99)]
    assert np.all(np.diff(ratios) > 0)


@pytest.mark.parametrize("family,shape", [("lognormal", 1.0), ("pareto", 2.0)])
def test_theorem2_growth_ratios(family: str, shape: float) -> None:
    model = distributions.make_model(family, shape)
    p0, p = 0.90, 0.975

    def profile(u: float) -> float:
        return distributions.theta_closed_form(family, u, shape)

    es_growth, var_growth = theta.theorem2_ratios(
        profile(p0), profile(p), p0, p, theta.theorem2_integral(profile, p0, p))
    mean = model.mean()
    expected_es = ((theta.expected_shortfall(model, p) - mean)
                   / (theta.expected_shortfall(model, p0) - mean))
    assert es_growth == pytest.approx(expected_es, rel=1e-6)
    assert var_growth == pytest.approx(
        (model.ppf(p) - mean) / (model.ppf(p0) - mean), rel=1e-6)


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        distributions.make_model("student")
    with pytest.raises(ValueError):
        distributions.make_model("normal", scale=-1.0)
    with pytest.raises(ValueError):
        theta.theta_numeric(distributions.make_model("exponential"), 0.3)
    assert distributions.theta_gev(0.99, 1.2) == 0.0
