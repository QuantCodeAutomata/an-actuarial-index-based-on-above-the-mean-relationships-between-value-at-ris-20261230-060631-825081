"""Numerical theta-index, its properties and the identities of paper Section 3."""

from typing import Callable

import numpy as np
from scipy import integrate, optimize, stats

from src import config


def _quad(func: Callable[[float], float], a: float, b: float) -> float:
    value, _ = integrate.quad(
        func, a, b, epsabs=0.0, epsrel=config.QUAD_RTOL, limit=config.QUAD_LIMIT
    )
    return value


def stop_loss(model: stats.rv_continuous, d: float) -> float:
    """E[(X - d)_+] as the integral of the survival function above d."""
    upper = model.support()[1]
    return _quad(model.sf, d, upper)


def theta_numeric(model: stats.rv_continuous, p: float) -> float:
    """theta_p = E[(X - VaR_p)_+] / (VaR_p - E[X]) without closed forms."""
    var = model.ppf(p)
    excess = var - model.mean()
    if excess <= 0:
        raise ValueError(f"p={p} is outside D_X^+")
    return stop_loss(model, var) / excess


def expected_shortfall(model: stats.rv_continuous, p: float) -> float:
    """ES_p = (1 - p)^-1 times the integral of the quantile function over (p, 1)."""
    return _quad(model.ppf, p, 1.0) / (1.0 - p)


def theta_from_es(model: stats.rv_continuous, p: float) -> float:
    """theta_p = (1 - p)(ES_p - VaR_p)/(VaR_p - E[X]) (paper Definition 1)."""
    var = model.ppf(p)
    return (1.0 - p) * (expected_shortfall(model, p) - var) / (var - model.mean())


def domain_lower_numeric(model: stats.rv_continuous) -> float:
    """Level at which VaR_p equals E[X], by root finding on the quantile function."""
    mean = model.mean()
    return optimize.brentq(lambda p: model.ppf(p) - mean, 1e-9, 1.0 - 1e-9, xtol=1e-13)


def theta_derivative_formula(model: stats.rv_continuous, p: float, theta: float) -> float:
    """d theta_p / dp = -(1 - p + theta_p) / ((VaR_p - E[X]) f(VaR_p)) (Proposition 4)."""
    var = model.ppf(p)
    return -(1.0 - p + theta) / ((var - model.mean()) * model.pdf(var))


def central_difference(func: Callable[[float], float], x: float, step: float) -> float:
    """Central finite difference of ``func`` at x."""
    return (func(x + step) - func(x - step)) / (2.0 * step)


def theta_transformed(model: stats.rv_continuous, transform: Callable[[float], float],
                      p: float) -> float:
    """theta_p(g(X)) of an increasing transformation g, through the quantiles of X."""
    def quantile(u: float) -> float:
        return transform(model.ppf(u))

    var = quantile(p)
    mean = _quad(quantile, 0.0, 1.0)
    if var <= mean:
        raise ValueError(f"p={p} is outside D_g(X)^+")
    return (_quad(quantile, p, 1.0) - (1.0 - p) * var) / (var - mean)


def es_ratio(model_x: stats.rv_continuous, model_y: stats.rv_continuous, p: float) -> float:
    """R_p(X, Y) = (ES_p(Y) - E[Y]) / (ES_p(X) - E[X]) (paper equation 10)."""
    centred = [expected_shortfall(m, p) - m.mean() for m in (model_x, model_y)]
    return centred[1] / centred[0]


def find_crossing(theta_x: Callable[[float], float], theta_y: Callable[[float], float],
                  low: float, high: float) -> float:
    """Level p* in (low, high) where the two theta profiles intersect."""
    return optimize.brentq(lambda p: theta_x(p) - theta_y(p), low, high, xtol=1e-12)


def theorem2_integral(theta: Callable[[float], float], p0: float, p: float) -> float:
    """Integral of theta_u / ((1 - u)(1 - u + theta_u)) over (p0, p)."""
    def integrand(u: float) -> float:
        value = theta(u)
        return value / ((1.0 - u) * (1.0 - u + value))

    return _quad(integrand, p0, p)


def theorem2_ratios(theta_p0: float, theta_p: float, p0: float, p: float,
                    integral: float) -> tuple[float, float]:
    """Right-hand sides of paper equations (7) and (8): ES and VaR growth ratios."""
    es_growth = np.exp(integral)
    var_growth = (1.0 + theta_p0 / (1.0 - p0)) / (1.0 + theta_p / (1.0 - p)) * es_growth
    return float(es_growth), float(var_growth)
