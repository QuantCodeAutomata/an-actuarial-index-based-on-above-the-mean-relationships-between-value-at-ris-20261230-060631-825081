"""Parametric loss models of paper Section 6 and their theta-index formulas."""

from typing import Callable

import numpy as np
from scipy import integrate, special, stats

from src import config


def _quad(func: Callable[[float], float], a: float, b: float) -> float:
    """Adaptive quadrature with the configured tolerance."""
    value, _ = integrate.quad(
        func, a, b, epsabs=0.0, epsrel=config.QUAD_RTOL, limit=config.QUAD_LIMIT
    )
    return value


def make_model(family: str, shape: float | None = None, loc: float = 0.0,
               scale: float = 1.0) -> stats.rv_continuous:
    """Frozen scipy distribution of a loss family in the parameterisation of Section 6.

    ``shape`` is nu, sigma, alpha or xi. ``loc`` and ``scale`` apply the affine
    map ``scale * X + loc`` to the standard model of the family.
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    if family == "uniform":
        a, b = config.UNIFORM_SUPPORT
        return stats.uniform(loc=loc + scale * a, scale=scale * (b - a))
    if family == "normal":
        mu, sigma = config.NORMAL_PARAMS
        return stats.norm(loc=loc + scale * mu, scale=scale * sigma)
    if family == "exponential":
        return stats.expon(loc=loc, scale=scale / config.EXPONENTIAL_RATE)
    if shape is None:
        raise ValueError(f"family {family!r} needs a shape parameter")
    if family == "student":
        return stats.t(df=shape, loc=loc, scale=scale)
    if family == "lognormal":
        return stats.lognorm(s=shape, loc=loc, scale=scale)
    if family == "gamma":
        return stats.gamma(a=shape, loc=loc, scale=scale)
    if family == "weibull":
        return stats.weibull_min(c=shape, loc=loc, scale=scale)
    if family == "pareto":
        return stats.lomax(c=shape, loc=loc, scale=scale)
    if family == "gev":
        return stats.genextreme(c=-shape, loc=loc, scale=scale)  # scipy c = -xi
    raise ValueError(f"unknown family {family!r}")


def gpd_quantile(p: np.ndarray | float, alpha: float, beta: float) -> np.ndarray | float:
    """VaR_p = (beta / alpha)((1 - p)^(-alpha/(alpha+1)) - 1) of GP(alpha, beta)."""
    if alpha == 0.0 or alpha <= -1.0 or beta <= 0:
        raise ValueError("GP(alpha, beta) needs alpha > -1, alpha != 0 and beta > 0")
    return beta / alpha * np.expm1(-alpha / (alpha + 1.0) * np.log1p(-np.asarray(p)))


def gpd_model(alpha: float, beta: float) -> stats.rv_continuous:
    """GP(alpha, beta) with mean excess alpha x + beta as a scipy genpareto.

    Matching the mean excess (scale + c u)/(1 - c) gives c = alpha/(1 + alpha)
    and scale = beta/(1 + alpha).
    """
    if alpha <= -1.0 or beta <= 0:
        raise ValueError("GP(alpha, beta) needs alpha > -1 and beta > 0")
    return stats.genpareto(c=alpha / (1.0 + alpha), scale=beta / (1.0 + alpha))


def domain_lower(family: str, shape: float | None = None) -> float:
    """Lower end of D_X^+ = {p : VaR_p(X) > E[X]} (paper Examples 1-9)."""
    if family in ("uniform", "normal", "student"):
        return 0.5
    if family == "exponential":
        return 1.0 - np.exp(-1.0)
    if family == "lognormal":
        return float(stats.norm.cdf(shape / 2.0))
    if family == "gamma":
        return float(special.gammainc(shape, shape))
    if family == "weibull":
        return float(-np.expm1(-special.gamma(1.0 + 1.0 / shape) ** shape))
    if family == "pareto":
        return 1.0 - ((shape - 1.0) / shape) ** shape
    if family == "gev":
        if shape == 0.0:
            return float(np.exp(-np.exp(-np.euler_gamma)))
        return float(np.exp(-special.gamma(1.0 - shape) ** (-1.0 / shape)))
    raise ValueError(f"unknown family {family!r}")


def log_integral(p: float) -> float:
    """li(p) = Ei(log p) for p in (0, 1)."""
    return float(special.expi(np.log(p)))


def theta_uniform(p: float, shape: float | None = None) -> float:
    """Paper Example 1."""
    return (1.0 - p) ** 2 / (2.0 * p - 1.0)


def theta_normal(p: float, shape: float | None = None) -> float:
    """Paper Example 2."""
    z = stats.norm.ppf(p)
    return stats.norm.pdf(z) / z - (1.0 - p)


def theta_exponential(p: float, shape: float | None = None) -> float:
    """Paper Example 3."""
    return -(1.0 - p) / (np.log1p(-p) + 1.0)


def theta_student(p: float, shape: float) -> float:
    """Paper Example 4 (nu = shape)."""
    t = stats.t.ppf(p, shape)
    return stats.t.pdf(t, shape) * (shape + t**2) / ((shape - 1.0) * t) - (1.0 - p)


def theta_lognormal(p: float, shape: float) -> float:
    """Paper Example 5 (sigma = shape)."""
    z = stats.norm.ppf(p)
    mean = np.exp(shape**2 / 2.0)
    var = np.exp(shape * z)
    return (mean * stats.norm.sf(z - shape) - (1.0 - p) * var) / (var - mean)


def theta_gamma(p: float, shape: float) -> float:
    """Paper Example 6, semi-closed form (alpha = shape)."""
    var = special.gammaincinv(shape, p)
    tail = _quad(lambda s: special.gammaincinv(shape, s), p, 1.0)
    return (tail - (1.0 - p) * var) / (var - shape)


def theta_weibull(p: float, shape: float) -> float:
    """Paper Example 7 with the standard CDF 1 - exp(-x^alpha).

    The factor (1 - p) of the second numerator term follows from the
    definition of the index.
    """
    var = (-np.log1p(-p)) ** (1.0 / shape)
    tail = _quad(lambda s: (-np.log1p(-s)) ** (1.0 / shape), p, 1.0)
    return (tail - (1.0 - p) * var) / (var - special.gamma(1.0 + 1.0 / shape))


def theta_pareto(p: float, shape: float) -> float:
    """Paper Example 8 (alpha = shape > 1)."""
    return (1.0 - p) / ((shape - 1.0) - shape * (1.0 - p) ** (1.0 / shape))


def theta_gev(p: float, shape: float) -> float:
    """Paper Example 9 (xi = shape); zero for xi >= 1."""
    if shape >= 1.0:
        return 0.0
    log_inv = -np.log(p)
    if shape == 0.0:
        return log_integral(p) / (np.log(log_inv) + np.euler_gamma) - 1.0
    lower_gamma = special.gammainc(1.0 - shape, log_inv) * special.gamma(1.0 - shape)
    power = log_inv ** (-shape)
    return (lower_gamma - (1.0 - p) * power) / (power - special.gamma(1.0 - shape))


_CLOSED_FORMS: dict[str, Callable[..., float]] = {
    "uniform": theta_uniform,
    "normal": theta_normal,
    "exponential": theta_exponential,
    "student": theta_student,
    "lognormal": theta_lognormal,
    "gamma": theta_gamma,
    "weibull": theta_weibull,
    "pareto": theta_pareto,
    "gev": theta_gev,
}


def theta_closed_form(family: str, p: float, shape: float | None = None) -> float:
    """Closed or semi-closed theta_p of Section 6; p must lie in D_X^+."""
    if not domain_lower(family, shape) < p < 1.0:
        raise ValueError(f"p={p} is outside D_X^+ of {family}({shape})")
    return float(_CLOSED_FORMS[family](p, shape))


def table1_models() -> list[tuple[str, str, float | None]]:
    """(label, family, shape) of every column of paper Table 1, in table order."""
    models: list[tuple[str, str, float | None]] = [
        ("Exp", "exponential", None),
        ("Normal", "normal", None),
        ("Uniform", "uniform", None),
    ]
    groups = (
        ("t", "student", config.STUDENT_NU),
        ("LN", "lognormal", config.LOGNORMAL_SIGMA),
        ("Weibull", "weibull", config.WEIBULL_ALPHA),
        ("Gamma", "gamma", config.GAMMA_ALPHA),
        ("GEV", "gev", config.GEV_XI),
        ("Pareto", "pareto", config.PARETO_ALPHA),
    )
    for label, family, shapes in groups:
        models.extend((f"{label}({shape:g})", family, shape) for shape in shapes)
    return models
