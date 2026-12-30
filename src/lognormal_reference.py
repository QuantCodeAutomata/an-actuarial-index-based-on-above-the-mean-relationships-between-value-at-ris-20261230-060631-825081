"""Quadrature reference values for a sum of three lognormals with a Gaussian copula.

The two first latent normals are integrated numerically and the third, given
them, analytically, which yields VaR, ES and both kinds of contributions of
paper Section 4 without simulation noise.
"""

import numpy as np
from scipy import optimize, special

from src import config

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _latent_grid(sigmas: tuple[float, ...], rho: float) -> dict[str, np.ndarray | float]:
    """Nodes, weights and conditional law of the third log-loss."""
    z = np.linspace(-config.REFERENCE_HALF_WIDTH, config.REFERENCE_HALF_WIDTH,
                    config.REFERENCE_NODES)
    z1, z2 = np.meshgrid(z, z, indexing="ij")
    weights = np.exp(-(z1**2 - 2 * rho * z1 * z2 + z2**2) / (2 * (1 - rho**2))).ravel()
    weights /= weights.sum()
    return {
        "w": weights,
        "x1": np.exp(sigmas[0] * z1).ravel(),
        "x2": np.exp(sigmas[1] * z2).ravel(),
        "m": (rho / (1 + rho) * (z1 + z2)).ravel(),
        "tau": float(np.sqrt(1 - 2 * rho**2 / (1 + rho))),
    }


def _tail(grid: dict, s3: float, x: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conditional survival, density and partial expectation of X_3 at x - X_1 - X_2."""
    remainder = x - grid["x1"] - grid["x2"]
    m, tau = grid["m"], grid["tau"]
    positive = remainder > 0
    safe = np.where(positive, remainder, 1.0)
    z = np.where(positive, (np.log(safe) / s3 - m) / tau, -np.inf)
    survival = special.ndtr(-z)
    density = np.where(positive, np.exp(-0.5 * np.where(positive, z, 0.0) ** 2)
                       / (_SQRT_2PI * safe * s3 * tau), 0.0)
    partial = np.exp(s3 * m + 0.5 * (s3 * tau) ** 2) * special.ndtr(s3 * tau - z)
    return survival, density, partial


def reference_contributions(sigmas: tuple[float, ...], rho: float,
                            p: float) -> dict[str, np.ndarray | float]:
    """VaR, ES, mean of the aggregate and ES and VaR contributions at level p."""
    if len(sigmas) != 3 or not -0.5 < rho < 1.0:
        raise ValueError("the reference needs three components and -0.5 < rho < 1")
    grid = _latent_grid(sigmas, rho)
    w, x1, x2 = grid["w"], grid["x1"], grid["x2"]
    s3 = sigmas[2]

    def excess_probability(x: float) -> float:
        return float(w @ _tail(grid, s3, x)[0]) - (1.0 - p)

    var = optimize.brentq(excess_probability, 1e-3, 1e4, xtol=1e-10)
    survival, density, partial = _tail(grid, s3, var)
    es_j = np.array([w @ (x1 * survival), w @ (x2 * survival), w @ partial]) / (1.0 - p)
    f_x = w @ density
    var_j = np.array([w @ (x1 * density), w @ (x2 * density),
                      w @ ((var - x1 - x2) * density)]) / f_x
    mean_j = np.exp(np.asarray(sigmas) ** 2 / 2.0)
    return {"var": float(var), "es": float(es_j.sum()), "mean": float(mean_j.sum()),
            "es_j": es_j, "var_j": var_j, "mean_j": mean_j, "density": float(f_x)}


def standalone_measures(sigmas: tuple[float, ...], p: float) -> dict[str, np.ndarray]:
    """Closed-form VaR, ES and mean of each lognormal(0, sigma) component."""
    sigma = np.asarray(sigmas, dtype=float)
    z = special.ndtri(p)
    mean = np.exp(sigma**2 / 2.0)
    return {"var": np.exp(sigma * z), "es": mean * special.ndtr(sigma - z) / (1.0 - p),
            "mean": mean}
