"""Simulated loss samples of Experiments 2-4."""

import numpy as np

from src import distributions


def iid_sample(rng: np.random.Generator, family: str, shape: float | None,
               size: int) -> np.ndarray:
    """iid losses of a parametric family of paper Section 6."""
    if size < 1:
        raise ValueError("size must be positive")
    return distributions.make_model(family, shape).rvs(size=size, random_state=rng)


def gpd_sample(rng: np.random.Generator, alpha: float, beta: float, size: int) -> np.ndarray:
    """GP(alpha, beta) losses by inversion of VaR_p (paper Section 3)."""
    if size < 1:
        raise ValueError("size must be positive")
    return distributions.gpd_quantile(rng.random(size), alpha, beta)


def lognormal_portfolio(rng: np.random.Generator, sigmas: tuple[float, ...], rho: float,
                        size: int) -> np.ndarray:
    """(size, d) lognormal losses with log-mean 0 under an equicorrelated Gaussian copula."""
    d = len(sigmas)
    if size < 1 or not -1.0 / max(d - 1, 1) < rho < 1.0:
        raise ValueError("size must be positive and rho must give a valid correlation matrix")
    correlation = np.full((d, d), rho) + (1.0 - rho) * np.eye(d)
    normals = rng.standard_normal((size, d)) @ np.linalg.cholesky(correlation).T
    return np.exp(normals * np.asarray(sigmas))
