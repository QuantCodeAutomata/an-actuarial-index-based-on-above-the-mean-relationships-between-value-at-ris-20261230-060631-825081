"""Euler risk contributions through the theta-index and FES (paper Section 4).

``components`` is an (n, d) array of simulated losses; the aggregate is their row
sum. VaR is the (ceil(n(1-p)) + 1)-th largest aggregate and ES the mean of the
losses at or above it.
"""

import numpy as np

from src.estimators import exceedance_rank


def theta_index(es: float, var: float, mean: float, p: float) -> float:
    """theta_p = (1 - p)(ES_p - VaR_p)/(VaR_p - E[X])."""
    if var <= mean:
        raise ValueError(f"p={p} is outside D_X^+: VaR {var} <= mean {mean}")
    return (1.0 - p) * (es - var) / (var - mean)


def fes(es: np.ndarray | float, mean: np.ndarray | float, theta: float,
        p: float) -> np.ndarray | float:
    """FES_p(.; theta) = ((1-p) ES_p + theta E[.]) / (1-p+theta) (equations 13 and 17).

    With conditional ES contributions this is the FES contribution of
    Proposition 7, with standalone ES the standalone FES of Proposition 10.
    """
    return ((1.0 - p) * es + theta * mean) / (1.0 - p + theta)


def theta_contribution(theta: float, es_j: np.ndarray, es: float, var_j: np.ndarray,
                       var: float, mean_j: np.ndarray, mean: float) -> np.ndarray:
    """theta_p(X_j | X), paper equation (19)."""
    return theta * ((es_j - var_j) / (es - var) - (var_j - mean_j) / (var - mean))


def theta_contribution_directional(es_j: np.ndarray, es: float, var_j: np.ndarray, var: float,
                                   mean_j: np.ndarray, mean: float, p: float) -> np.ndarray:
    """Directional-derivative form of theta_p(X_j | X) (proof of Proposition 8(i))."""
    gap = var - mean
    return (1.0 - p) * ((es_j - var_j) / gap - (es - var) * (var_j - mean_j) / gap**2)


def var_contribution(es_j: np.ndarray, mean_j: np.ndarray, theta_j: np.ndarray, theta: float,
                     var: float, mean: float, p: float) -> np.ndarray:
    """VaR_p(X_j | X) from ES contributions and theta, paper equation (20)."""
    return ((1.0 - p) * es_j + theta * mean_j - theta_j * (var - mean)) / (1.0 - p + theta)


def standalone_theta(es_j: np.ndarray, var_j: np.ndarray, mean_j: np.ndarray,
                     p: float) -> np.ndarray:
    """theta_{p,j} = (1-p)(ES_j - VaR_j)/(VaR_j - E[X_j]) of Remark 6."""
    return (1.0 - p) * (es_j - var_j) / (var_j - mean_j)


def tail_measures(aggregate: np.ndarray, levels: tuple[float, ...]) -> list[tuple[float, float]]:
    """Empirical (VaR_p, ES_p) of the aggregate at every level."""
    n = aggregate.size
    positions = [n - 1 - exceedance_rank(n, p) for p in levels]
    if min(positions) < 0:
        raise ValueError("sample too small for the requested levels")
    partitioned = np.partition(aggregate, positions)
    measures = []
    for position in positions:
        var = partitioned[position]
        tail = partitioned[position:]
        # Ties below the partition position would also satisfy X >= VaR.
        ties = np.count_nonzero(partitioned[:position] == var)
        es = (tail.sum() + ties * var) / (tail.size + ties)
        measures.append((float(var), float(es)))
    return measures


def es_contributions(components: np.ndarray, aggregate: np.ndarray, var: float) -> np.ndarray:
    """ES_p(X_j | X) = E[X_j | X >= VaR_p(X)]."""
    selected = aggregate >= var
    if not selected.any():
        raise ValueError("no scenario at or above VaR")
    return components[selected].mean(axis=0)


def var_contributions_kernel(components: np.ndarray, aggregate: np.ndarray, var: float,
                             bandwidth: float, truncation: float) -> np.ndarray:
    """Local-linear estimate of E[X_j | X = VaR_p(X)] with a Gaussian kernel.

    Because the components add up to the regressor, the estimates add up to
    VaR_p(X), so the full allocation of Proposition 9 holds in every sample.
    """
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    window = np.abs(aggregate - var) <= truncation * bandwidth
    if np.count_nonzero(window) < 2:
        raise ValueError("fewer than two scenarios inside the kernel window")
    distance = aggregate[window] - var
    weights = np.exp(-0.5 * (distance / bandwidth) ** 2)
    centre = weights @ distance / weights.sum()
    deviation = distance - centre
    spread = weights @ deviation ** 2
    if spread <= 0:
        raise ValueError("no variation of the aggregate inside the kernel window")
    local = components[window]
    mean = weights @ local / weights.sum()
    slope = (weights * deviation) @ local / spread
    return mean - centre * slope


def perturbed_measures(components: np.ndarray, aggregate: np.ndarray, levels: tuple[float, ...],
                       step: float) -> np.ndarray:
    """VaR and ES of X +/- step * X_j.

    Returns an array of shape (2, d, len(levels), 2) indexed by sign (+, -),
    component, level and measure (VaR, ES).
    """
    d = components.shape[1]
    out = np.empty((2, d, len(levels), 2))
    for s, sign in enumerate((1.0, -1.0)):
        for j in range(d):
            out[s, j] = tail_measures(aggregate + sign * step * components[:, j], levels)
    return out


def directional_derivatives(perturbed: np.ndarray, level_index: int, p: float,
                            mean_j: np.ndarray, mean: float, step: float,
                            theta_fixed: float) -> tuple[np.ndarray, np.ndarray]:
    """Central differences in h of theta_p(X + h X_j) and FES_p(X + h X_j; theta_fixed)."""
    thetas, values = [], []
    for s, sign in enumerate((1.0, -1.0)):
        var, es = perturbed[s, :, level_index, 0], perturbed[s, :, level_index, 1]
        shifted_mean = mean + sign * step * mean_j
        thetas.append((1.0 - p) * (es - var) / (var - shifted_mean))
        values.append(fes(es, shifted_mean, theta_fixed, p))
    return (thetas[0] - thetas[1]) / (2 * step), (values[0] - values[1]) / (2 * step)
