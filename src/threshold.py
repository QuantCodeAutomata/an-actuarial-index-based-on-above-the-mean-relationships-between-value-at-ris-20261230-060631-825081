"""Threshold representation theta(u) = F_bar(u) e(u)/(u - mu) of paper Section 5."""

from typing import Callable

import numpy as np
from scipy import integrate, signal, stats

from src import config

INCREASING = "increasing"
DECREASING = "decreasing"
TRANSITION = "transition"


def theta_at_threshold(survival: np.ndarray, mean_excess: np.ndarray, u: np.ndarray,
                       mu: float) -> np.ndarray:
    """theta(u) = F_bar(u) e(u)/(u - mu), paper equation (23), for u > mu."""
    u = np.asarray(u, dtype=float)
    if np.any(u <= mu):
        raise ValueError("thresholds must exceed the mean")
    return np.asarray(survival) * np.asarray(mean_excess) / (u - mu)


def decay_rate(mean_excess: np.ndarray, u: np.ndarray, mu: float) -> np.ndarray:
    """theta'(u)/theta(u) = -(1/e(u) + 1/(u - mu)), paper equation (24)."""
    return -(1.0 / np.asarray(mean_excess) + 1.0 / (np.asarray(u) - mu))


def curvature(mean_excess: np.ndarray, mean_excess_slope: np.ndarray, u: np.ndarray,
              mu: float) -> np.ndarray:
    """(log theta)''(u) = e'(u)/e(u)^2 + (u - mu)^-2, paper equation (27)."""
    return (np.asarray(mean_excess_slope) / np.asarray(mean_excess) ** 2
            + (np.asarray(u) - mu) ** -2.0)


def classify_regime(log_theta_curvature: np.ndarray, u: np.ndarray, mu: float,
                    epsilon: float) -> np.ndarray:
    """Regime of e(u) from the curvature of log theta (Proposition 12, Remark 9).

    ``transition`` where |(u - mu)^2 curvature - 1| <= epsilon, otherwise
    ``increasing`` above the boundary (u - mu)^-2 and ``decreasing`` below it.
    """
    scaled = (np.asarray(u) - mu) ** 2 * np.asarray(log_theta_curvature) - 1.0
    labels = np.where(scaled > 0, INCREASING, DECREASING).astype(object)
    labels[np.abs(scaled) <= epsilon] = TRANSITION
    labels[~np.isfinite(scaled)] = "undefined"
    return labels


def ratio_integral(mean_excess: Callable[[float], float], mu: float, u1: float,
                   u2: float) -> float:
    """theta(u1)/theta(u2) = exp of the integral of 1/e(u) + 1/(u - mu) (equation 25)."""
    value, _ = integrate.quad(
        lambda u: 1.0 / mean_excess(u) + 1.0 / (u - mu), u1, u2,
        epsabs=0.0, epsrel=config.QUAD_RTOL, limit=config.QUAD_LIMIT,
    )
    return float(np.exp(value))


def ratio_bounds(u1: float, u2: float, mu: float, smallest: float,
                 largest: float) -> tuple[float, float]:
    """Two-sided bounds of theta(u1)/theta(u2), paper equation (26).

    ``smallest`` and ``largest`` are the minimum and maximum of e on [u1, u2].
    """
    if not mu < u1 < u2 or not 0 < smallest <= largest:
        raise ValueError("need mu < u1 < u2 and 0 < m <= M")
    base = (u2 - mu) / (u1 - mu)
    return (float(base * np.exp((u2 - u1) / largest)),
            float(base * np.exp((u2 - u1) / smallest)))


def empirical_tail(sample: np.ndarray, thresholds: np.ndarray) -> dict[str, np.ndarray]:
    """Exceedance counts, survival and mean excess of a sample above each threshold.

    ``mean_excess`` is NaN where no observation exceeds the threshold.
    """
    ascending = np.sort(np.asarray(sample, dtype=float))
    thresholds = np.asarray(thresholds, dtype=float)
    first_above = np.searchsorted(ascending, thresholds, side="right")
    count = ascending.size - first_above
    suffix = np.append(np.cumsum(ascending[::-1])[::-1], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_excess = np.where(count > 0, suffix[first_above] / count - thresholds, np.nan)
    return {"count": count, "survival": count / ascending.size, "mean_excess": mean_excess}


def mean_excess_range(sample: np.ndarray, u1: float, u2: float) -> tuple[float, float]:
    """Exact minimum and maximum of the empirical mean excess on [u1, u2].

    Between order statistics the empirical mean excess decreases with slope -1,
    so extrema occur at the interval ends, at observations (upper jumps) and
    just below observations.
    """
    values = np.asarray(sample, dtype=float)
    jumps = np.unique(values[(values > u1) & (values <= u2)])
    points = np.concatenate([[u1, u2], jumps, np.nextafter(jumps, -np.inf)])
    excess = empirical_tail(values, points)["mean_excess"]
    if np.any(~np.isfinite(excess)):
        raise ValueError("the interval reaches beyond the largest observation")
    return float(excess.min()), float(excess.max())


def fit_gpd(sample: np.ndarray, threshold: float) -> tuple[float, float]:
    """Maximum-likelihood shape and scale of a GPD fitted to the excesses over ``threshold``."""
    values = np.asarray(sample, dtype=float)
    excesses = values[values > threshold] - threshold
    if excesses.size < config.GPD_MIN_EXCEEDANCES:
        raise ValueError(f"only {excesses.size} exceedances above {threshold}")
    shape, _, scale = stats.genpareto.fit(excesses, floc=0.0)
    return float(shape), float(scale)


def gpd_curves(sample: np.ndarray, thresholds: np.ndarray,
               mu: float) -> dict[str, np.ndarray]:
    """GPD-based theta, decay rate and curvature with a separate fit above each threshold.

    At the fit threshold the mean excess is scale/(1 - shape) and its slope
    shape/(1 - shape); entries are NaN when there are too few exceedances or the
    fitted shape is at least one (infinite mean excess).
    """
    thresholds = np.asarray(thresholds, dtype=float)
    tail = empirical_tail(sample, thresholds)
    shape = np.full(thresholds.shape, np.nan)
    scale = np.full(thresholds.shape, np.nan)
    for i, u in enumerate(thresholds):
        if tail["count"][i] < config.GPD_MIN_EXCEEDANCES:
            continue
        shape[i], scale[i] = fit_gpd(sample, u)
    with np.errstate(invalid="ignore"):
        mean_excess = np.where(shape < 1.0, scale / (1.0 - shape), np.nan)
        slope = np.where(shape < 1.0, shape / (1.0 - shape), np.nan)
    return {
        "shape": shape,
        "scale": scale,
        "mean_excess": mean_excess,
        "theta": theta_at_threshold(tail["survival"], mean_excess, thresholds, mu),
        "decay": decay_rate(mean_excess, thresholds, mu),
        "curvature": curvature(mean_excess, slope, thresholds, mu),
    }


def gpd_single_fit_curves(sample: np.ndarray, thresholds: np.ndarray, mu: float,
                          base: float) -> dict[str, np.ndarray]:
    """GPD-based decay rate and curvature from one fit to the excesses over ``base``.

    By threshold stability the fitted mean excess is (scale + shape (u - base))/(1 - shape).
    """
    thresholds = np.asarray(thresholds, dtype=float)
    shape, scale = fit_gpd(sample, base)
    if shape >= 1.0:
        raise ValueError("the fitted GPD has an infinite mean excess")
    mean_excess = (scale + shape * (thresholds - base)) / (1.0 - shape)
    slope = np.full(thresholds.shape, shape / (1.0 - shape))
    return {
        "shape": np.full(thresholds.shape, shape),
        "scale": np.full(thresholds.shape, scale),
        "mean_excess": mean_excess,
        "decay": decay_rate(mean_excess, thresholds, mu),
        "curvature": curvature(mean_excess, slope, thresholds, mu),
    }


def smoothed_derivatives(values: np.ndarray, step: float,
                         window: float) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivative of a uniformly spaced curve (Savitzky-Golay).

    ``window`` is the width of the local polynomial fit in the units of ``step``.
    """
    length = 2 * int(round(window / step / 2)) + 1
    values = np.asarray(values, dtype=float)
    if length <= config.SMOOTHING_POLYORDER or length > values.size:
        raise ValueError(f"window of {length} points does not fit {values.size} values")
    return tuple(
        signal.savgol_filter(values, length, config.SMOOTHING_POLYORDER, deriv=order, delta=step)
        for order in (1, 2)
    )
