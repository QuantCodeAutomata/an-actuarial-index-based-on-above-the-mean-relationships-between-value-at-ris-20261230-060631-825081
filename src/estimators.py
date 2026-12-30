"""Nonparametric estimators: plug-in theta (equation 6), kernel version (Remark 3), Hill."""

import math

import numpy as np
from scipy import stats

from src import config


def exceedance_rank(n: int, p: float) -> int:
    """ceil(n(1 - p)), guarded against floating-point noise."""
    return math.ceil(round(n * (1.0 - p), 9))


def _as_sample(sample: np.ndarray) -> np.ndarray:
    values = np.asarray(sample, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("sample must be a finite one-dimensional array of size >= 2")
    return values


def plugin_profile(sample: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
    """Plug-in estimates of equation (6) at several levels.

    Q_n(p) is the (ceil(n(1-p)) + 1)-th largest observation, so that about
    n(1 - p) observations exceed it. Returns arrays ``theta``, ``var`` (Q_n),
    ``es`` (mean of the observations above Q_n) and the scalar ``mean``. Theta
    is NaN where Q_n <= mean or nothing exceeds Q_n.
    """
    ascending = np.sort(_as_sample(sample))
    n = ascending.size
    levels = np.atleast_1d(np.asarray(levels, dtype=float))
    if np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("levels must lie in (0, 1)")
    ranks = np.array([exceedance_rank(n, p) for p in levels])
    var = ascending[np.clip(n - 1 - ranks, 0, n - 1)]
    mean = ascending.mean()
    # suffix[i] = sum of ascending[i:]
    suffix = np.append(np.cumsum(ascending[::-1])[::-1], 0.0)
    first_above = np.searchsorted(ascending, var, side="right")
    count = n - first_above
    with np.errstate(invalid="ignore", divide="ignore"):
        es = np.where(count > 0, suffix[first_above] / count, np.nan)
        theta = np.where(var > mean, (1.0 - levels) * (es - var) / (var - mean), np.nan)
    return {"theta": theta, "var": var, "es": es, "mean": mean}


def theta_plugin(sample: np.ndarray, p: float) -> float:
    """Plug-in estimate of theta_p (equation 6)."""
    return float(plugin_profile(sample, np.array([p]))["theta"][0])


def silverman_bandwidth(levels: np.ndarray) -> float:
    """Normal-reference Silverman rule on the smoother levels p_k (Remark 3)."""
    levels = np.asarray(levels, dtype=float)
    if levels.size < 2:
        raise ValueError("at least two levels are needed")
    return config.SILVERMAN_FACTOR * levels.std(ddof=1) * levels.size ** (-0.2)


def kernel_smooth(levels: np.ndarray, theta_hat: np.ndarray, targets: np.ndarray,
                  bandwidth: float) -> np.ndarray:
    """Gaussian-kernel weighted average of the plug-in estimates (Remark 3).

    Levels with an undefined estimate are dropped and the weights renormalised.
    """
    levels = np.asarray(levels, dtype=float)
    theta_hat = np.asarray(theta_hat, dtype=float)
    valid = np.isfinite(theta_hat)
    if not valid.any():
        return np.full(np.shape(targets), np.nan)
    z = (np.asarray(targets, dtype=float)[:, None] - levels[valid][None, :]) / bandwidth
    weights = np.exp(-0.5 * z**2)
    return weights @ theta_hat[valid] / weights.sum(axis=1)


def hill_estimator(sample: np.ndarray, orders: np.ndarray,
                   threshold_is_kth_largest: bool = False) -> np.ndarray:
    """gamma_hat(k) = k^-1 sum_{i<=k} log X_(n-i+1) - log X_(n-k) for each k.

    With ``threshold_is_kth_largest`` the threshold is X_(n-k+1) instead of
    X_(n-k), the convention of R ``evir::hill``.
    """
    values = _as_sample(sample)
    if np.any(values <= 0):
        raise ValueError("the Hill estimator needs positive observations")
    logs = np.log(np.sort(values)[::-1])
    orders = np.asarray(orders, dtype=int)
    if np.any((orders < 1) | (orders >= values.size)):
        raise ValueError("orders must satisfy 1 <= k < n")
    thresholds = logs[orders - 1] if threshold_is_kth_largest else logs[orders]
    return np.cumsum(logs)[orders - 1] / orders - thresholds


def hill_normal_band(tail_index: np.ndarray, orders: np.ndarray,
                     confidence: float) -> tuple[np.ndarray, np.ndarray]:
    """Asymptotic-normal band alpha (1 -/+ z / sqrt(k)) of the Hill tail index."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    half = stats.norm.ppf(0.5 + confidence / 2.0) / np.sqrt(np.asarray(orders, dtype=float))
    tail_index = np.asarray(tail_index, dtype=float)
    return tail_index * (1.0 - half), tail_index * (1.0 + half)
