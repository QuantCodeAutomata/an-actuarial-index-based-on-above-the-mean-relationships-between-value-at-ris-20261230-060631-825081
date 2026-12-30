"""Experiment 4: threshold-based theta-index analysis (paper Section 5).

Checks Proposition 6 on the generalized Pareto family, the decay rate
(equation 24), the ratio representation and bounds of Proposition 11 and the
curvature criterion of Proposition 12 / Remark 9, on exact models and on
simulated samples.
"""

from typing import Callable, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import gpd_sample, iid_sample
from src import config, distributions, reporting, theta, threshold


class LossModel(NamedTuple):
    """One loss model with its exact survival function, mean excess and mean."""

    name: str
    alpha: float | None
    frozen: object
    mean: float
    mean_excess: Callable[[float], float]
    draw: Callable[[np.random.Generator, int], np.ndarray]


def gpd_loss_model(alpha: float, beta: float) -> LossModel:
    """GP(alpha, beta): e(u) = alpha u + beta and E[X] = beta."""
    return LossModel(
        name=f"GP(alpha={alpha:g})",
        alpha=alpha,
        frozen=distributions.gpd_model(alpha, beta),
        mean=beta,
        mean_excess=lambda u: alpha * u + beta,
        draw=lambda rng, size: gpd_sample(rng, alpha, beta, size),
    )


def lognormal_loss_model(sigma: float) -> LossModel:
    """LogNormal(0, sigma), a model whose mean excess is not affine."""
    frozen = distributions.make_model("lognormal", sigma)
    return LossModel(
        name=f"LogNormal(sigma={sigma:g})",
        alpha=None,
        frozen=frozen,
        mean=float(frozen.mean()),
        mean_excess=lambda u: theta.stop_loss(frozen, u) / frozen.sf(u),
        draw=lambda rng, size: iid_sample(rng, "lognormal", sigma, size),
    )


def exact_quantities(model: LossModel, u: np.ndarray) -> dict[str, np.ndarray]:
    """theta, mean excess, its slope h(u) e(u) - 1, decay rate and curvature at ``u``."""
    excess = np.array([model.mean_excess(float(v)) for v in u])
    survival = model.frozen.sf(u)
    if model.alpha is None:
        slope = model.frozen.pdf(u) / survival * excess - 1.0
    else:
        slope = np.full(u.shape, model.alpha)
    return {
        "theta": threshold.theta_at_threshold(survival, excess, u, model.mean),
        "mean_excess": excess,
        "slope": slope,
        "decay": threshold.decay_rate(excess, u, model.mean),
        "curvature": threshold.curvature(excess, slope, u, model.mean),
    }


def numeric_log_derivatives(model: LossModel, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central differences of log theta(u), independent of equations (24) and (27)."""
    def log_theta(v: np.ndarray) -> np.ndarray:
        excess = np.array([model.mean_excess(float(x)) for x in v])
        return np.log(threshold.theta_at_threshold(model.frozen.sf(v), excess, v, model.mean))

    step = config.EXP4_DIFF_STEP * (u - model.mean)
    upper, centre, lower = log_theta(u + step), log_theta(u), log_theta(u - step)
    return (upper - lower) / (2 * step), (upper - 2 * centre + lower) / step**2


def proposition6_row(model: LossModel, sample: np.ndarray) -> dict:
    """Equation (12) against the definition, the domain formula and the empirical mean excess."""
    alpha, beta = model.alpha, model.mean
    levels = np.array(config.EXP4_THRESHOLD_LEVELS)
    u = model.frozen.ppf(levels)
    level_formula = (1 - levels) * (alpha * u + beta) / (u - beta)
    definition = np.array([theta.theta_numeric(model.frozen, float(p)) for p in levels])
    threshold_form = exact_quantities(model, u)["theta"]
    grid = model.frozen.ppf(np.linspace(levels[0], config.EXP4_GRID_MAX_LEVEL,
                                        config.EXP4_GRID_POINTS))
    excess = threshold.empirical_tail(sample, grid)["mean_excess"]
    slope, intercept = np.polyfit(grid, excess, 1)
    return {
        "model": model.name,
        "alpha": alpha,
        "beta": beta,
        "domain_lower_formula": 1 - (1 + alpha) ** (-(alpha + 1) / alpha),
        "domain_lower_numeric": theta.domain_lower_numeric(model.frozen),
        "max_rel_error_eq12_vs_definition": np.max(np.abs(level_formula / definition - 1)),
        "max_rel_error_threshold_vs_level_form":
            np.max(np.abs(threshold_form / level_formula - 1)),
        "max_rel_error_empirical_mean_excess":
            np.max(np.abs(excess / (alpha * grid + beta) - 1)),
        "fitted_alpha": slope,
        "fitted_beta": intercept,
    }


def subcase_table() -> pd.DataFrame:
    """Tails of the affine sub-cases against GP(alpha, beta) (Section 3)."""
    rows = []
    for name, alpha, beta, tail, top in config.GPD_SUBCASES:
        frozen = distributions.gpd_model(alpha, beta)
        x = frozen.ppf(np.linspace(0.01, config.EXP4_GRID_MAX_LEVEL, config.EXP4_GRID_POINTS))
        if tail == "exponential":
            survival = np.exp(-x / top)
        elif tail == "pareto":
            a, kappa = top
            survival = (kappa / (kappa + x)) ** a
        else:
            c, omega = top
            survival = (1 - x / omega) ** c
        quantiles = frozen.ppf(np.array(config.EXP4_THRESHOLD_LEVELS))
        excess = np.array([theta.stop_loss(frozen, float(v)) / frozen.sf(v) for v in quantiles])
        rows.append({
            "subcase": name, "alpha": alpha, "beta": beta,
            "max_abs_survival_error": np.max(np.abs(frozen.sf(x) - survival)),
            "max_rel_mean_excess_error":
                np.max(np.abs(excess / (alpha * quantiles + beta) - 1)),
        })
    return pd.DataFrame(rows)


def ratio_rows(model: LossModel, samples: list[np.ndarray]) -> list[dict]:
    """Proposition 11 for consecutive and end-to-end attachment pairs."""
    levels = config.EXP4_THRESHOLD_LEVELS
    pairs = list(zip(levels[:-1], levels[1:])) + [(levels[0], levels[-1])]
    rows = []
    for p1, p2 in pairs:
        u1, u2 = float(model.frozen.ppf(p1)), float(model.frozen.ppf(p2))
        exact = exact_quantities(model, np.array([u1, u2]))["theta"]
        grid = np.linspace(u1, u2, config.EXP4_GRID_POINTS)
        excess = np.array([model.mean_excess(float(v)) for v in grid])
        lower, upper = threshold.ratio_bounds(u1, u2, model.mean, excess.min(), excess.max())
        ratios, inside = [], []
        for sample in samples:
            mu_hat = float(sample.mean())
            tail = threshold.empirical_tail(sample, np.array([u1, u2]))
            empirical = threshold.theta_at_threshold(
                tail["survival"], tail["mean_excess"], np.array([u1, u2]), mu_hat)
            low, high = threshold.ratio_bounds(
                u1, u2, mu_hat, *threshold.mean_excess_range(sample, u1, u2))
            ratios.append(empirical[0] / empirical[1])
            inside.append(low * (1 - config.BOUND_RTOL) <= ratios[-1]
                          <= high * (1 + config.BOUND_RTOL))
        rows.append({
            "model": model.name, "level_1": p1, "level_2": p2,
            "ratio_exact": exact[0] / exact[1],
            "ratio_integral": threshold.ratio_integral(model.mean_excess, model.mean, u1, u2),
            "lower_bound": lower, "upper_bound": upper,
            "empirical_ratio_mean": np.mean(ratios),
            "empirical_ratio_std": np.std(ratios, ddof=1),
            "share_empirical_within_bounds": np.mean(inside),
        })
    return rows


def curves(model: LossModel, sample: np.ndarray) -> dict[str, np.ndarray | dict]:
    """Exact, empirical (smoothed) and GPD-based curves on a uniform threshold grid."""
    ends = model.frozen.ppf([config.EXP4_THRESHOLD_LEVELS[0], config.EXP4_GRID_MAX_LEVEL])
    u = np.linspace(ends[0], ends[1], config.EXP4_GRID_POINTS)
    mu_hat = float(sample.mean())
    tail = threshold.empirical_tail(sample, u)
    empirical_theta = threshold.theta_at_threshold(
        tail["survival"], tail["mean_excess"], u, mu_hat)
    # equation (27) with e'(u) from a local polynomial fit of the empirical mean excess
    slope, _ = threshold.smoothed_derivatives(
        tail["mean_excess"], u[1] - u[0], config.EXP4_SMOOTHING_FRACTION * (u[-1] - u[0]))
    return {
        "u": u,
        "mu_hat": mu_hat,
        "exact": exact_quantities(model, u),
        "empirical": {
            "theta": empirical_theta,
            "decay": threshold.decay_rate(tail["mean_excess"], u, mu_hat),
            "curvature": threshold.curvature(tail["mean_excess"], slope, u, mu_hat),
        },
        "gpd": threshold.gpd_curves(sample, u, mu_hat),
    }


def threshold_rows(model: LossModel, data: dict) -> list[dict]:
    """Decay rate and curvature of the three estimates at the threshold levels."""
    u = data["u"]
    at = model.frozen.ppf(np.array(config.EXP4_THRESHOLD_LEVELS))
    exact = exact_quantities(model, at)
    decay_numeric, curvature_numeric = numeric_log_derivatives(model, at)
    rows = []
    for i, level in enumerate(config.EXP4_THRESHOLD_LEVELS):
        row = {
            "model": model.name, "level": level, "u": at[i],
            "theta": exact["theta"][i],
            "decay_eq24": exact["decay"][i],
            "decay_numeric": decay_numeric[i],
            "curvature_eq27": exact["curvature"][i],
            "curvature_numeric": curvature_numeric[i],
            "boundary": (at[i] - model.mean) ** -2.0,
        }
        for source in ("empirical", "gpd"):
            for key in ("theta", "decay", "curvature"):
                row[f"{source}_{key}"] = np.interp(at[i], u, data[source][key])
        rows.append(row)
    return rows


def regime_rows(model: LossModel, data: dict) -> list[dict]:
    """Proposition 12 sign classification and the Remark 9 transition share per estimate."""
    u = data["u"]
    boundary = (u - model.mean) ** -2.0
    exact_increasing = data["exact"]["slope"] >= 0
    rows = []
    for source in ("exact", "empirical", "gpd"):
        mu = model.mean if source == "exact" else data["mu_hat"]
        values = data[source]["curvature"]
        valid = np.isfinite(values)
        increasing = values >= (u - mu) ** -2.0
        for epsilon in config.TRANSITION_EPSILONS:
            labels = threshold.classify_regime(values, u, mu, epsilon)
            rows.append({
                "model": model.name, "estimate": source, "epsilon": epsilon,
                "share_increasing": np.mean(labels == threshold.INCREASING),
                "share_decreasing": np.mean(labels == threshold.DECREASING),
                "share_transition": np.mean(labels == threshold.TRANSITION),
                "share_sign_matches_exact":
                    np.mean(increasing[valid] == exact_increasing[valid]),
                "share_above_boundary": np.mean(increasing[valid]),
                "median_scaled_curvature": np.median(values[valid] / boundary[valid]),
            })
    return rows


def plot_curves(results: list[tuple[LossModel, dict]], key: str, name: str, label: str) -> None:
    """One panel per model with the exact, empirical and GPD-based curve ``key``.

    The curvature is shown as (u - mu)^2 (log theta)'' so that the regime
    boundary of Proposition 12 is the horizontal line 1.
    """
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    styles = {"empirical": {"color": "grey"}, "gpd": {"color": "blue", "linestyle": "--"},
              "exact": {"color": "black", "linewidth": 1}}
    for axis, (model, data) in zip(axes.flat, results):
        u = data["u"]
        scale = (u - model.mean) ** 2 if key == "curvature" else 1.0
        for source, style in styles.items():
            axis.plot(u, scale * data[source][key], label={"gpd": "GPD-based"}.get(source, source), **style)
        if key == "curvature":
            axis.axhline(1.0, color="red", linestyle=":", label="boundary $e' = 0$")
            if data["exact"][key].min() * scale.max() < -config.CURVATURE_PLOT_LINTHRESH:
                axis.set_yscale("symlog", linthresh=config.CURVATURE_PLOT_LINTHRESH)
        axis.set_title(model.name)
        axis.set_xlabel("threshold u")
        axis.set_ylabel(label)
        axis.legend()
    reporting.save_figure(figure, name)


def main() -> None:
    models = [gpd_loss_model(alpha, config.GPD_BETA) for alpha in config.GPD_ALPHAS]
    models.append(lognormal_loss_model(config.EXP4_LOGNORMAL_SIGMA))
    rng = np.random.default_rng(config.SEED)

    proposition6, ratios, levels, regimes, results = [], [], [], [], []
    for model in models:
        samples = [model.draw(rng, config.EXP4_SAMPLE_SIZE)
                   for _ in range(config.EXP4_REPLICATIONS)]
        if model.alpha is not None:
            proposition6.append(proposition6_row(model, samples[0]))
        ratios += ratio_rows(model, samples)
        data = curves(model, samples[0])
        levels += threshold_rows(model, data)
        regimes += regime_rows(model, data)
        results.append((model, data))
        print(f"done {model.name}", flush=True)

    proposition6 = pd.DataFrame(proposition6)
    subcases = subcase_table()
    ratios, levels, regimes = pd.DataFrame(ratios), pd.DataFrame(levels), pd.DataFrame(regimes)
    gpd_fit_levels = levels[levels["level"] <= config.EXP4_FIT_REPORT_LEVEL]
    metrics = {
        "sample_size": config.EXP4_SAMPLE_SIZE,
        "replications": config.EXP4_REPLICATIONS,
        "max_rel_error_eq12_vs_definition":
            proposition6["max_rel_error_eq12_vs_definition"].max(),
        "max_rel_error_threshold_vs_level_form":
            proposition6["max_rel_error_threshold_vs_level_form"].max(),
        "max_abs_domain_error": (proposition6["domain_lower_numeric"]
                                 - proposition6["domain_lower_formula"]).abs().max(),
        "max_rel_error_empirical_mean_excess":
            proposition6["max_rel_error_empirical_mean_excess"].max(),
        "max_rel_error_decay_numeric":
            (levels["decay_numeric"] / levels["decay_eq24"] - 1).abs().max(),
        "max_abs_curvature_numeric_error_scaled":
            ((levels["curvature_numeric"] - levels["curvature_eq27"]).abs()
             / levels["boundary"]).max(),
        "all_decay_rates_negative": bool((levels["decay_eq24"] < 0).all()),
        "max_rel_error_ratio_integral":
            (ratios["ratio_integral"] / ratios["ratio_exact"] - 1).abs().max(),
        "all_exact_ratios_within_bounds": bool(
            ((ratios["ratio_exact"] >= ratios["lower_bound"] * (1 - config.BOUND_RTOL))
             & (ratios["ratio_exact"] <= ratios["upper_bound"] * (1 + config.BOUND_RTOL))).all()),
        "min_share_empirical_within_bounds": ratios["share_empirical_within_bounds"].min(),
        "median_abs_rel_error_gpd_decay_vs_empirical":
            (gpd_fit_levels["gpd_decay"] / gpd_fit_levels["empirical_decay"] - 1).abs().median(),
    }
    reporting.save_table(proposition6, "exp4_proposition6")
    reporting.save_table(subcases, "exp4_subcases")
    reporting.save_table(ratios, "exp4_ratio_bounds")
    reporting.save_table(levels, "exp4_threshold_values")
    reporting.save_table(regimes, "exp4_regimes")
    reporting.save_metrics(metrics, "exp4_metrics")
    plot_curves(results, "decay", "exp4_decay_rate", r"$\theta'(u)/\theta(u)$")
    plot_curves(results, "curvature", "exp4_curvature", r"$(u-\mu)^2(\log\theta)''(u)$")
    plot_curves(results, "theta", "exp4_theta", r"$\theta(u)$")
    for table in (proposition6, subcases, ratios, levels, regimes):
        print(table.to_string(index=False))
    print(metrics)


if __name__ == "__main__":
    main()
