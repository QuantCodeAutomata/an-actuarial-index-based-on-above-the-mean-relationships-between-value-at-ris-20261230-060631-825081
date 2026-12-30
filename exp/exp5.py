"""Experiment 5: theta-index diagnostics of the Danish fire insurance losses (paper Section 7).

Reproduces Figures 4-7: descriptive plots, mean excess, the theta(u) curve, the
Hill plot, the relative decay rate with its GPD-based approximation, the ratio
bounds of Proposition 11 and the curvature-based regime classification in
threshold and probability-level coordinates.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data.data_loader import load_danish_fire
from src import config, estimators, reporting, threshold

REGIME_COLOURS = {
    threshold.INCREASING: "#f4cccc",
    threshold.TRANSITION: "#cfcfff",
    threshold.DECREASING: "#d9eaf3",
}


def uniform_grid(start: float, stop: float, step: float) -> np.ndarray:
    """Equally spaced thresholds from ``start`` to at most ``stop``."""
    return start + step * np.arange(int(np.floor((stop - start) / step + 1e-9)) + 1)


def descriptive_table(losses: np.ndarray) -> pd.DataFrame:
    """Sample statistics of the losses (million DKK)."""
    q1, median, q3, q95 = np.quantile(losses, [0.25, 0.5, 0.75, 0.95])
    return pd.DataFrame([{
        "n": losses.size, "mean": losses.mean(), "std": losses.std(ddof=1),
        "min": losses.min(), "q1": q1, "median": median, "q3": q3, "q95": q95,
        "max": losses.max(), "skewness": stats.skew(losses),
        "share_above_10": np.mean(losses > 10),
    }])


def empirical_theta(sample: np.ndarray, u: np.ndarray, mu: float) -> dict[str, np.ndarray]:
    """theta(u), mean excess and counts above each threshold; NaN below the minimum count."""
    tail = threshold.empirical_tail(sample, u)
    excess = np.where(tail["count"] >= config.DANISH_MIN_EXCEEDANCES, tail["mean_excess"], np.nan)
    return {
        "count": tail["count"],
        "mean_excess": excess,
        "theta": threshold.theta_at_threshold(tail["survival"], excess, u, mu),
    }


def curvature_curves(sample: np.ndarray, u: np.ndarray, mu: float,
                     window: float) -> dict[str, np.ndarray]:
    """Derivatives of log theta(u) on a uniform grid.

    ``curvature`` inserts the Savitzky-Golay slope of the empirical mean excess
    into equation (27), the estimator also used in experiment 4;
    ``curvature_smoothed`` and ``decay`` differentiate a local polynomial fit of
    log theta itself.
    """
    tail = empirical_theta(sample, u, mu)
    if np.any(~np.isfinite(tail["theta"])):
        raise ValueError("the grid reaches thresholds with too few exceedances")
    step = u[1] - u[0]
    decay, smoothed = threshold.smoothed_derivatives(np.log(tail["theta"]), step, window)
    slope, _ = threshold.smoothed_derivatives(tail["mean_excess"], step, window)
    return {
        **tail,
        "decay": decay,
        "curvature": threshold.curvature(tail["mean_excess"], slope, u, mu),
        "curvature_smoothed": smoothed,
    }


def decay_data(sample: np.ndarray, mu: float) -> dict[str, np.ndarray]:
    """Decay rate from equation (24), the smoothed curve and both GPD approximations."""
    start = float(np.quantile(sample, config.DANISH_DECAY_LEVEL))
    u = uniform_grid(start, config.DANISH_DECAY_U_MAX, config.DANISH_CURVE_STEP)
    tail = empirical_theta(sample, u, mu)
    base = float(np.quantile(sample, config.GPD_FIT_LEVEL))
    smoothed, _ = threshold.smoothed_derivatives(
        np.log(tail["theta"]), u[1] - u[0], config.SMOOTHING_WINDOW)
    return {
        "u": u,
        "empirical": threshold.decay_rate(tail["mean_excess"], u, mu),
        "smoothed": smoothed,
        "gpd_single": threshold.gpd_single_fit_curves(sample, u, mu, base)["decay"],
        "gpd_rolling": threshold.gpd_curves(sample, u, mu)["decay"],
    }


def ratio_data(sample: np.ndarray, mu: float, u: np.ndarray, offset: float) -> pd.DataFrame:
    """Empirical theta(u)/theta(u + offset) with the bounds of equation (26)."""
    rows = []
    for u1 in u:
        u2 = u1 + offset
        values = empirical_theta(sample, np.array([u1, u2]), mu)["theta"]
        smallest, largest = threshold.mean_excess_range(sample, u1, u2)
        lower, upper = threshold.ratio_bounds(u1, u2, mu, smallest, largest)
        ratio = values[0] / values[1]
        rows.append({
            "u1": u1, "u2": u2, "ratio": ratio, "m": smallest, "M": largest,
            "lower_bound": lower, "upper_bound": upper,
            "within_bounds": bool(lower * (1 - config.BOUND_RTOL) <= ratio
                                  <= upper * (1 + config.BOUND_RTOL)),
            "relative_violation": max(lower / ratio - 1, ratio / upper - 1, 0.0),
        })
    return pd.DataFrame(rows)


def regime_shares(u: np.ndarray, curvature: np.ndarray, mu: float) -> list[dict]:
    """Share of each regime within the threshold ranges of Figure 7, for each tolerance."""
    rows = []
    for epsilon in config.TRANSITION_EPSILONS:
        labels = threshold.classify_regime(curvature, u, mu, epsilon)
        for paper_label, (low, high) in zip(("e' > 0", "transition", "e' ~ 0"),
                                            config.PAPER_REGIME_RANGES):
            inside = (u >= low) & (u < high)
            rows.append({
                "epsilon": epsilon, "paper_range_label": paper_label, "u_from": low, "u_to": high,
                "share_increasing": np.mean(labels[inside] == threshold.INCREASING),
                "share_transition": np.mean(labels[inside] == threshold.TRANSITION),
                "share_decreasing": np.mean(labels[inside] == threshold.DECREASING),
            })
    return rows


def curvature_analysis(sample: np.ndarray, mu: float) -> tuple[dict, pd.DataFrame]:
    """Curves at the main smoothing window and regime shares for every window."""
    # the grid also covers VaR at the lowest probability level of Figure 7
    start = min(config.DANISH_CURVE_U_MIN, np.floor(np.quantile(sample, config.DANISH_P_MIN)))
    u = uniform_grid(start, config.DANISH_CURVE_U_MAX, config.DANISH_CURVE_STEP)
    rows = []
    for window in config.SMOOTHING_WINDOWS_SENSITIVITY:
        curves = curvature_curves(sample, u, mu, window)
        for method, estimator in (("curvature", "equation (27)"),
                                  ("curvature_smoothed", "smoothed log theta")):
            rows += [{"estimator": estimator, "window": window, **row}
                     for row in regime_shares(u, curves[method], mu)]
    main = curvature_curves(sample, u, mu, config.SMOOTHING_WINDOW)
    base = float(np.quantile(sample, config.GPD_FIT_LEVEL))
    main["u"] = u
    main["gpd"] = threshold.gpd_single_fit_curves(sample, u, mu, base)["curvature"]
    main["gpd_rolling"] = threshold.gpd_curves(sample, u, mu)["curvature"]
    return main, pd.DataFrame(rows)


def level_table(sample: np.ndarray, mu: float, curves: dict) -> pd.DataFrame:
    """theta_hat_{p,n} of equation (6) with the regime at u = VaR_p."""
    levels = np.array(config.DANISH_P_REPORT)
    profile = estimators.plugin_profile(sample, levels)
    curvature = np.interp(profile["var"], curves["u"], curves["curvature"],
                          left=np.nan, right=np.nan)
    return pd.DataFrame({
        "p": levels,
        "var_p": profile["var"],
        "es_p": profile["es"],
        "theta_hat": profile["theta"],
        "scaled_curvature_at_var": (profile["var"] - mu) ** 2 * curvature,
        "regime": threshold.classify_regime(
            curvature, profile["var"], mu, config.TRANSITION_EPSILON),
    })


def threshold_table(sample: np.ndarray, mu: float, decay: dict) -> pd.DataFrame:
    """theta, mean excess and decay rates at the reported thresholds."""
    u = np.array(config.DANISH_REPORT_THRESHOLDS)
    tail = empirical_theta(sample, u, mu)
    base = float(np.quantile(sample, config.GPD_FIT_LEVEL))
    inside = u <= decay["u"][-1]
    table = pd.DataFrame({
        "u": u,
        "exceedances": tail["count"],
        "mean_excess": tail["mean_excess"],
        "theta": tail["theta"],
        "decay_eq24": threshold.decay_rate(tail["mean_excess"], u, mu),
        "decay_smoothed_log_theta": np.where(
            inside, np.interp(u, decay["u"], decay["smoothed"]), np.nan),
        "decay_gpd_single_fit": threshold.gpd_single_fit_curves(sample, u, mu, base)["decay"],
        "decay_gpd_fit_per_threshold": threshold.gpd_curves(sample, u, mu)["decay"],
    })
    return table


def hill_table(sample: np.ndarray, orders: np.ndarray) -> pd.DataFrame:
    """Hill tail index 1/gamma_hat(k) and its asymptotic-normal band.

    ``tail_index`` takes X_(n-k) as threshold; the ``kth_threshold`` columns take
    X_(n-k+1), which reproduces the curve and band of Figure 5.
    """
    table = {"k": orders}
    for suffix, kth_largest in (("", False), ("_kth_threshold", True)):
        tail_index = 1.0 / estimators.hill_estimator(sample, orders, kth_largest)
        lower, upper = estimators.hill_normal_band(tail_index, orders, config.HILL_CONFIDENCE)
        table.update({f"tail_index{suffix}": tail_index, f"lower{suffix}": lower,
                      f"upper{suffix}": upper})
    return pd.DataFrame(table)


def plot_descriptive(losses: np.ndarray) -> None:
    """Figure 4: histogram with density of the log losses and violin/box plot."""
    logs = np.log10(losses)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.hist(logs, bins=60, density=True, color="#9ab6d3", label="histogram")
    x = np.linspace(logs.min(), logs.max(), 400)
    left.plot(x, stats.gaussian_kde(logs)(x), color="navy", label="kernel density")
    left.set(title="Danish fire losses", xlabel="log10 loss (million DKK)", ylabel="density")
    left.legend()
    right.violinplot(logs, showextrema=False)
    right.boxplot(logs, widths=0.12)
    right.set(title="Violin and box plot", ylabel="log10 loss (million DKK)", xticks=[])
    reporting.save_figure(figure, "exp5_descriptive")


def plot_diagnostics(losses: np.ndarray, mu: float) -> None:
    """Figure 5: mean excess plot, theta(u) curve and Hill plot."""
    u = uniform_grid(config.DANISH_U_MIN, config.DANISH_U_MAX, config.DANISH_U_STEP)
    figure, (first, second, third) = plt.subplots(1, 3, figsize=(15, 4.2))
    tail = threshold.empirical_tail(losses, u)
    enough = tail["count"] >= config.DANISH_MIN_EXCEEDANCES
    first.plot(u[enough], tail["mean_excess"][enough], ".", color="blue", label="empirical")
    first.set(title="Mean excess", xlabel="threshold u", ylabel="e(u)")
    first.legend()
    curve = uniform_grid(config.DANISH_THETA_U_MIN, config.DANISH_DECAY_U_MAX + 7.0,
                         config.DANISH_CURVE_STEP)
    second.plot(curve, empirical_theta(losses, curve, mu)["theta"], color="blue",
                label="empirical")
    second.set(title="theta-index curve", xlabel="threshold u", ylabel="theta(u)")
    second.legend()
    orders = np.arange(config.HILL_K_MIN, min(config.HILL_K_MAX, losses.size - 1) + 1)
    hill = hill_table(losses, orders)
    third.fill_between(orders, hill["lower_kth_threshold"], hill["upper_kth_threshold"],
                       color="lightgrey", label=f"{config.HILL_CONFIDENCE:.0%} band")
    third.plot(orders, hill["tail_index_kth_threshold"], color="black",
               label="threshold X_(n-k+1)")
    third.plot(orders, hill["tail_index"], color="tab:red", linestyle="--", linewidth=0.8,
               label="threshold X_(n-k)")
    third.set(title="Hill plot", xlabel="upper order statistics k", ylabel="tail index",
              xscale="log")
    third.legend()
    reporting.save_figure(figure, "exp5_mean_excess_theta_hill")


def plot_decay_and_ratio(decay: dict, ratios: pd.DataFrame) -> None:
    """Figure 6: decay rate with GPD approximation and ratio with its bounds."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    left.plot(decay["u"], decay["empirical"], color="silver", linewidth=3,
              label="empirical, equation (24)")
    left.plot(decay["u"], decay["gpd_single"], "--", color="blue", label="GPD, single fit")
    left.plot(decay["u"], decay["gpd_rolling"], ":", color="darkorange",
              label="GPD, fit per threshold")
    left.plot(decay["u"], decay["smoothed"], color="green", linewidth=0.8,
              label="smoothed log theta")
    left.set(title="Decay rate of theta(u)", xlabel="threshold u", ylabel="theta'(u)/theta(u)")
    left.legend()
    right.fill_between(ratios["u1"], ratios["lower_bound"], ratios["upper_bound"],
                       color="lightgrey", label="Proposition 11 bounds")
    right.plot(ratios["u1"], ratios["ratio"], color="blue", label="empirical ratio")
    right.set(title=f"theta(u)/theta(u+{config.RATIO_OFFSET:g})", xlabel="attachment level u",
              ylabel="ratio", ylim=(0, 22))
    right.legend()
    reporting.save_figure(figure, "exp5_decay_ratio_bounds")


def shade_regimes(axis: plt.Axes, x: np.ndarray, labels: np.ndarray) -> None:
    """Background colour of each contiguous regime, one legend entry per regime."""
    edges = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    seen: set[str] = set()
    for start, stop in zip(np.r_[0, edges], np.r_[edges, len(x)]):
        label = labels[start]
        axis.axvspan(x[start], x[min(stop, len(x) - 1)], color=REGIME_COLOURS[label], linewidth=0,
                     label=None if label in seen else label)
        seen.add(label)


def plot_regimes(losses: np.ndarray, mu: float, curves: dict) -> None:
    """Figure 7: curvature and theta with regimes, against u (top) and p (bottom)."""
    levels = np.linspace(config.DANISH_P_MIN, config.DANISH_P_MAX, 481)
    profile = estimators.plugin_profile(losses, levels)
    at_var = np.interp(profile["var"], curves["u"], curves["curvature"],
                       left=np.nan, right=np.nan)
    gpd_at_var = np.interp(profile["var"], curves["u"], curves["gpd"], left=np.nan, right=np.nan)
    shown = curves["u"] >= config.DANISH_CURVE_U_MIN
    u_axis = curves["u"][shown]
    rows = (
        (u_axis, u_axis, curves["curvature"][shown], curves["gpd"][shown],
         curves["theta"][shown], "attachment level u"),
        (levels, profile["var"], at_var, gpd_at_var, profile["theta"], "probability level p"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for (left, right), (x, u, curvature, gpd, values, xlabel) in zip(axes, rows):
        labels = threshold.classify_regime(curvature, u, mu, config.TRANSITION_EPSILON)
        for axis in (left, right):
            shade_regimes(axis, x, labels)
        left.plot(x, curvature, color="blue", label="empirical")
        left.plot(x, gpd, color="darkgreen", label="GPD, single fit")
        left.plot(x, (u - mu) ** -2.0, "--", color="black", label="(u - mu)^-2 (e' = 0)")
        left.set(title="Curvature of log theta", xlabel=xlabel, ylabel="curvature")
        right.plot(x, values, color="black", label="theta")
        right.set(title="theta-index", xlabel=xlabel, ylabel="theta")
        left.legend(fontsize=8)
        right.legend(fontsize=8)
    reporting.save_figure(figure, "exp5_regimes")


def main() -> dict:
    """Run the analysis and save the tables, metrics and figures."""
    losses = load_danish_fire()["loss"].to_numpy()
    mu = float(losses.mean())
    decay = decay_data(losses, mu)
    ratios = ratio_data(losses, mu, decay["u"], config.RATIO_OFFSET)
    curves, shares = curvature_analysis(losses, mu)
    orders = np.array(config.HILL_REPORT_K)
    hill_all = hill_table(losses, np.arange(config.HILL_K_MIN, config.HILL_K_MAX + 1))
    reported = threshold_table(losses, mu, decay)
    levels = level_table(losses, mu, curves)
    main_shares = shares[(shares["estimator"] == "equation (27)")
                         & (shares["window"] == config.SMOOTHING_WINDOW)
                         & (shares["epsilon"] == config.TRANSITION_EPSILON)]

    high = ratios["u1"] >= 30.0
    metrics = {
        "n": losses.size,
        "mean": mu,
        "theta_at_thresholds": dict(zip(reported["u"].astype(int), reported["theta"])),
        "theta_monotone_violations_u10_to_60": int(np.sum(np.diff(
            empirical_theta(losses, uniform_grid(10.0, 60.0, 1.0), mu)["theta"]) > 0)),
        "hill_tail_index_min": hill_all["tail_index"].min(),
        "hill_tail_index_max": hill_all["tail_index"].max(),
        "hill_kth_threshold_min": hill_all["tail_index_kth_threshold"].min(),
        "hill_kth_threshold_max": hill_all["tail_index_kth_threshold"].max(),
        "decay_rate_all_negative": bool(np.all(decay["empirical"] < 0)),
        "max_rel_gap_gpd_single_vs_empirical_decay":
            np.max(np.abs(decay["gpd_single"] / decay["empirical"] - 1)),
        "median_rel_gap_gpd_single_vs_empirical_decay":
            np.median(np.abs(decay["gpd_single"] / decay["empirical"] - 1)),
        "ratio_at_first_attachment": ratios["ratio"].iloc[0],
        "first_attachment": ratios["u1"].iloc[0],
        "share_ratios_within_bounds": ratios["within_bounds"].mean(),
        "share_ratios_within_bounds_u_below_30": ratios.loc[~high, "within_bounds"].mean(),
        "share_ratios_within_bounds_u_from_30": ratios.loc[high, "within_bounds"].mean(),
        "max_relative_bound_violation": ratios["relative_violation"].max(),
        "gpd_fit_at_q90": dict(zip(("shape", "scale"), threshold.fit_gpd(
            losses, float(np.quantile(losses, config.GPD_FIT_LEVEL))))),
        "curvature_at_u10": np.interp(10.0, curves["u"], curves["curvature"]),
        "boundary_at_u10": (config.DANISH_CURVE_U_MIN - mu) ** -2.0,
        "regime_shares": main_shares.drop(columns=["estimator", "window", "epsilon"])
            .to_dict("records"),
    }
    reporting.save_table(descriptive_table(losses), "exp5_descriptive")
    reporting.save_table(reported, "exp5_thresholds")
    reporting.save_table(hill_table(losses, orders), "exp5_hill")
    reporting.save_table(ratios[ratios["u1"].isin(ratios["u1"].iloc[::20])], "exp5_ratio_bounds")
    reporting.save_table(shares, "exp5_regime_shares")
    reporting.save_table(levels, "exp5_levels")
    reporting.save_metrics(metrics, "exp5_metrics")
    plot_descriptive(losses)
    plot_diagnostics(losses, mu)
    plot_decay_and_ratio(decay, ratios)
    plot_regimes(losses, mu, curves)
    print(reported.to_string(index=False))
    print(levels.to_string(index=False))
    print({key: value for key, value in metrics.items() if key != "regime_shares"})
    print(main_shares.to_string(index=False))
    return metrics


if __name__ == "__main__":
    main()
