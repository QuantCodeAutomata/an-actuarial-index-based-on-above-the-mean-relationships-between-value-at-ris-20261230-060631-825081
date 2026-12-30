"""Experiment 2: nonparametric estimation of the theta-index (paper Section 3).

Plug-in estimator of equation (6), kernel smoother of Remark 3, strong
consistency of Theorem 1 and the representations of Theorem 2.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, distributions, estimators, reporting, theta


def true_theta(family: str, shape: float | None, p: float) -> float:
    """Closed-form theta_p of a simulated model."""
    return distributions.theta_closed_form(family, p, shape)


def draw(family: str, shape: float | None, n: int, rng: np.random.Generator) -> np.ndarray:
    """iid sample of size n from a loss model."""
    return distributions.make_model(family, shape).rvs(size=n, random_state=rng)


def consistency_study(rng: np.random.Generator) -> pd.DataFrame:
    """Bias, RMSE and tolerance-band coverage of the plug-in estimator."""
    rows = []
    for label, family, shape in config.EXP2_MODELS:
        for n in config.SAMPLE_SIZES:
            levels = np.array([p for p in config.CONSISTENCY_LEVELS
                               if n * (1 - p) >= config.MIN_EXPECTED_EXCEEDANCES - 1e-9])
            if levels.size == 0:
                continue
            estimates = np.array([
                estimators.plugin_profile(draw(family, shape, n, rng), levels)["theta"]
                for _ in range(config.REPLICATIONS)
            ])
            for column, p in enumerate(levels):
                truth = true_theta(family, shape, p)
                values = estimates[:, column]
                defined = values[np.isfinite(values)]
                error = defined - truth
                rows.append({
                    "model": label, "p": p, "n": n, "theta": truth,
                    "mean_estimate": defined.mean(), "bias": error.mean(),
                    "rmse": np.sqrt(np.mean(error**2)),
                    "relative_rmse": np.sqrt(np.mean(error**2)) / truth,
                    # undefined estimates count as outside the band
                    "share_within_band": np.sum(
                        np.abs(error) <= config.TOLERANCE_BAND * truth) / values.size,
                    "share_undefined": 1.0 - defined.size / values.size,
                })
    return pd.DataFrame(rows)


def rmse_rates(study: pd.DataFrame) -> pd.DataFrame:
    """Slope of log RMSE on log n per model and level (-0.5 is the Monte Carlo rate)."""
    rows = []
    for (model, p), group in study.groupby(["model", "p"], sort=False):
        slope = np.polyfit(np.log(group["n"]), np.log(group["rmse"]), 1)[0]
        rows.append({"model": model, "p": p, "n_from": group["n"].min(),
                     "n_to": group["n"].max(), "log_rmse_slope": slope,
                     "rmse_decreasing": bool(np.all(np.diff(group["rmse"]) < 0))})
    return pd.DataFrame(rows)


def trajectories(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Single-sample paths of the estimator along nested samples (Theorem 1)."""
    p = config.TRAJECTORY_LEVEL
    start = int(np.ceil(config.MIN_EXPECTED_EXCEEDANCES / (1 - p)))
    sizes = np.unique(np.geomspace(start, config.TRAJECTORY_N, 60).astype(int))
    paths, rows = {}, []
    for label, family, shape in config.EXP2_MODELS:
        sample = draw(family, shape, config.TRAJECTORY_N, rng)
        path = np.array([estimators.theta_plugin(sample[:n], p) for n in sizes])
        truth = true_theta(family, shape, p)
        paths[label] = (sizes, path / truth - 1.0)
        for low, high in zip((start, 1_000, 10_000, 100_000), (1_000, 10_000, 100_000,
                                                               config.TRAJECTORY_N)):
            window = np.abs(path[(sizes >= low) & (sizes <= high)] / truth - 1.0)
            rows.append({"model": label, "p": p, "n_from": low, "n_to": high,
                         "max_abs_relative_error": np.nanmax(window)})
    return pd.DataFrame(rows), paths


def smoother_levels(family: str, shape: float | None, n: int) -> np.ndarray:
    """Equally spaced p_k in D_X^+ that keep the minimum expected exceedance count."""
    low = distributions.domain_lower(family, shape) + config.KERNEL_DOMAIN_MARGIN
    high = 1.0 - config.MIN_EXPECTED_EXCEEDANCES / n
    return np.linspace(low, high, config.KERNEL_LEVELS)


def smoother_study(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Error of the raw and kernel-smoothed profiles for small samples (Remark 3)."""
    rows, examples = [], {}
    for label, family, shape in config.EXP2_MODELS:
        for n in config.KERNEL_SAMPLE_SIZES:
            levels = smoother_levels(family, shape, n)
            truth = np.array([true_theta(family, shape, p) for p in levels])
            silverman = estimators.silverman_bandwidth(levels)
            raw = np.empty((config.REPLICATIONS, levels.size))
            smooth = {m: np.empty_like(raw) for m in config.BANDWIDTH_MULTIPLIERS}
            for i in range(config.REPLICATIONS):
                raw[i] = estimators.plugin_profile(draw(family, shape, n, rng), levels)["theta"]
                for multiplier, values in smooth.items():
                    values[i] = estimators.kernel_smooth(
                        levels, raw[i], levels, multiplier * silverman)
            fifth = levels.size // 5
            regions = {"all": slice(None), "lower_fifth": slice(0, fifth),
                       "middle": slice(fifth, -fifth), "upper_fifth": slice(-fifth, None)}
            variants = [("plug-in", 0.0, raw)] + [
                ("kernel", m, values) for m, values in smooth.items()]
            for name, multiplier, values in variants:
                for region, part in regions.items():
                    selected, target = values[:, part], truth[part]
                    error = selected - target
                    rows.append({
                        "model": label, "n": n, "estimator": name,
                        "bandwidth_multiplier": multiplier,
                        "bandwidth": multiplier * silverman, "region": region,
                        "rmse": np.sqrt(np.nanmean(error**2)),
                        "median_abs_error": np.nanmedian(np.abs(error)),
                        "abs_bias": np.mean(np.abs(np.nanmean(error, axis=0))),
                        "std": np.mean(np.nanstd(selected, axis=0)),
                        # mean absolute jump between neighbouring levels of one profile
                        "local_fluctuation": np.nanmean(np.abs(np.diff(selected, axis=1))),
                    })
            if n == config.KERNEL_SAMPLE_SIZES[-1]:
                examples[label] = (levels, truth, raw[0], smooth[1.0][0])
    return pd.DataFrame(rows), examples


def closed_form_theorem2() -> pd.DataFrame:
    """Equations (7)-(9) with the closed-form profile against quadrature ES and VaR."""
    rows = []
    p0 = config.THEOREM2_P0
    for label, family, shape in config.THEOREM2_MODELS:
        model = distributions.make_model(family, shape)
        mean = model.mean()
        es0 = theta.expected_shortfall(model, p0)
        for p in config.THEOREM2_LEVELS:
            integral = theta.theorem2_integral(
                lambda u: true_theta(family, shape, u), p0, p)
            es_rhs, var_rhs = theta.theorem2_ratios(
                true_theta(family, shape, p0), true_theta(family, shape, p), p0, p, integral)
            es, var = theta.expected_shortfall(model, p), model.ppf(p)
            es_lhs = (es - mean) / (es0 - mean)
            var_lhs = (var - mean) / (model.ppf(p0) - mean)
            identity9 = (true_theta(family, shape, p) + 1 - p) / (1 - p) * (var - mean)
            step = config.DERIVATIVE_STEP * (1 - p)
            derivative = theta.central_difference(
                lambda u: theta.expected_shortfall(model, u), p, step)
            rows.append({
                "model": label, "p0": p0, "p": p,
                "es_ratio_direct": es_lhs, "es_ratio_eq7": es_rhs,
                "es_rel_error": abs(es_rhs / es_lhs - 1),
                "var_ratio_direct": var_lhs, "var_ratio_eq8": var_rhs,
                "var_rel_error": abs(var_rhs / var_lhs - 1),
                "identity9_rel_error": abs(identity9 / (es - mean) - 1),
                "es_derivative_rel_error": abs(derivative / ((es - var) / (1 - p)) - 1),
            })
    return pd.DataFrame(rows)


def theorem2_from_profile(grid: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ES and VaR growth ratios of equations (7)-(8) from a theta profile on ``grid``.

    The grid starts at p0; the integral uses the trapezoidal rule.
    """
    p0, levels = config.THEOREM2_P0, np.array(config.THEOREM2_LEVELS)
    integrand = values / ((1 - grid) * (1 - grid + values))
    steps = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(grid)
    integral = np.interp(levels, grid, np.concatenate([[0.0], np.cumsum(steps)]))
    theta_p = np.interp(levels, grid, values)
    ratios = [theta.theorem2_ratios(values[0], t, p0, p, i)
              for t, p, i in zip(theta_p, levels, integral)]
    es_growth, var_growth = np.array(ratios).T
    return es_growth, var_growth


def empirical_theorem2_replication(sample: np.ndarray, grid: np.ndarray) -> dict:
    """Growth ratios from one sample, by Theorem 2 and directly.

    The profile on ``grid`` (from p0 upwards) is used raw and kernel-smoothed.
    Returns arrays over THEOREM2_LEVELS keyed by estimator and quantity.
    """
    p0, levels = config.THEOREM2_P0, np.array(config.THEOREM2_LEVELS)
    profile = estimators.plugin_profile(sample, grid)
    smoothed = estimators.kernel_smooth(
        grid, profile["theta"], grid, estimators.silverman_bandwidth(grid))
    ends = estimators.plugin_profile(sample, np.append(p0, levels))
    out = {
        "direct_es": (ends["es"][1:] - ends["mean"]) / (ends["es"][0] - ends["mean"]),
        "direct_var": (ends["var"][1:] - ends["mean"]) / (ends["var"][0] - ends["mean"]),
    }
    for name, values in (("plug-in", profile["theta"]), ("kernel", smoothed)):
        out[f"{name}_es"], out[f"{name}_var"] = theorem2_from_profile(grid, values)
    return out


def smoothing_bias_theorem2(exact: pd.DataFrame) -> pd.DataFrame:
    """Error of equations (7)-(8) when the true profile is kernel-smoothed (no sampling noise)."""
    p0, levels = config.THEOREM2_P0, np.array(config.THEOREM2_LEVELS)
    grid = np.linspace(p0, levels.max(), config.THEOREM2_GRID_POINTS)
    bandwidth = estimators.silverman_bandwidth(grid)
    rows = []
    for label, family, shape in config.THEOREM2_MODELS:
        truth = np.array([true_theta(family, shape, u) for u in grid])
        smoothed = estimators.kernel_smooth(grid, truth, grid, bandwidth)
        ratios = theorem2_from_profile(grid, smoothed)
        target = exact[exact["model"] == label]
        for column, p in enumerate(levels):
            rows.append({
                "model": label, "p": p, "bandwidth": bandwidth,
                "es_rel_error": ratios[0][column] / target["es_ratio_direct"].iloc[column] - 1,
                "var_rel_error": ratios[1][column] / target["var_ratio_direct"].iloc[column] - 1,
            })
    return pd.DataFrame(rows)


def empirical_theorem2(rng: np.random.Generator, exact: pd.DataFrame) -> pd.DataFrame:
    """Estimation error of Theorem 2 with the empirical theta profile."""
    levels = config.THEOREM2_LEVELS
    grid = np.linspace(config.THEOREM2_P0, max(levels), config.THEOREM2_GRID_POINTS)
    rows = []
    for label, family, shape in config.THEOREM2_MODELS:
        truth = exact[exact["model"] == label]
        for n in config.THEOREM2_SAMPLE_SIZES:
            runs = [empirical_theorem2_replication(draw(family, shape, n, rng), grid)
                    for _ in range(config.THEOREM2_REPLICATIONS)]
            for estimator in ("direct", "plug-in", "kernel"):
                for quantity in ("es", "var"):
                    values = np.array([run[f"{estimator}_{quantity}"] for run in runs])
                    target = truth[f"{quantity}_ratio_direct"].to_numpy()
                    direct = np.array([run[f"direct_{quantity}"] for run in runs])
                    relative = values / target - 1
                    for column, p in enumerate(levels):
                        rows.append({
                            "model": label, "n": n, "p": p, "estimator": estimator,
                            "quantity": quantity, "true_ratio": target[column],
                            "mean_relative_error": np.nanmean(relative[:, column]),
                            "rms_relative_error": np.sqrt(np.nanmean(relative[:, column]**2)),
                            "rms_gap_to_empirical_ratio": np.sqrt(np.nanmean(
                                (values[:, column] / direct[:, column] - 1)**2)),
                        })
    return pd.DataFrame(rows)


def plot_consistency(study: pd.DataFrame, paths: dict) -> None:
    """RMSE against n and single-sample trajectories."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    at_level = study[study["p"] == config.TRAJECTORY_LEVEL]
    for model, group in at_level.groupby("model", sort=False):
        axes[0].loglog(group["n"], group["relative_rmse"], marker="o", label=model)
    axes[0].set(title=f"Plug-in estimator, p = {config.TRAJECTORY_LEVEL}",
                xlabel="Sample size n", ylabel="RMSE / theta")
    axes[0].legend()
    for model, (sizes, error) in paths.items():
        axes[1].semilogx(sizes, error, label=model)
    for sign in (-1, 1):
        axes[1].axhline(sign * config.TOLERANCE_BAND, color="grey", linestyle="--")
    axes[1].set(title="Single-sample trajectories", xlabel="Sample size n",
                ylabel="Relative error of theta", ylim=(-0.6, 0.6))
    axes[1].legend(ncol=2, fontsize=8)
    reporting.save_figure(figure, "exp2_consistency")


def plot_smoother(examples: dict) -> None:
    """True, plug-in and kernel-smoothed profiles of one sample per model."""
    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, (model, (levels, truth, raw, smooth)) in zip(axes.ravel(), examples.items()):
        axis.plot(levels, truth, color="black", label="true")
        axis.plot(levels, raw, color="tab:blue", linestyle=":", label="plug-in")
        axis.plot(levels, smooth, color="tab:red", linestyle="--", label="kernel")
        axis.set(title=f"{model}, n = {config.KERNEL_SAMPLE_SIZES[-1]}",
                 xlabel="Probability level p", ylabel=r"$\theta_p(X)$")
        axis.legend()
    for axis in axes.ravel()[len(examples):]:
        axis.axis("off")
    reporting.save_figure(figure, "exp2_kernel_smoothing")


def main() -> None:
    """Run the simulation studies and save tables, metrics and figures."""
    rng = np.random.default_rng(config.SEED)
    study = consistency_study(rng)
    rates = rmse_rates(study)
    bands, paths = trajectories(rng)
    smoother, examples = smoother_study(rng)
    exact = closed_form_theorem2()
    empirical = empirical_theorem2(rng, exact)
    smoothing_bias = smoothing_bias_theorem2(exact)

    overall = smoother[(smoother["region"] == "all")
                       & smoother["bandwidth_multiplier"].isin([0.0, 1.0])]
    pivot = overall.pivot_table(index=["model", "n"], columns="estimator",
                                values=["rmse", "median_abs_error", "local_fluctuation"])
    largest = study[study["n"] == study["n"].max()]
    largest_empirical = empirical[empirical["n"] == max(config.THEOREM2_SAMPLE_SIZES)]
    metrics = {
        "replications": config.REPLICATIONS,
        "max_abs_relative_bias_largest_n": (largest["bias"] / largest["theta"]).abs().max(),
        "max_relative_rmse_largest_n": largest["relative_rmse"].max(),
        "min_share_within_band_largest_n": largest["share_within_band"].min(),
        "series_with_decreasing_rmse": int(rates["rmse_decreasing"].sum()),
        "series_checked": len(rates),
        "median_log_rmse_slope": rates["log_rmse_slope"].median(),
        "kernel_to_plugin_rmse_ratio_range": [
            (pivot[("rmse", "kernel")] / pivot[("rmse", "plug-in")]).min(),
            (pivot[("rmse", "kernel")] / pivot[("rmse", "plug-in")]).max()],
        "kernel_to_plugin_fluctuation_ratio_range": [
            (pivot[("local_fluctuation", "kernel")]
             / pivot[("local_fluctuation", "plug-in")]).min(),
            (pivot[("local_fluctuation", "kernel")]
             / pivot[("local_fluctuation", "plug-in")]).max()],
        "theorem2_max_es_rel_error": exact["es_rel_error"].max(),
        "theorem2_max_var_rel_error": exact["var_rel_error"].max(),
        "identity9_max_rel_error": exact["identity9_rel_error"].max(),
        "es_derivative_max_rel_error": exact["es_derivative_rel_error"].max(),
        "empirical_theorem2_max_rms_rel_error_largest_n": {
            name: group["rms_relative_error"].max()
            for name, group in largest_empirical.groupby("estimator")},
        "smoothing_bias_max_es_rel_error": smoothing_bias["es_rel_error"].abs().max(),
        "smoothing_bias_max_var_rel_error": smoothing_bias["var_rel_error"].abs().max(),
        "median_abs_error_kernel_to_plugin_range": [
            (pivot[("median_abs_error", "kernel")] / pivot[("median_abs_error", "plug-in")]).min(),
            (pivot[("median_abs_error", "kernel")]
             / pivot[("median_abs_error", "plug-in")]).max()],
    }
    reporting.save_table(study, "exp2_consistency")
    reporting.save_table(rates, "exp2_rmse_rates")
    reporting.save_table(bands, "exp2_trajectory_bands")
    reporting.save_table(smoother, "exp2_kernel_smoothing")
    reporting.save_table(exact, "exp2_theorem2_closed_form")
    reporting.save_table(empirical, "exp2_theorem2_empirical")
    reporting.save_table(smoothing_bias, "exp2_theorem2_smoothing_bias")
    reporting.save_metrics(metrics, "exp2_metrics")
    plot_consistency(study, paths)
    plot_smoother(examples)
    print(study.to_string(index=False))
    print(rates.to_string(index=False))
    print(bands.to_string(index=False))
    print(overall.to_string(index=False))
    print(exact.to_string(index=False))
    print(empirical[empirical["p"] == 0.99].to_string(index=False))
    print(smoothing_bias.to_string(index=False))
    print(metrics)


if __name__ == "__main__":
    main()
