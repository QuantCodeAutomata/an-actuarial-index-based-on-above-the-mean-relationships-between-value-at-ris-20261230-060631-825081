"""Experiment 3: Euler risk contributions through the theta-index and FES (paper Section 4).

Monte Carlo study of a three-component lognormal portfolio under a Gaussian
copula: FES contributions (Proposition 7), theta contributions and VaR
contributions (Proposition 8), the zero-sum property (Proposition 9) and the
coherent upper bound (Proposition 10).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import lognormal_portfolio
from src import allocation, config, lognormal_reference, reporting

KEYS = ["rho", "p"]


def run_replication(components: np.ndarray, rho: float) -> tuple[list, list, list]:
    """All Section 4 quantities of one sample at every level.

    Returns rows per (level), per (level, component) and per (level, tuning
    parameter of the VaR-contribution estimators).
    """
    levels = config.ALLOCATION_LEVELS
    aggregate = components.sum(axis=1)
    mean_j = components.mean(axis=0)
    mean = float(aggregate.mean())
    measures = allocation.tail_measures(aggregate, levels)
    d = components.shape[1]
    standalone = [allocation.tail_measures(components[:, j], levels) for j in range(d)]
    perturbed = {h: allocation.perturbed_measures(components, aggregate, levels, h)
                 for h in config.DERIVATIVE_STEPS}
    level_rows, component_rows, tuning_rows = [], [], []

    for i, p in enumerate(levels):
        var, es = measures[i]
        theta = allocation.theta_index(es, var, mean, p)
        es_j = allocation.es_contributions(components, aggregate, var)
        kernel = {
            b: allocation.var_contributions_kernel(
                components, aggregate, var, b * var, config.KERNEL_TRUNCATION)
            for b in config.KERNEL_REL_BANDWIDTHS
        }
        var_kernel = kernel[config.KERNEL_REL_BANDWIDTH_MAIN]
        theta_19 = allocation.theta_contribution(theta, es_j, es, var_kernel, var, mean_j, mean)

        # theta_p(X_j | X) from d/dh theta_p(X + h X_j), independent of any VaR contribution
        formula, theta_numeric = {}, {}
        for h in config.DERIVATIVE_STEPS:
            theta_numeric[h], _ = allocation.directional_derivatives(
                perturbed[h], i, p, mean_j, mean, h, config.FES_TEST_THETA)
            formula[h] = allocation.var_contribution(
                es_j, mean_j, theta_numeric[h], theta, var, mean, p)
        main = config.DERIVATIVE_STEP_MAIN
        var_formula, theta_fd = formula[main], theta_numeric[main]

        _, fes_numeric = allocation.directional_derivatives(
            perturbed[min(config.DERIVATIVE_STEPS)], i, p, mean_j, mean,
            min(config.DERIVATIVE_STEPS), config.FES_TEST_THETA)
        fes_j = allocation.fes(es_j, mean_j, config.FES_TEST_THETA, p)
        fes_total = allocation.fes(es, mean, config.FES_TEST_THETA, p)

        es_alone = np.array([standalone[j][i][1] for j in range(d)])
        var_alone = np.array([standalone[j][i][0] for j in range(d)])
        fes_alone = allocation.fes(es_alone, mean_j, theta, p)

        theta_j_alone = allocation.standalone_theta(es_j, var_kernel, mean_j, p)
        level_rows.append({
            "rho": rho, "p": p, "var": var, "es": es, "mean": mean, "theta": theta,
            "fes_at_theta_rel_gap": allocation.fes(es, mean, theta, p) / var - 1.0,
            "fes_allocation_rel_error": fes_j.sum() / fes_total - 1.0,
            "fes_contribution_derivative_max_rel_error": np.max(np.abs(fes_numeric / fes_j - 1)),
            "sum_theta_eq19": theta_19.sum(),
            "sum_theta_numeric": theta_fd.sum(),
            "sum_abs_theta_eq19": np.abs(theta_19).sum(),
            "sum_var_j_kernel_rel_gap": var_kernel.sum() / var - 1.0,
            "sum_var_j_formula_rel_gap": var_formula.sum() / var - 1.0,
            "sum_fes_standalone": fes_alone.sum(),
            "sum_es_standalone": es_alone.sum(),
            "bound_chain_holds": bool(var <= fes_alone.sum() <= es_alone.sum()),
            "components_in_domain": bool(np.all(var_alone > mean_j)),
        })
        for j in range(d):
            component_rows.append({
                "rho": rho, "p": p, "component": j + 1, "mean_j": mean_j[j],
                "es_j": es_j[j], "var_j_kernel": var_kernel[j], "var_j_formula": var_formula[j],
                "theta_j_eq19": theta_19[j], "theta_j_numeric": theta_fd[j],
                "theta_j_standalone": theta_j_alone[j],
                "sign_rule_holds": bool((theta_19[j] > 0) == (theta_j_alone[j] > theta)),
                "var_j_above_mean": bool(var_kernel[j] > mean_j[j]),
                "fes_j": fes_j[j],
            })
        for b, values in kernel.items():
            for j in range(d):
                tuning_rows.append({"rho": rho, "p": p, "component": j + 1,
                                    "estimator": "kernel", "tuning": b, "var_j": values[j]})
        for h, values in formula.items():
            for j in range(d):
                tuning_rows.append({"rho": rho, "p": p, "component": j + 1,
                                    "estimator": "equation (20)", "tuning": h,
                                    "var_j": values[j]})
    return level_rows, component_rows, tuning_rows


def reference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Noise-free quadrature values per (rho, p) and per component."""
    level_rows, component_rows = [], []
    for rho in config.CORRELATIONS:
        for p in config.ALLOCATION_LEVELS:
            ref = lognormal_reference.reference_contributions(config.MARGINAL_SIGMAS, rho, p)
            alone = lognormal_reference.standalone_measures(config.MARGINAL_SIGMAS, p)
            theta = allocation.theta_index(ref["es"], ref["var"], ref["mean"], p)
            theta_j = allocation.theta_contribution(
                theta, ref["es_j"], ref["es"], ref["var_j"], ref["var"], ref["mean_j"],
                ref["mean"])
            fes_alone = allocation.fes(alone["es"], alone["mean"], theta, p).sum()
            level_rows.append({
                "rho": rho, "p": p, "var_ref": ref["var"], "es_ref": ref["es"],
                "theta_ref": theta, "sum_var_j_ref_rel_gap": ref["var_j"].sum() / ref["var"] - 1,
                "sum_fes_standalone_ref": fes_alone,
                "sum_es_standalone_ref": alone["es"].sum(),
            })
            for j in range(len(config.MARGINAL_SIGMAS)):
                component_rows.append({
                    "rho": rho, "p": p, "component": j + 1, "es_j_ref": ref["es_j"][j],
                    "var_j_ref": ref["var_j"][j], "theta_j_ref": theta_j[j]})
    return pd.DataFrame(level_rows), pd.DataFrame(component_rows)


def summarise(levels: pd.DataFrame, components: pd.DataFrame, tuning: pd.DataFrame,
              level_ref: pd.DataFrame, component_ref: pd.DataFrame
              ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Means and Monte Carlo dispersion across replications."""
    grouped = levels.groupby(KEYS)
    summary = grouped[["var", "es", "theta", "sum_fes_standalone", "sum_es_standalone"]].mean()
    summary["var_std"] = grouped["var"].std()
    summary["theta_std"] = grouped["theta"].std()
    for column in ["fes_at_theta_rel_gap", "fes_allocation_rel_error",
                   "fes_contribution_derivative_max_rel_error", "sum_theta_eq19",
                   "sum_theta_numeric", "sum_var_j_kernel_rel_gap",
                   "sum_var_j_formula_rel_gap"]:
        summary[f"max_abs_{column}"] = grouped[column].agg(lambda s: s.abs().max())
    summary["mean_sum_abs_theta_eq19"] = grouped["sum_abs_theta_eq19"].mean()
    summary["share_bound_chain_holds"] = grouped["bound_chain_holds"].mean()
    summary["share_components_in_domain"] = grouped["components_in_domain"].mean()
    summary["fes_bound_position"] = (
        (summary["sum_fes_standalone"] - summary["var"])
        / (summary["sum_es_standalone"] - summary["var"]))
    summary = summary.reset_index().merge(level_ref, on=KEYS)

    keys = KEYS + ["component"]
    values = ["es_j", "var_j_kernel", "var_j_formula", "theta_j_eq19", "theta_j_numeric",
              "theta_j_standalone", "fes_j"]
    grouped = components.groupby(keys)
    table = grouped[values].mean()
    for column in ["var_j_kernel", "var_j_formula", "theta_j_eq19", "theta_j_numeric"]:
        table[f"{column}_std"] = grouped[column].std()
    table["share_sign_rule_holds"] = grouped["sign_rule_holds"].mean()
    table = table.reset_index().merge(component_ref, on=keys)

    stability = tuning.merge(component_ref, on=keys)
    stability["squared_error"] = (stability["var_j"] - stability["var_j_ref"]) ** 2
    grouped = stability.groupby(keys + ["estimator", "tuning"])
    stability = grouped.agg(mean_estimate=("var_j", "mean"), std=("var_j", "std"),
                            reference=("var_j_ref", "first"),
                            rmse=("squared_error", "mean")).reset_index()
    stability["rmse"] = np.sqrt(stability["rmse"])
    stability["bias"] = stability["mean_estimate"] - stability["reference"]
    return summary, table, stability


def plot_stability(stability: pd.DataFrame) -> None:
    """RMSE of the VaR contribution estimators, largest component."""
    component = len(config.MARGINAL_SIGMAS)
    part = stability[stability["component"] == component]
    figure, axes = plt.subplots(1, len(config.CORRELATIONS), figsize=(13, 4), sharey=True)
    for axis, rho in zip(axes, config.CORRELATIONS):
        for (estimator, tune), group in part[part["rho"] == rho].groupby(["estimator", "tuning"]):
            symbol = "b" if estimator == "kernel" else "h"
            axis.plot(group["p"].astype(str), group["rmse"], marker="o",
                      linestyle="-" if estimator == "kernel" else "--",
                      label=f"{estimator}, {symbol} = {tune}")
        axis.set(title=rf"$\rho$ = {rho}", xlabel="Probability level p", yscale="log")
    axes[0].set_ylabel(rf"RMSE of VaR$_p(X_{component}|X)$")
    axes[0].legend(fontsize=7)
    reporting.save_figure(figure, "exp3_var_contribution_stability")


def plot_bounds(summary: pd.DataFrame) -> None:
    """VaR, sum of standalone FES and sum of standalone ES."""
    figure, axes = plt.subplots(1, len(config.CORRELATIONS), figsize=(13, 4), sharey=True)
    width = 0.27
    positions = np.arange(len(config.ALLOCATION_LEVELS))
    series = [("var", r"VaR$_p(X)$"), ("sum_fes_standalone", r"$\sum$ FES$_p(X_i;\theta_p)$"),
              ("sum_es_standalone", r"$\sum$ ES$_p(X_i)$")]
    for axis, rho in zip(axes, config.CORRELATIONS):
        part = summary[summary["rho"] == rho]
        for offset, (column, label) in enumerate(series):
            axis.bar(positions + (offset - 1) * width, part[column], width, label=label)
        axis.set_xticks(positions, [str(p) for p in config.ALLOCATION_LEVELS])
        axis.set(title=rf"$\rho$ = {rho}", xlabel="Probability level p")
    axes[0].set_ylabel("Loss units")
    axes[0].legend()
    reporting.save_figure(figure, "exp3_upper_bounds")


def main() -> None:
    """Run the replications and save summary tables, metrics and figures."""
    rng = np.random.default_rng(config.SEED)
    level_rows, component_rows, tuning_rows = [], [], []
    for rho in config.CORRELATIONS:
        for _ in range(config.ALLOCATION_REPLICATIONS):
            sample = lognormal_portfolio(rng, config.MARGINAL_SIGMAS, rho,
                                         config.ALLOCATION_SCENARIOS)
            rows = run_replication(sample, rho)
            for store, new in zip((level_rows, component_rows, tuning_rows), rows):
                store.extend(new)
        print(f"rho={rho} done", flush=True)

    level_ref, component_ref = reference_tables()
    component_frame = pd.DataFrame(component_rows)
    summary, contributions, stability = summarise(
        pd.DataFrame(level_rows), component_frame, pd.DataFrame(tuning_rows),
        level_ref, component_ref)

    main_rows = stability[
        ((stability["estimator"] == "kernel")
         & (stability["tuning"] == config.KERNEL_REL_BANDWIDTH_MAIN))
        | ((stability["estimator"] == "equation (20)")
           & (stability["tuning"] == config.DERIVATIVE_STEP_MAIN))]
    std = main_rows.pivot_table(index=KEYS + ["component"], columns="estimator", values="std")
    rmse = main_rows.pivot_table(index=KEYS + ["component"], columns="estimator", values="rmse")
    std_ratio = std["equation (20)"] / std["kernel"]
    rmse_ratio = rmse["equation (20)"] / rmse["kernel"]
    gap = (contributions["var_j_formula"] - contributions["var_j_kernel"]).abs()
    spread = np.sqrt(contributions["var_j_formula_std"] ** 2
                     + contributions["var_j_kernel_std"] ** 2)
    metrics = {
        "scenarios": config.ALLOCATION_SCENARIOS,
        "replications": config.ALLOCATION_REPLICATIONS,
        "max_abs_fes_at_theta_rel_gap": summary["max_abs_fes_at_theta_rel_gap"].max(),
        "max_abs_fes_allocation_rel_error": summary["max_abs_fes_allocation_rel_error"].max(),
        "max_fes_contribution_derivative_rel_error":
            summary["max_abs_fes_contribution_derivative_max_rel_error"].max(),
        "max_abs_sum_theta_eq19": summary["max_abs_sum_theta_eq19"].max(),
        "max_abs_sum_theta_numeric": summary["max_abs_sum_theta_numeric"].max(),
        "min_mean_sum_abs_theta_eq19": summary["mean_sum_abs_theta_eq19"].min(),
        "max_abs_sum_var_j_kernel_rel_gap": summary["max_abs_sum_var_j_kernel_rel_gap"].max(),
        "max_abs_sum_var_j_formula_rel_gap": summary["max_abs_sum_var_j_formula_rel_gap"].max(),
        "max_formula_kernel_gap_in_std": (gap / spread).max(),
        "std_ratio_formula_to_kernel_range": [std_ratio.min(), std_ratio.max()],
        "std_ratio_formula_to_kernel_median": std_ratio.median(),
        "share_cases_formula_less_variable": (std_ratio < 1).mean(),
        "rmse_ratio_formula_to_kernel_median": rmse_ratio.median(),
        "share_cases_formula_lower_rmse": (rmse_ratio < 1).mean(),
        "min_share_bound_chain_holds": summary["share_bound_chain_holds"].min(),
        "fes_bound_position_range": [summary["fes_bound_position"].min(),
                                     summary["fes_bound_position"].max()],
        "min_share_sign_rule_holds": contributions["share_sign_rule_holds"].min(),
        "sign_rule_violations": int((~component_frame["sign_rule_holds"]).sum()),
        "sign_rule_violations_with_var_j_above_mean":
            int((~component_frame["sign_rule_holds"] & component_frame["var_j_above_mean"]).sum()),
        "max_abs_var_rel_error_vs_reference": (summary["var"] / summary["var_ref"] - 1).abs().max(),
        "max_abs_theta_rel_error_vs_reference":
            (summary["theta"] / summary["theta_ref"] - 1).abs().max(),
    }
    reporting.save_table(summary, "exp3_portfolio_summary")
    reporting.save_table(contributions, "exp3_contributions")
    reporting.save_table(stability, "exp3_var_contribution_stability")
    reporting.save_metrics(metrics, "exp3_metrics")
    plot_stability(stability)
    plot_bounds(summary)
    print(summary.T.to_string())
    print(contributions.to_string(index=False))
    print(metrics)


if __name__ == "__main__":
    main()
