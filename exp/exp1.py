"""Experiment 1: theta-index of standard parametric loss models and theta-ordering.

Reproduces Table 1 and Figures 1-3 of the paper (Section 6) and checks the
closed forms, Propositions 3-4 and Theorem 3 numerically.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, distributions, reporting, theta

FAMILY_GROUPS = (
    ("Student-t", "student", config.STUDENT_NU, r"$\nu$"),
    ("LogNormal", "lognormal", config.LOGNORMAL_SIGMA, r"$\sigma$"),
    ("Gamma", "gamma", config.GAMMA_ALPHA, r"$\alpha$"),
    ("Weibull", "weibull", config.WEIBULL_ALPHA, r"$\alpha$"),
    ("Pareto II (Lomax)", "pareto", config.PARETO_ALPHA, r"$\alpha$"),
    ("GEV", "gev", config.GEV_XI, r"$\xi$"),
)
# Direction of the shape parameter that makes the tail heavier (paper Section 6).
HEAVIER_WITH_LARGER_SHAPE = {
    "student": False, "lognormal": True, "gamma": False,
    "weibull": False, "pareto": False, "gev": True,
}
TRANSFORMS = (
    ("x^2", "convex", np.square),
    ("exp(x)", "convex", np.exp),
    ("log(x)", "concave", np.log),
    ("sqrt(x)", "concave", np.sqrt),
    ("1-exp(-x)", "concave", lambda x: -np.expm1(-x)),
)
LINE_STYLES = ("-", "--", ":", "-.")


def table1_comparison() -> pd.DataFrame:
    """Computed theta next to every entry of paper Table 1."""
    models = distributions.table1_models()
    rows = []
    for level, reported in zip(config.TABLE1_LEVELS, config.PAPER_TABLE1, strict=True):
        for (label, family, shape), paper in zip(models, reported, strict=True):
            value = distributions.theta_closed_form(family, level, shape)
            difference = value - paper
            rows.append({
                "p": level, "model": label, "paper": paper, "computed": value,
                "difference": difference,
                "relative_difference": difference / paper if paper > 0 else np.nan,
                # within one unit of the last printed digit
                "matches_print": abs(difference) <= 10.0 ** -config.TABLE1_DECIMALS,
            })
    return pd.DataFrame(rows)


def monotonicity_grid(lower: float) -> np.ndarray:
    """Levels strictly inside D_X^+ up to the configured upper end."""
    margin = 0.02 * (1.0 - lower)
    return np.linspace(lower + margin, config.MONOTONICITY_P_MAX, config.MONOTONICITY_POINTS)


def validate_model(label: str, family: str, shape: float | None) -> dict:
    """Closed form, domain, invariance and monotonicity checks of one model."""
    model = distributions.make_model(family, shape)
    shifted = distributions.make_model(
        family, shape, loc=config.INVARIANCE_SHIFT, scale=config.INVARIANCE_SCALE)
    closed = np.array([distributions.theta_closed_form(family, p, shape)
                       for p in config.TABLE1_LEVELS])
    numeric = np.array([theta.theta_numeric(model, p) for p in config.TABLE1_LEVELS])
    from_es = np.array([theta.theta_from_es(model, p) for p in config.TABLE1_LEVELS])
    invariant = np.array([theta.theta_numeric(shifted, p) for p in config.TABLE1_LEVELS])

    lower = distributions.domain_lower(family, shape)
    grid = monotonicity_grid(lower)
    values = np.array([distributions.theta_closed_form(family, p, shape) for p in grid])
    derivative_errors = []
    for p, value in zip(grid, values):
        step = config.DERIVATIVE_STEP * min(1.0 - p, p - lower)
        difference = theta.central_difference(
            lambda u: distributions.theta_closed_form(family, u, shape), p, step)
        formula = theta.theta_derivative_formula(model, p, value)
        derivative_errors.append(abs(difference / formula - 1.0))
    return {
        "model": label,
        "domain_lower_closed_form": lower,
        "domain_lower_numeric": theta.domain_lower_numeric(model),
        "max_rel_error_vs_stop_loss": np.max(np.abs(closed / numeric - 1.0)),
        "max_rel_error_vs_es": np.max(np.abs(closed / from_es - 1.0)),
        "max_rel_error_location_scale": np.max(np.abs(invariant / closed - 1.0)),
        "strictly_decreasing": bool(np.all(np.diff(values) < 0)),
        "max_rel_error_derivative": max(derivative_errors),
    }


def transformation_table() -> pd.DataFrame:
    """theta of increasing convex and concave transforms of a Gamma loss (Proposition 3)."""
    shape, rate = config.TRANSFORM_BASE_GAMMA
    base = distributions.make_model("gamma", shape, scale=1.0 / rate)
    rows = []
    for name, kind, transform in TRANSFORMS:
        for p in config.TRANSFORM_LEVELS:
            original = theta.theta_numeric(base, p)
            transformed = theta.theta_transformed(base, transform, p)
            holds = transformed >= original if kind == "convex" else transformed <= original
            rows.append({"transform": name, "kind": kind, "p": p, "theta_X": original,
                         "theta_gX": transformed, "inequality_holds": holds})
    return pd.DataFrame(rows)


def family_ordering() -> pd.DataFrame:
    """Whether theta is ordered by tail weight within each family on a common domain."""
    rows = []
    for title, family, shapes, _ in FAMILY_GROUPS:
        heavier_first = sorted(shapes, reverse=HEAVIER_WITH_LARGER_SHAPE[family])
        lower = max(distributions.domain_lower(family, s) for s in shapes)
        grid = monotonicity_grid(lower)
        curves = np.array([[distributions.theta_closed_form(family, p, s) for p in grid]
                           for s in heavier_first])
        ordered = np.diff(curves, axis=0) < 0
        rows.append({
            "family": title,
            "shapes_heaviest_first": " > ".join(f"{s:g}" for s in heavier_first),
            "p_from": grid[0], "p_to": grid[-1],
            "share_of_levels_ordered": ordered.all(axis=0).mean(),
            "uniformly_ordered": bool(ordered.all()),
        })
    return pd.DataFrame(rows)


def ratio_pairs() -> dict[str, tuple]:
    """(X, Y) pairs of paper Figure 3 as (family, shape)."""
    return {
        "LN1_over_LN0.5": (("lognormal", 0.5), ("lognormal", 1.0)),
        "LN1_over_t2": (("student", 2.0), ("lognormal", 1.0)),
    }


def ratio_at(pair: tuple, p: float) -> float:
    """R_p(X, Y) of a pair of (family, shape) models."""
    model_x, model_y = (distributions.make_model(*spec) for spec in pair)
    return theta.es_ratio(model_x, model_y, p)


def ratio_table() -> pd.DataFrame:
    """R_p at the levels read from paper Figure 3."""
    references = {
        "LN1_over_LN0.5": (config.PAPER_RATIO_LN_LEVELS, config.PAPER_RATIO_LN),
        "LN1_over_t2": (config.PAPER_RATIO_T_LEVELS, config.PAPER_RATIO_T),
    }
    rows = []
    for name, pair in ratio_pairs().items():
        reported = dict(zip(*references[name], strict=True))
        for p in sorted(set(reported) | set(config.RATIO_LEVELS)):
            level = min(p, config.RATIO_P_END)
            rows.append({"pair": name, "p": p, "p_evaluated": level,
                         "computed": ratio_at(pair, level), "paper": reported.get(p, np.nan)})
    return pd.DataFrame(rows)


def theorem3_agreement(pair: tuple) -> float:
    """Share of levels where the sign of dR_p/dp equals the sign of theta_Y - theta_X."""
    lower = max(distributions.domain_lower(*spec) for spec in pair)
    grid = monotonicity_grid(lower)
    agreement = []
    for p in grid:
        step = 1e-3 * min(1.0 - p, p - lower)
        slope = theta.central_difference(lambda u: ratio_at(pair, u), p, step)
        theta_x, theta_y = (distributions.theta_closed_form(f, p, s) for f, s in pair)
        agreement.append(np.sign(slope) == np.sign(theta_y - theta_x))
    return float(np.mean(agreement))


def crossing_level() -> tuple[float, float]:
    """p* where the t(2) and LogNormal(1) profiles intersect, and R_p* there."""
    p_star = theta.find_crossing(
        lambda p: distributions.theta_closed_form("lognormal", p, 1.0),
        lambda p: distributions.theta_closed_form("student", p, 2.0),
        *config.CROSSING_BRACKET)
    return p_star, ratio_at(ratio_pairs()["LN1_over_t2"], p_star)


def profile(family: str, shape: float | None) -> tuple[np.ndarray, np.ndarray]:
    """theta over the plotted range of p, restricted to D_X^+."""
    lower = distributions.domain_lower(family, shape)
    start = max(config.PROFILE_P_MIN, lower + 0.02 * (1.0 - lower))
    grid = np.linspace(start, config.PROFILE_P_MAX, config.PROFILE_POINTS)
    return grid, np.array([distributions.theta_closed_form(family, p, shape) for p in grid])


def plot_shape_invariant() -> None:
    """Paper Figure 1."""
    figure, axis = plt.subplots(figsize=(6, 4))
    for style, (label, family) in zip(
            LINE_STYLES, (("Uniform", "uniform"), ("Normal", "normal"),
                          ("Exponential", "exponential"))):
        axis.plot(*profile(family, None), style, color="black", label=label)
    axis.set(title="Shape invariant loss distributions", xlabel="Probability level p",
             ylabel=r"$\theta_p(X)$")
    axis.legend()
    reporting.save_figure(figure, "exp1_figure1_shape_invariant")


def plot_shape_varying() -> None:
    """Paper Figure 2."""
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for axis, (title, family, shapes, symbol) in zip(axes.ravel(), FAMILY_GROUPS):
        for style, shape in zip(LINE_STYLES, shapes):
            axis.plot(*profile(family, shape), style, color="black",
                      label=f"{symbol} = {shape:g}")
        axis.set(title=f"Loss distribution: {title}", xlabel="Probability level p",
                 ylabel=r"$\theta_p(X)$")
        if family == "pareto":
            axis.set_ylim(0.0, 2.0)  # the alpha = 1.5 profile diverges at its domain end
        axis.legend()
    reporting.save_figure(figure, "exp1_figure2_shape_varying")


def plot_ratios(p_star: float) -> None:
    """Paper Figure 3."""
    titles = {
        "LN1_over_LN0.5": "X ~ LN(0, 0.5), Y ~ LN(0, 1)",
        "LN1_over_t2": "X ~ t(2), Y ~ LN(0, 1)",
    }
    grid = 1.0 - np.geomspace(0.2, 1.0 - config.RATIO_P_END, config.PROFILE_POINTS)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, (name, pair) in zip(axes, ratio_pairs().items()):
        axis.plot(grid, [ratio_at(pair, p) for p in grid], color="black")
        axis.set(title=titles[name], xlabel="Probability level p", ylabel=r"$R_p(X, Y)$")
    axes[1].axvline(p_star, linestyle="--", color="grey", label=f"p* = {p_star:.4f}")
    axes[1].legend()
    reporting.save_figure(figure, "exp1_figure3_es_ratio")


def main() -> None:
    """Run all checks and save tables, metrics and figures."""
    table1 = table1_comparison()
    validation = pd.DataFrame([validate_model(*m) for m in distributions.table1_models()])
    transforms = transformation_table()
    ordering = family_ordering()
    ratios = ratio_table()
    p_star, r_star = crossing_level()
    profile_values = pd.DataFrame([
        {"p": p, "model": label,
         "theta": (distributions.theta_closed_form(family, p, shape)
                   if p > distributions.domain_lower(family, shape) else np.nan)}
        for p in config.FIGURE_LEVELS
        for label, family, shape in distributions.table1_models()
    ])
    cross_family = {
        f"theta_{name}_p{p}": distributions.theta_closed_form(family, p, shape)
        for name, family, shape in (("LN1", "lognormal", 1.0), ("t2", "student", 2.0))
        for p in (0.90, 0.95)
    }
    metrics = {
        "table1_entries": len(table1),
        "table1_matching_entries": int(table1["matches_print"].sum()),
        "max_rel_error_closed_vs_stop_loss": validation["max_rel_error_vs_stop_loss"].max(),
        "max_rel_error_closed_vs_es": validation["max_rel_error_vs_es"].max(),
        "max_abs_error_domain_lower": (validation["domain_lower_closed_form"]
                                       - validation["domain_lower_numeric"]).abs().max(),
        "max_rel_error_location_scale": validation["max_rel_error_location_scale"].max(),
        "max_rel_error_derivative_proposition4": validation["max_rel_error_derivative"].max(),
        "models_strictly_decreasing": int(validation["strictly_decreasing"].sum()),
        "models_checked": len(validation),
        "transform_inequalities_holding": int(transforms["inequality_holds"].sum()),
        "transform_inequalities_checked": len(transforms),
        "families_uniformly_ordered": int(ordering["uniformly_ordered"].sum()),
        "crossing_level_p_star": p_star,
        "ratio_at_p_star": r_star,
        "theorem3_sign_agreement": {name: theorem3_agreement(pair)
                                    for name, pair in ratio_pairs().items()},
        "cross_family": cross_family,
    }
    reporting.save_table(table1, "exp1_table1_comparison")
    reporting.save_table(validation, "exp1_validation")
    reporting.save_table(transforms, "exp1_transformations")
    reporting.save_table(ordering, "exp1_family_ordering")
    reporting.save_table(ratios, "exp1_es_ratios")
    reporting.save_table(profile_values, "exp1_profile_values")
    reporting.save_metrics(metrics, "exp1_metrics")
    plot_shape_invariant()
    plot_shape_varying()
    plot_ratios(p_star)
    print(validation.to_string(index=False))
    print(ordering.to_string(index=False))
    print(ratios.to_string(index=False))
    print(table1.loc[~table1["matches_print"]].to_string(index=False))
    print(metrics)


if __name__ == "__main__":
    main()
