"""Integration tests of the experiment workflows on reduced samples and the Danish losses."""

import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic import lognormal_portfolio
from exp import exp1, exp2, exp3, exp4, exp5
from src import config


def test_exp1_table_matches_reported_exponential_value() -> None:
    table = exp1.table1_comparison()
    row = table[(table["model"] == "Exp") & (table["p"] == 0.90)]
    assert row["computed"].iloc[0] == pytest.approx(0.0767, abs=1e-4)


def test_exp2_theorem2_closed_form_identities_hold() -> None:
    table = exp2.closed_form_theorem2()
    errors = table.filter(like="rel_error")
    assert errors.shape[1] > 0
    assert np.abs(errors.to_numpy()).max() < 1e-6


def test_exp3_replication_satisfies_allocation_identities() -> None:
    sample = lognormal_portfolio(np.random.default_rng(2), config.MARGINAL_SIGMAS, 0.5, 200_000)
    level_rows, component_rows, _ = exp3.run_replication(sample, 0.5)
    levels = pd.DataFrame(level_rows)
    assert np.abs(levels["fes_at_theta_rel_gap"]).max() < 1e-12
    assert np.abs(levels["fes_allocation_rel_error"]).max() < 1e-10
    assert levels["bound_chain_holds"].all()
    assert np.abs(levels["sum_theta_eq19"]).max() < 1e-3
    components = pd.DataFrame(component_rows)
    assert components.groupby("p")["var_j_formula"].sum().to_numpy() == pytest.approx(
        levels["var"].to_numpy(), rel=0.03)


def test_exp4_proposition6_holds_for_gpd() -> None:
    model = exp4.gpd_loss_model(0.25, 1.0)
    row = exp4.proposition6_row(model, model.draw(np.random.default_rng(4), 100_000))
    assert row["max_rel_error_eq12_vs_definition"] < 1e-6
    assert row["max_rel_error_threshold_vs_level_form"] < 1e-10
    assert row["fitted_alpha"] == pytest.approx(0.25, abs=0.1)


@pytest.mark.parametrize("alpha, increasing", [(0.5, 1.0), (-0.5, 0.0)])
def test_exp4_regimes_follow_the_mean_excess_slope(alpha: float, increasing: float) -> None:
    model = exp4.gpd_loss_model(alpha, 1.0)
    data = exp4.curves(model, model.draw(np.random.default_rng(5), 100_000))
    rows = pd.DataFrame(exp4.regime_rows(model, data))
    exact = rows[rows["estimate"] == "exact"]
    assert (exact["share_above_boundary"] == increasing).all()
    assert (rows[rows["estimate"] == "gpd"]["share_sign_matches_exact"] > 0.9).all()


def test_exp5_ratios_respect_proposition11_and_decay_is_negative(danish: pd.DataFrame) -> None:
    losses = danish["loss"].to_numpy()
    mu = float(losses.mean())
    decay = exp5.decay_data(losses, mu)
    assert np.all(decay["empirical"] < 0)
    ratios = exp5.ratio_data(losses, mu, decay["u"][::20], config.RATIO_OFFSET)
    assert (ratios["ratio"] > 1).all()
    assert ratios["within_bounds"].all()


def test_exp5_theta_decreases_with_threshold_and_level(danish: pd.DataFrame) -> None:
    losses = danish["loss"].to_numpy()
    mu = float(losses.mean())
    u = exp5.uniform_grid(10.0, 120.0, 0.25)
    curves = exp5.curvature_curves(losses, u, mu, config.SMOOTHING_WINDOW)
    assert np.all(np.diff(curves["theta"]) < 0)
    assert curves["curvature"].shape == u.shape
    assert curves["curvature"][0] > (u[0] - mu) ** -2.0
    levels = exp5.level_table(losses, mu, {**curves, "u": u})
    assert (levels["var_p"].diff().dropna() > 0).all()
    assert (levels["theta_hat"].diff().dropna() < 0).all()
