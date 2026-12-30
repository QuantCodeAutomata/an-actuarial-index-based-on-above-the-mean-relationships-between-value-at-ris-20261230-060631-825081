"""Integration tests of the simulation-based experiment workflows on reduced samples."""

import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic import lognormal_portfolio
from exp import exp1, exp2, exp3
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
