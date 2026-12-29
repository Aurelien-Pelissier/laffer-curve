"""Sensitivity of 30-year public-investment peaks to the iteration limit.

Run from the analysis repository root or pass its path as the first argument.
Uses the processed core panel and primary posterior with the sampling scheme
in scripts/run_all.py. Prints JSON without modifying the main results.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(root / "src"))

from laffer_curve.bayesian_model import TAU_REF
from laffer_curve.fiscal_capacity import _solve_coupled_budget_grid
from laffer_curve.simulation import _simulate_unit_factor_kernels


def evaluate():
    published = json.loads((root / "results/endogenous_budget.json").read_text("utf8"))
    panel = pd.read_csv(root / "data/processed/causal_panel_16.csv")
    sample = panel.loc[panel.year.between(1972, 2019)]
    alpha = sample.groupby("iso3").alpha_k.mean().mean()
    weights = np.array([alpha, 1.0, 1.0 - alpha, 1.0 - alpha])
    with np.load(root / "results/primary_posterior_draws.npz") as draws:
        idx = np.random.default_rng(314).choice(len(draws["gamma"]), size=900, replace=False)
        gamma = draws["gamma"][idx]
        tax, investment = _simulate_unit_factor_kernels(draws, idx, 30, True)

    cal = published["eta_g_calibrated"]
    elasticity = np.clip(((investment / 100.0) @ weights)[:, 5]
                         / cal["dlog_kg_5yr_per_1pp_gdp"], 0, 0.25)
    np.testing.assert_allclose(np.median(elasticity), cal["median"], atol=1e-12)
    tax_loss = (tax / 100.0) @ weights
    rows = []
    for phi, limit in [(0, 7), (1, 7), (1, 24), (1, 80)]:
        stats = _solve_coupled_budget_grid(
            np.linspace(0.05, 0.80, 151), TAU_REF, tax_loss, elasticity,
            np.zeros(31), np.zeros(31), "quadratic", gamma,
            phi_inv=phi, inv0_share=published["inv0_share_gdp"],
            delta_g=published["delta_g"], n_iter=limit, horizons=(1, 10, 30),
        )["horizons"]["30"]
        if limit == 7:
            key = "full_pubinv_concave" if phi else "debt_or_lump_sum"
            reference = published["policies"][key]["horizons"]["30"]
            for metric in ("tau_star_median", "sfr_at_tau0_median"):
                np.testing.assert_allclose(stats[metric], reference[metric], atol=1e-12)
        rows.append({"phi_inv": phi, "iteration_limit": limit,
                     "median_peak_pct": 100 * stats["tau_star_median"],
                     "median_sfr": stats["sfr_at_tau0_median"]})
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
