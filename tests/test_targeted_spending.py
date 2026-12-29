"""Numerical and accounting checks for the targeted spending and horizon analyses."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from targeted_robustness import ordering
from targeted_spending import DISCOUNT, HIKE, REF, TREND, payback, simulate

CAL = {"inv0_share_gdp": 0.03244720865, "delta_g": 0.05}
GRID = np.array([0.35, REF, HIKE])


def test_budget_and_delay():
    loss = np.zeros((2, 3, 31))
    eta = np.array([0, 0.15])
    for delay in (0, 2, 5):
        y, cost = simulate(loss, GRID, eta, 0.5, delay, CAL)
        np.testing.assert_allclose(cost, 0.5 * np.maximum(GRID[None, :, None] * y - REF * TREND, 0))
        np.testing.assert_allclose(y[0, 2], TREND)
        np.testing.assert_allclose(y[1, 0], TREND)
        np.testing.assert_allclose(y[1, 2, :delay], TREND[:delay])
        assert y[1, 2, delay] > TREND[delay]
        assert np.max(cost[:, :2]) == 0
        kg = CAL["inv0_share_gdp"] / (1 - 0.95 / TREND[1])
        capital = 0
        for t in range(31):
            capital = 0.95 * capital + (cost[1, 2, t - delay] if t >= delay else 0)
            expected = TREND[t] * (1 + capital / (kg * TREND[t])) ** eta[1]
            np.testing.assert_allclose(y[1, 2, t], expected, atol=1e-10, rtol=0)


def test_payback_uses_realized_outlays_and_discounts():
    c = np.zeros((3, 31))
    r = np.zeros_like(c)
    c[:2, 0] = 1
    r[0, 5] = 1.1
    r[1, 5] = 1.01 / DISCOUNT[5]
    p = payback(c, r, 5)
    assert p["n_invested"] == 2
    assert p["p_payback_given_invested"] == 0.5
    assert p["first_payback_median_if_repaid"] == 5


def test_censoring():
    g = np.array([0.05, 0.3, 0.4, 0.8])
    stats = ordering(g[[0, 3, 2, 3, 1]], g[[0, 3, 1, 2, 2]], g)
    assert stats["p_left"] == 0.4
    assert stats["p_left_if_all_tied_edges_left"] == 0.8
    assert stats["p_left_given_interior"] == 0.5


def test_output_coverage():
    out = ROOT / "results/targeted"
    if not (out / "robustness/horizons.csv").exists():
        pytest.skip("Optional targeted results absent in a standalone paper refit")
    s = pd.read_csv(out / "spending/scenarios.csv")
    assert len(s) == 5 * 5 * 3 * 3
    assert s.loc[s.share == 1, "pv_net_median"].max() <= 1e-8
    assert s.loc[s.share == 0, "n_invested"].max() == 0
    assert s.loc[s.productivity == "fixed_0.00", "pv_induced_median"].abs().max() < 1e-9
    full = pd.read_csv(out / "spending/all_draws.csv")
    assert len(full) == 225 and (full.n == 4096).all()
    assert not full.duplicated(["productivity", "share", "delay", "horizon"]).any()
    assert full.peak_pct_median.between(5, 80).all()
    assert (full.loc[full.share == 1, "pv_net_median"] <= 1e-8).all()
    assert (full.loc[full.share == 0, "pv_induced_median"].abs() <= 1e-8).all()
    assert (full.loc[full.share > 0, "p_covered_at_h_given_invested"]
            <= full.loc[full.share > 0, "p_payback_given_invested"]).all()
    reference = full.query("delay == 0 and horizon == 30 and productivity == 'calibrated'")
    assert reference.loc[reference.share == 1, "n_paid_back"].item() == 1195
    assert reference.sort_values("share").pv_receipts_median.is_monotonic_increasing
    thresholds = pd.read_csv(out / "spending/all_draws_break_even.csv")
    assert len(thresholds) == 36
    assert (thresholds.p_offset_given_loss_calibrated <= thresholds.p_offset_given_loss_at_cap).all()
    h = pd.read_csv(out / "robustness/horizons.csv")
    assert len(h) == 13 * 3
    assert (h.p_left_if_all_tied_edges_left >= h.p_left).all()
    assert h.query("spec == 'causal_aug_primary' and upper_pct == 80").p_left.item() == 0.939
    assert (h.groupby("spec").sfr_30.nunique() == 1).all()


def test_signed_investment_response():
    from targeted_productivity import ex_ante

    tax = np.zeros((3, 31))
    inv = np.broadcast_to(np.array([-.05, 0., .05])[:, None], tax.shape)
    a = ex_ante(np.ones(3), tax, inv, 1.0)
    np.testing.assert_allclose(a["pv_cost"], TREND @ DISCOUNT)
    assert a["p_gross_gain"] == a["p_net_gain"] == 1/3
    assert a["pv_gross_gain_q05"] < 0 < a["pv_gross_gain_q95"]
    assert a["pv_gross_gain_median"] == 0
    with pytest.raises(ValueError):
        ex_ante(np.ones(3), tax, None, 1.0)


def test_supplied_robustness_results():
    base = ROOT / "results/targeted/robustness"
    if not (base / "ex_ante.csv").exists():
        pytest.skip("Optional outputs absent")
    ex = pd.read_csv(base / "ex_ante.csv")
    np.testing.assert_allclose(ex.pv_gross_gain_median - ex.pv_cost, ex.pv_net_gain_median, atol=1e-7)
    assert len(ex) == 14
    diffs = pd.read_csv(base / "refit_differences_pp.csv")
    assert len(diffs) == 6
    assert diffs.iloc[:, 1:].abs().max().max() <= 0.050001  # rounding of archived summaries
    opt = pd.read_csv(base / "optima.csv")
    assert len(opt) == 26 and (opt.p_gross_gain >= opt.p_net_gain).all()
    invest = pd.read_csv(base / "investment.csv")
    assert len(invest) == 104
    assert (invest.p_net_gain <= invest.p_gross_gain).all()
    assert (invest.p_gross_gain <= invest.p_invested).all()
