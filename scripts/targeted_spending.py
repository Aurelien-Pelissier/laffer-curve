"""Incremental public investment. See docs/targeted_spending.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "targeted" / "spending"
sys.path.insert(0, str(ROOT / "src"))
from laffer_curve.simulation import _np_phi_tilde, _simulate_unit_factor_kernels

REF, HIKE = 0.36, 0.37
GROWTH, BETA = 0.015, 0.96
GRID = np.linspace(0.05, 0.80, 151)
YEARS = np.arange(31)
TREND = np.exp(GROWTH * YEARS)
DISCOUNT = BETA ** YEARS
HORIZONS = (5, 10, 30)


def calibration():
    data = json.loads((RES / "endogenous_budget.json").read_text(encoding="utf8"))
    panel = pd.read_csv(ROOT / "data/processed/causal_panel_16.csv")
    alpha = panel.loc[panel.year.between(1972, 2019)].groupby("iso3").alpha_k.mean().mean()
    return data, np.array([alpha, 1.0, 1.0 - alpha, 1.0 - alpha])


def kernels(path, weights, n=None, seed=None):
    with np.load(path) as z:
        draws = dict(z)
    idx = np.arange(len(draws["gamma"]))
    if n is not None:
        idx = np.random.default_rng(seed).choice(len(idx), n, replace=False)
    # Compact alternative-model archives retain only the tax block.
    has_inv = "gamma_imp" in draws
    if not has_inv:
        for key in ("gamma_imp", "gamma_mem"):
            draws[key] = np.zeros_like(draws["theta_imp"])
    tax, investment = _simulate_unit_factor_kernels(draws, idx, 30, "theta_mem" in draws)
    return draws["gamma"][idx], tax / 100 @ weights, investment / 100 @ weights if has_inv else None


def loss_paths(gamma, kernel, grid):
    relative = _np_phi_tilde(grid, "quadratic", gamma) - _np_phi_tilde(np.array([REF]), "quadratic", gamma)
    return relative[:, :, None] * kernel[:, None, :]


def simulate(loss, grid, eta, share, delay, cal, *, cap=3.0):
    """Real GDP and additional outlays, draw x rate x year. Pay now, activate after delay."""
    if delay < 0 or not 0 <= share <= 1 or np.any(eta < 0) or np.any(eta > 0.25):
        raise ValueError("Outside the spending scenario domain")
    carry = (1 - cal["delta_g"]) * np.exp(-GROWTH)
    kg = cal["inv0_share_gdp"] / (1 - carry)
    stock = np.zeros(loss.shape[:2])
    y = np.empty_like(loss)
    cost = np.zeros_like(loss)
    e = eta[:, None]
    for t in range(loss.shape[-1]):
        before = carry * stock
        if delay and t >= delay:
            before += cost[:, :, t - delay] * np.exp(-GROWTH * delay)
        log_base = -loss[:, :, t]
        level = np.exp(np.clip(log_base + e * np.log1p(before / kg), -cap, cap))
        if not delay and share and np.any(e):
            # Solve the contemporaneous budget in units of trend GDP.
            for _ in range(16):
                extra = share * np.maximum(grid * level - REF, 0.0)
                total = before + extra
                log_level = log_base + e * np.log1p(total / kg)
                target = np.exp(np.clip(log_level, -cap, cap))
                diff = target - level
                if np.max(np.abs(diff)) < 1e-11:
                    break
                slope = np.where((extra > 0) & (np.abs(log_level) < cap),
                                 target * e * share * grid / (kg + total), 0.0)
                level += np.where(slope < 0.9, diff / np.maximum(1 - slope, 0.1), diff)
            else:
                raise ArithmeticError("Public capital recursion did not converge")
        y[:, :, t] = level
        cost[:, :, t] = share * np.maximum(grid * level - REF, 0.0)
        stock = before if delay else before + cost[:, :, t]
    return y * TREND, cost * TREND


def summary(values, name):
    q = np.quantile(values, [0.05, 0.50, 0.95])
    return {f"{name}_{k}": v for k, v in zip(("q05", "median", "q95"), q)}


def payback(cost, induced, h):
    spent = np.cumsum((cost * DISCOUNT)[:, :h + 1], axis=1) > 1e-10
    covered = np.cumsum(((induced - cost) * DISCOUNT)[:, :h + 1], axis=1) >= -1e-10
    first = (spent & covered).any(axis=1)
    when = (spent & covered).argmax(axis=1)
    active = spent[:, -1]
    return dict(p_ever_invested=active.mean(),
                p_payback_given_invested=first[active].mean() if active.any() else np.nan,
                p_covered_at_h_given_invested=covered[active, -1].mean() if active.any() else np.nan,
                first_payback_median_if_repaid=np.median(when[first]) if first.any() else np.nan,
                n_paid_back=first.sum(), n_invested=active.sum())


def row(y, cost, y_no, grid, h, share, delay, productivity):
    i = np.argmin(abs(grid - HIKE))
    sl = slice(h + 1)
    baseline = TREND[sl]
    wt = DISCOUNT[sl]
    pv = np.sum(y[:, :, sl] * wt, axis=-1) * grid
    peak = grid[pv.argmax(axis=1)]
    change = (y[:, i, sl] - baseline).sum(axis=1)
    receipts = pv[:, i] - REF * (baseline @ wt)
    invest = cost[:, i, sl] @ wt
    induced = (y[:, i, :] - y_no[:, i, :]) * HIKE
    uplift = induced[:, sl] @ wt
    result = dict(productivity=productivity, delay=delay, share=share, horizon=h,
                  p_output_nonnegative=(change >= 0).mean(),
                  p_net_positive=(receipts - invest > 1e-10).mean(),
                  p_peak_at_upper=(peak == grid[-1]).mean(),
                  p_peak_at_lower=(peak == grid[0]).mean())
    for key, vals in dict(gdp_cumulative=change, gdp_pct_of_trend=change / baseline.sum(),
                          pv_receipts=receipts, pv_cost=invest, pv_net=receipts - invest,
                          pv_induced=uplift, pv_net_vs_no_reinvest=uplift - invest,
                          gdp_vs_no_reinvest=(induced[:, sl] / HIKE).sum(axis=1),
                          peak_pct=peak).items():
        result.update(summary(100 * vals, key))
    result.update(payback(cost[:, i, :], induced, h))
    return result


def thresholds(loss, share, delay, cal, eta):
    """Separate zero thresholds, finite crossings, and unobserved crossings."""
    grid = np.array([HIKE])

    def change(e):
        y, _ = simulate(loss, grid, e, share, delay, cal)
        return np.cumsum(y[:, 0, :] - TREND, axis=1)

    zero = change(np.zeros_like(eta))
    high = change(np.full_like(eta, 0.25))
    fitted = change(eta)
    for h in HORIZONS:
        harmed = zero[:, h] < 0
        reached = (high[:, h] >= 0) & harmed
        low, upper = np.zeros_like(eta), np.full_like(eta, 0.25)
        for _ in range(19):
            mid = (low + upper) / 2
            above = change(mid)[:, h] >= 0
            low = np.where(above, low, mid)
            upper = np.where(above, mid, upper)
        crossing = np.where(harmed, upper, 0)
        yield dict(share=share, delay=delay, horizon=h, n=len(eta),
                   n_harmed=harmed.sum(), n_finite_positive=reached.sum(),
                   p_already_nonnegative=(~harmed).mean(),
                   p_unreached=(high[:, h] < 0).mean(),
                   p_offset_given_loss_at_cap=reached.sum() / harmed.sum(),
                   p_offset_given_loss_calibrated=(fitted[harmed, h] >= 0).mean(),
                   median_eta_if_finite_positive=np.median(upper[reached]) if reached.any() else np.nan,
                   median_eta_given_loss=np.median(upper[harmed]) if reached.sum() > harmed.sum()/2 else np.nan,
                   median_eta_all=np.median(crossing) if (high[:, h] >= 0).mean() > 0.5 else np.nan)


def signed_sensitivity(kernel, gamma, eta, cal):
    """Reapply the paper's signed spending rule including decreases in investment."""
    from laffer_curve.fiscal_capacity import _solve_coupled_budget_grid

    grid = np.array([REF, HIKE])
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        paths = []
        for iterations in (80, 160):
            result = _solve_coupled_budget_grid(
                grid, REF, kernel, eta, np.zeros(31), np.zeros(31), "quadratic", gamma,
                phi_inv=share, inv0_share=cal["inv0_share_gdp"], delta_g=cal["delta_g"],
                n_iter=iterations, horizons=HORIZONS,
            )
            paths.append(result["_y_abs"][:, 1, :])
        np.testing.assert_allclose(*paths, atol=1e-6)
        y = paths[-1]
        dr = HIKE * y - REF * TREND
        cost = np.maximum(share * dr, -0.9 * cal["inv0_share_gdp"] * TREND)
        for h in HORIZONS:
            s = slice(h + 1)
            yield dict(share=share, horizon=h,
                       **summary(100 * (y - TREND)[:, s].sum(axis=1), "gdp_cumulative"),
                       **summary(100 * dr[:, s] @ DISCOUNT[s], "pv_receipts"),
                       **summary(100 * (dr - cost)[:, s] @ DISCOUNT[s], "pv_net"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cal, weights = calibration()
    gamma, kernel, inv = kernels(RES / "primary_posterior_draws.npz", weights, 900, 314)
    param = cal["eta_g_calibrated"]
    eta = np.clip(inv[:, 5] / param["dlog_kg_5yr_per_1pp_gdp"], 0, 0.25)
    np.testing.assert_allclose(np.median(eta), param["median"], atol=1e-12)
    loss = loss_paths(gamma, kernel, GRID)
    y_no = TREND * np.exp(np.clip(-loss, -3, 3))
    grid_hike = loss_paths(gamma, kernel, np.array([HIKE]))
    rows, limits = [], []
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        for delay in (0, 2, 5):
            print("Spending", share, delay, flush=True)
            for label, elasticities in [("calibrated", eta)] + [
                (f"fixed_{x:.2f}", np.full_like(eta, x)) for x in (0, 0.05, 0.15, 0.25)
            ]:
                y, cost = simulate(loss, GRID, elasticities, share, delay, cal)
                for h in HORIZONS:
                    rows.append(row(y, cost, y_no, GRID, h, share, delay, label))
            if share:
                limits.extend(thresholds(grid_hike, share, delay, cal, eta))
    for name, data in [("scenarios", rows), ("break_even", limits),
                       ("signed_rule", signed_sensitivity(kernel, gamma, eta, cal))]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
