"""Unit and integration tests for laffer_curve theory, econometrics, and data pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from laffer_curve.theory import (
    check_log_rev_single_crossing,
    critical_phi_g_horizon_invariant,
    cumulative_pv_revenue,
    dynamic_sfr,
    endogenous_public_capital_path,
    exponential_memory_kernel,
    memory_reversal_witness,
    rate_decay_memory_kernel,
    solve_optimal_tau,
)
from laffer_curve.local_projections import _demean_twoway, _ledoit_wolf_corr_shrinkage, _ols_with_dk_and_cluster

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("kind,gamma", [("linear", 0.0), ("quadratic", 2.5), ("wedge", 0.0)])
def test_proposition1_foc_matches_numerical_argmax(kind: str, gamma: float) -> None:
    k_tau = exponential_memory_kernel(20, impact=0.8, memory_weight=1.4, rho=0.78, growth_slope=0.02)
    k_g = exponential_memory_kernel(20, impact=0.3, memory_weight=0.9, rho=0.75, growth_slope=0.01)
    tau_star, is_int = solve_optimal_tau(k_tau, k_g, phi_g=0.25, kind=kind, gamma=gamma)
    assert is_int
    assert abs(dynamic_sfr(tau_star, k_tau, k_g, phi_g=0.25, kind=kind, gamma=gamma)) < 1e-8
    eps = 1e-4
    r_lo = cumulative_pv_revenue(tau_star - eps, k_tau, k_g, phi_g=0.25, kind=kind, gamma=gamma)[0]
    r_mid = cumulative_pv_revenue(tau_star, k_tau, k_g, phi_g=0.25, kind=kind, gamma=gamma)[0]
    r_hi = cumulative_pv_revenue(tau_star + eps, k_tau, k_g, phi_g=0.25, kind=kind, gamma=gamma)[0]
    assert r_mid > r_lo and r_mid > r_hi


def test_closed_form_constant_kernel_peaks() -> None:
    M = 2.5
    k_tau = np.full(11, M)
    k_g = np.zeros(11)
    t_lin, _ = solve_optimal_tau(k_tau, k_g, kind="linear")
    assert np.isclose(t_lin, 1.0 / M, atol=1e-9)

    t_w, _ = solve_optimal_tau(k_tau, k_g, kind="wedge")
    assert np.isclose(t_w, 1.0 / (1.0 + M), atol=1e-9)

    gam = 3.0
    t_q, _ = solve_optimal_tau(k_tau, k_g, kind="quadratic", gamma=gam)
    expected = (-M + np.sqrt(M ** 2 + 4.0 * gam * M)) / (2.0 * gam * M)
    assert np.isclose(t_q, expected, atol=1e-9)


def test_corollary1_left_and_right_horizon_shifts() -> None:
    k_tau = exponential_memory_kernel(30, impact=0.8, memory_weight=1.4, rho=0.82, growth_slope=0.02)
    k_g = exponential_memory_kernel(30, impact=0.5, memory_weight=2.4, rho=0.82, growth_slope=0.04)
    # phi_G = 0 => strictly increasing net distortion => strictly decreasing tau*_T (leftward shift)
    stars_left = [solve_optimal_tau(k_tau[: H + 1], k_g[: H + 1], phi_g=0.0, kind="wedge")[0] for H in [0, 2, 5, 10, 20, 30]]
    assert all(stars_left[i + 1] < stars_left[i] for i in range(len(stars_left) - 1))

    # Interior positive decreasing net distortion (M_net: 2.2 -> 0.8 > 0) => strictly increasing tau*_T (rightward shift)
    k_tau_r = exponential_memory_kernel(30, impact=2.5, memory_weight=0.4, rho=0.82, growth_slope=0.0)
    k_g_r = exponential_memory_kernel(30, impact=0.3, memory_weight=1.6, rho=0.82, growth_slope=0.005)
    stars_right = [solve_optimal_tau(k_tau_r[: H + 1], k_g_r[: H + 1], phi_g=1.0, kind="wedge") for H in [0, 2, 5, 10, 20, 30]]
    assert all(is_int for _, is_int in stars_right)
    assert all(stars_right[i + 1][0] > stars_right[i][0] for i in range(len(stars_right) - 1))

    # Proportional kernels have exact horizon invariance at critical phi_G*
    k_g_prop = 2.0 * k_tau
    phi_crit = critical_phi_g_horizon_invariant(k_tau, k_g_prop)
    assert phi_crit is not None and np.isclose(phi_crit, 0.5)


def test_proposition2_memory_reversal_witness() -> None:
    w = memory_reversal_witness()
    assert np.isclose(w.tau_star_fast[0], w.tau_star_slow[0], atol=1e-10)
    assert np.isclose(w.sfr_at_tau0_fast[0], w.sfr_at_tau0_slow[0], atol=1e-10)
    assert w.sfr_at_tau0_fast[-1] > 0.0
    assert w.sfr_at_tau0_slow[-1] < 0.0
    assert w.tau_star_slow[-1] < w.tau0 < w.tau_star_fast[-1]


def test_jax_phi_tilde_normalization_and_memory_conservation() -> None:
    import jax.numpy as jnp
    from laffer_curve.bayesian_model import TAU_REF, _exp_memory_filter, jax_phi_tilde

    eps = 1e-5
    for kind in ("linear", "quadratic", "wedge"):
        v0 = float(jax_phi_tilde(jnp.array(TAU_REF), kind, 2.4))
        assert abs(v0) < 1e-10
        vp = float(jax_phi_tilde(jnp.array(TAU_REF + eps), kind, 2.4))
        vm = float(jax_phi_tilde(jnp.array(TAU_REF - eps), kind, 2.4))
        slope_per_pp = (vp - vm) / (2.0 * 100.0 * eps)
        assert np.isclose(slope_per_pp, 1.0, atol=1e-5)

    # Unit impulse sum conservation of geometric memory filter
    d_inp = jnp.zeros((1, 200)).at[0, 0].set(1.0)
    m = _exp_memory_filter(d_inp, jnp.array([0.2, 0.5, 0.8, 0.9]))
    assert np.allclose(np.sum(np.asarray(m[0]), axis=0), 1.0, atol=1e-4)


def test_twoway_demean_and_ols_recovers_slope() -> None:
    rng = np.random.default_rng(0)
    N, T = 12, 30
    e_fe = rng.normal(0, 2.0, N)
    t_fe = rng.normal(0, 1.5, T)
    rows = []
    for i in range(N):
        for t in range(T):
            x = rng.normal() + 0.5 * e_fe[i] - 0.3 * t_fe[t]
            y = e_fe[i] + t_fe[t] - 1.75 * x + rng.normal(0, 0.2)
            rows.append({"iso3": f"C{i}", "year": 1990 + t, "y": y, "x": x})
    df = pd.DataFrame(rows)
    dm = _demean_twoway(df, ["y", "x"])
    b, sdk, scl = _ols_with_dk_and_cluster(
        dm["y"].to_numpy(), dm[["x"]].to_numpy(), df["iso3"].to_numpy(), df["year"].to_numpy(), bandwidth=2
    )
    assert np.isclose(b[0], -1.75, atol=0.05)
    assert sdk[0] > 0 and scl[0] > 0


def test_processed_core_panel_integrity() -> None:
    path = REPO_ROOT / "data" / "processed" / "causal_panel_16.csv"
    if not path.exists():
        pytest.skip("Processed panel not yet built")
    df = pd.read_csv(path)
    assert df["iso3"].nunique() == 16
    assert len(df) == 16 * 54
    for col in ["y_pc", "k_pc", "rtfpna", "hc", "hours_pc", "tax_total", "debt_gdp", "gov_exp_gdp"]:
        assert df[col].isna().sum() == 0, f"Unexpected NaNs in {col}"
    afg = df[df["in_afg_window"] == 1]
    assert np.allclose(afg["afg_tax_total_u"], afg["afg_eh_tax_u"], atol=1e-10)
    assert np.allclose(afg["afg_tax_total_a"], afg["afg_eh_tax_a"], atol=1e-10)
    assert "marg_pit_ssc_aw100" in df.columns
    assert "pit_progressivity_wedge" in df.columns


def test_pure_decay_witness_isolates_rho_only() -> None:
    w = memory_reversal_witness()
    assert w.rho_fast < w.rho_slow
    kf = rate_decay_memory_kernel(30, impact=w.impact, drag_amp=w.drag_amp, rho=w.rho_fast)
    ks = rate_decay_memory_kernel(30, impact=w.impact, drag_amp=w.drag_amp, rho=w.rho_slow)
    assert np.isclose(kf[0], ks[0], atol=1e-12)
    assert np.isclose(kf[1], ks[1], atol=1e-12)  # identical c_0 + c_1 at t=1!
    assert ks[-1] > kf[-1]


def test_milgrom_shannon_strict_single_crossing() -> None:
    grid = np.linspace(0.05, 0.90, 50)
    k_inc = rate_decay_memory_kernel(15, impact=0.8, drag_amp=0.25, rho=0.80)
    diffs_inc = check_log_rev_single_crossing(grid, k_inc, np.zeros(16), kind="wedge")
    assert np.all(diffs_inc < 0.0)
    k_dec = np.linspace(2.2, 0.8, 16)
    diffs_dec = check_log_rev_single_crossing(grid, k_dec, np.zeros(16), kind="wedge")
    assert np.all(diffs_dec > 0.0)


def test_endogenous_public_capital_diminishing_returns() -> None:
    k_tau = rate_decay_memory_kernel(20, impact=0.6, drag_amp=0.15, rho=0.70)
    y0, r0, kg0 = endogenous_public_capital_path(0.36, 0.36, k_tau, phi_inv=0.25)
    assert np.allclose(y0, np.exp(0.015 * np.arange(21)), atol=1e-9)
    # Increasing phi_inv from 0 -> 0.5 -> 1.0 raises Y_20 with strictly concave marginal log-output per unit I^G
    k_mild = rate_decay_memory_kernel(20, impact=0.3, drag_amp=0.05, rho=0.60)
    y_a, _, kg_a = endogenous_public_capital_path(0.46, 0.36, k_mild, phi_inv=0.0, eta_g=0.08)
    y_b, _, kg_b = endogenous_public_capital_path(0.46, 0.36, k_mild, phi_inv=0.5, eta_g=0.08)
    y_c, _, kg_c = endogenous_public_capital_path(0.46, 0.36, k_mild, phi_inv=1.0, eta_g=0.08)
    assert y_b[-1] > y_a[-1] and y_c[-1] > y_b[-1]
    mpk_ab = (np.log(y_b[-1]) - np.log(y_a[-1])) / (kg_b[-1] - kg_a[-1])
    mpk_bc = (np.log(y_c[-1]) - np.log(y_b[-1])) / (kg_c[-1] - kg_b[-1])
    assert mpk_bc < mpk_ab


def test_ledoit_wolf_corr_shrinkage_well_conditioned() -> None:
    rng = np.random.default_rng(123)
    # T < p regime where raw sample correlation is rank-deficient
    Z = rng.normal(size=(20, 28))
    R, delta = _ledoit_wolf_corr_shrinkage(Z)
    assert R.shape == (28, 28)
    assert 0.0 < delta <= 1.0
    assert np.allclose(R, R.T, atol=1e-12)
    assert np.allclose(np.diag(R), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(R).min() >= 0.019
