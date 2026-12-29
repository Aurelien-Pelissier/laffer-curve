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


def test_unit_area_memory_reversal_witness() -> None:
    from laffer_curve.theory import unit_area_memory_kernel, unit_area_memory_reversal_witness
    # Exact identical static impact and asymptotic steady-state loss across rho
    k_f = unit_area_memory_kernel(200, impact=0.80, total_delayed_drag=2.00, rho=0.25)
    k_b = unit_area_memory_kernel(200, impact=0.80, total_delayed_drag=2.00, rho=0.88)
    assert np.isclose(k_f[0], k_b[0], atol=1e-12)
    assert np.isclose(k_f[-1], 2.80, atol=1e-9)
    assert np.isclose(k_b[-1], 2.80, atol=1e-9)
    # At T=10, pure temporal redistribution reverses SFR sign at tau0 = 38%!
    w = unit_area_memory_reversal_witness()
    i10 = w["horizons"].index(10)
    assert w["sfr_front"][i10] < 0.0 < w["sfr_back"][i10]
    assert np.isclose(w["tau_star_front"][0], w["tau_star_back"][0], atol=1e-10)
    assert w["delayed_shift_10_to_50_back_pp"] < w["delayed_shift_10_to_50_front_pp"]


def test_public_capital_banach_contraction_and_envelope_bound() -> None:
    from laffer_curve.theory import (
        check_public_capital_contraction,
        dynamic_envelope_sensitivity_bound,
        unit_area_memory_kernel,
    )
    k_oecd = unit_area_memory_kernel(30, impact=0.65, total_delayed_drag=1.60, rho=0.70)
    chk = check_public_capital_contraction(
        np.linspace(0.05, 0.80, 31), 0.36, k_oecd, phi_inv=1.0, eta_g=0.156, inv0_share=0.0324, delta_g=0.05,
    )
    assert chk["is_strict_contraction"] is True
    assert chk["max_rel_fixed_point_residual"] < 1e-11
    bnd = dynamic_envelope_sensitivity_bound(
        0.36, k_oecd, phi_inv=0.25, eta_g=0.156, inv0_share=0.0324, delta_g=0.05, kind="quadratic", gamma=1.1,
    )
    assert np.isclose(bnd["F_score_at_star0"], bnd["F_identity_check_rhs"], rtol=1e-3, atol=1e-4)
    assert bnd["mvt_bound_holds"] is True
    assert bnd["cs_bound_holds"] is True


def test_fieller_ratio_set_all_topologies() -> None:
    from laffer_curve.econometric_audits import fieller_ratio_set
    # Strong denominator -> bounded interval containing true ratio 0.40 = 40%
    f_bnd = fieller_ratio_set(0.40, 1.00, 0.01 ** 2, 0.05 ** 2, 0.0, alpha=0.10)
    assert f_bnd["topology"] == "bounded_interval"
    assert f_bnd["ci_lo_pct"] < 40.0 < f_bnd["ci_hi_pct"]
    # Both weak -> entire real line
    f_all = fieller_ratio_set(0.05, 0.05, 0.50 ** 2, 0.50 ** 2, 0.0, alpha=0.10)
    assert f_all["topology"] == "entire_real_line"
    # Strong numerator, weak denominator -> disjoint unbounded
    f_dis = fieller_ratio_set(0.80, 0.05, 0.05 ** 2, 0.40 ** 2, 0.0, alpha=0.10)
    assert f_dis["topology"] == "disjoint_unbounded"


def test_webb_wild_cluster_bootstrap_sanity() -> None:
    from laffer_curve.econometric_audits import webb_wild_cluster_pvalue
    rng = np.random.default_rng(7)
    ent = np.repeat(np.arange(16), 20)
    infl_strong = rng.normal(0.0, 0.02, size=len(ent))
    res_s = webb_wild_cluster_pvalue(1.0, 0.08, ent, infl_strong, n_boot=499, seed=7)
    assert res_s["p_webb_wcr"] < 0.05
    assert res_s["prob_pos_webb"] > 0.99
    res_0 = webb_wild_cluster_pvalue(0.01, 0.50, ent, rng.normal(0.0, 0.1, size=len(ent)), n_boot=499, seed=8)
    assert res_0["p_webb_wcr"] > 0.20


def test_unrestricted_joint_fs_targets_have_no_floor() -> None:
    from laffer_curve.bayesian_model import build_causal_targets
    hs = [0, 1, 2, 3, 5, 8, 10]
    neg_fs = [0.40, 0.30, 0.10, -0.05, -0.12, -0.08, -0.02]
    def _mk_lp(col, vals):
        return {"horizons": [{"h": h, "coefs": {col: {"beta": v, "se_dk": 0.15, "se_cl": 0.12}}} for h, v in zip(hs, vals)]}
    fake_lp = {
        "irf_targets": {"horizons": hs},
        "headline_imf_ext": {
            "tax_gdp": _mk_lp("ext_tax_shock", neg_fs),
            "capital_pc": _mk_lp("ext_tax_shock", [-0.1] * 7),
            "tfp": _mk_lp("ext_tax_shock", [-0.1] * 7),
            "human_capital": _mk_lp("ext_tax_shock", [-0.02] * 7),
            "hours_pc": _mk_lp("ext_tax_shock", [-0.2] * 7),
        },
        "spending_disagg_aug": {
            k: _mk_lp("sp_inv_inc", [0.1] * 7) for k in ("capital_pc", "tfp", "human_capital", "hours_pc")
        },
        "state_dep_aug": {"tax_level_gdp": _mk_lp("afg_tax_total_imp__x__tax_total_l1", [-0.01] * 7)},
        "heterogeneity": {"meta_gdp_h5_aug": {"mu_re": -1.0, "se_re": 0.5, "countries": []}},
        "joint_cov": {},
    }
    t_unr = build_causal_targets(fake_lp, ["USA", "FRA"], source="imf_ext", fs_mode="joint_unrestricted")
    t_fl = build_causal_targets(fake_lp, ["USA", "FRA"], source="imf_ext", fs_mode="fixed_floored")
    assert np.min(t_unr["fs_path"]) < 0.0
    assert np.min(t_unr["fs_beta_raw"]) == -0.12
    assert t_unr["fs5_beta_flat"].shape == (35,)
    assert t_unr["fs5_joint_chol"].shape == (35, 35)
    assert np.min(t_fl["fs_path"]) == 0.25


def test_prop3_anchored_limiting_annual_vs_discounted_pv_infty() -> None:
    """Gap 2: identical limiting annual optimum (26.32%) vs strictly distinct discounted PV-infty optima."""
    from laffer_curve.theory import unit_area_memory_reversal_witness
    w = unit_area_memory_reversal_witness()
    assert np.isclose(w["tau_ref_anchoring"], 0.38, atol=1e-12)
    assert np.isclose(100.0 * w["tau_star_static_both"], 55.5556, atol=1e-3)
    assert np.isclose(100.0 * w["tau_star_limiting_annual_both"], 26.3158, atol=1e-3)
    assert np.isclose(100.0 * w["tau_star_discounted_infty_front"], 26.6833, atol=1e-2)
    assert np.isclose(100.0 * w["tau_star_discounted_infty_back"], 28.7381, atol=1e-2)
    assert w["tau_star_discounted_infty_back"] > w["tau_star_discounted_infty_front"] > w["tau_star_limiting_annual_both"]
    assert w["truncation_tail_weight"] < 1e-20
    # Unanchored reference also preserved side by side
    u0 = w["unanchored_tau_ref_0"]
    assert np.isclose(100.0 * u0["tau_star_discounted_infty_front"], 27.1114, atol=1e-2)
    assert np.isclose(100.0 * u0["tau_star_discounted_infty_back"], 30.1019, atol=1e-2)


def test_prop2_global_uniform_contraction_and_nonuniqueness_counterexample() -> None:
    """Gap 3: global uniform Lipschitz bound on invariant compact interval + non-uniqueness witness."""
    from laffer_curve.theory import check_public_capital_contraction, unit_area_memory_kernel
    k_oecd = unit_area_memory_kernel(30, impact=0.65, total_delayed_drag=1.60, rho=0.70)
    grid = np.linspace(0.05, 0.80, 51)
    chk_hist = check_public_capital_contraction(
        grid, 0.36, k_oecd, phi_inv=0.074, eta_g=0.164, inv0_share=0.0324, delta_g=0.05,
    )
    assert chk_hist["is_global_uniform_contraction"] is True
    assert chk_hist["invariant_domain_verified"] is True
    assert chk_hist["all_intercepts_nonnegative"] is True
    assert chk_hist["n_cells_floor_binding"] == 0
    assert chk_hist["max_lipschitz_L_uniform_kmin"] < 0.05

    chk_full = check_public_capital_contraction(
        grid, 0.36, k_oecd, phi_inv=1.0, eta_g=0.164, inv0_share=0.0324, delta_g=0.05,
    )
    assert chk_full["is_global_uniform_contraction"] is True
    assert chk_full["max_lipschitz_L_uniform_exact"] <= chk_full["max_lipschitz_L_uniform_kmin"] + 1e-12
    assert chk_full["max_lipschitz_L_uniform_kmin"] < 1.0
    ce = chk_full["counterexample_nonunique"]
    assert len(ce["fixed_points"]) == 3
    assert ce["local_deriv_at_largest_fp"] < 1.0 < ce["uniform_deriv_at_kink"]


def test_chronological_lp_outcome_cutoff_isolation() -> None:
    """Sec. 4.5: outcome year t + h strictly <= outcome_year_max prevents leakage across split boundaries."""
    from laffer_curve.local_projections import prepare_lp_controls, run_panel_lp
    path = REPO_ROOT / "data" / "processed" / "causal_panel_16.csv"
    if not path.exists():
        pytest.skip("Processed panel not yet built")
    df_orig = prepare_lp_controls(pd.read_csv(path))
    df_corrupt = df_orig.copy()
    # Corrupt all outcomes strictly after 2007; cutoff=2007 LPs must be bit-identical!
    mask_future = df_corrupt["year"] > 2007
    df_corrupt.loc[mask_future, "log_y_pc"] += 999.0
    for h in (0, 1, 3, 5, 10):
        r1 = run_panel_lp(
            df_orig, "log_y_pc", ["afg_tax_total_imp", "afg_spend_total_imp"],
            horizons=[h], control_cols=["d_log_y_pc_l1", "d_tax_total_l1"],
            shock_year_min=1978, shock_year_max=2007, outcome_year_max=2007,
        )
        r2 = run_panel_lp(
            df_corrupt, "log_y_pc", ["afg_tax_total_imp", "afg_spend_total_imp"],
            horizons=[h], control_cols=["d_log_y_pc_l1", "d_tax_total_l1"],
            shock_year_min=1978, shock_year_max=2007, outcome_year_max=2007,
        )
        b1 = r1["horizons"][0]["coefs"]["afg_tax_total_imp"]["beta"]
        b2 = r2["horizons"][0]["coefs"]["afg_tax_total_imp"]["beta"]
        assert np.isclose(b1, b2, atol=1e-12), f"Future leakage detected at h={h}: {b1} vs {b2}"


def test_foundational_audits_json_integrity() -> None:
    """Verify results/foundational_audits.json contains all required v4 sections with finite values."""
    import json
    p = REPO_ROOT / "results" / "foundational_audits.json"
    if not p.exists():
        pytest.skip("foundational_audits.json not yet generated")
    fa = json.loads(p.read_text())
    expected = {
        "unmediated_direct_effect_sensitivity",
        "mckay_wolf_2023_counterfactual",
        "tier1_comparable_revenue_ppc",
        "admissible_continuation_class_K",
        "residual_confounding_sensitivity",
        "cit_break_and_vegh_vuletin",
        "leave_usa_out_and_oos_audit",
        "international_external_validation",
    }
    assert expected.issubset(fa.keys())
    # Pooled Tier-1 PPC must match empirical AFG inside 90% CI at all 5 horizons
    for T in ("1", "3", "5", "8", "10"):
        row = fa["tier1_comparable_revenue_ppc"]["pooled_by_T"][T]
        assert row["emp_inside_ppc90"] is True
        assert row["ppc_med_inside_emp_ci90"] is True
    # Gunter 2021 quarterly GDP shocks scaled per +1 pp (not 100 pp!)
    g_q0 = fa["international_external_validation"]["gunter_2021_global_vat"]["quarterly_gdp_texo_all53"][0]
    assert -2.0 < g_q0["beta"] < 0.0
    # Zero interior probe violations of formal continuation class K
    assert fa["admissible_continuation_class_K"]["max_interior_probe_violation_over_envelope"] == 0.0


def test_direct_revenue_scaling_no_double_counting() -> None:
    """Verify log-to-level identity (1/R_0) sum beta^h dR_{t+h}/ds = sum (beta*e^{g0})^h d(log R_{t+h})/ds."""
    beta, g0, R0 = 0.96, 0.015, 125.0
    hs = np.arange(11, dtype=float)
    dlog_r = np.array([0.012, 0.007, 0.001, -0.005, -0.003, -0.002, 0.0, 0.001, -0.001, 0.0, 0.0005])
    R_base = R0 * np.exp(g0 * hs)
    lhs = np.sum((beta ** hs) * (R_base * dlog_r)) / R0
    rhs = np.sum(((beta * np.exp(g0)) ** hs) * dlog_r)
    assert np.isclose(lhs, rhs, atol=1e-14)


def test_adler2024_workbook_parser_exact_counts() -> None:
    """Verify WP/24/210 side-by-side parser recovers exact 242 OECD-17 + 82 LAC-14 rows with zero duplicates."""
    from laffer_curve.imf_global_validation import parse_adler2024_workbook
    p = REPO_ROOT / "data" / "raw" / "adler2024_wp24210.xlsx"
    if not p.exists():
        pytest.skip("adler2024_wp24210.xlsx not present")
    df = parse_adler2024_workbook(p)
    assert len(df) == 242 + 82
    assert df["iso3"].nunique() == 31
    assert df[df["group"] == "OECD17"]["iso3"].nunique() == 17
    assert df[df["group"] == "LAC14"]["iso3"].nunique() == 14
    assert np.max(np.abs(df["adler_total"] - df["adler_tax"] - df["adler_spend"])) <= 0.0011


def test_imf_global_validation_json_integrity() -> None:
    """Verify results/imf_global_validation.json schema, QC counts, and finite estimates."""
    import json, math
    p = REPO_ROOT / "results" / "imf_global_validation.json"
    if not p.exists():
        pytest.skip("imf_global_validation.json not yet generated")
    d = json.loads(p.read_text())
    a = d["adler_2024_wp24210"]
    g = d["imf_gfa_2026_wp26221"]
    assert a["oecd17_exact_tax"]["counts_1978_2019"]["n_countries"] == 17
    assert a["lac14_exact_tax"]["counts_1989_2019"]["n_countries"] == 14
    assert a["pooled31_common_1989_2019"]["counts_1989_2019"]["n_countries"] == 31
    qc = g["qc_and_counts"]
    assert qc["total_csv_rows"] == 60504
    assert qc["total_countries"] == 142
    assert qc["pre_1990_rows_excluded"] == 447
    assert qc["sign_inverted_negative_rows"] == 133
    assert qc["sign_inverted_positive_rows"] == 0
    assert qc["countries_matched_pwt_gdp"] >= 135
    assert qc["countries_matched_imf_rev"] >= 115
    # Verify no NaN/Inf anywhere in payload
    def _chk(o):
        if isinstance(o, float):
            assert math.isfinite(o)
        elif isinstance(o, dict):
            for v in o.values(): _chk(v)
        elif isinstance(o, list):
            for v in o: _chk(v)
    _chk(d)


def test_gfa_bucket_digit_helper() -> None:
    """Verify motivation_buckets parser cleanly separates endogenous bucket 1 from exogenous 2/3."""
    from laffer_curve.imf_global_validation import _has_bucket_digit
    assert _has_bucket_digit("2a;2d", {"2", "3"}) is True
    assert _has_bucket_digit("2a;2d", {"1"}) is False
    assert _has_bucket_digit("1b;3a", {"1"}) is True
    assert _has_bucket_digit("2B", {"2"}) is True
    assert _has_bucket_digit(None, {"2"}) is False


def test_exact_dinkelbach_continuation_bounds_vs_grid_and_interior() -> None:
    """Verify Dinkelbach (1967) fractional solver captures strict interior extrema for dphi > 0 and dphi < 0."""
    from laffer_curve.theory import exact_dinkelbach_continuation_bounds
    w = np.array([1.0, 0.9, 0.8])
    kp = np.array([0.01])
    lo = np.array([0.0, 0.0])
    hi = np.array([0.40, 0.40])
    g = np.linspace(0.0, 0.40, 81)
    K1, K2 = np.meshgrid(g, g, indexing="ij")
    for dphi in (-12.0, -0.5, 0.0, 0.5, 12.0):
        res = exact_dinkelbach_continuation_bounds(kp, lo, hi, dphi, w, tol=1e-12)
        ew0 = w[0] * np.exp(-dphi * kp[0])
        ew1 = w[1] * np.exp(-dphi * K1)
        ew2 = w[2] * np.exp(-dphi * K2)
        kbar_grid = (ew0 * kp[0] + ew1 * K1 + ew2 * K2) / (ew0 + ew1 + ew2)
        assert res["kbar_min"] <= float(np.min(kbar_grid)) + 1e-10
        assert res["kbar_max"] >= float(np.max(kbar_grid)) - 1e-10
        assert np.isclose(res["kbar_min"], float(np.min(kbar_grid)), atol=5e-4)
        assert np.isclose(res["kbar_max"], float(np.max(kbar_grid)), atol=5e-4)
    # Non-monotone interior gap witnesses (large |dphi| with stationary point inside (lo, hi))
    res_neg = exact_dinkelbach_continuation_bounds(np.array([0.35]), lo, hi, -12.0, w, tol=1e-12)
    assert res_neg["interior_gap_lo"] > 1e-3
    res_pos = exact_dinkelbach_continuation_bounds(np.array([0.01]), lo, hi, +12.0, w, tol=1e-12)
    assert res_pos["interior_gap_hi"] > 1e-3


def test_prop2_contraction_explicit_zero_recycling_branch() -> None:
    """Verify check_public_capital_contraction handles B_t = 0 (phi_inv = 0) explicitly with L = 0."""
    from laffer_curve.theory import check_public_capital_contraction, unit_area_memory_kernel
    k_oecd = unit_area_memory_kernel(30, impact=0.65, total_delayed_drag=1.60, rho=0.70)
    grid = np.linspace(0.05, 0.80, 31)
    chk0 = check_public_capital_contraction(
        grid, 0.36, k_oecd, phi_inv=0.0, eta_g=0.164, inv0_share=0.0324, delta_g=0.05,
    )
    assert chk0["is_global_uniform_contraction"] is True
    assert chk0["invariant_domain_verified"] is True
    assert chk0["max_lipschitz_L_uniform_kmin"] == 0.0
    assert chk0["max_lipschitz_L_uniform_exact"] == 0.0
    assert chk0["n_cells_floor_binding"] == 0


def test_build_causal_targets_adler_exact_source() -> None:
    """Verify source='adler_exact' reads exact Adler et al. (2024) Tax shocks controlling for Spend."""
    from laffer_curve.bayesian_model import build_causal_targets
    hs = [0, 1, 2, 3, 5, 8, 10]
    fs_pos = [0.61, 0.62, 0.45, 0.23, 0.24, 0.58, 0.66]
    def _mk_lp(col, vals):
        return {"horizons": [{"h": h, "coefs": {col: {"beta": v, "se_dk": 0.12, "se_cl": 0.12}}} for h, v in zip(hs, vals)]}
    fake_lp = {
        "irf_targets": {"horizons": hs},
        "headline_adler_exact": {
            "tax_gdp": _mk_lp("adler_tax", fs_pos),
            "capital_pc": _mk_lp("adler_tax", [-0.2] * 7),
            "tfp": _mk_lp("adler_tax", [-0.15] * 7),
            "human_capital": _mk_lp("adler_tax", [-0.03] * 7),
            "hours_pc": _mk_lp("adler_tax", [-0.25] * 7),
        },
        "spending_disagg_aug": {
            k: _mk_lp("sp_inv_inc", [0.1] * 7) for k in ("capital_pc", "tfp", "human_capital", "hours_pc")
        },
        "state_dep_aug": {"tax_level_gdp": _mk_lp("afg_tax_total_imp__x__tax_total_l1", [-0.01] * 7)},
        "heterogeneity": {"meta_gdp_h5_aug": {"mu_re": -1.0, "se_re": 0.5, "countries": []}},
        "joint_cov": {},
    }
    t_adl = build_causal_targets(fake_lp, ["USA", "AUS"], source="adler_exact", fs_mode="joint_unrestricted")
    assert t_adl["fs5_beta_flat"].shape == (35,)
    assert t_adl["fs5_joint_chol"].shape == (35, 35)
    assert np.allclose(t_adl["fs_beta_raw"], fs_pos)


def test_final_consolidation_json_and_23_models_integrity() -> None:
    """Verify results/final_consolidation.json and 23-model laffer_comparison.json are complete and finite."""
    import json, math
    p_fc = REPO_ROOT / "results" / "final_consolidation.json"
    p_lc = REPO_ROOT / "results" / "laffer_comparison.json"
    if not p_fc.exists() or not p_lc.exists():
        pytest.skip("Consolidation result JSONs not yet generated")
    fc = json.loads(p_fc.read_text())
    lc = json.loads(p_lc.read_text())
    assert len(lc) == 23
    assert "causal_adler_exact" in lc
    expected = {
        "matched_sample_adler_vs_proxy_core16",
        "causal_adler_exact_summary",
        "reproducibility_check_5_models",
        "joint_tier3_dinkelbach",
        "mckay_wolf_webb_bootstrap",
        "global_revenue_harmonization",
        "strictly_self_financed_recycling",
    }
    assert expected.issubset(fc.keys())
    assert fc["reproducibility_check_5_models"]["all_five_match_table_bit_for_bit"] is True
    assert fc["joint_tier3_dinkelbach"]["dinkelbach_exact_audit"]["n_total_draw_country_checks"] == 19200
    assert fc["global_revenue_harmonization"]["gfa_133_discordant_quote_audit"]["n_total_discordant"] == 133
    assert all(r["peak_is_strictly_self_financed"] for r in fc["strictly_self_financed_recycling"]["by_phi"])
    def _chk(o):
        if isinstance(o, float):
            assert math.isfinite(o)
        elif isinstance(o, dict):
            for v in o.values(): _chk(v)
        elif isinstance(o, list):
            for v in o: _chk(v)
    _chk(fc)
