"""Unit and schema verification tests for ``laffer_curve.prosperity_welfare``."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from laffer_curve.prosperity_welfare import (
    CORE16,
    DELTA_J,
    PHI_J,
    SPEND_CATS,
    _evaluate_tau_grid_country,
    _fieller_ratio_ci,
    _saez_stantcheva_weights,
    _simulate_service_stocks,
)

RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "prosperity_welfare.json"


def _dummy_profile(tau_pct: float = 36.0, q: float = 1.0) -> dict:
    return {
        "regime": "Pooled",
        "tau_2023_pct": tau_pct,
        "gov_exp_gdp_pct": 42.0,
        "debt_gdp_pct": 85.0,
        "hh_cons_gdp_pct": 52.0,
        "labor_share": 0.58,
        "efficiency_q_base": q,
        "cofog_5cat_shares": {
            "infra": 0.08,
            "educ": 0.12,
            "health": 0.16,
            "core": 0.28,
            "transfers": 0.36,
        },
        "distributional": {
            "disp_inc_shares": [0.08, 0.13, 0.18, 0.24, 0.37],
            "actual_cons_shares": [0.10, 0.15, 0.19, 0.23, 0.33],
            "direct_tax_d5_shares": [0.02, 0.06, 0.13, 0.24, 0.55],
            "ssc_d61_shares": [0.04, 0.10, 0.18, 0.28, 0.40],
            "cash_trans_d62_shares": [0.24, 0.23, 0.20, 0.18, 0.15],
            "stik_health_shares": [0.23, 0.22, 0.20, 0.18, 0.17],
            "stik_educ_shares": [0.24, 0.21, 0.20, 0.19, 0.16],
            "cap_inc_shares": [0.04, 0.08, 0.13, 0.21, 0.54],
        },
    }


def test_saez_stantcheva_weights_normalization_and_monotonicity() -> None:
    c_q = np.array([0.08, 0.13, 0.18, 0.24, 0.37])
    for stance in ("flat", "utilitarian", "ineq_averse", "opportunity"):
        g = _saez_stantcheva_weights(c_q, stance)
        assert g.shape == (5,)
        assert np.all(g > 0.0)
        assert math.isclose(float(np.mean(g)), 1.0, rel_tol=1e-12)
        if stance == "flat":
            assert np.allclose(g, 1.0)
        else:
            assert np.all(np.diff(g) < 0.0)
    # Inequality-averse places strictly greater weight on Q1 than utilitarian
    assert _saez_stantcheva_weights(c_q, "ineq_averse")[0] > _saez_stantcheva_weights(c_q, "utilitarian")[0]
    with pytest.raises(ValueError):
        _saez_stantcheva_weights(c_q, "unknown_stance")


def test_fieller_ratio_ci_bounded_unbounded_and_all_reals() -> None:
    # Strongly identified denominator -> bounded interval around num/den = 2.0
    b = _fieller_ratio_ci(num=2.0, den=1.0, v_nn=0.0, v_dd=0.01, v_nd=0.0, z=1.64485)
    assert b["type"] == "bounded"
    assert b["lo"] < 2.0 < b["hi"]

    # Weakly identified denominator with positive numerator -> disjoint unbounded set
    u = _fieller_ratio_ci(num=1.0, den=0.04, v_nn=0.0, v_dd=4.0, v_nd=0.0, z=1.64485)
    assert u["type"] == "disjoint_unbounded"
    assert u["excl_lo"] < u["excl_hi"]

    # Both numerator and denominator completely insignificant -> all reals
    r = _fieller_ratio_ci(num=0.01, den=0.01, v_nn=10.0, v_dd=10.0, v_nd=0.0, z=1.64485)
    assert r["type"] == "all_reals_unidentified"


def test_service_stocks_steady_state_and_recurrence_exactness() -> None:
    G0 = np.array([0.03, 0.04, 0.06, 0.10, 0.13])
    T = 30
    G_const = np.tile(G0, (T + 1, 1))
    s_const = _simulate_service_stocks(G_const, G0, q_eff=1.0)
    assert np.allclose(s_const, 1.0, atol=1e-13)

    # Compare vectorized convolution against direct step-by-step recurrence
    rng = np.random.default_rng(7)
    G_var = G0[None, :] * np.exp(rng.normal(0.0, 0.15, size=(T + 1, 5)))
    s_vec = _simulate_service_stocks(G_var, G0, q_eff=1.15)
    f0 = 1.15 * (G0 ** PHI_J)
    S0 = f0 / DELTA_J
    s_cur = S0.copy()
    s_ref = np.zeros_like(G_var)
    for t in range(T + 1):
        s_ref[t] = s_cur / S0
        s_cur = (1.0 - DELTA_J) * s_cur + 1.15 * (G_var[t] ** PHI_J)
    assert np.allclose(s_vec, s_ref, atol=1e-13)

    # Batched input equals stacked 2D inputs
    s_bat = _simulate_service_stocks(np.stack([G_const, G_var], axis=0), G0, q_eff=1.15)
    assert np.allclose(s_bat[0], s_const, atol=1e-13)
    assert np.allclose(s_bat[1], s_ref, atol=1e-13)


def test_zero_double_counting_baseline_and_budget_neutral_reallocation() -> None:
    prof = _dummy_profile(tau_pct=36.0, q=1.0)
    K_gdp = np.linspace(0.008, 0.025, 31)
    K_hrs = np.linspace(0.005, 0.015, 31)
    ev0 = _evaluate_tau_grid_country(np.array([0.36]), prof, K_gdp, K_hrs, gamma_q=0.5, T=30)
    assert math.isclose(float(ev0["rev"][0]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(ev0["gdp"][0]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(ev0["prosperity"][0]), 1.0, abs_tol=1e-12)
    for st in ("flat", "utilitarian", "ineq_averse", "opportunity"):
        assert math.isclose(float(ev0[f"welf_{st}"][0]), 0.0, abs_tol=1e-12)

    # CRRA service concavity sigma_s=1.5 preserves exact baseline zero AND local marginal slope!
    eps = 1e-5
    g_log = _evaluate_tau_grid_country(np.array([0.36 - eps, 0.36 + eps]), prof, K_gdp, K_hrs, 0.5, T=30, sigma_s=1.0)
    g_crra = _evaluate_tau_grid_country(np.array([0.36 - eps, 0.36 + eps]), prof, K_gdp, K_hrs, 0.5, T=30, sigma_s=1.5)
    slope_log = (g_log["welf_utilitarian"][1] - g_log["welf_utilitarian"][0]) / (2 * eps)
    slope_crra = (g_crra["welf_utilitarian"][1] - g_crra["welf_utilitarian"][0]) / (2 * eps)
    assert math.isclose(float(slope_log), float(slope_crra), rel_tol=1e-4)

    # Budget-neutral shift from core -> educ & infra at fixed tau=0.36 must generate strictly positive gain!
    sh_shift = np.array([0.11, 0.15, 0.16, 0.22, 0.36])
    ev_re = _evaluate_tau_grid_country(np.array([0.36]), prof, K_gdp, K_hrs, 0.5, T=30, shares_override=sh_shift)
    assert float(ev_re["gdp"][0]) > 1.0
    assert float(ev_re["welf_utilitarian"][0]) > 0.0


def test_prosperity_welfare_json_finite_and_complete() -> None:
    if not RESULTS_PATH.exists():
        pytest.skip("prosperity_welfare.json not yet built")
    data = json.loads(RESULTS_PATH.read_text())

    def _assert_finite(obj: object, path: str = "") -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _assert_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _assert_finite(v, f"{path}[{i}]")

    _assert_finite(data)
    for sec in (
        "data_audit_and_profiles",
        "extended_causal_lps",
        "mvpf_breakeven",
        "five_objectives_and_certification",
        "joint_tax_spending_optimization",
    ):
        assert sec in data
    assert set(data["data_audit_and_profiles"]["country_profiles"].keys()) == set(CORE16)
    assert set(data["five_objectives_and_certification"]["by_country_T30"].keys()) == set(CORE16)
    assert data["data_audit_and_profiles"]["n_egdna_direct_countries"] >= 10
    # Every joint optimization scenario must converge cleanly with non-negative budget slack
    for sc_name, sc in data["joint_tax_spending_optimization"]["scenarios"].items():
        assert sc["converged"], f"Scenario {sc_name} did not converge"
        assert sc["budget_slack_pct_gdp"] >= -1e-3, f"Scenario {sc_name} violated budget constraint"
    assert len(SPEND_CATS) == 5
