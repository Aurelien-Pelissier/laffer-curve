"""Unit & integrity tests for the Final JPubE Research Program (Priorities 1–6)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from laffer_curve.jpube_final_partial_id import (
    solve_certified_mccormick_outer_lp,
    solve_inner_projection_sup_t,
)
from laffer_curve.jpube_phase4 import _solve_lp_bounds_single

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results"


def _assert_all_finite(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_mccormick_outer_lp_provably_contains_inner_and_point_lp():
    """Certified McCormick outer LP must strictly contain both the exact point LP
    and the inner sup-t confidence-region projection."""
    th_tau = np.array([0.60, 0.55, 0.48, 0.40, 0.35, 0.32])
    th_y = np.array([-0.40, -0.85, -1.05, -1.15, -1.10, -1.05])
    se_t = np.full(6, 0.08)
    se_y = np.full(6, 0.25)
    disc = (0.96 * np.exp(0.015)) ** np.arange(6, dtype=float)
    w_obj = disc / np.sum(disc)

    lo_pt, hi_pt, ok_pt = _solve_lp_bounds_single(
        th_tau, th_y, w_obj, class_name="persistent_box", eps=0.25, k_box=(-3.0, 6.0), monotone_K=True
    )
    assert ok_pt
    inner = solve_inner_projection_sup_t(
        th_tau, th_y, th_tau - 1.5 * se_t, th_tau + 1.5 * se_t, th_y - 1.5 * se_y, th_y + 1.5 * se_y,
        w_obj, class_name="persistent_box", eps=0.25, k_box=(-3.0, 6.0), nonneg_K=True, n_boundary_samples=25, seed=1,
    )
    outer = solve_certified_mccormick_outer_lp(
        th_tau - 1.5 * se_t, th_tau + 1.5 * se_t, th_y - 1.5 * se_y, th_y + 1.5 * se_y,
        w_obj, class_name="persistent_box", eps=0.25, k_box=(-3.0, 6.0), nonneg_K=True,
    )
    assert inner["feasible"] and outer["feasible"]
    in_lo, in_hi = inner["Kbar_inner_bounds"]
    out_lo, out_hi = outer["Kbar_outer_bounds"]
    assert out_lo <= in_lo + 1e-2
    assert in_lo <= lo_pt + 1e-2
    assert hi_pt <= in_hi + 1e-2
    assert in_hi <= out_hi + 1e-2


def test_mccormick_outer_flags_zero_in_impact_box():
    """Weak pass-through with 0 inside the impact tax confidence box must be flagged."""
    tau_lo = np.array([-0.05, 0.0, 0.0, 0.0])
    tau_hi = np.array([0.25, 0.30, 0.30, 0.30])
    y_lo = np.array([-1.0, -1.5, -1.5, -1.5])
    y_hi = np.array([0.2, 0.2, 0.2, 0.2])
    w_obj = np.full(4, 0.25)
    outer = solve_certified_mccormick_outer_lp(tau_lo, tau_hi, y_lo, y_hi, w_obj, eps=0.25)
    assert outer["zero_in_impact_box"] is True


@pytest.mark.parametrize("fname", [
    "jpube_final_global.json",
    "jpube_final_foresight.json",
    "jpube_final_partial_id.json",
    "jpube_final_welfare_and_checks.json",
])
def test_final_jpube_jsons_exist_and_finite(fname):
    p = RES_DIR / fname
    assert p.exists(), f"Missing output {p}"
    data = json.loads(p.read_text())
    _assert_all_finite(data, fname)


def test_priority1_global_four_normalizations_same_sample():
    d = json.loads((RES_DIR / "jpube_final_global.json").read_text())
    bo = d["by_outcome_lag1_common_sample"]
    n_obs = {bo[k]["n_obs"] for k in ("gdp_normalized_pct_Y0", "tax_gdp_cum_pp", "real_pc_100usd", "rev_normalized_log_pct")}
    assert len(n_obs) == 1, f"Mismatched common sample sizes across normalizations: {n_obs}"
    assert d["meta"]["n_countries_common"] >= 90


def test_priority2_structural_models_converged():
    d = json.loads((RES_DIR / "jpube_final_foresight.json").read_text())
    models = d["part_b_structural_models_ABCD"]
    for req in ("A_full_sample_1978_2014", "B_matched_1990_2014_base", "C_matched_1990_2014_weo", "D_matched_1990_2014_weo_stress"):
        assert req in models
        diag = models[req]["diagnostics"]
        assert diag["n_divergences"] == 0, f"Divergences in {req}"
        assert diag["max_r_hat"] <= 1.03, f"High R-hat in {req}: {diag['max_r_hat']}"
    # Accounting identity gap must be zero
    for snm, sc in d["part_a_foresight_timing"]["forecast_adjusted_revenue_accounting"].items():
        for T in ("T1", "T5", "T10"):
            assert abs(sc[T]["identity_gap"]) < 1e-4


def test_priority3_and_5_containment_and_sharpness():
    d = json.loads((RES_DIR / "jpube_final_partial_id.json").read_text())
    emp = d["priority3a_empirical_projection"]["inference_method_comparison"]["bounded_nonneg_K"]["by_eps"]
    for ek, ev in emp.items():
        pt_lo, pt_hi = ev["sharp_point_id_set"]
        in_lo, in_hi = ev["supt_projection_inner"]
        out_lo, out_hi = ev["supt_projection_certified_outer"]
        assert out_lo <= in_lo + 1e-2
        assert in_lo <= pt_lo + 1e-2
        assert pt_hi <= in_hi + 1e-2
        assert in_hi <= out_hi + 1e-2
    # All 14 Monte Carlo scenarios present
    assert len(d["priority3b_monte_carlo_benchmark"]) == 14
    # Single-peakedness checked across 19,200 curves and common-continuation sharpness verified
    sp = d["priority5_common_continuation_sharpness"]["single_peakedness_audit"]
    assert sp["n_country_draw_curves"] == 19200
    assert sp["frac_strictly_single_peaked"] > 0.99
    assert sp["frac_local_SFR_sign_equals_peak_side"] > 0.99
    bs = d["priority5_common_continuation_sharpness"]["baseline_sharpness_witness"]
    assert bs["n_countries_endpoint_sharp_lo"] == 16
    assert bs["n_countries_endpoint_sharp_hi"] == 16
    assert bs["max_gap_across_16"] == 0.0


def test_priority4_and_6_afg_accounting_and_tost():
    d = json.loads((RES_DIR / "jpube_final_welfare_and_checks.json").read_text())
    ver = d["priority4a_liability_verification"]["incremental_accounting_verification"]
    assert ver["corr_f1_t_vs_at_tplus1"] > 0.99
    assert len(d["priority4a_liability_verification"]["manual_10_plan_audit"]) == 10
    # TOST: D10 should fail equivalence at +-5% margin due to large SE
    tost_d10 = d["priority6_targeted_checks"]["tost_equivalence_and_mdes"]["AFG_unbalanced_D10"]
    assert tost_d10["tost_by_margin"]["pm_5pct"]["equivalent_at_alpha10"] is False
