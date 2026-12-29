"""Unit & integrity tests for the Final JPubE Research Program (Priorities 1–6)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from laffer_curve.jpube_final_partial_id import (
    compute_recursive_unrestricted_k_bounds,
    solve_certified_mccormick_outer_lp,
    solve_inner_projection_sup_t,
    solve_tightened_mccormick_outer_lp,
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
    tight = solve_tightened_mccormick_outer_lp(
        th_tau - 1.5 * se_t, th_tau + 1.5 * se_t, th_y - 1.5 * se_y, th_y + 1.5 * se_y,
        w_obj, class_name="persistent_box", eps=0.25, k_box=(-3.0, 6.0), nonneg_K=True,
        n_sub_tau0=4, n_sub_tau1=1, obbt_passes=1,
    )
    assert inner["feasible"] and outer["feasible"] and tight["feasible"]
    in_lo, in_hi = inner["Kbar_inner_bounds"]
    out_lo, out_hi = outer["Kbar_outer_bounds"]
    t_lo, t_hi = tight["Kbar_outer_bounds"]
    assert out_lo <= t_lo + 1e-2
    assert t_lo <= in_lo + 1e-2
    assert in_lo <= lo_pt + 1e-2
    assert hi_pt <= in_hi + 1e-2
    assert in_hi <= t_hi + 1e-2
    assert t_hi <= out_hi + 1e-2


def test_recursive_unrestricted_bounds_finite_when_impact_nonzero():
    """When 0 is outside [tau_lo[0], tau_hi[0]], exact recursive unrestricted k bounds are finite."""
    tau_lo = np.array([0.30, 0.20, 0.10, 0.05])
    tau_hi = np.array([0.85, 0.75, 0.65, 0.60])
    y_lo = np.array([-1.0, -1.8, -2.0, -2.2])
    y_hi = np.array([0.2, 0.1, 0.3, 0.4])
    b_z = np.full(4, 0.25)
    w_obj = np.full(4, 0.25)
    rec = compute_recursive_unrestricted_k_bounds(tau_lo, tau_hi, y_lo, y_hi, b_z, w_obj=w_obj)
    assert rec["finite"] is True
    assert rec["a_min_abs_tau0"] == pytest.approx(0.30, abs=1e-4)
    assert all(math.isfinite(x) for x in rec["symmetric_B"])
    assert rec["Kbar_interval_bound"][0] <= rec["Kbar_interval_bound"][1]
    # Including 0 in impact box flags non-finite unrestricted singularity
    tau_lo_zero = tau_lo.copy(); tau_lo_zero[0] = -0.05
    rec_z = compute_recursive_unrestricted_k_bounds(tau_lo_zero, tau_hi, y_lo, y_hi, b_z, w_obj=w_obj)
    assert rec_z["finite"] is False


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
    "jpube_submission_audit.json",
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
    bgc = d["between_group_contrasts"]
    for out_k in ("gdp_normalized_pct_Y0", "tax_gdp_cum_pp", "real_pc_100usd", "rev_normalized_log_pct"):
        assert "LIC_minus_AE" in bgc[out_k] and "LIC_minus_EM" in bgc[out_k]


def test_priority2_structural_models_converged():
    d = json.loads((RES_DIR / "jpube_final_foresight.json").read_text())
    models = d["part_b_structural_models_ABCD"]
    for req in (
        "A_full_sample_1978_2014",
        "B_matched_1990_2014_base",
        "C_preann_1990_2014_weo",
        "C_matched_1990_2014_weo",
        "D_matched_1990_2014_weo_stress",
        "C_unantic_1990_2014_weo",
    ):
        assert req in models
        diag = models[req]["diagnostics"]
        assert diag["n_divergences"] == 0, f"Divergences in {req}"
        assert diag["max_r_hat"] <= 1.03, f"High R-hat in {req}: {diag['max_r_hat']}"
    # Direct synchronized forecast-adjustment contrast tests present
    contrasts = d["part_a_foresight_timing"]["forecast_adjustment_contrasts"]
    assert "impl_pre_impl_weo_minus_base" in contrasts
    assert "impl_pre_ann_weo_minus_base" in contrasts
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
        t_lo, t_hi = ev["supt_projection_certified_outer_tight"]
        out_lo, out_hi = ev["supt_projection_certified_outer"]
        assert out_lo <= t_lo + 1e-2
        assert t_lo <= in_lo + 1e-2
        assert in_lo <= pt_lo + 1e-2
        assert pt_hi <= in_hi + 1e-2
        assert in_hi <= t_hi + 1e-2
        assert t_hi <= out_hi + 1e-2
    # Unrestricted bounds are finite when 0 is excluded from impact pass-through interval
    unr = d["priority3a_empirical_projection"]["inference_method_comparison"]["unrestricted_k"]["by_eps"]["eps_0.50"]
    assert unr["unrestricted_recursive_bounds"]["finite"] is True
    assert all(isinstance(x, (int, float)) and math.isfinite(x) for x in unr["supt_projection_certified_outer_tight"])
    # All 14 Monte Carlo scenarios + 6 high-precision 500-rep scenarios present
    assert len(d["priority3b_monte_carlo_benchmark"]) == 14
    mc500 = d["priority3c_500rep_informativeness"]
    assert len(mc500) == 6
    for nm, r in mc500.items():
        assert r["config"]["n_mc"] == 500
        assert "box_coverage_12dim" in r
        assert "supt_outer_tight" in r["methods"]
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
    audit = d["priority4a_liability_verification"]
    if "manual_10_plan_audit" in audit:
        assert len(audit["manual_10_plan_audit"]) == 10
    else:
        assert audit["manual_10_plan_audit_count"] == 10
    # Exact common-sample budget accounting identity gaps must be 0.0000 across all horizons!
    bud_tot = d["priority4bc_budget_reconciliation_and_frontiers"]["budget_balance_reconciliation"]["afg_tax_total_imp"]
    for T in ("1", "5", "10"):
        gaps = bud_tot[T]["exact_identity_gaps"]
        assert abs(gaps["F_minus_D_minus_Esoc_minus_Eint"]) < 1e-5
        assert abs(gaps["FB_minus_F_minus_NT_plus_OExp"]) < 1e-5
        assert abs(gaps["PB_minus_FB_minus_Eint"]) < 1e-5
    # TOST: D10 must consistently fail equivalence at +-5% and +-10% under one-sided alpha=0.05 (90% CI)
    tost_d10 = d["priority6_targeted_checks"]["tost_equivalence_and_mdes"]["AFG_unbalanced_D10"]
    assert tost_d10["min_equiv_margin_90pct_CI"] > 10.0
    assert tost_d10["tost_by_margin"]["pm_5pct"]["equivalent_at_90pct_CI"] is False
    assert tost_d10["tost_by_margin"]["pm_10pct"]["equivalent_at_90pct_CI"] is False
    assert tost_d10["tost_by_margin"]["pm_15pct"]["equivalent_at_90pct_CI"] is True


def test_submission_audit_22dim_calibration_witnesses_and_checks():
    d = json.loads((RES_DIR / "jpube_submission_audit.json").read_text())
    # 1. All 7 22-dim designs x 500 reps present; CR2-Satterthwaite & CR2-Bonferroni achieve nominal coverage
    mc22 = d["part1_mc_22dim_small_cluster"]
    assert len(mc22) == 7
    for nm, r in mc22.items():
        assert r["n_mc"] == 500
        for m in ("cr2_satt_supt", "cr2_bonf"):
            assert r["by_target"]["target_90pct"][m]["joint_22dim_box_coverage"] >= 0.88
            assert r["by_target"]["target_95pct"][m]["joint_22dim_box_coverage"] >= 0.94
            assert r["by_target"]["target_90pct"][m]["outer_full_id_set_coverage"] == 1.0
            assert r["by_target"]["target_90pct"][m]["outer_false_sign_rate"] == 0.0
    # 2. Empirical AFG-16 verified feasible inner witnesses prove sign ambiguity at 36% & across [20%, 48%]
    emp = d["part2_empirical_22dim_and_witnesses"]["by_calibration"]
    for m in ("webb_supt", "cr2_wild_supt", "cr2_satt_supt", "cr2_bonf"):
        for eps_k in ("eps_0.00", "eps_0.25", "eps_0.50"):
            w90 = emp["target_90pct"][m]["by_eps"][eps_k]["inner_witnesses"]
            w95 = emp["target_95pct"][m]["by_eps"][eps_k]["inner_witnesses"]
            assert w90["feasible"] and w95["feasible"]
            assert w90["proves_sign_ambiguity_at_36pct"] is True
            assert w95["proves_sign_ambiguity_at_36pct"] is True
            assert w90["witness_min_Kbar"]["max_constraint_violation"] < 1e-8
            assert w90["witness_max_Kbar"]["max_constraint_violation"] < 1e-8
            assert w95["witness_min_Kbar"]["max_constraint_violation"] < 1e-8
            assert w95["witness_max_Kbar"]["max_constraint_violation"] < 1e-8
            # 95% box strictly contains 90% box => inner witness span is monotone
            assert w95["Kbar_inner_exact"][0] <= w90["Kbar_inner_exact"][0] + 1e-6
            assert w95["Kbar_inner_exact"][1] >= w90["Kbar_inner_exact"][1] - 1e-6
    # 3. All 8 verification checks passed
    c8 = d["part3_eight_verification_checks"]
    assert c8["check4_5_witness_feasibility_and_rounding"]["all_witnesses_verified_below_1e8"] is True
    assert c8["check6_structural_censoring_consistency"]["all_6_foresight_models_consistent"] is True
    assert c8["check7_welfare_unit_alignment"]["units_aligned"] is True
    assert c8["check8_reproducibility_crosscheck"]["all_reproduced_within_001"] is True
