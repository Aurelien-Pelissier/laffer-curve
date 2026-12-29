#!/usr/bin/env python3
"""Run final JPubE pre-submission 22-dim small-cluster calibration experiment,
verified feasible inner endpoint witnesses, and 8-item code/data verification audit."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.jpube_submission_audit import run_submission_audit


def main() -> None:
    res = run_submission_audit(REPO_ROOT)
    emp = res["part2_empirical_22dim_and_witnesses"]
    print("\n=== EMPIRICAL AFG-16 22-DIM CALIBRATIONS & VERIFIED WITNESSES (eps=0.50) ===")
    print("  Satterthwaite df (min/med/max):", emp["df_satt_min_med_max"])
    for tgt in ("target_90pct", "target_95pct"):
        print(f"  --- {tgt} ---")
        for mk, mb in emp["by_calibration"][tgt].items():
            e50 = mb["by_eps"]["eps_0.50"]
            iw = e50["inner_witnesses"]
            print(
                f"    {mk:15s} (crit={mb['crit_val_median']:.2f}, tau0={mb['impact_tau0_interval']}) | "
                f"inner_witness={iw['Kbar_inner_inward_rounded']} (SFR36={iw['SFR36_witness_range']}, ambig36={iw['proves_sign_ambiguity_at_36pct']}) | "
                f"outer={e50['certified_outer_conservative_rounded']} | max_viol={max(iw['witness_min_Kbar']['max_constraint_violation'], iw['witness_max_Kbar']['max_constraint_violation']):.2e}"
            )
    c8 = res["part3_eight_verification_checks"]
    print("\n=== 8 VERIFICATION CHECKS SUMMARY ===")
    print("  Check 1 (strict pre-ann N=375):", c8["check1_forecast_timing"]["zero_fallback_strict_N375"])
    print("  Check 2 (COFOG level corr):", c8["check2_fiscal_accounting_observed_vs_residual"]["cofog_independent_overlap_check"]["level_corr_residual_vs_cofog_nonsoc"])
    print("  Check 3 (2-df vs 1-df spline):", c8["check3_global_spline_null_hypotheses"]["results_common_sample_G96_N1251"])
    print("  Check 4-5 (max witness viol):", c8["check4_5_witness_feasibility_and_rounding"]["max_constraint_violation_across_all_24_witness_pairs"])
    print("  Check 6 (censoring consistent):", c8["check6_structural_censoring_consistency"]["all_6_foresight_models_consistent"])
    print("  Check 8 (repro max diff):", c8["check8_reproducibility_crosscheck"]["recomputed_vs_saved_max_diff"])


if __name__ == "__main__":
    main()
