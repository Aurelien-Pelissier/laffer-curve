#!/usr/bin/env python3
"""Run Priority 4 (verified AFG liabilities, budget balance reconciliation & joint frontiers)
and Priority 6 (balanced annualized attenuation, TOST/MDEs, country weighting, MHT)."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.jpube_final_welfare_and_checks import run_priority4_and_6


def main() -> None:
    res = run_priority4_and_6(REPO_ROOT)
    p4a = res["priority4a_liability_verification"]
    print("\n=== PRIORITY 4A INCREMENTAL VERIFICATION ===")
    print(" ", p4a["incremental_accounting_verification"]["pct_exact_match"], "% exact match (r=",
          p4a["incremental_accounting_verification"]["corr_f1_t_vs_at_tplus1"], ")")
    for blk in ("tax_total", "tax_personal", "tax_corporate", "tax_goods", "tax_property"):
        d = p4a["deduplicated_liability_schedules"][blk]
        print(f"  {blk:14s}: n_new={d['n_new_positive_bills']:3d} temp={d['n_temp_surcharge_bills']:2d} | ratio_perm={d['ratio_dedup_perm_to_flat_T10']:.3f} decay10={d['ratio_dedup_decay10_to_flat_T10']:.3f} C10_ci90={d['C_dedup_boot_ci90']['10']}")

    print("\n=== PRIORITY 4B BUDGET BALANCE RECONCILIATION (Total Tax) ===")
    tot = res["priority4bc_budget_reconciliation_and_frontiers"]["budget_balance_reconciliation"]["afg_tax_total_imp"]
    for T in ("1", "5", "10"):
        r = tot[T]
        print(f"  T={T:2s}: D={r['gross_tax_rev_D']['est']:+.2f} | F_soc+int={r['net_F_soc_and_int']['est']:+.2f} ({r['net_F_soc_and_int']['se_cr2']:.2f}) | IMF_FB={r['imf_overall_balance_FB']['est']:+.2f} ({r['imf_overall_balance_FB']['se_cr2']:.2f}) | IMF_PB={r['imf_primary_balance_PB']['est']:+.2f}")

    print("\n=== PRIORITY 6 TOST / MDEs ===")
    for k, v in res["priority6_targeted_checks"]["tost_equivalence_and_mdes"].items():
        print(f"  {k:26s}: est={v['est_pct_R0']:+.2f} se={v['se']:.2f} | MDE80(a=.10)={v['mde_80pct_power_alpha10']:.1f}% | min_equiv90=+/-{v['min_equiv_margin_90pct_CI']:.1f}%")


if __name__ == "__main__":
    main()
