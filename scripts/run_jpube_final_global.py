#!/usr/bin/env python3
"""Run Priority 1 final JPubE international revenue normalization & heterogeneity suite."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.jpube_final_global import run_priority1_global_nonlinearity


def main() -> None:
    res = run_priority1_global_nonlinearity(REPO_ROOT)
    print("\n=== PRIORITY 1 HEADLINE SUMMARY ===")
    for onm in ("gdp_normalized_pct_Y0", "tax_gdp_cum_pp", "real_pc_100usd", "rev_normalized_log_pct"):
        r = res["by_outcome_lag1_common_sample"][onm]
        print(
            f"  {onm:24s} | G={r['n_countries']} N={r['n_obs']} | "
            f"Wald={r['joint_nonlin_wald']:.2f} (p={r['joint_nonlin_p_chi2']:.4f}, F_p={r['joint_nonlin_p_F']:.4f}) | "
            f"slope/10pp={r['linear_slope_per_10pp']:+.3f} (p_cr2={r['linear_slope_p_cr2']:.4f}) | "
            f"tau10={r['curve'][0]['est']:+.2f}, tau15={r['curve'][1]['est']:+.2f}, "
            f"tau20={r['curve'][2]['est']:+.2f}, tau30={r['curve'][4]['est']:+.2f} | "
            f"diff(10-30)={r['diff_tau10_minus_tau30']:+.2f} (p={r['p_diff_10_30']:.4f})"
        )
    print("\n--- Within vs. Between (lag1) ---")
    for onm, v in res["within_vs_between_decomposition"].items():
        w = v["lag1_tau"]
        print(
            f"  {onm:24s} | between={w['between_slope_per_10pp']:+.3f} (p_w={w['between_p_webb']:.4f}) | "
            f"within={w['within_slope_per_10pp']:+.3f} (p_w={w['within_p_webb']:.4f}) | p_eq={w['p_equality_between_vs_within']:.4f}"
        )


if __name__ == "__main__":
    main()
