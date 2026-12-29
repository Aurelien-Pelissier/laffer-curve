#!/usr/bin/env python3
"""Run Priority 3 (partial-ID confidence-region projection & Monte Carlo) & Priority 5 (common-continuation sharpness)."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.jpube_final_partial_id import run_priority3_and_5


def main() -> None:
    res = run_priority3_and_5(REPO_ROOT)
    print("\n=== PRIORITY 3A EMPIRICAL PROJECTION (bounded_nonneg_K) ===")
    for ek, ev in res["priority3a_empirical_projection"]["inference_method_comparison"]["bounded_nonneg_K"]["by_eps"].items():
        print(f"  {ek}: pt={ev['sharp_point_id_set']} | gauss={ev['gaussian_draw_ci90']} | webb={ev['webb_bootstrap_ci90']} | supt_in={ev['supt_projection_inner']} | supt_tight={ev['supt_projection_certified_outer_tight']} | supt_out={ev['supt_projection_certified_outer']} (red={ev['outer_width_reduction_pct']}%)")
    print("\n=== PRIORITY 3A UNRESTRICTED FINITE BOUNDS ===")
    for ek, ev in res["priority3a_empirical_projection"]["inference_method_comparison"]["unrestricted_k"]["by_eps"].items():
        print(f"  {ek}: tight={ev['supt_projection_certified_outer_tight']} | rec={ev['unrestricted_recursive_bounds']}")
    p5 = res["priority5_common_continuation_sharpness"]
    bw = p5["baseline_sharpness_witness"]
    print(f"\n=== PRIORITY 5 SHARPNESS === endpoint sharp lo/hi: {bw['n_countries_endpoint_sharp_lo']}/16, {bw['n_countries_endpoint_sharp_hi']}/16 | max_gap={bw['max_gap_across_16']}")
    print("  Single-peakedness audit:", p5["single_peakedness_audit"])


if __name__ == "__main__":
    main()
