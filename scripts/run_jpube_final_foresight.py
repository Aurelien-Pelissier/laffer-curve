#!/usr/bin/env python3
"""Run Priority 2 final JPubE fiscal-foresight timing & 4-model structural comparison (A, B, C, D)."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.jpube_final_foresight import run_priority2_foresight_and_structural


def main() -> None:
    res = run_priority2_foresight_and_structural(REPO_ROOT)
    print("\n=== PRIORITY 2 STRUCTURAL MODELS A-D SUMMARY ===")
    for nm, m in res["part_b_structural_models_ABCD"].items():
        lp = m["laffer_peaks_pct"]
        cc = m["country_classifications_T30_alpha80"]
        print(
            f"  {nm:32s} | Kbar10={m['Kbar10_median']:.2f} {m['Kbar10_ci90']} | "
            f"tau*30={lp['T30']:.1f}% {lp['T30_ci90']} (cens={lp['T30_cens_pct']:.1f}%) | "
            f"param={cc['parametric']} | boxK={cc['continuation_box_K']} | Rhat={m['diagnostics']['max_r_hat']}"
        )


if __name__ == "__main__":
    main()
