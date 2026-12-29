"""Ex-ante investment using the signed factor responses in the paper."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from targeted_spending import DISCOUNT, HIKE, REF, RES, TREND, calibration, kernels, loss_paths, summary

OUT = RES / "targeted" / "robustness"


def ex_ante(gamma, tax, inv, share):
    """Spend a share of the mechanical tax increment, even in years of shortfall."""
    if inv is None:
        raise ValueError("Investment factor draws required")
    log_y = -loss_paths(gamma, tax, np.array([HIKE]))[:, 0]
    step = share * (HIKE - REF)
    base = TREND * np.exp(np.clip(log_y, -3.5, 3.5))
    policy = TREND * np.exp(np.clip(log_y + 100 * step * inv, -3.5, 3.5))
    induced = HIKE * (policy - base) @ DISCOUNT
    spend = step * (TREND @ DISCOUNT)
    net = induced - spend
    return dict(n=len(gamma), share=share, p_gross_gain=(induced > 1e-10).mean(),
                p_net_gain=(net > 1e-10).mean(), pv_cost=100 * spend,
                **summary(100 * induced, "pv_gross_gain"),
                **summary(100 * net, "pv_net_gain"))


def check_peaks(gamma, tax, reference):
    """Reconstruct the four rounded no-investment peaks and year-30 censoring."""
    grid = np.linspace(0.05, 0.8, 151)
    y = TREND * np.exp(np.clip(-loss_paths(gamma, tax, grid), -3.5, 3.5))
    comparisons = {}
    for h in (1, 5, 10, 30):
        pv = grid * (y[:, :, :h + 1] @ DISCOUNT[:h + 1])
        idx = pv.argmax(axis=1)
        comparisons[f"T{h}"] = 100 * np.median(grid[idx])
    comparisons["T30_cens_pct"] = 100 * np.mean(idx == len(grid) - 1)
    return {key: value - reference[key] for key, value in comparisons.items()}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    _, weights = calibration()
    models = json.loads((RES / "jpube_final_foresight.json").read_text(encoding="utf8"))[
        "part_b_structural_models_ABCD"]
    changes, checks = [], []
    for name in ("causal_aug_primary", *models):
        if name == "causal_aug_primary":
            inputs = kernels(RES / "primary_posterior_draws.npz", weights, 2000, 142)
        else:
            inputs = kernels(OUT.parent / "forecast_draws" / f"{name}.npz", weights)
            diff = check_peaks(*inputs[:2], models[name]["laffer_peaks_pct"])
            checks.append(dict(spec=name, **diff))
        for share in (0.5, 1.0):
            changes.append(dict(spec=name, **ex_ante(*inputs, share)))
    pd.DataFrame(changes).to_csv(OUT / "ex_ante.csv", index=False, float_format="%.10g")
    pd.DataFrame(checks).to_csv(OUT / "refit_differences_pp.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
