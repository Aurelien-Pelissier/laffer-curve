"""Paired changes in peaks, local returns and fiscal capacity across specifications."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from targeted_spending import (
    RES, DISCOUNT, HIKE, REF, TREND, calibration, kernels, loss_paths, simulate, summary,
)

OUT = RES / "targeted" / "robustness"
CORE = ("causal_aug_primary", "causal_adler_exact", "causal_aug_markov",
        "causal_base_afg", "causal_unantic")
OTHER = ("causal_imf_ext", "causal_us_rr")


def ordering(early, late, grid):
    """Sets for same-endpoint pairs allow either ordering beyond that endpoint."""
    cens1 = (early == grid[0]) | (early == grid[-1])
    cens2 = (late == grid[0]) | (late == grid[-1])
    inside = ~(cens1 | cens2)
    unknown = cens1 & (early == late)
    left = late < early
    return dict(p_left=left.mean(), p_left_if_all_tied_edges_left=(left | unknown).mean(),
                p_tied_edge=unknown.mean(), p_both_interior=inside.mean(),
                p_left_given_interior=left[inside].mean() if inside.any() else np.nan,
                p_left_both_interior=(left & inside).mean(),
                p_lower_1=(early == grid[0]).mean(), p_lower_30=(late == grid[0]).mean(),
                p_upper_1=(early == grid[-1]).mean(), p_upper_30=(late == grid[-1]).mean(),
                peak_1_pct=100 * np.median(early), peak_30_pct=100 * np.median(late),
                **summary(100 * (late - early), "peak_shift_pp"))


def archived(release):
    for name, model in release.items():
        pol = model["pooled_policies"]
        debt = pol["transfers_or_debt"]
        short, long = (debt["horizons"][t] for t in ("1", "30"))
        full = pol.get("full_pubinv", {}).get("horizons", {}).get("30", {})
        yield dict(spec=name, p_left=debt["shift_30_vs_1"]["prob_leftward"],
                   peak_shift_pp=debt["shift_30_vs_1"]["median_pp"],
                   peak_1_pct=100 * short["tau_star_median"], peak_30_pct=100 * long["tau_star_median"],
                   p_upper_1=short["frac_at_upper_bound"], p_upper_30=long["frac_at_upper_bound"],
                   sfr_1=short.get("sfr_at_tau0_median", np.nan), sfr_30=long.get("sfr_at_tau0_median", np.nan),
                   sfr_30_full_ex_ante=full.get("sfr_at_tau0_median", np.nan),
                   peak_30_full_ex_ante_pct=100 * full.get("tau_star_median", np.nan),
                   p_upper_30_full_ex_ante=full.get("frac_at_upper_bound", np.nan))


def compare(spec, gamma, tax, cal):
    group = "core" if spec in CORE else "alternative" if spec in OTHER else "forecasts"
    grid = np.linspace(0.05, 0.95, 181)
    loss = loss_paths(gamma, tax, grid)
    y = TREND * np.exp(np.clip(-loss, -3.5, 3.5))
    i = np.argmin(abs(grid - REF))
    j = np.argmin(abs(grid - HIKE))

    def fiscal(h):
        wt = DISCOUNT[:h + 1]
        pv = (y[:, :, :h + 1] @ wt) * grid
        derivative = (pv[:, i + 1] - pv[:, i - 1]) / (grid[i + 1] - grid[i - 1])
        return pv, derivative / (TREND[:h + 1] @ wt)

    early, sfr1 = fiscal(1)
    late, sfr30 = fiscal(30)
    rows = []
    for cap in (0.7, 0.8, 0.95):
        k = np.argmin(abs(grid - cap)) + 1
        peak1 = grid[early[:, :k].argmax(axis=1)]
        peak30 = grid[late[:, :k].argmax(axis=1)]
        rows.append(dict(group=group, spec=spec, n=len(gamma), upper_pct=100 * cap,
                         **ordering(peak1, peak30, grid[:k]),
                         sfr_1=np.median(sfr1), sfr_30=np.median(sfr30),
                         p_sfr_falls=(sfr30 < sfr1).mean(), p_sfr30_positive=(sfr30 > 0).mean(),
                         **summary(sfr30 - sfr1, "sfr_shift")))
    # Hold the technology fixed across models. No inferred investment parameters
    # are needed from the compact tax-only archives.
    extra = []
    for eta, delay in [(0.05, 0), (cal["eta_g_calibrated"]["median"], 0), (0.25, 0),
                       (cal["eta_g_calibrated"]["median"], 5)]:
        for share in (0.5, 1.0):
            paths, cost = simulate(loss[:, j:j+1], grid[j:j+1], np.full(len(gamma), eta),
                                   share, delay, cal, cap=3.5)
            induced = HIKE * (paths[:, 0] - y[:, j]) @ DISCOUNT
            spend = cost[:, 0] @ DISCOUNT
            net = induced - spend
            extra.append(dict(group=group, spec=spec, n=len(gamma), share=share, eta=eta, delay=delay,
                              p_gross_gain=(induced > 1e-10).mean(), p_net_gain=(net > 1e-10).mean(),
                              p_invested=(spend > 1e-10).mean(),
                              **summary(100 * induced, "pv_gross_gain"),
                              **summary(100 * net, "pv_net_gain")))
    # Re-optimize gross receipts under the same 50% rule, including a wider grid.
    # Net resources below are evaluated at these gross optima.
    k = np.searchsorted(grid, 0.8 + 1e-10)
    y_half, cost_half = simulate(loss, grid, np.full(len(gamma), cal["eta_g_calibrated"]["median"]),
                                 0.5, 0, cal, cap=3.5)
    half = (y_half @ DISCOUNT) * grid
    cost_pv = cost_half @ DISCOUNT
    idx = np.arange(len(gamma))
    capacity = []
    for end in (k, len(grid)):
        base_idx = late[:, :end].argmax(axis=1)
        policy_idx = half[:, :end].argmax(axis=1)
        base = late[idx, base_idx]
        gain = half[idx, policy_idx] - base
        net_gain = gain - cost_pv[idx, policy_idx]
        inside = (base_idx > 0) & (policy_idx > 0) & (base_idx < end - 1) & (policy_idx < end - 1)
        if gain.min() < -1e-8:
            raise ArithmeticError("Gross receipts fell under nonnegative feedback")
        capacity.append(dict(group=group, spec=spec, n=len(gamma), upper_pct=100 * grid[end - 1],
                             p_base_upper=(base_idx == end - 1).mean(),
                             p_policy_upper=(policy_idx == end - 1).mean(),
                             p_both_interior=inside.mean(), p_gross_gain=(gain > 1e-10).mean(),
                             p_net_gain=(net_gain > 1e-10).mean(),
                             **summary(100 * gain / base, "gross_gain_pct"),
                             **summary(100 * net_gain / base, "net_gain_pct"),
                             **summary(100 * (grid[policy_idx] - grid[base_idx]), "shift_pp")))
    return rows, extra, capacity


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cal, weights = calibration()
    release = json.loads((RES / "laffer_comparison.json").read_text(encoding="utf8"))
    forecasts = json.loads((RES / "jpube_final_foresight.json").read_text(encoding="utf8"))[
        "part_b_structural_models_ABCD"]
    archive = pd.DataFrame(archived(release))
    archive.to_csv(OUT / "published.csv", index=False, float_format="%.10g")
    collected, capacity, peaks = [], [], []
    for spec in (*CORE, *OTHER, *forecasts):
        if spec == CORE[0]:
            inputs = kernels(RES / "primary_posterior_draws.npz", weights, 2000, 142)
        elif spec in forecasts:
            inputs = kernels(OUT.parent / "forecast_draws" / f"{spec}.npz", weights)
        else:
            inputs = kernels(RES / "draws" / f"{spec}.npz", weights)
        rows, extra, change = compare(spec, *inputs[:2], cal)
        main_row = rows[1]
        if spec == CORE[0]:
            for field in ("sfr_1", "sfr_30", "p_left", "peak_30_pct"):
                np.testing.assert_allclose(main_row[field], archive.iloc[0][field], atol=1e-10)
        if spec in forecasts:
            check = forecasts[spec]["laffer_peaks_pct"]
            main_row["published_30_pct"] = check["T30"]
            main_row["published_p_upper_30"] = check["T30_cens_pct"] / 100
        print(spec, main_row["peak_30_pct"], main_row["p_left"], main_row["p_sfr_falls"])
        collected.extend(rows)
        capacity.extend(extra)
        peaks.extend(change)
    for name, data in [("horizons", collected), ("investment", capacity), ("optima", peaks)]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
