"""Repeat all spending scenarios on all archived primary draws."""
import numpy as np
import pandas as pd

from targeted_spending import (
    DISCOUNT, GRID, HIKE, HORIZONS, OUT, RES, TREND, calibration, kernels, loss_paths, row, simulate,
    thresholds, summary, signed_sensitivity,
)


def optima(gamma, tax, eta, share, delay, cal):
    """Evaluate the entire tax grid in batches to bound memory use."""
    peak = {h: [] for h in HORIZONS}
    for i in range(0, len(gamma), 256):
        sl = slice(i, i + 256)
        loss = loss_paths(gamma[sl], tax[sl], GRID)
        y, _ = simulate(loss, GRID, eta[sl], share, delay, cal)
        for h in HORIZONS:
            pv = GRID * (y[:, :, :h + 1] @ DISCOUNT[:h + 1])
            peak[h].append(GRID[pv.argmax(axis=1)])
    return {h: np.concatenate(p) for h, p in peak.items()}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cal, weights = calibration()
    gamma, tax, inv = kernels(RES / "primary_posterior_draws.npz", weights)
    eta = np.clip(inv[:, 5] / cal["eta_g_calibrated"]["dlog_kg_5yr_per_1pp_gdp"], 0, 0.25)
    grid = np.array([HIKE])
    loss = loss_paths(gamma, tax, grid)
    y_no = TREND * np.exp(np.clip(-loss, -3, 3))
    estimates, limits = [], []
    base_peak = optima(gamma, tax, eta, 0., 0, cal)
    for delay in (0, 2, 5):
        for share in (0., .25, .5, .75, 1.):
            for label, elasticities in [("calibrated", eta)] + [
                (f"fixed_{x:.2f}", np.full_like(eta, x)) for x in (0, 0.05, 0.15, 0.25)
            ]:
                y, cost = simulate(loss, grid, elasticities, share, delay, cal)
                peaks = (optima(gamma, tax, elasticities, share, delay, cal)
                         if share and elasticities.any() else base_peak)
                for h in HORIZONS:
                    vals = row(y, cost, y_no, grid, h, share, delay, label)
                    p = peaks[h]
                    vals.update(p_peak_at_upper=(p == GRID[-1]).mean(),
                                p_peak_at_lower=(p == GRID[0]).mean(), **summary(100 * p, "peak_pct"))
                    estimates.append(dict(n=len(gamma), eta_median=np.median(elasticities), **vals))
            if share:
                limits.extend(thresholds(loss, share, delay, cal, eta))
    for name, data in [("all_draws", estimates), ("all_draws_break_even", limits),
                       ("all_draws_signed_rule", signed_sensitivity(tax, gamma, eta, cal))]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
