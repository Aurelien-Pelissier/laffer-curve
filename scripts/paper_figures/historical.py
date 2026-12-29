"""Paired historical estimates in the lower panels of Figure 2."""
import numpy as np

from . import draw as g
from .draw import N, TE, OR, GRID, MID, axes, panel, zero
from .supplement import key


def fixed_samples(cumulative):
    paths = g.load('historical/paths')
    estimates = g.load('historical/estimates')
    panel(3, 'C   Following the same reforms', 'Cumulative gain, % of annual tax receipts', 212)
    panel(244, 'D   Years 2–10 minus years 0–1', 'Average annual log change × 100', 212)
    key(22, 244, 'Varying sample', N)
    key(122, 244, 'Fixed sample', TE, 's')
    key(245, 244, 'No forecasts', N, style='')
    key(337, 244, 'With forecasts', OR, style='')
    a = axes(22, 201, 258, 33)
    h = np.arange(11)
    for mode, color, mark in [('varying', N, 'o'), ('constant', TE, 's')]:
        row, = paths.query("panel == 'afg_aug' and sample == 'full' and sample_by_horizon == @mode").itertuples()
        values = np.cumsum([getattr(row, f'beta_{j}') for j in h] * (.96*np.exp(.015))**h)
        np.testing.assert_allclose(values[[1, 5, 10]], [row.cumulative_1, row.cumulative_5, row.cumulative_10])
        if mode == 'varying':
            np.testing.assert_allclose(values, cumulative, rtol=0, atol=.001)
        a.plot(h, values, color=color, marker=mark, mec='white', mew=.55)
    a.set(xlim=(-.27, 10.32), xticks=h[::2], ylim=(-.2, 2.7), yticks=[0, 1, 2],
          xlabel='Years since implementation')
    zero(a)
    data = estimates.query("panel == 'afg_aug' and metric == 'log_discounted'").set_index(['sample', 'controls'])
    choices = [('full', 'base'), ('matched', 'base'), ('matched', 'S7_preann'),
               ('strict', 'base'), ('strict', 'preann')]
    b = axes(313, 147, 258, 33, False)
    y = [0, 1.3, 2.3, 3.6, 4.6]
    b.grid(axis='x', color=GRID, lw=.55)
    b.axvline(0, color=MID, lw=1)
    for pos, choice in zip(y, choices):
        row = data.loc[choice]
        color = N if choice[1] == 'base' else OR
        b.plot([row.difference_cr2_lo90, row.difference_cr2_hi90], [pos]*2, color=color, lw=1.35)
        b.plot(row.difference, pos, 'o', ms=5, color=color, mec='white', mew=.6)
    b.set(yticks=y, yticklabels=['Full (496)', 'Matched (304)', '+ forecasts', 'Strict (291)', '+ forecasts'],
          xlim=(-4.55, 1.05), xticks=range(-4, 2), ylim=(5.15, -.6), xlabel='Difference and 90% CR2 interval')
