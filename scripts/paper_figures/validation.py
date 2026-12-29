"""Figure S5. Forecasts of the output loss at withheld horizons."""

import numpy as np

from . import draw as g


def render(predictions):
    """Plot the AFG and IMF local projections and forecasts from predictions.csv."""
    from .supplement import key, num

    g.start(285)
    purple = '#69497F'
    band = '#BCE2D7'
    scalar = (0, (4.5, 2))
    flat = (0, (1.2, 1.5))
    style = {'size': 8.45, 'wide': 15}
    key(5, 42, 'Local projection', g.N, **style)
    key(104, 42, 'Memory model', g.OR, 's', '-', op=True, **style)
    key(201, 42, 'Scalar fit', purple, '', scalar, **style)
    key(271, 42, 'Flat from year 5', g.GR, '', flat, **style)
    key(372, 42, 'Allowed paths', band, '', 'box', **style)
    g.text(235, 242, 'Pointwise 90% intervals for the local projections', 8.7, g.N, 'center', True)

    h = np.arange(6, 11)
    xlim = (5.68, 10.32)
    for j, (sample, title) in enumerate([('AFG', 'A   Full AFG sample'),
                                         ('IMF', 'B   IMF OECD-16 sample')]):
        rows = predictions.loc[predictions.panel == sample]
        forecasts = rows.pivot(index='h', columns='model', values='forecast').sort_index()
        np.testing.assert_array_equal(forecasts.index, h)
        emp = rows.loc[rows.model == 'memory'].sort_values('h')
        y = emp.observed.to_numpy()
        ci = 1.64485 * emp.obs_lp_se.to_numpy()
        lo = forecasts.decay_5y.to_numpy()
        hi = forecasts.S17_upper.to_numpy()
        # The five-year half-life path is the lower bound in both samples.
        np.testing.assert_allclose(lo, forecasts.flat_h5 * 2.**(-(h-5)/5))
        assert np.all(lo <= hi) and np.all(y > forecasts.memory)
        np.testing.assert_array_equal(h[y <= hi], [9])
        assert np.all((y - ci <= hi) & (y + ci >= lo))

        left = j * 235
        g.panel(left+3, title, 'GDP per capita loss (log change × −100)')
        x, width = left+26, 198
        ax = g.axes(x, width, 56, 85)
        ax.set(xlim=xlim, xticks=h, xlabel='Years since implementation',
               ylim=(.35, 2.85), yticks=np.arange(.5, 2.8, .5))
        ax.fill_between(h, lo, hi, fc=band, lw=0, zorder=1)
        for edge in (lo, hi):
            ax.plot(h, edge, color=g.TE, lw=.85)
        ax.plot(h, forecasts.flat_h5, color=g.GR, ls=flat, lw=1.4, zorder=3)
        ax.plot(h, forecasts.S17_scalar, color=purple, ls=scalar, lw=1.5, zorder=4)
        ax.plot(h, forecasts.memory, 's-', color=g.OR, mfc='white', ms=4.3, lw=1.5, zorder=5)
        ax.plot(h, y, 'o-', color=g.N, ms=5.1, mec='white', mew=.65, lw=1.7, zorder=6)

        # Align intervals with the plotted horizons, leaving the tighter scale
        # above for comparing the scalar fit and the nearby year-five path.
        g.rule(left+3, 250, left+228)
        centers = x + width * (h - xlim[0]) / (xlim[1] - xlim[0])
        for pos, lab, vals in [(260, 'High', y+ci), (274, 'Low', y-ci)]:
            g.text(left+3, pos, lab, 8.3, g.GR)
            for xx, val in zip(centers, vals):
                g.text(xx, pos, num(val, 2), 8.5, g.GR, 'center')
    g.save('S5')
