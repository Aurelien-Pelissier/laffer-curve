"""Figure 6. Reinvestment of additional tax receipts through year 30."""

import numpy as np

from . import draw as g


def render(data):
    """Plot calibrated scenarios from results/targeted/spending/all_draws.csv."""
    from .supplement import key

    rows = data.loc[(data.productivity == 'calibrated') & (data.horizon == 30)]
    x = np.arange(0, 101, 25)
    now, lag = (rows.loc[rows.delay == d].sort_values('share') for d in (0, 5))
    for scenario in (now, lag):
        np.testing.assert_array_equal(100 * scenario.share, x)
        assert (scenario.n == 4096).all()
        np.testing.assert_array_equal(scenario.n_invested, np.where(x > 0, 4096, 0))
        np.testing.assert_array_equal(scenario.p_covered_at_h_given_invested.isna(), x == 0)

    g.start(210)
    g.panel(3, 'A   Cumulative output', '% of cumulative baseline GDP')
    g.panel(162, 'B   Discounted receipts', '% of initial GDP, no delay')
    g.panel(319, 'C   Year-30 cost coverage', '% of investing draws')
    for left in (4, 320):
        key(left, 41, 'Immediate', g.N, wide=14)
        key(left+72, 41, '5-year lag', g.TE, 's', '--', op=True, wide=14)
    key(163, 41, 'Gross', g.N, wide=14)
    key(235, 41, 'Net', g.OR, 's', '--', op=True, wide=14)

    a, b, c = (g.axes(left, 96, 57, 36) for left in (28, 183, 339))
    for ax in (a, b, c):
        ax.set(xticks=x, xlim=(-4, 104))
    a.set(yticks=np.arange(-28, -17, 2)/10, ylim=(-2.8, -1.75))
    b.set(yticks=np.arange(-1, 7), ylim=(-1.4, 6.4))
    g.zero(b)
    c.set(yticks=np.arange(0, 51, 10), ylim=(0, 50))
    g.text(235, 199, 'Share of positive additional receipts invested (%)', 9, g.GR, 'center')

    def pair(ax, shares, upper, lower, color):
        ax.plot(shares, lower, 's--', color=color, mfc='white', ms=4.7, mew=.9, zorder=3)
        ax.plot(shares, upper, 'o-', color=g.N, mec='white', ms=5, mew=.6, zorder=4)
        for values, col in ((upper, g.N), (lower, color)):
            v = values.iloc[-1]
            label = f'{v:.1f}%' if ax is c else g.sign(v)
            g.note(ax, 107, v, label, col, ha='left')

    pair(a, x, now.gdp_pct_of_trend_median, lag.gdp_pct_of_trend_median, g.TE)
    pair(b, x, now.pv_receipts_median, now.pv_net_median, g.OR)
    # Coverage is undefined without investment. Count costs still covered at
    # year 30, even if an earlier year had a different payback status.
    pair(c, x[1:], 100*now.p_covered_at_h_given_invested.iloc[1:],
         100*lag.p_covered_at_h_given_invested.iloc[1:], g.TE)
    g.save('6')
