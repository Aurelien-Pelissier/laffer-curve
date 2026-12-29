"""Figure S9. Paired declines between years 1 and 30."""

import numpy as np

from . import draw as g


GROUPS = (
    ('core', 'Core models', g.N, (
        ('causal_aug_primary', 'Primary'),
        ('causal_adler_exact', 'Adler'),
        ('causal_aug_markov', 'Markov'),
        ('causal_base_afg', 'AFG baseline'),
        ('causal_unantic', 'Unanticipated'),
    )),
    ('alternative', 'Other samples', g.OR, (
        ('causal_imf_ext', 'IMF extended'),
        ('causal_us_rr', 'United States'),
    )),
    ('forecasts', 'Forecast refits', g.TE, (
        ('A_full_sample_1978_2014', 'A   Full sample'),
        ('B_matched_1990_2014_base', 'B   Matched'),
        ('C_preann_1990_2014_weo', 'C   Pre-announcement'),
        ('C_matched_1990_2014_weo', 'C   Pre-implementation'),
        ('D_matched_1990_2014_weo_stress', 'D   Fiscal stress'),
        ('C_unantic_1990_2014_weo', 'C   Unanticipated'),
    )),
)


def render(data):
    """Draw the 5–80% grid results from robustness/horizons.csv."""
    from .supplement import key, num

    d = data.loc[data.upper_pct == 80].set_index('spec', verify_integrity=True)
    assert set(d.index) == {spec for _, _, _, rows in GROUPS for spec, _ in rows}
    cols = ['p_left', 'p_left_if_all_tied_edges_left', 'p_sfr_falls', 'p_tied_edge']
    p = d[cols].astype(float)
    assert p.ge(0).all().all() and p.le(1).all().all()
    np.testing.assert_allclose(p.p_left + p.p_tied_edge,
                               p.p_left_if_all_tied_edges_left, rtol=0, atol=1e-8)

    g.start(309)
    g.panel(116, 'A   Lower peak tax share')
    g.panel(301, 'B   Lower SFR at 36%')
    key(116, 25, 'Strict decline', style='', wide=6)
    key(189, 25, 'With endpoint ties', style='', wide=6, op=True)
    key(301, 25, 'Strict decline', style='', wide=6)

    axes = []
    ticks = [0, 25, 50, 75, 100]
    for left in (116, 301):
        ax = g.axes(left, 136, 40, 21, grid=False)
        ax.set(xlim=(-1, 102), ylim=(288, 40), yticks=[])
        ax.set_xticks(ticks, [f'{t}%' for t in ticks])
        for t in ticks:
            ax.axvline(t, color=g.MID if t == 50 else g.GRID,
                       ls=(0, (4, 3)) if t == 50 else '-', lw=.65, zorder=0)
        axes.append(ax)

    y = 40
    for group, title, color, rows in GROUPS:
        g.text(3, y, title, 9.1, color, bold=True)
        g.rule(111, y, 283)
        g.rule(296, y, 468)
        for spec, label in rows:
            assert d.at[spec, 'group'] == group
            y += 15
            g.text(9, y, label, 8.65)
            strict, ties, falls, _ = p.loc[spec].to_numpy() * 100
            axes[0].hlines(y, strict, ties, colors=color, lw=1.6, zorder=2)
            axes[0].plot(ties, y, 'o', ms=5.3, mec=color, mfc='white', mew=1, zorder=3)
            for ax, value, right in zip(axes, (strict, falls), (282, 467)):
                ax.plot(value, y, 'o', ms=5.5, mec='white', mfc=color, mew=.45, zorder=4)
                g.text(right, y, num(round(value, 8), 1) + '%', 8.45, color, 'right', True)
        y += 21
    g.save('S9')
