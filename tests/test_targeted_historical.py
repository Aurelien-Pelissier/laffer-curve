"""Tests for paired historical contrasts, without rereading the raw workbooks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import targeted_historical as hist


def test_nonoverlapping_windows():
    path = np.arange(11.)
    early, late = hist.window_means(path, np.ones(11))
    assert (early, late) == (0.5, 6.0)
    for weights in hist.WEIGHTS.values():
        a, b = hist.window_means(path, weights)
        np.testing.assert_allclose((b - a) * weights[2:].sum() / weights.sum(),
                                   np.average(path, weights=weights) - a)


def test_no_vintage_substitution_or_capped_target():
    data = pd.DataFrame(dict(iso3=["AAA"] * 4, year=[1999, 1999, 2000, 2000],
                             target_year=[2003, 2003, 2003, 2004],
                             Round=[1, 2, 2, 2], Fngdp_rpch=[1., 2., 3., 4.],
                             Fpcpi_pch=[3.] * 4, Fbca_gdp=[2.] * 4))
    panel = pd.DataFrame({"iso3": ["AAA"], "year": [2003]})
    hist.attach_exact(panel, hist.forecast_table(data), panel.year - 4, hist.EXACT)
    assert panel.loc[0, hist.EXACT[0]] == 2.
    assert np.isnan(panel.loc[0, hist.EXACT[1]])


def test_constant_window_excludes_missing_interior_outcome():
    years = np.arange(1997, 2012)
    d = pd.DataFrame({"iso3": "AAA", "year": years, "rev_real_pc": 1.,
                      "log_rev_pc": 0., "irl_2015_level": 0., "deu_1991_level": 0.})
    assert hist.outcomes(d, [], []).common.sum() == 4
    d.loc[d.year == 2004, "rev_real_pc"] = np.nan
    assert not hist.outcomes(d, [], []).common.any()


def test_paired_regression_cancels_shared_fluctuations(monkeypatch):
    # A shared disturbance affects both windows, but cancels in the difference.
    rng = np.random.default_rng(7)
    monkeypatch.setattr(hist, "B", 199)
    n = 120
    d = pd.DataFrame({"iso3": np.repeat(list("ABCDEFGHIJ"), 12),
                      "year": np.tile(np.arange(1990, 2002), 10),
                      "tax": rng.normal(size=n), "spend": rng.normal(size=n)})
    disturbance = rng.normal(size=n) + 0.4 * d.spend
    for h in range(11):
        d[f"log{h}"] = disturbance + (1. if h < 2 else -0.25) * d.tax
    row, scores = hist.paired_fit(d, ["tax", "spend"], [], "log_discounted")
    np.testing.assert_allclose(row["difference"], -1.25, atol=1e-9)
    np.testing.assert_allclose(scores, 0., atol=1e-9)
    assert row["difference_se_cluster"] < 1e-8
    d[["_brk_deu", "_brk_irl"]] = 0.
    checks = list(hist.leave_country_out(d, ["tax", "spend"], [], row))
    assert len(checks) == 10
    np.testing.assert_allclose([r["difference"] for r in checks], -1.25, atol=1e-9)
