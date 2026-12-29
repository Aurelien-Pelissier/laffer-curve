"""Checks of AFG schedule accounting, forecast support and exported estimates."""
import sys
from pathlib import Path
from unittest import skipUnless

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import targeted_composition as tc


def test_schedule_news_does_not_recount_announced_stream():
    q = pd.DataFrame([[0, 0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 0],
                      [0.2, 2, 3, 4, 5, 0, 0.1], [0, 0, 0, 0, 0, 0, 0]])
    countries = pd.Series(["A", "A", "A", "B"])
    s = tc.schedule_news(q, countries)
    np.testing.assert_allclose(s.news, [15, 0, 0.3, 0])
    np.testing.assert_allclose(s.prior, [0, 15, 14, 0])
    np.testing.assert_allclose(s.due_gap, 0)
    q.loc[1, 1] = 3
    changed = tc.schedule_news(q, countries)
    np.testing.assert_allclose(changed.news, s.news)
    assert changed.due_gap.iloc[1] == 2


def test_prior_fall_vintage_only(monkeypatch):
    name = next(c for c, iso in tc.MFPD_NAME_TO_ISO3.items() if iso in tc.CORE_16)
    w = pd.DataFrame({"country": [name] * 4, "Round": [1, 2, 2, 2],
                      "year": [2000, 1999, 1999, 2000], "h": [1, 1, 2, 1],
                      "target_year": [2001, 2000, 2001, 2001],
                      "Fngdp_rpch": [10., 2., 3., 4.], "Fpcpi_pch": 0., "Fbca_gdp": 0.})
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: w.copy())
    f = tc.fall_forecasts(tc.RAW)
    assert f.year.tolist() == [2000]
    assert f.vintage.tolist() == [1999]
    np.testing.assert_allclose(f[tc.FORECAST], [[2., 3., 0., 0.]])


@skipUnless((tc.RAW / "afg2019/NewComponents1978-2014_final.xlsx").exists()
            and (tc.ROOT / "data/processed/causal_panel_16.csv").exists(), "requires refreshed inputs")
def test_classification_and_gross_reconciliation():
    a = tc.announcements(tc.RAW)
    assert len(a) == 592 and a.new_plan.sum() == 184
    e = a[a.eligible]
    assert len(e) == 109
    assert e.category.value_counts()[tc.CATEGORIES].tolist() == [32, 37, 40]
    assert (e.cut & (e.spend_inv_today <= tc.EPS)).sum() == 5
    assert (e.cut & e.current_led).sum() == 10
    assert e.schedule_gap.sum() == 2
    panel = pd.read_csv(tc.ROOT / "data/processed/causal_panel_16.csv")
    b = a.merge(panel, on=tc.KEY, how="left", validate="1:1")
    for name in ("spend_inv", "spend_total", "tax_total"):
        np.testing.assert_allclose(b[name + "_gross"], b[f"afg_{name}_plan"], atol=tc.EPS)


@skipUnless((tc.OUT / "events.csv").exists() and (tc.OUT / "contrasts.csv").exists(), "run targeted_composition.py first")
def test_support_and_independent_ols_from_exports():
    e = pd.read_csv(tc.OUT / "events.csv")
    f = e[e.weo_available]
    assert len(f) == 83 and f.cut.sum() == 24
    assert (f.vintage == f.year - 1).all()
    support = tc.pair_support(f, "cut", True)
    assert support["same_country_treated"] == 17
    assert support["same_country_size_treated"] == 9
    assert support["same_country_size_conditions_treated"] == 2
    s = tc.pair_support(f[f.spell_start], "cut", True)
    assert s["n"] == 30 and s["same_country_size_conditions_treated"] == 0
    y = tc.both_groups(f[~f.break_window], "cut")
    assert len(y) == 46 and y.iso3.nunique() == 7
    # Unscaled controls with saturated country dummies and an implicit intercept.
    X = np.column_stack([y.cut, pd.get_dummies(y.iso3, dtype=float),
                         pd.get_dummies(y.period, drop_first=True, dtype=float),
                         y[tc.POLICY + tc.INITIAL + ["other"] + tc.FORECAST]])
    names = tc.RESPONSES + tc.PLACEBOS
    expected = np.linalg.lstsq(X, y[names].to_numpy(), rcond=None)[0][0]
    c = pd.read_csv(tc.OUT / "contrasts.csv")
    r = c[(c.model == "forecast_adjusted") & (c.contrast == "cut")].set_index("outcome")
    np.testing.assert_allclose(r.loc[names, "estimate"], expected, atol=1e-6)
    assert (r.loo_fits == r.countries).all()
    assert ((r.lo90 < 0) & (r.hi90 > 0)).all()
