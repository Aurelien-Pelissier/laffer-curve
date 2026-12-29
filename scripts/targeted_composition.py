"""Composition of newly announced AFG consolidations. Descriptive, not causal.

Run from any directory with Python 3.11+ and the repository requirements.
See docs/targeted_composition.md. No simulation or stochastic estimation.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[thread_var] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from laffer_curve.data import AFG_BLOCKS, CORE_16
from laffer_curve.jpube_phase1 import _extract_consolidation_plans, cr2_bell_mccaffrey
from laffer_curve.jpube_phase3 import MFPD_NAME_TO_ISO3

RAW = ROOT / "data/raw"
OUT = ROOT / "results/targeted/composition"
KEY = ["iso3", "year"]
EPS = 1e-6
BLOCKS = dict((name, col) for col, name in AFG_BLOCKS)
COMPONENTS = ["spend_cons", "spend_sal", "spend_trans", "spend_inv", "spend_other", "spend_nyc"]
POLICY = ["tax_total", "spend_total", "tax_total_prior", "spend_total_prior"]
INITIAL = ["lag_growth", "lag_debt", "lag_tax", "lag_primary"]
FORECAST = ["weo_growth", "weo_growth_next", "weo_cpi", "weo_current_account"]
RESPONSES = [f"{var}_{h}" for h in (0, 1, 5) for var in ("output", "receipts")]
PLACEBOS = ["pre_output", "pre_receipts"]
CATEGORIES = ["investment_cut", "no_cut_current_led", "no_cut_other"]


def schedule_news(block: pd.DataFrame, iso: pd.Series) -> pd.DataFrame:
    """AFG columns u, a, f1..f5 in date order. Exclude a, compare like target dates."""
    q = block.to_numpy(dtype=float)
    if q.shape[1] != 7 or not np.isfinite(q).all():
        raise ValueError("Expected complete AFG u, a and 5-year schedule")
    prev = block.groupby(iso, sort=False).shift(fill_value=0).to_numpy(dtype=float)
    # Last year's f1 was due today. f2..f5 are still in the forward schedule.
    future = q[:, 2:].sum(axis=1) - prev[:, 3:].sum(axis=1)
    return pd.DataFrame({
        "news": q[:, 0] + future,
        "today": q[:, 0],
        "prior": prev[:, 2:].sum(axis=1),
        "due_gap": q[:, 1] - prev[:, 2],
    }, index=block.index)


def announcements(raw_dir: Path) -> pd.DataFrame:
    """Implement the classification without any macroeconomic outcomes."""
    w = pd.read_excel(raw_dir / "afg2019/NewComponents1978-2014_final.xlsx",
                      sheet_name="GDP", header=None)
    if str(w.iloc[0, 126]).strip() != "New Plan":
        raise ValueError("AFG sheet layout changed")
    for name in ("tax_total", "spend_total", *COMPONENTS):
        i = BLOCKS[name]
        labels = w.iloc[1, i:i+7].astype(str).str.strip().tolist()
        if labels != ["u_t", "a_t", *[f"a_t+{k}" for k in range(1, 6)]]:
            raise ValueError(f"Incorrect block for {name}")
    w = w.loc[w[0].isin(CORE_16)].sort_values([0, 1]).reset_index(drop=True)
    frame = pd.DataFrame({"iso3": w[0], "year": w[1].astype(int),
                          "new_plan": w[126].astype(int)})
    grid = pd.MultiIndex.from_product([sorted(CORE_16), range(1978, 2015)], names=KEY)
    if not pd.MultiIndex.from_frame(frame[KEY]).equals(grid):
        raise ValueError("Unexpected AFG coverage or ordering")
    for name in ("tax_total", "spend_total", *COMPONENTS):
        i = BLOCKS[name]
        block = w.iloc[:, i:i+7].astype(float)
        info = schedule_news(block, frame.iso3)
        frame[name] = info.news
        frame[name + "_gap"] = info.due_gap
        if name in ("tax_total", "spend_total", "spend_inv"):
            frame[name + "_today"] = info.today
            frame[name + "_prior"] = info.prior
            frame[name + "_gross"] = info.today + block.iloc[:, 2:].sum(axis=1)
    if not np.allclose(frame[COMPONENTS].sum(axis=1), frame.spend_total, atol=EPS, rtol=0):
        raise ValueError("Announced spending components do not reconcile")
    frame["schedule_gap"] = frame.filter(regex="_gap$").abs().max(axis=1) > EPS
    frame["eligible"] = (frame.new_plan == 1) & (frame.tax_total > EPS) & (frame.spend_total > EPS)
    frame["current"] = frame.spend_cons + frame.spend_sal + frame.spend_trans
    frame["other"] = frame.spend_other + frame.spend_nyc
    frame["cut"] = frame.spend_inv > EPS
    frame["current_led"] = frame.current > 0.5 * (frame.tax_total + frame.spend_total) + EPS
    frame["category"] = np.select(
        [~frame.eligible, frame.cut, frame.current_led], ["excluded", *CATEGORIES[:2]],
        default=CATEGORIES[2])
    return frame


def fall_forecasts(raw_dir: Path) -> pd.DataFrame:
    """Only the fall vintage before announcement. No forecast substitutions."""
    weo = pd.read_excel(raw_dir / "imf_weo_mfpd_forecasts.xlsx", sheet_name=0)
    weo["iso3"] = weo.country.map(MFPD_NAME_TO_ISO3)
    f = weo.loc[weo.iso3.isin(CORE_16) & weo["Round"].eq(2)
                & weo.h.isin([1, 2]) & weo.year.lt(2014)].copy()
    if not (f.target_year == f.year + f.h).all():
        raise ValueError("WEO vintage does not match forecast horizon")
    f["vintage"] = f.year.astype(int)
    f["year"] = f.vintage + 1
    first = f[f.h == 1][KEY + ["vintage", "Fngdp_rpch", "Fpcpi_pch", "Fbca_gdp"]]
    second = f[f.h == 2][KEY + ["Fngdp_rpch"]]
    return first.rename(columns={"Fngdp_rpch": FORECAST[0], "Fpcpi_pch": FORECAST[2],
                                 "Fbca_gdp": FORECAST[3]}).merge(
        second.rename(columns={"Fngdp_rpch": FORECAST[1]}), on=KEY, validate="1:1")


def outcomes(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(KEY).copy()
    g = p.groupby("iso3")
    if not g.year.diff().dropna().eq(1).all():
        raise ValueError("Offsets require a contiguous annual panel")
    y = p[KEY].copy()
    y["lag_growth"] = 100 * (g.log_y_pc.shift(1) - g.log_y_pc.shift(2))
    y["lag_debt"] = g.debt_gdp.shift(1)
    y["lag_tax"] = g.tax_total.shift(1)
    y["lag_primary"] = g.gov_pb_gdp.shift(1)
    for name, col in [("output", "log_y_pc"), ("receipts", "log_rev_pc")]:
        y["pre_" + name] = 100 * (g[col].shift(2) - g[col].shift(4))
        for h in (0, 1, 5):
            y[f"{name}_{h}"] = 100 * (g[col].shift(-h) - g[col].shift(1))
    # Exclude level breaks anywhere in the t-4 to t+5 comparison window.
    y["break_window"] = ((y.iso3.eq("DEU") & y.year.between(1986, 1994)) |
                         (y.iso3.eq("IRL") & y.year.between(2010, 2018)))
    plans = _extract_consolidation_plans(p, "afg_tax_total_imp")
    lookup = {(pl["iso3"], yr): pl["plan_id"] for pl in plans for yr in pl["years"]}
    starts = {(pl["iso3"], pl["start_year"]) for pl in plans}
    y["implementation_spell"] = [lookup.get(key, "") for key in zip(y.iso3, y.year)]
    y["spell_start"] = [key in starts for key in zip(y.iso3, y.year)]
    return y


def both_groups(x: pd.DataFrame, treatment: str) -> pd.DataFrame:
    return x[x.groupby("iso3")[treatment].transform("nunique") == 2].copy()


def pair_support(x: pd.DataFrame, treatment: str, forecasts: bool) -> dict:
    """Exact country and transparent closeness checks. No outcomes enter."""
    treated, controls = x[x[treatment]], x[~x[treatment]]
    a, b = treated.reset_index(drop=True), controls.reset_index(drop=True)

    def near(col, radius):
        return np.abs(a[col].to_numpy()[:, None] - b[col].to_numpy()) <= radius

    within = a.iso3.to_numpy()[:, None] == b.iso3.to_numpy()
    size = within & near("tax_total", 0.5) & near("spend_total", 0.5)
    close = size & near("lag_growth", 1) & near("lag_debt", 20)
    if forecasts:
        close &= near("weo_growth", 1)
    counts = {"n": len(x), "countries": x.iso3.nunique(),
              "treated": len(a), "comparison": len(b)}
    for key, mask in [("same_country", within), ("same_country_size", size),
                      ("same_country_size_conditions", close)]:
        counts[key + "_treated"] = int(mask.any(axis=1).sum())
        counts[key + "_comparison"] = int(mask.any(axis=0).sum())
        counts[key + "_countries"] = a.loc[mask.any(axis=1), "iso3"].nunique()
    return counts


def design(x: pd.DataFrame, treatment: str, covariates: list[str]) -> np.ndarray:
    # Include a country intercept and allow different means before/after 2008.
    fe = pd.get_dummies(x[["iso3", "period"]], drop_first=True, dtype=float)
    z = x[covariates].astype(float)
    z = (z - z.mean()) / z.std(ddof=0).replace(0, 1)
    return np.column_stack([np.ones(len(x)), x[treatment].astype(float), fe, z])


def fits(x: pd.DataFrame, treatment: str, covariates: list[str], label: str) -> list[dict]:
    """Country FE, cluster CR2 intervals, delete-one-country stability on common outcomes."""
    X = design(x, treatment, covariates)
    outcomes_to_fit = [var for var in RESPONSES + PLACEBOS if var not in covariates]
    Y = x[outcomes_to_fit].to_numpy(float)
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError(f"Missing values in {label}")
    n, k = X.shape
    ent = x.iso3.to_numpy()
    if np.linalg.matrix_rank(X) != k or n - k < 10:
        raise ValueError(f"Insufficient rank or residual degrees of freedom for {label}")
    looc = []
    for country in sorted(set(ent)):
        keep = ent != country
        # Country dummies can become redundant. Require the contrast to remain identified.
        Z = X[keep]
        if np.linalg.matrix_rank(Z) > np.linalg.matrix_rank(np.delete(Z, 1, axis=1)):
            looc.append(np.linalg.lstsq(Z, Y[keep], rcond=None)[0][1])
    out = []
    for i, outcome in enumerate(outcomes_to_fit):
        est = cr2_bell_mccaffrey(Y[:, i], X, ent, 1)
        # Verify the point estimate with a second linear solver.
        if not np.isclose(est["beta"], np.linalg.lstsq(X, Y[:, i], rcond=None)[0][1],
                          rtol=1e-7, atol=1e-8):
            raise ValueError(f"Numerical instability in {label}")
        out.append({"model": label, "contrast": treatment, "outcome": outcome, "n": n,
                    "treated": int(x[treatment].sum()), "countries": x.iso3.nunique(),
                    "residual_df": n-k, "estimate": est["beta"], "se_cr2": est["se_cr2"],
                    "df_bm": est["df_bm"], "lo90": est["ci90_lo_cr2"],
                    "hi90": est["ci90_hi_cr2"], "loo_fits": len(looc),
                    "loo_min": np.min(looc, axis=0)[i], "loo_max": np.max(looc, axis=0)[i]})
    return out


def summarize(a: pd.DataFrame) -> dict[str, pd.DataFrame]:
    x = a[a.eligible].copy()
    if x[RESPONSES + PLACEBOS + INITIAL].isna().any(axis=None):
        raise ValueError("Outcome or baseline attrition in eligible sample")
    x["period"] = pd.cut(x.year, [1977, 1989, 1999, 2007, 2014],
                         labels=["1978-89", "1990-99", "2000-07", "2008-14"])
    x["period"] = x.period.astype(str)
    x["weo_available"] = x[FORECAST].notna().all(axis=1)
    if not x.loc[x.weo_available, "vintage"].eq(x.loc[x.weo_available, "year"] - 1).all():
        raise ValueError("Forecast vintage mismatch")
    # Report potentially confounding later events. Never use them to select or adjust.
    years = x.groupby("iso3").year.apply(list)
    x["repeat_within_5"] = [any(y < s <= y+5 for s in years[c]) for c, y in zip(x.iso3, x.year)]
    f = x[x.weo_available]
    groups, support, balance, results = [], [], [], []
    measures = POLICY + ["current", "spend_inv", "other"] + INITIAL + FORECAST
    for sample, y in [("all", x), ("forecast", f), ("spell_starts", x[x.spell_start]),
                      ("forecast_spell_starts", f[f.spell_start])]:
        for group, sub in [("all", y), ("no_cut", y[~y.cut]),
                           *[(c, y[y.category == c]) for c in CATEGORIES]]:
            groups.append({"sample": sample, "category": group, "n": len(sub),
                           "countries": sub.iso3.nunique(), "current_led": int(sub.current_led.sum()),
                           "later_announcement_5": int(sub.repeat_within_5.sum()),
                           **sub[measures + RESPONSES + PLACEBOS].mean().to_dict()})
        for treatment, comp in [("cut", y), ("current_led", y[~y.cut])]:
            support.append({"sample": sample, "contrast": treatment,
                            **pair_support(comp, treatment, sample.startswith("forecast"))})
            if "spell_starts" in sample:
                continue
            for subset, matched in [("all", comp), ("both_in_country", both_groups(comp, treatment))]:
                for var in measures + ["year", "spend_inv_prior", "tax_total_today",
                                       "spend_total_today", *PLACEBOS]:
                    if matched[var].isna().any():
                        continue
                    u, v = matched.loc[matched[treatment], var], matched.loc[~matched[treatment], var]
                    sd = np.sqrt((u.var()+v.var())/2)
                    balance.append({"sample": sample, "contrast": treatment, "subset": subset,
                                    "variable": var, "treated_mean": u.mean(),
                                    "comparison_mean": v.mean(),
                                    "smd": (u.mean()-v.mean())/sd if sd > EPS else np.nan})
    # Restrict the comparison to countries in which both categories occur.
    # Keep identical outcomes through year five in every adjusted model.
    for treatment in ["cut", "current_led"]:
        pool = x if treatment == "cut" else x[~x.cut]
        pool = pool[~pool.break_window]
        full = both_groups(pool, treatment)
        fc = both_groups(pool[pool.weo_available], treatment)
        controls = POLICY + INITIAL
        if treatment == "cut":
            controls += ["other"]
        results += fits(full, treatment, controls, "full")
        results += fits(fc, treatment, controls, "forecast_sample")
        results += fits(fc, treatment, controls + FORECAST, "forecast_adjusted")
        if treatment == "cut":
            results += fits(fc, treatment, controls + FORECAST + PLACEBOS, "forecast_plus_pretrends")
            clean = both_groups(pool[pool.weo_available & ~pool.schedule_gap &
                                     (~pool.cut | (pool.spend_inv >= 0.05))], treatment)
            results += fits(clean, treatment, controls + FORECAST, "forecast_no_gaps_or_small_cuts")
            results += fits(fc, treatment, controls + FORECAST +
                            ["tax_total_today", "spend_total_today"], "forecast_plus_timing")
            results += fits(fc, treatment, controls + FORECAST + ["current_led"],
                            "forecast_plus_current_led")
    return {"events": x, "group_means": pd.DataFrame(groups), "support": pd.DataFrame(support),
            "balance": pd.DataFrame(balance), "contrasts": pd.DataFrame(results)}


def main() -> None:
    panel = pd.read_csv(ROOT / "data/processed/causal_panel_16.csv")
    audit = announcements(RAW).merge(outcomes(panel), on=KEY, how="left", validate="1:1")
    audit = audit.merge(fall_forecasts(RAW), on=KEY, how="left", validate="1:1")
    out = summarize(audit)
    gross = (audit.tax_total_gross > EPS) & (audit.spend_total_gross > EPS)
    flow = {
        "implementation_spells": audit.spell_start.sum(),
        "implementation_years": audit.implementation_spell.ne("").sum(),
        "new_plan_flag": audit.new_plan.sum(),
        "gross_u_plus_future_mixed": gross.sum(),
        "gross_mixed_without_new_plan_flag": (gross & audit.new_plan.eq(0)).sum(),
        "positive_tax_news_new_plan": (audit.new_plan.eq(1) & (audit.tax_total > EPS)).sum(),
        "eligible": audit.eligible.sum(),
        "eligible_at_spell_start": (audit.eligible & audit.spell_start).sum(),
        "eligible_schedule_gaps": (audit.eligible & audit.schedule_gap).sum(),
        "eligible_investment_future_only": (audit.eligible & audit.cut &
                                             (audit.spend_inv_today <= EPS)).sum(),
        "eligible_unallocated_spend": (audit.eligible & (audit.spend_nyc.abs() > EPS)).sum(),
        "eligible_forecasts": out["events"].weo_available.sum(),
    }
    out["selection"] = pd.DataFrame({"measure": flow.keys(), "n": flow.values()})
    out["audit"] = audit
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in out.items():
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(out["selection"].to_string(index=False))
    print(out["support"].to_string(index=False))
    print(out["contrasts"].query("model == 'forecast_adjusted'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
