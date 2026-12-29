"""Paired early versus late revenue responses on a constant historical sample."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env_var] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from laffer_curve.econometric_audits import WEBB_WEIGHTS, _fit_panel_lp_single
from laffer_curve.jpube_final_foresight import (
    _attach_pre_announcement_weo, _recover_afg_announcement_years,
)
from laffer_curve.jpube_phase1 import (
    ADLER_MATCHED_CTRLS, ADLER_NATIVE_CTRLS, AUG_CTRLS,
    _build_adler_oecd_panels, _fit_direct_dep,
)
from laffer_curve.jpube_phase3 import MFPD_NAME_TO_ISO3
from laffer_curve.local_projections import prepare_lp_controls

RAW = ROOT / "data/raw"
RES = ROOT / "results"
OUT = RES / "targeted/historical"
SEED = 20261229
B = 9999
KEY = ["iso3", "year"]
AFG = ["afg_tax_total_imp", "afg_spend_total_imp"]
IMF = ["adler_tax", "adler_spend"]
IMP = ["weo_f_gdp_t", "weo_f_gdp_t1", "weo_f_cpi_t", "weo_f_cab_t"]
ANN = [x.replace("_f_", "_preann_") for x in IMP]
EXACT = [x.replace("_f_", "_exact_") for x in IMP]
STRESS = ["d3_tax_pre", "d3_rev_pre", "d3_debt_pre", "gov_int_gdp_l1", "gov_pb_gdp_l1"]
WEIGHTS = {
    "log_discounted": (0.96 * np.exp(0.015)) ** np.arange(11),
    "level_discounted": 0.96 ** np.arange(11),
    "log_equal": np.ones(11),
    "level_equal": np.ones(11),
}


def forecast_table(mf):
    """Fall if present, else spring. Keep the exact origin and target years."""
    keys = ["iso3", "year", "target_year"]
    return (mf.sort_values(keys + ["Round"], ascending=[True, True, True, False])
            .drop_duplicates(keys).set_index(keys))


def attach_exact(d, lookup, origin, cols):
    def for_horizon(h):
        idx = pd.MultiIndex.from_arrays([d.iso3, origin, d.year + h])
        return lookup.reindex(idx)

    f0, f1 = for_horizon(0), for_horizon(1)
    d[cols] = np.column_stack([f0.Fngdp_rpch, f1.Fngdp_rpch, f0.Fpcpi_pch, f0.Fbca_gdp])
    d[cols[0] + "_round"] = f0.Round.to_numpy()
    d[cols[1] + "_round"] = f1.Round.to_numpy()


def traceable_announcements(d):
    """Identify AFG rows for which the dating routine would impute a lag."""
    sheet = pd.read_excel(RAW / "afg2019/NewComponents1978-2014_final.xlsx",
                          sheet_name="GDP", header=None).iloc[2:]
    legs = {(str(row[0]).strip(), int(row[1]) + k, int(row[1]))
            for row in sheet.itertuples(index=False, name=None) if pd.notna(row[1])
            for k in range(1, 6) if pd.notna(row[101 + k]) and abs(float(row[101 + k])) > 1e-6}
    return np.array([abs(row.afg_tax_total_a) <= 1e-6 or
                     (row.iso3, row.year, row.t_ann) in legs for row in d.itertuples()])


def panels():
    def read(name):
        df = pd.read_csv(ROOT / f"data/processed/{name}.csv").sort_values(KEY)
        return prepare_lp_controls(df.reset_index(drop=True))

    core = read("causal_panel_16")
    imf16, imf17 = _build_adler_oecd_panels(RAW, core, read("oecd_macro_panel"))
    mf = pd.read_excel(RAW / "imf_weo_mfpd_forecasts.xlsx", sheet_name=0)
    mf["iso3"] = mf.country.map(MFPD_NAME_TO_ISO3)
    mf = mf[mf.iso3.notna()].copy()
    for k in ["year", "target_year", "Round", "h"]:
        mf[k] = mf[k].astype(int)
    lookup = forecast_table(mf)
    ann = _recover_afg_announcement_years(RAW)
    d = _attach_pre_announcement_weo(core, mf, ann).sort_values(KEY).reset_index(drop=True)
    attach_exact(d, lookup, d.year - 1, IMP)
    attach_exact(d, lookup, d.t_ann - 1, EXACT)
    g = d.groupby("iso3", sort=False)
    d["d3_tax_pre"] = g.tax_total.shift(1) - g.tax_total.shift(4)
    d["d3_rev_pre"] = 100 * (g.log_rev_pc.shift(1) - g.log_rev_pc.shift(4))
    d["d3_debt_pre"] = g.debt_gdp.shift(1) - g.debt_gdp.shift(4)
    d["gov_int_gdp_l1"] = g.gov_int_gdp.shift(1)
    d["gov_pb_gdp_l1"] = g.gov_pb_gdp.shift(1)
    req = AFG + ["afg_tax_total_u", "afg_tax_total_a", "afg_tax_total_fut"] + AUG_CTRLS
    d["matched"] = d.year.between(1990, 2014) & d[req + IMP + ANN + STRESS].notna().all(axis=1)
    d["traceable"] = traceable_announcements(d)
    d["strict"] = d.matched & d.traceable & d[EXACT].notna().all(axis=1)
    np.testing.assert_allclose(d.loc[d.strict, EXACT], d.loc[d.strict, ANN])
    # IMF has no native announcement calendar. Use own t-1 WEO controls on the
    # same rows and, as a sensitivity only, use the AFG calendar on those rows.
    flags = ["matched", "strict"] + EXACT + IMP
    imf16 = imf16.merge(d[KEY + flags], on=KEY, how="left", validate="one_to_one")
    attach_exact(imf17, lookup, imf17.year - 1, IMP)
    imf17["matched"] = imf17.year.between(1990, 2014) & imf17[IMP].notna().all(axis=1)
    return d, imf16, imf17


def outcomes(df, shocks, controls):
    """Construct outcomes before any sample cuts. Match S5's full-window breaks."""
    d = df.sort_values(KEY).reset_index(drop=True).copy()
    if "rev_real_pc" not in d:
        d["rev_real_pc"] = d.tax_total / 100 * d.y_pc
    g = d.groupby("iso3", sort=False)
    if not g.year.diff().dropna().eq(1).all():
        raise ValueError("A lead or lag would cross a missing year")
    base = g.rev_real_pc.shift(1)
    logbase = g.log_rev_pc.shift(1)
    cols = []
    for h in range(11):
        d[f"log{h}"] = 100 * (g.log_rev_pc.shift(-h) - logbase)
        d[f"level{h}"] = 100 * (g.rev_real_pc.shift(-h) / base - 1)
        cols.extend([f"log{h}", f"level{h}"])
    d["_brk_irl"] = g.irl_2015_level.shift(-10) - g.irl_2015_level.shift(1)
    d["_brk_deu"] = g.deu_1991_level.shift(-10) - g.deu_1991_level.shift(1)
    req = shocks + controls + ["_brk_irl", "_brk_deu"] + cols
    d["common"] = d.year.between(1978, 2009) & (base > 0) & d[req].notna().all(axis=1)
    return d


def window_means(paths, weights):
    """Unnested means, each normalized using only the weights in its own window."""
    early = np.average(paths[..., :2], weights=weights[:2], axis=-1)
    late = np.average(paths[..., 2:], weights=weights[2:], axis=-1)
    return early, late


def country_scores(fit):
    return pd.Series(fit["infl"]).groupby(fit["ent"]).sum().sort_index()


def paired_fit(panel, shocks, controls, metric):
    """Same rows, regressors and fixed effects for both periods and the contrast."""
    w = WEIGHTS[metric]
    prefix = metric.split("_")[0]
    d = panel.copy()
    paths = d[[f"{prefix}{h}" for h in range(11)]].to_numpy()
    d["early"], d["late"] = window_means(paths, w)
    d["difference"] = d.late - d.early
    rec = dict(metric=metric, n=len(d), countries=d.iso3.nunique(),
               first_year=int(d.year.min()), last_year=int(d.year.max()),
               nonzero_tax=int((d[shocks[0]].abs() > 1e-6).sum()))
    fits = {}
    for y in ["early", "late", "difference"]:
        f = _fit_direct_dep(d, y, shocks, shocks[0], controls, bw=11, n_boot=B, seed=SEED)
        if f is None or f["n_obs"] != len(d):
            raise ValueError(f"Incomplete sample for {y}")
        np.testing.assert_array_equal(f["ent"], d.iso3)
        np.testing.assert_array_equal(f["yrs"], d.year)
        rec[y] = f["beta"]
        rec[y + "_lo90"], rec[y + "_hi90"] = f["ci90_webb"]
        rec[y + "_p_webb"] = f["p_webb"]
        rec[y + "_p_cr2"] = f["p_cr2"]
        fits[y] = f
    for name in ("beta", "infl", "infl_r"):
        np.testing.assert_allclose(fits["late"][name] - fits["early"][name],
                                   fits["difference"][name], atol=1e-8)
    diff = fits["difference"]
    rec["difference_se_cluster"] = diff["se_cl"]
    rec["difference_se_dk"] = diff["se_dk"]
    rec["difference_p_dk"] = diff["p_dk"]
    rec["difference_cr2_df"] = diff["df_bm"]
    rec["difference_cr2_lo90"], rec["difference_cr2_hi90"] = diff["ci90_cr2"]
    rec["cumulative_1"] = rec["early"] * w[:2].sum()
    rec["cumulative_10"] = rec["cumulative_1"] + rec["late"] * w[2:].sum()
    rec["annualized_10_minus_1"] = rec["difference"] * w[2:].sum() / w.sum()
    return rec, country_scores(diff)


def path_fit(df, mask, shocks, controls, last):
    """Separate horizon-specific LPs for the sample/break diagnostics only."""
    d = df.copy()
    d.loc[~mask, shocks[0]] = np.nan
    fits = [_fit_panel_lp_single(d, "log_rev_pc", shocks, shocks[0], h, 100., controls,
                                shock_year_min=1978, shock_year_max=last, outcome_year_max=2019)
            for h in range(11)]
    betas = np.array([f["beta"] for f in fits])
    w = WEIGHTS["log_discounted"]
    early, late = window_means(betas, w)
    return dict(early=early, late=late, difference=late - early,
                **{f"cumulative_{h}": betas[:h + 1] @ w[:h + 1] for h in [1, 5, 10]},
                **{f"n_{h}": f["n_obs"] for h, f in enumerate(fits)},
                **{f"beta_{h}": b for h, b in enumerate(betas)})


def control_change(label, fit, reference):
    """Paired uncertainty for how the contrast changes when controls enter."""
    (adj, scores_adj), (base, scores_base) = fit, reference
    if adj["n"] != base["n"] or not scores_adj.index.equals(scores_base.index):
        raise ValueError("Comparison requires identical support")
    scores = (scores_adj - scores_base).to_numpy()
    g = len(scores)
    multipliers = np.random.default_rng(SEED).choice(WEBB_WEIGHTS, size=(B, g))
    change = adj["difference"] - base["difference"]
    draws = change + (multipliers @ scores) * np.sqrt(g / (g - 1))
    lo, hi = np.quantile(draws, [0.05, 0.95])
    return dict(**label, metric=adj["metric"], n=adj["n"],
                early_change=adj["early"] - base["early"], late_change=adj["late"] - base["late"],
                difference_change=change, difference_change_lo90=lo, difference_change_hi90=hi)


def leave_country_out(d, shocks, controls, reference):
    """Independently check the estimates using explicit fixed effects."""
    regressors = shocks + controls + ["_brk_irl", "_brk_deu"]
    country = pd.get_dummies(d.iso3, dtype=float)
    year = pd.get_dummies(d.year, drop_first=True, dtype=float)
    x = np.column_stack([d[regressors], country, year])
    early, late = window_means(d[[f"log{h}" for h in range(11)]].to_numpy(),
                               WEIGHTS["log_discounted"])
    y = np.column_stack([early, late, late - early])
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0][0]
    np.testing.assert_allclose(coefficients, [reference[k] for k in ["early", "late", "difference"]],
                               atol=1e-7, rtol=0)
    for iso in country.columns:
        keep = d.iso3 != iso
        coef = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0][0]
        yield dict(excluded=iso, n=int(keep.sum()), early=coef[0], late=coef[1], difference=coef[2])


def main():
    p1 = json.loads((RES / "jpube_phase1_attenuation.json").read_text(encoding="utf-8"))
    s7 = json.loads((RES / "jpube_final_foresight.json").read_text(encoding="utf-8"))[
        "part_a_foresight_timing"]
    components = panels()
    rows, path_rows, changes, samples, influence = [], [], [], [], []
    checks = {"seed": SEED, "webb_draws": B, "comparisons": {}}

    def check(key, actual, expected, tol=1e-7):
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=0, err_msg=key)
        checks["comparisons"][key] = {"value": float(actual), "reference": float(expected)}

    for data, (name, shocks, ctrls, last) in zip(components, [
        ("afg_aug", AFG, AUG_CTRLS, 2014),
        ("adler_oecd16", IMF, ADLER_MATCHED_CTRLS, 2019),
        ("adler_oecd17", IMF, ADLER_NATIVE_CTRLS, 2019),
    ]):
        d = outcomes(data, shocks, ctrls)
        full = d.year.between(1978, last)
        matched = d.matched
        masks = {"full": full, "matched": matched}
        specifications = {"full": {"base": []}, "matched": {"base": [], "t_minus_1": IMP}}
        if name != "adler_oecd17":
            masks["strict"] = d.strict
            specifications["strict"] = {"base": [], "t_minus_1": IMP}
        if name == "afg_aug":
            check("S7.matched", matched.sum(), s7["matched_sample_counts"]["n_matched_obs"])
            specifications["matched"]["S7_preann"] = ANN
            specifications["strict"]["preann"] = EXACT
            specifications["strict"]["preann_stress"] = EXACT + STRESS
            fields = KEY + ["t_ann", "ann_lag", "matched", "traceable", "strict", "common"]
            audit = d.loc[d.matched, fields].copy()
            audit["origin_year_required"] = audit.t_ann - 1
            audit["target_t_complete"] = d[[EXACT[0], *EXACT[2:]]].notna().all(axis=1)
            audit["target_t1_complete"] = d[EXACT[1]].notna()
            audit["round_t"] = d[EXACT[0] + "_round"]
            audit["round_t1"] = d[EXACT[1] + "_round"]
        elif name == "adler_oecd16":
            specifications["strict"]["afg_calendar_proxy"] = EXACT
        else:
            # Keep the native IMF controls and OECD data source, restrict the
            # panel to the same 16 countries used in the matched IMF exercise.
            masks["matched_16"] = matched & d.iso3.isin(components[1].iso3.unique())
            specifications["matched_16"] = {"base": [], "t_minus_1": IMP}

        # Reproduce the archived annual paths with their horizon-specific rows
        # and breaks, then change only the rows (holding them fixed through h=10).
        for sample, options in specifications.items():
            mask = masks[sample]
            common = mask & d.common
            samples.append(d.loc[common, KEY].assign(panel=name, sample=sample,
                                                     tax_shock=d.loc[common, shocks[0]]))
            baseline = {}
            for model, add in options.items():
                label = dict(panel=name, sample=sample, controls=model)
                for design, included in [("varying", mask), ("constant", common)]:
                    path = path_fit(d, included, shocks, ctrls + add, last)
                    path_rows.append(dict(**label, sample_by_horizon=design, **path))
                    if design == "constant":
                        for h in range(11):
                            if path[f"n_{h}"] != int(common.sum()):
                                raise ValueError(f"Sample changed at h={h} in {label}")
                    elif sample == "full":
                        s5a = p1["analysis_1a_attenuation"][name]
                        np.testing.assert_array_equal([path[f"n_{h}"] for h in range(11)],
                                                      s5a["n_obs_by_h"])
                        for h in [1, 5, 10]:
                            check(f"{name}.S5A.{h}", path[f"cumulative_{h}"],
                                  s5a["D_T"][str(h)]["est"], 5.1e-5)
                    elif sample == "matched" and name == "afg_aug":
                        ref = {"base": "baseline_matched_1990_2014", "t_minus_1": "plus_pre_impl_weo",
                               "S7_preann": "plus_pre_ann_weo"}[model]
                        reference = s7["forecast_adjusted_revenue_accounting"][ref]
                        for h in [1, 5, 10]:
                            check(f"S7.{model}.{h}", path[f"cumulative_{h}"],
                                  reference[f"T{h}"]["D_rev_log"], 5.1e-4)

                for metric in WEIGHTS:
                    fit = paired_fit(d.loc[common], shocks, ctrls + add, metric)
                    rec = fit[0]
                    rows.append({**label, **rec})
                    if metric == "log_discounted":
                        influence.extend({**label, **entry} for entry in leave_country_out(
                            d.loc[common], shocks, ctrls + add, rec))
                        print(name, sample, model, rec["n"], *[round(rec[k], 4) for k in
                              ["early", "late", "difference", "difference_lo90", "difference_hi90",
                               "difference_p_webb", "difference_p_cr2", "cumulative_1", "cumulative_10"]],
                              flush=True)
                    if model == "base":
                        baseline[metric] = fit
                    else:
                        changes.append(control_change(label, fit, baseline[metric]))
                    if sample != "full" or metric.endswith("_equal"):
                        continue
                    s5b = p1["analysis_1b_common_sample"][name]
                    key, att = (("Q_log_beta_eg0", "Abar_log_gr_10_1") if metric == "log_discounted"
                                else ("Q_level_beta096", "Abar_lvl_beta_10_1"))
                    check(f"{name}.S5B.N", rec["n"], s5b["common_n_obs"])
                    check(f"{name}.S5B.nonzero", rec["nonzero_tax"], s5b["common_nonzero_shocks"])
                    for h in [1, 10]:
                        check(f"{name}.S5B.{key}.{h}", rec[f"cumulative_{h}"],
                              s5b[key][str(h)]["beta"])
                    check(f"{name}.S6.{att}", rec["annualized_10_minus_1"],
                          s5b["common_attenuation_tests"][att]["beta"])

    sample_df = pd.concat(samples, ignore_index=True)
    for sample in ["full", "matched", "strict"]:
        subset = sample_df.loc[sample_df["sample"] == sample]
        country_years = [subset.loc[subset.panel == p, KEY].reset_index(drop=True)
                         for p in ("afg_aug", "adler_oecd16")]
        pd.testing.assert_frame_equal(*country_years, check_dtype=False)
    matched16 = sample_df.loc[(sample_df.panel == "adler_oecd16") & (sample_df["sample"] == "matched")]
    native16 = sample_df.loc[sample_df["sample"] == "matched_16"]
    pd.testing.assert_frame_equal(matched16[KEY + ["tax_shock"]].reset_index(drop=True),
                                  native16[KEY + ["tax_shock"]].reset_index(drop=True), check_dtype=False)
    align = pd.MultiIndex.from_frame(matched16[KEY])
    check_cols = IMF + ADLER_NATIVE_CTRLS + IMP + ["_brk_irl", "_brk_deu"]
    check_cols += [f"log{h}" for h in range(11)]
    left = outcomes(components[1], IMF, ADLER_MATCHED_CTRLS).set_index(KEY).loc[align, check_cols]
    right = outcomes(components[2], IMF, ADLER_NATIVE_CTRLS).set_index(KEY).loc[align, check_cols]
    checks["IMF16_native_and_matched_max_abs_input_difference"] = float(np.max(np.abs(
        left.to_numpy(dtype=float) - right.to_numpy(dtype=float))))
    OUT.mkdir(parents=True, exist_ok=True)
    for file, table in [("estimates", pd.DataFrame(rows)), ("controls", pd.DataFrame(changes)),
                        ("paths", pd.DataFrame(path_rows)), ("samples", sample_df),
                        ("forecast_audit", audit), ("leave_one_out", pd.DataFrame(influence))]:
        table.to_csv(OUT / f"{file}.csv", float_format="%.12g", index=False, lineterminator="\n")
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} paired estimates and {len(checks['comparisons'])} archive comparisons passed.")


if __name__ == "__main__":
    main()
