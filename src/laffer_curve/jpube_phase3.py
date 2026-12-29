"""Phase III JPubE Identification Extensions:
  2A. Real-time pre-reform IMF WEO macro & fiscal forecast controls + fiscal-stress
      adjustment + WEO-propensity matched comparison (1990-2014 AFG, 1990-2019 &
      2007-2019 Adler exact).
  4.  Sequential 6-step harmonization waterfall reconciling AFG-16 Indirect/Goods vs.
      Gunter et al. (2021) 53-country narrative VAT (common frequency/horizons, common
      countries, common years, hikes-only, pure OECD VAT T_5111 vs. T_5000, and exact
      pre-reform taxable-base yield normalization with bootstrapped uncertainty).
  6.  Harmonized global evidence linking IMF GFA (142 countries) to OECD Global Revenue
      Statistics (general-government S13 pure tax revenue, 108 overlapping economies):
      - Direct comparison of OECD S13 pure tax vs. IMF total rev vs. WDI central tax
      - Pooled AE-vs-EM interaction models with sequential controls (initial tax/GDP,
        WGI governance, growth/income, resource rents, informality, reform mix)
      - Continuous nonlinear quadratic & natural cubic spline across initial tax-to-GDP
      - Stratified random audit of N = 120 IMF GFA source text quotes across AE/EM/LIC.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import openpyxl
from scipy import stats
from scipy.optimize import minimize

from .econometric_audits import (
    WEBB_WEIGHTS,
    _compute_panel_D_T,
    _fit_panel_lp_single,
    webb_wild_cluster_pvalue,
)
from .foundational_audits import AUG_CTRLS, GUNTER_TO_ISO3
from .imf_global_validation import (
    OECD_17,
    _has_bucket_digit,
    _load_global_macro_panel,
    parse_adler2024_workbook,
)
from .jpube_phase1 import (
    ADLER_MATCHED_CTRLS,
    ADLER_NATIVE_CTRLS,
    _build_adler_oecd_panels,
    _fit_direct_dep,
    _strip_arrays,
    cr2_bell_mccaffrey,
)
from .local_projections import _demean_twoway, _ols_with_dk_and_cluster, prepare_lp_controls

MFPD_NAME_TO_ISO3 = {
    "Australia": "AUS", "Austria": "AUT", "Belgium": "BEL", "Canada": "CAN",
    "Denmark": "DNK", "Finland": "FIN", "France": "FRA", "Germany": "DEU",
    "Ireland": "IRL", "Italy": "ITA", "Japan": "JPN", "Netherlands": "NLD",
    "Portugal": "PRT", "Spain": "ESP", "Sweden": "SWE",
    "United Kingdom": "GBR", "United States": "USA",
}


# ---------------------------------------------------------------------------
# Analysis 2A: Real-Time WEO Pre-Reform Forecasts & Fiscal-Stress Adjustment
# ---------------------------------------------------------------------------

def _load_weo_mfpd_core(raw_dir: Path) -> pd.DataFrame:
    """Load strictly predetermined Fall (Round=2) vintage from year t-1 forecasting
    year t (h=1) and year t+1 (h=2), plus year t-1 nowcast (h=0), from Mendeley MFPD (1990-2026)."""
    mf = pd.read_excel(raw_dir / "imf_weo_mfpd_forecasts.xlsx", sheet_name=0)
    mf["iso3"] = mf["country"].map(MFPD_NAME_TO_ISO3)
    mf = mf[mf["iso3"].notna()].copy()
    # Strictly predetermined for reform year t = target_year:
    # Use Fall vintage (Round == 2) published in Oct of year t-1 (i.e. year == target_year - 1, h == 1)
    # Fallback to Spring vintage of year t-1 if Fall is missing (still strictly before reform year t!)
    f1 = mf[mf["h"] == 1].sort_values(["iso3", "target_year", "Round"], ascending=[True, True, False])
    f1 = f1.drop_duplicates(["iso3", "target_year"], keep="first")[
        ["iso3", "target_year", "Fngdp_rpch", "Fpcpi_pch", "Fbca_gdp"]
    ].rename(columns={
        "target_year": "year",
        "Fngdp_rpch": "weo_f_gdp_t",
        "Fpcpi_pch": "weo_f_cpi_t",
        "Fbca_gdp": "weo_f_cab_t",
    })

    # Medium-term forecast made in Oct of year t-1 for year t+1 (h == 2, mapped to reform year t = origin_year + 1!)
    f2 = mf[mf["h"] == 2].copy()
    f2["reform_year"] = f2["year"].astype(int) + 1
    f2 = f2.sort_values(["iso3", "reform_year", "Round"], ascending=[True, True, False])
    f2 = f2.drop_duplicates(["iso3", "reform_year"], keep="first")[
        ["iso3", "reform_year", "Fngdp_rpch"]
    ].rename(columns={
        "reform_year": "year",
        "Fngdp_rpch": "weo_f_gdp_t1",
    })

    # Nowcast made in Oct of year t-1 for year t-1 (h == 0, mapped to reform year t = origin_year + 1)
    f0 = mf[mf["h"] == 0].copy()
    f0["reform_year"] = f0["year"].astype(int) + 1
    f0 = f0.sort_values(["iso3", "reform_year", "Round"], ascending=[True, True, False])
    f0 = f0.drop_duplicates(["iso3", "reform_year"], keep="first")[
        ["iso3", "reform_year", "Fngdp_rpch"]
    ].rename(columns={
        "reform_year": "year",
        "Fngdp_rpch": "weo_now_gdp_tm1",
    })

    out = f1.merge(f2, on=["iso3", "year"], how="left").merge(f0, on=["iso3", "year"], how="left")
    out["year"] = out["year"].astype(int)
    out["weo_f_gdp_decel"] = out["weo_f_gdp_t"] - out["weo_now_gdp_tm1"]
    return out


def _load_weo_ext_fiscal_core(raw_dir: Path) -> pd.DataFrame:
    """Fast streaming read of Mendeley Extended WEO Forecasts (2006-2026) for OECD-17,
    extracting strictly predetermined Fall (round=2) h=1 macro + fiscal forecasts for reform year t."""
    wb = openpyxl.load_workbook(raw_dir / "imf_weo_ext_forecasts.xlsx", read_only=True, data_only=True)
    ws = wb["Forecasts"]
    it = ws.iter_rows(values_only=True)
    hdr = next(it)
    idx = {k: i for i, k in enumerate(hdr)}
    want_isos = set(OECD_17)
    want_codes = {
        "NGDP_RPCH": "ext_f_gdp",
        "LUR": "ext_f_unemp",
        "NGAP_NPGDP": "ext_f_ogap",
        "GGR_NGDP": "ext_f_rev",
        "GGX_NGDP": "ext_f_exp",
        "GGXCNL_NGDP": "ext_f_fb",
        "GGXONLB_NGDP": "ext_f_pb",
        "GGSB_NPGDP": "ext_f_sb",
        "GGXWDG_NGDP": "ext_f_debt",
    }
    rows = []
    for row in it:
        iso = row[idx["iso3"]]
        if iso not in want_isos:
            continue
        code = row[idx["indicator_code"]]
        if code not in want_codes:
            continue
        h = row[idx["h"]]
        rnd = row[idx["round"]]
        val = row[idx["forecast_value"]]
        if h == 1 and rnd == 2 and val is not None:
            ty = int(row[idx["target_year"]])
            if 2006 <= ty <= 2020:
                rows.append((iso, ty, want_codes[code], float(val)))
    wb.close()
    df = pd.DataFrame(rows, columns=["iso3", "year", "col", "val"])
    piv = df.pivot_table(index=["iso3", "year"], columns="col", values="val", aggfunc="first").reset_index()
    piv.columns.name = None
    return piv


def _run_progressive_forecast_suite(
    df: pd.DataFrame,
    shock_cols: list[str],
    target_shock: str,
    base_ctrls: list[str],
    forecast_ctrls: list[str],
    stress_ctrls: list[str],
    *,
    ymin: int,
    ymax: int,
    omax: int = 2019,
    horizons_report: tuple[int, ...] = (1, 5, 10),
    seed: int = 8100,
) -> dict[str, Any]:
    """Estimate progressive specifications on the EXACT SAME forecast-matched sample:
      1. Baseline controls on matched forecast sample
      2. + Predetermined WEO forecasts
      3. + Prior fiscal-stress controls (3-yr revenue/tax/debt drift + interest expense)
      4. Propensity-matched (IPTW) on WEO forecasts + fiscal stress.
    Also runs a first-stage predictability test of tax reforms from predetermined WEO forecasts."""
    d = df.sort_values(["iso3", "year"]).copy()
    g = d.groupby("iso3", sort=False)
    # Build prior 3-year fiscal stress variables strictly predetermined at t-1 (ending at t-1)
    d["d3_tax_pre"] = g["tax_total"].shift(1) - g["tax_total"].shift(4)
    d["d3_rev_pre"] = 100.0 * (g["log_rev_pc"].shift(1) - g["log_rev_pc"].shift(4))
    d["d3_debt_pre"] = g["debt_gdp"].shift(1) - g["debt_gdp"].shift(4)
    d["gov_int_gdp_l1"] = g["gov_int_gdp"].shift(1)
    d["gov_pb_gdp_l1"] = g["gov_pb_gdp"].shift(1)

    avail_f = [c for c in forecast_ctrls if c in d.columns and d.loc[d["year"].between(ymin, ymax), c].notna().sum() >= 60]
    avail_s = [c for c in stress_ctrls if c in d.columns and d.loc[d["year"].between(ymin, ymax), c].notna().sum() >= 60]
    all_req = list(shock_cols) + [c for c in base_ctrls if c in d.columns] + avail_f + avail_s
    # Restrict shock-year rows to exact non-missing forecast+stress matched sample!
    match_mask = d["year"].between(ymin, ymax)
    for c in all_req:
        match_mask &= d[c].notna()
    matched_idx = d.index[match_mask]

    # Mark matched shock rows cleanly by setting target_shock = NaN outside matched_idx (preserves outcomes at t+h!)
    d_m = d.copy()
    d_m.loc[~d_m.index.isin(matched_idx) & d_m["year"].between(ymin, ymax), target_shock] = np.nan

    # 0. First-stage predictability test: do predetermined WEO forecasts & fiscal stress predict s_tax?
    pred_sub = d.loc[matched_idx, ["iso3", "year", target_shock] + avail_f + avail_s].dropna().copy()
    pred_vars = avail_f + avail_s
    dm_p = _demean_twoway(pred_sub, [target_shock] + pred_vars)
    yp = dm_p[target_shock].to_numpy(float)
    Xp = dm_p[pred_vars].to_numpy(float)
    ent_p, yrs_p = pred_sub["iso3"].to_numpy(), pred_sub["year"].to_numpy(int)
    bp, sdk_p, scl_p = _ols_with_dk_and_cluster(yp, Xp, ent_p, yrs_p, bandwidth=3)
    ss_tot = float(np.sum(yp ** 2))
    ss_res = float(np.sum((yp - Xp @ bp) ** 2))
    r2_within = float(1.0 - ss_res / max(ss_tot, 1e-12))
    # Joint F-test of forecast controls only (first len(avail_f) vars)
    k_f = len(avail_f)
    if k_f > 0:
        Xf_only = Xp[:, :k_f]
        bf_only = np.linalg.lstsq(Xf_only, yp, rcond=None)[0]
        r2_f_only = float(1.0 - np.sum((yp - Xf_only @ bf_only) ** 2) / max(ss_tot, 1e-12))
        f_stat_f = float((r2_f_only / k_f) / max((1.0 - r2_f_only) / max(len(yp) - k_f - 30, 1), 1e-12))
        p_f_only = float(1.0 - stats.f.cdf(f_stat_f, k_f, max(len(yp) - k_f - 30, 1)))
    else:
        r2_f_only, f_stat_f, p_f_only = 0.0, 0.0, 1.0

    pred_coefs = {}
    for j, cname in enumerate(pred_vars):
        cr2_j = cr2_bell_mccaffrey(yp, Xp, ent_p, j)
        pred_coefs[cname] = {
            "coef": round(float(bp[j]), 4),
            "se_cl": round(float(scl_p[j]), 4),
            "p_cr2": round(float(cr2_j["p_cr2"]), 4),
        }

    # Build WEO-based propensity weights on matched sample for Spec 4 (treated vs. untreated facing similar WEO forecasts!)
    valid_ps = d.loc[matched_idx, ["iso3", "year", target_shock] + avail_f + avail_s].dropna().copy()
    valid_ps["_treat"] = (valid_ps[target_shock] > 1e-6).astype(float)
    Xps = valid_ps[avail_f + avail_s].to_numpy(float)
    Xps_z = (Xps - Xps.mean(axis=0)) / np.maximum(Xps.std(axis=0), 1e-6)
    cd = pd.get_dummies(valid_ps["iso3"], drop_first=True, dtype=float).to_numpy()
    Zps = np.column_stack([np.ones(len(valid_ps)), Xps_z, cd])
    yt = valid_ps["_treat"].to_numpy(float)
    def _nll(w):
        eta = np.clip(Zps @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        loss = -np.sum(yt * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - yt) * np.log(np.clip(1.0 - p, 1e-12, 1.0))) + 0.5 * np.sum(w[1:] ** 2)
        grad = Zps.T @ (p - yt); grad[1:] += w[1:]
        return float(loss), grad
    res_ps = minimize(_nll, np.zeros(Zps.shape[1]), jac=True, method="BFGS")
    phat = 1.0 / (1.0 + np.exp(-np.clip(Zps @ res_ps.x, -20.0, 20.0)))
    pos_p, neg_p = phat[yt == 1], phat[yt == 0]
    auc_weo = float(np.mean(pos_p[:, None] > neg_p[None, :]) + 0.5 * np.mean(pos_p[:, None] == neg_p[None, :])) if len(pos_p) and len(neg_p) else float("nan")
    ptrim = np.clip(phat, 0.05, 0.95)
    pm = float(yt.mean())
    valid_ps["_w_weo"] = np.where(yt == 1, pm / ptrim, (1.0 - pm) / (1.0 - ptrim))
    d_m = d_m.merge(valid_ps[["iso3", "year", "_w_weo"]], on=["iso3", "year"], how="left")

    specs = [
        ("1_baseline_matched", base_ctrls, None),
        ("2_forecast_augmented", base_ctrls + avail_f, None),
        ("3_fiscal_stress_adjusted", base_ctrls + avail_f + avail_s, None),
        ("4_weo_propensity_matched", base_ctrls + avail_f + avail_s, "_w_weo"),
    ]
    spec_out = {}
    for si, (snm, ctrls, wcol) in enumerate(specs):
        # Compute GDP h=1, 5, 10 + Direct D_T + non-overlapping pre-trend check (y_{t-4}-y_{t-7})!
        dt = _compute_panel_D_T(
            d_m, shock_cols, target_shock, ctrls,
            shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax,
            weights_col=wcol, n_boot=1499, seed=seed + 50 * si,
        )
        gdp_h = {}
        for h in horizons_report:
            f = _fit_panel_lp_single(
                d_m, "log_y_pc", shock_cols, target_shock, h, 100.0, ctrls,
                shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax, weights_col=wcol,
            )
            if f:
                wb = webb_wild_cluster_pvalue(f["beta"], f["se_cl"], f["ent"], f["infl"], f["infl_r"], n_boot=999, seed=seed + 50 * si + h)
                gdp_h[str(h)] = {
                    "n_obs": f["n_obs"], "beta": round(f["beta"], 3),
                    "se_cl": round(f["se_cl"], 3), "p_webb": round(wb["p_webb_wcr"], 4),
                }
        # Pre-trend diagnostic on real revenue & tax/GDP (non-overlapping t-7 -> t-4)
        pre_chk = {}
        for oc, sc, onm in [("log_rev_pc", 100.0, "real_rev_pc"), ("tax_total", 1.0, "tax_gdp"), ("log_y_pc", 100.0, "gdp_pc")]:
            dtmp = d_m.copy()
            gt = dtmp.groupby("iso3", sort=False)
            dtmp["_pre"] = sc * (gt[oc].shift(4) - gt[oc].shift(7))
            wpre = dtmp[dtmp["year"].between(ymin, ymax)]
            fp = _fit_direct_dep(wpre, "_pre", shock_cols, target_shock, ctrls, bw=4, weights_col=wcol, n_boot=999, seed=seed + 200 + si, add_breaks=False)
            if fp:
                pre_chk[onm] = {"beta_t7_t4": round(fp["beta"], 3), "se_cl": round(fp["se_cl"], 3), "p_webb": round(fp["p_webb"], 4)}

        spec_out[snm] = {
            "gdp": gdp_h,
            "D_T": {
                str(T): {
                    "D_cum": round(float(dt[str(T)]["D_cum_pct_rev0"]), 3),
                    "se_cl": round(float(dt[str(T)]["se_cl_cum"]), 3),
                    "ci90_webb": [round(float(x), 3) for x in dt[str(T)]["ci90_webb_cum"]],
                    "p_webb": round(float(dt[str(T)]["p_val_webb_wcr"]), 4),
                }
                for T in horizons_report if str(T) in dt
            },
            "pretrend_t7_to_t4": pre_chk,
        }

    return {
        "window": [ymin, ymax],
        "n_matched_obs": int(len(matched_idx)),
        "n_matched_nonzero_shocks": int((d.loc[matched_idx, target_shock].abs() > 1e-6).sum()),
        "forecast_controls_used": avail_f,
        "stress_controls_used": avail_s,
        "first_stage_predictability": {
            "n_obs": int(len(pred_sub)),
            "within_r2_forecasts_only": round(r2_f_only, 4),
            "F_stat_forecasts_only": round(f_stat_f, 3),
            "p_val_forecasts_only": round(p_f_only, 4),
            "within_r2_forecasts_plus_stress": round(r2_within, 4),
            "propensity_roc_auc_weo": round(auc_weo, 4),
            "coefficients": pred_coefs,
        },
        "progressive_specifications": spec_out,
    }


def run_analysis_2a_weo_forecasts(
    core16: pd.DataFrame, adler16: pd.DataFrame, adler17: pd.DataFrame, raw_dir: Path
) -> dict[str, Any]:
    """Analysis 2A: Real-time pre-reform WEO macro (1990-2019) & fiscal (2007-2019) forecast controls."""
    print("[Phase III - 2A] Merging real-time pre-reform WEO macro & fiscal forecasts...")
    mfpd = _load_weo_mfpd_core(raw_dir)
    ext_f = _load_weo_ext_fiscal_core(raw_dir)

    c16_w = core16.merge(mfpd, on=["iso3", "year"], how="left").merge(ext_f, on=["iso3", "year"], how="left")
    a16_w = adler16.merge(mfpd, on=["iso3", "year"], how="left").merge(ext_f, on=["iso3", "year"], how="left")
    a17_w = adler17.merge(mfpd, on=["iso3", "year"], how="left").merge(ext_f, on=["iso3", "year"], how="left")

    macro_f_cols = ["weo_f_gdp_t", "weo_f_gdp_t1", "weo_f_cpi_t", "weo_f_cab_t"]
    fiscal_f_cols = ["ext_f_gdp", "ext_f_unemp", "ext_f_fb", "ext_f_sb", "ext_f_debt"]
    stress_cols = ["d3_tax_pre", "d3_rev_pre", "d3_debt_pre", "gov_int_gdp_l1", "gov_pb_gdp_l1"]

    return {
        "afg16_1990_2014_weo_macro": _run_progressive_forecast_suite(
            c16_w, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp",
            AUG_CTRLS, macro_f_cols, stress_cols, ymin=1990, ymax=2014, omax=2019,
            horizons_report=(1, 5, 10), seed=8100,
        ),
        "adler16_1990_2019_weo_macro": _run_progressive_forecast_suite(
            a16_w, ["adler_tax", "adler_spend"], "adler_tax",
            ADLER_MATCHED_CTRLS, macro_f_cols, stress_cols, ymin=1990, ymax=2019, omax=2019,
            horizons_report=(1, 5, 10), seed=8200,
        ),
        "adler17_2007_2019_weo_full_fiscal": _run_progressive_forecast_suite(
            a17_w, ["adler_tax", "adler_spend"], "adler_tax",
            ADLER_NATIVE_CTRLS, fiscal_f_cols, stress_cols, ymin=2007, ymax=2019, omax=2019,
            horizons_report=(1, 3, 5), seed=8300,
        ),
    }


# ---------------------------------------------------------------------------
# Analysis 4: Sequential 6-Step Waterfall (AFG Indirect vs. Gunter-53 VAT)
# ---------------------------------------------------------------------------

def run_analysis_4_vat_waterfall(
    core16: pd.DataFrame, oecd38: pd.DataFrame, raw_dir: Path
) -> dict[str, Any]:
    """Analysis 4: Sequential harmonization waterfall reconciling AFG-16 Indirect/Goods vs.
    Gunter et al. (2021) 53-country narrative VAT using exact pure VAT T_5111 & pre-reform
    taxable-base yield normalization with bootstrapped base-elasticity uncertainty."""
    print("[Phase III - 4] Running 6-step AFG Indirect vs. Gunter-53 VAT harmonization waterfall...")

    # Load pure VAT (T_5111) and total goods (T_5000) from OECD Revenue Statistics 2026
    rev26 = pd.read_csv(raw_dir / "oecd_revenue_stats_2026.csv", low_memory=False)
    rev26 = rev26[(rev26["SECTOR"] == "S13") & (rev26["STANDARD_REVENUE"].isin(["_T", "T_5000", "T_5111"]))].copy()
    rev26["year"] = pd.to_numeric(rev26["TIME_PERIOD"], errors="coerce")
    rev26["val"] = pd.to_numeric(rev26["OBS_VALUE"], errors="coerce")
    rev26 = rev26.dropna(subset=["year", "val"])
    rev26["year"] = rev26["year"].astype(int)
    vat_oecd = (
        rev26.groupby(["REF_AREA", "year", "STANDARD_REVENUE"], as_index=False)["val"].mean()
        .pivot(index=["REF_AREA", "year"], columns="STANDARD_REVENUE", values="val")
        .reset_index()
        .rename(columns={"REF_AREA": "iso3", "_T": "tax_total_26", "T_5000": "tax_goods_26", "T_5111": "tax_vat_pure"})
    )
    vat_oecd.columns.name = None

    # Also load OECD Global Revenue Statistics pure VAT T_5111 for non-OECD Gunter countries!
    grs = pd.read_csv(raw_dir / "oecd_global_rev_stats.csv", low_memory=False)
    grs = grs[(grs["SECTOR"] == "S13") & (grs["STANDARD_REVENUE"].isin(["_T", "T_5000", "T_5111"]))].copy()
    grs["year"] = pd.to_numeric(grs["TIME_PERIOD"], errors="coerce")
    grs["val"] = pd.to_numeric(grs["OBS_VALUE"], errors="coerce")
    grs = grs.dropna(subset=["year", "val"])
    grs["year"] = grs["year"].astype(int)
    vat_glob = (
        grs.groupby(["REF_AREA", "year", "STANDARD_REVENUE"], as_index=False)["val"].mean()
        .pivot(index=["REF_AREA", "year"], columns="STANDARD_REVENUE", values="val")
        .reset_index()
        .rename(columns={"REF_AREA": "iso3", "_T": "grs_tax_tot", "T_5000": "grs_goods", "T_5111": "grs_vat_pure"})
    )
    vat_glob.columns.name = None

    # Merge pure VAT T_5111 onto core16
    c16 = core16.merge(vat_oecd[["iso3", "year", "tax_vat_pure"]], on=["iso3", "year"], how="left")
    c16 = prepare_lp_controls(c16)

    # Load Gunter et al. (2021) quarterly panel & annualize
    gun = pd.read_stata(raw_dir / "gunter2021_vat.dta")
    gun["iso3"] = gun["name"].map(GUNTER_TO_ISO3)
    qp = gun["quarter"].astype(str).str.extract(r"^(\d{4})Q(\d)$")
    gun["cal_year"] = qp[0].astype(int)
    gun["qtr"] = qp[1].astype(int)
    gun["texo_pp"] = 100.0 * gun["texo"].fillna(0.0)
    gun["tall_pp"] = 100.0 * gun["tall"].fillna(0.0)
    gun["tnon_pp"] = gun["tall_pp"] - gun["texo_pp"]
    gun["vat_rate_pct"] = pd.to_numeric(gun["lt_base_all"], errors="coerce")

    # Annualize Gunter to country-year panel
    gun_ann = (
        gun.groupby(["iso3", "cal_year"], as_index=False)
        .agg(
            gun_texo_pp=("texo_pp", "sum"),
            gun_tnon_pp=("tnon_pp", "sum"),
            gun_tall_pp=("tall_pp", "sum"),
            gun_vat_rate=("vat_rate_pct", "mean"),
        )
        .rename(columns={"cal_year": "year"})
    )
    # Merge onto global PWT 11.0 + OECD pure VAT + OECD Global Rev Stats
    gmacro = _load_global_macro_panel(raw_dir, oecd38)
    gmacro = gmacro.merge(vat_oecd, on=["iso3", "year"], how="left").merge(vat_glob, on=["iso3", "year"], how="left")
    gmacro["vat_pure_gdp"] = gmacro["tax_vat_pure"].combine_first(gmacro["grs_vat_pure"])
    gmacro["goods_gdp"] = gmacro["tax_goods_26"].combine_first(gmacro["grs_goods"])
    gmacro["tax_pure_gdp"] = gmacro["tax_total_26"].combine_first(gmacro["grs_tax_tot"])
    gmacro["log_tax_rev_pc"] = gmacro["log_y_pc"] + np.log(np.where(gmacro["tax_pure_gdp"] > 0, gmacro["tax_pure_gdp"] / 100.0, np.nan))

    gp = gmacro.merge(gun_ann, on=["iso3", "year"], how="inner").sort_values(["iso3", "year"]).reset_index(drop=True)
    # Merge AFG shocks onto gp so we can check consolidation-episode overlap!
    afg_cols = core16[["iso3", "year", "afg_tax_total_imp", "afg_tax_goods_imp", "afg_spend_total_imp"]].drop_duplicates(["iso3", "year"])
    gp = gp.merge(afg_cols, on=["iso3", "year"], how="left")
    gg = gp.groupby("iso3", sort=False)
    gp["gun_texo_l1"] = gg["gun_texo_pp"].shift(1)
    gp["gun_texo_l2"] = gg["gun_texo_pp"].shift(2)
    gp["vat_rate_l1"] = gg["gun_vat_rate"].shift(1)
    gp["vat_pure_l1"] = gg["vat_pure_gdp"].shift(1)
    # Exact pre-reform mechanical taxable VAT base (% of GDP per +1 pp statutory VAT rate)!
    # B_{i,t-1} = VAT_rev_GDP_{i,t-1} / vat_rate_{i,t-1} (e.g., 7.0% / 19% = 0.368% of GDP per +1 pp VAT rate!)
    gp["vat_base_ratio"] = np.where(
        (gp["vat_rate_l1"] > 2.0) & (gp["vat_pure_l1"] > 0.5),
        gp["vat_pure_l1"] / gp["vat_rate_l1"],
        np.nan,
    )
    # Country-level median fallback when lagged rate is missing in a specific year
    c_base_med = gp.groupby("iso3")["vat_base_ratio"].transform("median")
    gp["vat_base_filled"] = gp["vat_base_ratio"].fillna(c_base_med).fillna(float(gp["vat_base_ratio"].median()))
    # Mechanical ex-ante VAT shock in % of GDP units!
    gp["gun_texo_mech_gdp"] = gp["gun_texo_pp"] * gp["vat_base_filled"]
    gp["gun_tnon_mech_gdp"] = gp["gun_tnon_pp"] * gp["vat_base_filled"]
    gp["gun_texo_mech_l1"] = gp.groupby("iso3")["gun_texo_mech_gdp"].shift(1)
    gp["gun_texo_mech_l2"] = gp.groupby("iso3")["gun_texo_mech_gdp"].shift(2)
    gp["gun_texo_hike_pp"] = np.where(gp["gun_texo_pp"] > 0, gp["gun_texo_pp"], 0.0)
    gp["gun_texo_cut_pp"] = np.where(gp["gun_texo_pp"] < 0, gp["gun_texo_pp"], 0.0)
    gp["gun_texo_hike_mech"] = np.where(gp["gun_texo_mech_gdp"] > 0, gp["gun_texo_mech_gdp"], 0.0)
    gp["gun_texo_cut_mech"] = np.where(gp["gun_texo_mech_gdp"] < 0, gp["gun_texo_mech_gdp"], 0.0)

    # Helper to compute 4-year average GDP (h=1..4), h=4 GDP, pure VAT pass-through (T_5111),
    # total goods pass-through (T_5000), and 4-yr cumulative discounted real tax revenue
    def _eval_vat_step(
        df_in: pd.DataFrame,
        shocks: list[str],
        target: str,
        ctrls: list[str],
        *,
        ymin: int,
        ymax: int,
        omax: int = 2019,
        rev_col: str = "log_tax_rev_pc",
        vat_col: str = "vat_pure_gdp",
        goods_col: str = "goods_gdp",
        seed0: int = 8400,
    ) -> dict[str, Any]:
        hs4 = [1, 2, 3, 4]
        gdp_b, gdp_se = [], []
        for h in hs4:
            f = _fit_panel_lp_single(df_in, "log_y_pc", shocks, target, h, 100.0, ctrls,
                                     shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax)
            gdp_b.append(f["beta"] if f else np.nan)
            gdp_se.append(f["se_cl"] if f else np.nan)
        # Direct 4-year average GDP dependent variable for exact cluster/Webb SE!
        dtmp = df_in.sort_values(["iso3", "year"]).copy()
        gt = dtmp.groupby("iso3", sort=False)
        dtmp["_gdp_avg4"] = sum(100.0 * (gt["log_y_pc"].shift(-h) - gt["log_y_pc"].shift(1)) for h in hs4) / 4.0
        dtmp["_brk_irl"] = gt["irl_2015_level"].shift(-4) - gt["irl_2015_level"].shift(1)
        dtmp["_brk_deu"] = gt["deu_1991_level"].shift(-4) - gt["deu_1991_level"].shift(1)
        win = dtmp["year"].between(ymin, ymax) & ((dtmp["year"] + 4) <= omax)
        f_avg = _fit_direct_dep(dtmp[win], "_gdp_avg4", shocks, target, ctrls, bw=5, n_boot=999, seed=seed0)

        # Own-category pass-through at h=1 (pure VAT T_5111 vs. total goods T_5000) & total tax/GDP
        f_vat1 = _fit_panel_lp_single(df_in, vat_col, shocks, target, 1, 1.0, ctrls, shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax)
        f_gds1 = _fit_panel_lp_single(df_in, goods_col, shocks, target, 1, 1.0, ctrls, shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax)
        f_rev = None
        if rev_col in df_in.columns:
            disc4 = (0.96 * np.exp(0.015)) ** np.arange(5, dtype=float)
            dtmp["_rev_D4"] = sum(disc4[h] * 100.0 * (gt[rev_col].shift(-h) - gt[rev_col].shift(1)) for h in range(5))
            f_rev = _fit_direct_dep(dtmp[win], "_rev_D4", shocks, target, ctrls, bw=5, n_boot=999, seed=seed0 + 10)

        w_sub = df_in[df_in["year"].between(ymin, ymax)]
        nz = int((w_sub[target].fillna(0.0).abs() > 1e-6).sum())
        return {
            "n_countries": int(f_avg["n_countries"]) if f_avg else 0,
            "n_obs_avg4": int(f_avg["n_obs"]) if f_avg else 0,
            "n_nonzero_shocks": nz,
            "gdp_avg_h1_4_pct": round(f_avg["beta"], 3) if f_avg else None,
            "gdp_avg_h1_4_se_cl": round(f_avg["se_cl"], 3) if f_avg else None,
            "gdp_avg_h1_4_p_webb": round(f_avg["p_webb"], 4) if f_avg else None,
            "gdp_h4_pct": round(float(gdp_b[-1]), 3) if np.isfinite(gdp_b[-1]) else None,
            "gdp_h4_se_cl": round(float(gdp_se[-1]), 3) if np.isfinite(gdp_se[-1]) else None,
            "pure_vat_T5111_h1_pp": round(f_vat1["beta"], 3) if f_vat1 else None,
            "pure_vat_T5111_h1_se": round(f_vat1["se_cl"], 3) if f_vat1 else None,
            "goods_T5000_h1_pp": round(f_gds1["beta"], 3) if f_gds1 else None,
            "goods_T5000_h1_se": round(f_gds1["se_cl"], 3) if f_gds1 else None,
            "cum_rev_D4_pct": round(f_rev["beta"], 3) if f_rev else None,
            "cum_rev_D4_se_cl": round(f_rev["se_cl"], 3) if f_rev else None,
            "cum_rev_D4_p_webb": round(f_rev["p_webb"], 4) if f_rev else None,
        }

    gun_ctrls_pp = ["d_log_y_pc_l1", "d_log_y_pc_l2", "gun_texo_l1", "gun_texo_l2"]
    gun_ctrls_mech = ["d_log_y_pc_l1", "d_log_y_pc_l2", "gun_texo_mech_l1", "gun_texo_mech_l2"]
    core15_vat = sorted(set(core16["iso3"].unique()) - {"USA"})  # USA has no federal VAT
    gp_core15 = gp[gp["iso3"].isin(core15_vat)].copy()
    c15_afg = c16[c16["iso3"].isin(core15_vat)].copy()

    # Exact mechanical VAT base statistics across Gunter-53 and Core-15
    base_all = gp.loc[gp["gun_texo_pp"].abs() > 1e-6, "vat_base_ratio"].dropna()
    base_c15 = gp_core15.loc[gp_core15["gun_texo_pp"].abs() > 1e-6, "vat_base_ratio"].dropna()
    mean_base_c15 = float(base_c15.mean()) if len(base_c15) > 0 else float(base_all.mean())

    # Step 1-6 Waterfall
    waterfall = {
        "step1_gunter53_annual_pp_1970_2014": _eval_vat_step(
            gp, ["gun_texo_pp", "gun_tnon_pp"], "gun_texo_pp", gun_ctrls_pp, ymin=1970, ymax=2014, seed0=8401,
        ),
        "step2_gunter_core15_pp_1970_2014": _eval_vat_step(
            gp_core15, ["gun_texo_pp", "gun_tnon_pp"], "gun_texo_pp", gun_ctrls_pp, ymin=1970, ymax=2014, seed0=8402,
        ),
        "step3_gunter_core15_pp_1978_2014": _eval_vat_step(
            gp_core15, ["gun_texo_pp", "gun_tnon_pp"], "gun_texo_pp", gun_ctrls_pp, ymin=1978, ymax=2014, seed0=8403,
        ),
        "step4_gunter_core15_hikes_only_pp_1978_2014": _eval_vat_step(
            gp_core15, ["gun_texo_hike_pp", "gun_texo_cut_pp", "gun_tnon_pp"], "gun_texo_hike_pp", gun_ctrls_pp, ymin=1978, ymax=2014, seed0=8404,
        ),
        "step5_gunter_core15_mech_gdp_all_1978_2014": _eval_vat_step(
            gp_core15, ["gun_texo_mech_gdp", "gun_tnon_mech_gdp"], "gun_texo_mech_gdp", gun_ctrls_mech, ymin=1978, ymax=2014, seed0=8405,
        ),
        "step6_gunter_core15_mech_gdp_hikes_1978_2014": _eval_vat_step(
            gp_core15, ["gun_texo_hike_mech", "gun_texo_cut_mech", "gun_tnon_mech_gdp"], "gun_texo_hike_mech", gun_ctrls_mech, ymin=1978, ymax=2014, seed0=8406,
        ),
        "step6b_gunter53_mech_gdp_hikes_1978_2014": _eval_vat_step(
            gp, ["gun_texo_hike_mech", "gun_texo_cut_mech", "gun_tnon_mech_gdp"], "gun_texo_hike_mech", gun_ctrls_mech, ymin=1978, ymax=2014, seed0=8407,
        ),
        "benchmark_afg_core15_goods_1978_2014": _eval_vat_step(
            c15_afg, ["afg_tax_goods_imp", "afg_tax_direct_imp", "afg_spend_total_imp"], "afg_tax_goods_imp",
            AUG_CTRLS, ymin=1978, ymax=2014, rev_col="log_rev_pc", vat_col="tax_vat_pure", goods_col="tax_goods", seed0=8408,
        ),
        "benchmark_afg_core16_goods_1978_2014": _eval_vat_step(
            c16, ["afg_tax_goods_imp", "afg_tax_direct_imp", "afg_spend_total_imp"], "afg_tax_goods_imp",
            AUG_CTRLS, ymin=1978, ymax=2014, rev_col="log_rev_pc", vat_col="tax_vat_pure", goods_col="tax_goods", seed0=8409,
        ),
    }

    # Check overlap: how many Gunter Core-15 exogenous VAT hikes occur INSIDE vs. OUTSIDE AFG consolidation years?
    g15_w = gp_core15[gp_core15["year"].between(1978, 2014)].copy()
    g_hikes = g15_w[g15_w["gun_texo_pp"] > 1e-6]
    in_afg_consol = (g_hikes["afg_tax_total_imp"].fillna(0.0).abs() > 1e-6) | (g_hikes["afg_spend_total_imp"].fillna(0.0).abs() > 1e-6)
    in_afg_goods = g_hikes["afg_tax_goods_imp"].fillna(0.0).abs() > 1e-6

    # Country-cluster bootstrap propagating base-elasticity conversion uncertainty (B=500)
    # Resample country clusters in Gunter Core-15 (1978-2014) -> jointly re-estimate base ratio & GDP avg4
    rng = np.random.default_rng(8450)
    g15_sub = gp_core15[gp_core15["year"].between(1978, 2014)].sort_values(["iso3", "year"]).copy()
    gt15 = g15_sub.groupby("iso3", sort=False)
    g15_sub["_gdp_avg4"] = sum(100.0 * (gt15["log_y_pc"].shift(-h) - gt15["log_y_pc"].shift(1)) for h in [1, 2, 3, 4]) / 4.0
    boot_scaled = []
    u_isos = sorted(g15_sub["iso3"].unique().tolist())
    # Pair-cluster bootstrap over countries
    for _ in range(400):
        pick = rng.choice(u_isos, size=len(u_isos), replace=True)
        parts = []
        for idx_c, iso_p in enumerate(pick):
            part = g15_sub[g15_sub["iso3"] == iso_p].copy()
            part["iso3"] = f"{iso_p}_{idx_c}"
            parts.append(part)
        bdf = pd.concat(parts, ignore_index=True)
        fb = _fit_direct_dep(
            bdf, "_gdp_avg4", ["gun_texo_hike_mech", "gun_texo_cut_mech", "gun_tnon_mech_gdp"],
            "gun_texo_hike_mech", gun_ctrls_mech, bw=5, n_boot=49, seed=8460, add_breaks=False,
        )
        if fb and np.isfinite(fb["beta"]):
            boot_scaled.append(fb["beta"])

    return {
        "vat_taxable_base_stats": {
            "n_gunter_shocks_with_exact_T5111_base_all": int(len(base_all)),
            "mean_base_pct_gdp_per_1pp_vat_all": round(float(base_all.mean()), 4),
            "median_base_pct_gdp_per_1pp_vat_all": round(float(base_all.median()), 4),
            "n_gunter_shocks_with_exact_T5111_base_core15": int(len(base_c15)),
            "mean_base_pct_gdp_per_1pp_vat_core15": round(mean_base_c15, 4),
            "implied_pp_vat_hike_for_1pct_gdp_yield_core15": round(1.0 / max(mean_base_c15, 0.05), 3),
        },
        "consolidation_overlap_core15": {
            "n_gunter_exog_hikes_core15_1978_2014": int(len(g_hikes)),
            "n_inside_afg_consolidation_year": int(in_afg_consol.sum()),
            "n_inside_afg_goods_shock_year": int(in_afg_goods.sum()),
            "n_outside_afg_consolidation": int((~in_afg_consol).sum()),
        },
        "waterfall_steps": waterfall,
        "step6_bootstrapped_gdp_avg4_ci90": [
            round(float(np.quantile(boot_scaled, 0.05)), 3),
            round(float(np.quantile(boot_scaled, 0.95)), 3),
        ] if len(boot_scaled) >= 50 else None,
    }


# ---------------------------------------------------------------------------
# Analysis 6: Harmonized OECD Global Revenue Stats + AE-vs-EM + Spline + Text Audit
# ---------------------------------------------------------------------------

def run_analysis_6_global_harmonized(
    oecd38: pd.DataFrame, raw_dir: Path
) -> dict[str, Any]:
    """Analysis 6:
      6A. IMF GFA matched to OECD Global Revenue Statistics (S13 general-government pure tax)
      6B. Formal pooled AE-vs-EM interaction LPs with sequential covariate controls
      6C. Continuous quadratic & natural cubic spline across initial tax-to-GDP
      6D. Stratified random validation audit of N = 120 IMF GFA source text quotes."""
    print("[Phase III - 6] Running OECD Global Revenue Stats harmonization, AE-EM interactions, splines & 120-quote audit...")

    # 1. Load OECD Global Revenue Statistics S13 _T (pure general-government tax) + T_5111 (pure VAT)
    grs = pd.read_csv(raw_dir / "oecd_global_rev_stats.csv", low_memory=False)
    grs_s13 = grs[(grs["SECTOR"] == "S13") & (grs["STANDARD_REVENUE"].isin(["_T", "T_5111"]))].copy()
    grs_s13["year"] = pd.to_numeric(grs_s13["TIME_PERIOD"], errors="coerce")
    grs_s13["val"] = pd.to_numeric(grs_s13["OBS_VALUE"], errors="coerce")
    grs_s13 = grs_s13.dropna(subset=["year", "val"])
    grs_s13["year"] = grs_s13["year"].astype(int)
    grs_piv = (
        grs_s13.groupby(["REF_AREA", "year", "STANDARD_REVENUE"], as_index=False)["val"].mean()
        .pivot(index=["REF_AREA", "year"], columns="STANDARD_REVENUE", values="val")
        .reset_index()
        .rename(columns={"REF_AREA": "iso3", "_T": "grs_tax_gdp", "T_5111": "grs_vat_gdp"})
    )
    grs_piv.columns.name = None

    # 2. Load IMF GFA (sign-realigned primary spec)
    gfa = pd.read_csv(raw_dir / "imf_gfa_2026.csv", low_memory=False)
    g90 = gfa[(gfa["year"] >= 1990) & (gfa["year"] <= 2019)].copy()
    cov = g90[g90["timing_scope"] == "Current"].groupby(["iso3", "year"], as_index=False).size().rename(columns={"size": "n_quarters"})
    meta_c = g90.groupby("iso3", as_index=False)[["ae", "em", "lic"]].max()

    cur = g90[(g90["timing_scope"] == "Current") & (g90["fiscal_mentioned"] == "Yes")].copy()
    active_st = ~cur["status_action"].fillna("").str.contains("Suspended|Withdrawn|Expired", case=False)
    disc_neg = (cur["tax_effect"] == "Negative") & (cur["intensity_tax"] < 0)
    itax = pd.to_numeric(cur["intensity_tax"], errors="coerce").fillna(0.0)
    ispend = pd.to_numeric(cur["intensity_spend"], errors="coerce").fillna(0.0)
    flip_tx = np.where(disc_neg, -np.abs(itax), -itax)
    raw_sp = -ispend
    has_b1 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"1"}))
    has_b2 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"2"}))
    has_b3 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"3"}))
    is_exog = active_st & (has_b2 | has_b3) & (~has_b1)
    cur["tx_exog"] = np.where(is_exog, flip_tx, 0.0)
    cur["sp_exog"] = np.where(is_exog, raw_sp, 0.0)
    cur["tx_b2"] = np.where(active_st & has_b2 & (~has_b1), flip_tx, 0.0)
    cur["tx_hike"] = np.where(is_exog & (flip_tx > 0), flip_tx, 0.0)

    ann = cur.groupby(["iso3", "year"], as_index=False)[["tx_exog", "sp_exog", "tx_b2", "tx_hike"]].sum()
    ann = cov.merge(ann, on=["iso3", "year"], how="left").merge(meta_c, on="iso3", how="left")
    for c in ("tx_exog", "sp_exog", "tx_b2", "tx_hike"):
        ann[c] = ann[c].fillna(0.0)
    ann["income_group"] = np.where(ann["ae"] == 1, "AE", np.where(ann["em"] == 1, "EM", "LIC"))

    # Merge macro panel + OECD Global RS + WDI rents/pure-tax + WDI informality + WGI governance!
    macro = _load_global_macro_panel(raw_dir, oecd38)
    wdi_r = pd.read_csv(raw_dir / "wdi_global_tax_and_rents.csv")
    wdi_x = pd.read_csv(raw_dir / "wdi_jpube_extra.csv")
    wgi_glob_p = raw_dir / "wgi_global_goveff.csv"
    if wgi_glob_p.exists():
        wgi_ge = pd.read_csv(wgi_glob_p).groupby(["iso3", "year"], as_index=False)["wgi_gov_eff"].mean()
    else:
        wgi = pd.read_csv(raw_dir / "wgi_governance.csv")
        wgi_ge = wgi[wgi["indicator"] == "wgi_gov_eff"].groupby(["iso3", "year"], as_index=False)["value"].mean().rename(columns={"value": "wgi_gov_eff"})

    gm = (
        macro.merge(grs_piv, on=["iso3", "year"], how="left")
        .merge(wdi_r, on=["iso3", "year"], how="left")
        .merge(wdi_x[["iso3", "year", "wdi_self_emp_pct", "wdi_urban_pct", "wdi_trade_gdp"]], on=["iso3", "year"], how="left")
        .merge(wgi_ge, on=["iso3", "year"], how="left")
        .merge(ann, on=["iso3", "year"], how="inner")
        .sort_values(["iso3", "year"]).reset_index(drop=True)
    )
    sd_tx = float(gm["tx_exog"].std())
    gm["gfa_tax_sd"] = gm["tx_exog"] / max(sd_tx, 1e-6)
    gm["gfa_spend_sd"] = gm["sp_exog"] / max(sd_tx, 1e-6)
    # Country-level reform mix descriptors (share deficit-driven, share hikes)
    c_mix = gm.groupby("iso3").agg(
        c_b2_share=("tx_b2", lambda s: float(np.sum(np.abs(s)))),
        c_tot_abs=("tx_exog", lambda s: float(np.sum(np.abs(s)))),
        c_hike_sum=("tx_hike", "sum"),
        c_rents_mean=("wdi_natres_rents_gdp", "mean"),
        c_goveff_mean=("wgi_gov_eff", "mean"),
        c_selfemp_mean=("wdi_self_emp_pct", "mean"),
    ).reset_index()
    c_mix["c_b2_frac"] = np.where(c_mix["c_tot_abs"] > 0, np.clip(c_mix["c_b2_share"] / c_mix["c_tot_abs"], 0, 1), 0.5)
    c_mix["c_hike_frac"] = np.where(c_mix["c_tot_abs"] > 0, np.clip(c_mix["c_hike_sum"] / c_mix["c_tot_abs"], 0, 1), 0.5)
    gm = gm.merge(c_mix[["iso3", "c_b2_frac", "c_hike_frac", "c_rents_mean", "c_goveff_mean", "c_selfemp_mean"]], on="iso3", how="left")

    # Real per-capita OECD Global RS general-government pure tax revenue!
    gm["log_grs_tax_pc"] = gm["log_y_pc"] + np.log(np.where(gm["grs_tax_gdp"] > 0, gm["grs_tax_gdp"] / 100.0, np.nan))
    gm["log_grs_vat_pc"] = gm["log_y_pc"] + np.log(np.where(gm["grs_vat_gdp"] > 0, gm["grs_vat_gdp"] / 100.0, np.nan))
    gm["log_wdi_tax_pc"] = gm["log_y_pc"] + np.log(np.where(gm["wdi_tax_gdp"] > 0, gm["wdi_tax_gdp"] / 100.0, np.nan))
    gg = gm.groupby("iso3", sort=False)
    gm["gfa_tax_sd_l1"] = gg["gfa_tax_sd"].shift(1)
    gm["gfa_spend_sd_l1"] = gg["gfa_spend_sd"].shift(1)
    gm["d_grs_tax_l1"] = gg["grs_tax_gdp"].diff().shift(1)
    gm["grs_tax_l1"] = gg["grs_tax_gdp"].shift(1)
    gm["imf_rev_l1"] = gg["imf_rev_gdp"].shift(1)
    gm["log_y_pc_l1"] = gg["log_y_pc"].shift(1)

    # 6A. Direct cumulative discounted revenue D_1, D_5, D_10 across OECD Global RS (S13 pure tax),
    #     IMF DataMapper total rev, and WDI central tax — by Global / AE / EM / LIC & non-resource!
    disc_gr = (0.96 * np.exp(0.015)) ** np.arange(11, dtype=float)
    def _direct_DT_gfa(sub_df: pd.DataFrame, rev_col: str, lag_rev_ctrl: str, seed0: int) -> dict[str, Any]:
        dg = sub_df.sort_values(["iso3", "year"]).copy()
        gg2 = dg.groupby("iso3", sort=False)
        ctrls = ["d_log_y_pc_l1", "d_log_y_pc_l2", lag_rev_ctrl, "gfa_tax_sd_l1", "gfa_spend_sd_l1"]
        out_t = {}
        for T in [1, 5, 10]:
            dep = np.zeros(len(dg))
            val = np.ones(len(dg), dtype=bool)
            for h in range(T + 1):
                sh = 100.0 * (gg2[rev_col].shift(-h) - gg2[rev_col].shift(1))
                val &= sh.notna().to_numpy()
                dep += disc_gr[h] * sh.fillna(0.0).to_numpy()
            dg["_dep"] = np.where(val, dep, np.nan)
            dg["_brk_irl"] = gg2["irl_2015_level"].shift(-T) - gg2["irl_2015_level"].shift(1)
            wdf = dg[dg["year"].between(1990, 2019) & ((dg["year"] + T) <= 2019)]
            f = _fit_direct_dep(wdf, "_dep", ["gfa_tax_sd", "gfa_spend_sd"], "gfa_tax_sd", ctrls, bw=T + 1, n_boot=1999, seed=seed0 + T)
            if f:
                out_t[str(T)] = {
                    "n_obs": f["n_obs"], "n_countries": f["n_countries"],
                    "D_cum": round(f["beta"], 3), "se_cl": round(f["se_cl"], 3), "se_cr2": round(f["se_cr2"], 3),
                    "ci90_webb": [round(x, 3) for x in f["ci90_webb"]],
                    "p_webb": round(f["p_webb"], 4), "freq_pos_webb": round(f["prob_pos_webb"], 4),
                }
        return out_t

    res_6a = {}
    for gnm, mask in [
        ("global", pd.Series(True, index=gm.index)),
        ("AE", gm["income_group"] == "AE"),
        ("EM", gm["income_group"] == "EM"),
        ("LIC", gm["income_group"] == "LIC"),
        ("non_resource_global", gm["c_rents_mean"].fillna(0.0) < 10.0),
        ("non_resource_EM", (gm["income_group"] == "EM") & (gm["c_rents_mean"].fillna(0.0) < 10.0)),
    ]:
        s = gm[mask]
        res_6a[gnm] = {
            "oecd_global_rs_s13_pure_tax": _direct_DT_gfa(s, "log_grs_tax_pc", "d_grs_tax_l1", 8500 + hash(gnm) % 71),
            "imf_datamapper_total_rev": _direct_DT_gfa(s, "log_imf_rev_pc", "d_imf_rev_l1", 8600 + hash(gnm) % 71),
        }

    # 6B. Formal Pooled AE-vs-EM Interaction Model with Sequential Covariate Controls (T = 10)!
    def _ae_em_sequential(rev_col: str, init_col: str, lag_diff_col: str, seed0: int) -> dict[str, Any]:
        dg = gm[gm["income_group"].isin(["AE", "EM"])].sort_values(["iso3", "year"]).copy()
        gg2 = dg.groupby("iso3", sort=False)
        dep = np.zeros(len(dg)); val = np.ones(len(dg), dtype=bool)
        for h in range(11):
            sh = 100.0 * (gg2[rev_col].shift(-h) - gg2[rev_col].shift(1))
            val &= sh.notna().to_numpy()
            dep += disc_gr[h] * sh.fillna(0.0).to_numpy()
        dg["_dep10"] = np.where(val, dep, np.nan)
        dg["_brk_irl"] = gg2["irl_2015_level"].shift(-10) - gg2["irl_2015_level"].shift(1)
        dg["_is_em"] = (dg["income_group"] == "EM").astype(float)
        dg["_s_x_em"] = dg["gfa_tax_sd"] * dg["_is_em"]

        # Standardize moderator covariates on the valid T=10 AE+EM sample so main & EM effects stay centered!
        base_ctrls = ["d_log_y_pc_l1", "d_log_y_pc_l2", lag_diff_col, "gfa_tax_sd_l1", "gfa_spend_sd_l1", "_brk_irl"]
        cov_defs = [
            ("init_tax_ratio", init_col),
            ("wgi_gov_eff", "c_goveff_mean"),
            ("gdp_growth_l1", "d_log_y_pc_l1"),
            ("log_gdp_pc_l1", "log_y_pc_l1"),
            ("resource_rents", "c_rents_mean"),
            ("self_emp_informality", "c_selfemp_mean"),
            ("deficit_share_mix", "c_b2_frac"),
            ("hike_share_mix", "c_hike_frac"),
        ]
        # Build matched non-missing sample across ALL moderators so every step compares identical observations!
        req_cols = ["_dep10", "gfa_tax_sd", "_s_x_em", "gfa_spend_sd"] + base_ctrls + [c for _, c in cov_defs]
        win = dg["year"].between(1990, 2009) & dg[req_cols].notna().all(axis=1)
        sub_all = dg[win].copy()
        for nm_c, col_c in cov_defs:
            mu = float(sub_all[col_c].mean())
            sd = max(float(sub_all[col_c].std()), 1e-6)
            sub_all[f"_z_{nm_c}"] = (sub_all[col_c] - mu) / sd
            sub_all[f"_s_x_{nm_c}"] = sub_all["gfa_tax_sd"] * sub_all[f"_z_{nm_c}"]

        steps_def = [
            ("1_raw_EM_gap", []),
            ("2_plus_initial_tax_ratio", ["init_tax_ratio"]),
            ("3_plus_governance", ["init_tax_ratio", "wgi_gov_eff"]),
            ("4_plus_growth_and_income", ["init_tax_ratio", "wgi_gov_eff", "gdp_growth_l1", "log_gdp_pc_l1"]),
            ("5_plus_resource_rents", ["init_tax_ratio", "wgi_gov_eff", "gdp_growth_l1", "log_gdp_pc_l1", "resource_rents"]),
            ("6_plus_informality", ["init_tax_ratio", "wgi_gov_eff", "gdp_growth_l1", "log_gdp_pc_l1", "resource_rents", "self_emp_informality"]),
            ("7_plus_reform_mix_full", ["init_tax_ratio", "wgi_gov_eff", "gdp_growth_l1", "log_gdp_pc_l1", "resource_rents", "self_emp_informality", "deficit_share_mix", "hike_share_mix"]),
        ]
        out_steps = {}
        for si, (snm, mods) in enumerate(steps_def):
            inter_cols = [f"_s_x_{m}" for m in mods]
            # Include time-varying level terms for time-varying moderators (init_tax_ratio, log_gdp_pc_l1)
            lvl_cols = [f"_z_{m}" for m in mods if m in ("init_tax_ratio", "log_gdp_pc_l1")]
            shocks_cur = ["_s_x_em", "gfa_tax_sd", "gfa_spend_sd"] + inter_cols
            ctrls_cur = base_ctrls + lvl_cols
            f_em = _fit_direct_dep(sub_all, "_dep10", shocks_cur, "_s_x_em", ctrls_cur, bw=11, n_boot=1999, seed=seed0 + si, add_breaks=False)
            f_ae = _fit_direct_dep(sub_all, "_dep10", shocks_cur, "gfa_tax_sd", ctrls_cur, bw=11, n_boot=999, seed=seed0 + 20 + si, add_breaks=False)
            rec = {
                "n_obs": f_em["n_obs"], "n_countries": f_em["n_countries"],
                "em_minus_ae_gap": round(f_em["beta"], 3),
                "se_gap_cl": round(f_em["se_cl"], 3),
                "se_gap_cr2": round(f_em["se_cr2"], 3),
                "p_gap_webb": round(f_em["p_webb"], 4),
                "ae_baseline_at_mean": round(f_ae["beta"], 3),
            }
            if mods:
                # Also record the coefficient on the most recently added moderator interaction!
                last_m = mods[-1]
                fm = _fit_direct_dep(sub_all, "_dep10", shocks_cur, f"_s_x_{last_m}", ctrls_cur, bw=11, n_boot=999, seed=seed0 + 40 + si, add_breaks=False)
                rec[f"coef_s_x_{last_m}"] = round(fm["beta"], 3)
                rec[f"p_webb_s_x_{last_m}"] = round(fm["p_webb"], 4)
            out_steps[snm] = rec
        return {
            "n_obs_matched": int(len(sub_all)),
            "n_countries_AE": int(sub_all.loc[sub_all["income_group"] == "AE", "iso3"].nunique()),
            "n_countries_EM": int(sub_all.loc[sub_all["income_group"] == "EM", "iso3"].nunique()),
            "steps": out_steps,
        }

    res_6b = {
        "oecd_global_rs_s13_pure_tax": _ae_em_sequential("log_grs_tax_pc", "grs_tax_l1", "d_grs_tax_l1", 8700),
        "imf_datamapper_total_rev": _ae_em_sequential("log_imf_rev_pc", "imf_rev_l1", "d_imf_rev_l1", 8750),
    }

    # 6C. Continuous Nonlinear Response across Initial Tax-to-GDP (Quadratic + Natural Cubic Spline!)
    def _continuous_spline_nonlin(rev_col: str, init_col: str, lag_diff_col: str, knots: tuple[float, float, float]) -> dict[str, Any]:
        dg = gm.sort_values(["iso3", "year"]).copy()
        gg2 = dg.groupby("iso3", sort=False)
        dep = np.zeros(len(dg)); val = np.ones(len(dg), dtype=bool)
        for h in range(11):
            sh = 100.0 * (gg2[rev_col].shift(-h) - gg2[rev_col].shift(1))
            val &= sh.notna().to_numpy()
            dep += disc_gr[h] * sh.fillna(0.0).to_numpy()
        dg["_dep10"] = np.where(val, dep, np.nan)
        dg["_brk_irl"] = gg2["irl_2015_level"].shift(-10) - gg2["irl_2015_level"].shift(1)
        ctrls = ["d_log_y_pc_l1", "d_log_y_pc_l2", lag_diff_col, "gfa_tax_sd_l1", "gfa_spend_sd_l1", "_brk_irl"]
        sub = dg[dg["year"].between(1990, 2009)][["iso3", "year", "_dep10", "gfa_tax_sd", "gfa_spend_sd", init_col] + ctrls].dropna().copy()
        tau_c = sub[init_col].to_numpy(float)
        s_vec = sub["gfa_tax_sd"].to_numpy(float)

        # (1) Linear + Quadratic interaction: beta(tau) = b0 + b1*(tau-25) + b2*(tau-25)^2
        t0 = 25.0
        sub["_t_lin"] = (tau_c - t0) / 10.0
        sub["_t_sq"] = ((tau_c - t0) / 10.0) ** 2
        sub["_s_lin"] = s_vec * sub["_t_lin"]
        sub["_s_sq"] = s_vec * sub["_t_sq"]
        reg_q = ["gfa_tax_sd", "_s_lin", "_s_sq", "_t_lin", "_t_sq", "gfa_spend_sd"] + ctrls
        dm_q = _demean_twoway(sub, ["_dep10"] + reg_q)
        yq, Xq = dm_q["_dep10"].to_numpy(float), dm_q[reg_q].to_numpy(float)
        ent_q = sub["iso3"].to_numpy()
        XtX_q = np.linalg.pinv(Xq.T @ Xq, rcond=1e-10)
        bq = XtX_q @ (Xq.T @ yq)
        eq = yq - Xq @ bq
        # Cluster covariance on (b0, b1, b2)
        u_e = np.unique(ent_q); Gq = len(u_e)
        Sq = np.zeros((Gq, Xq.shape[1]))
        for gi, ev in enumerate(u_e):
            Sq[gi] = (Xq[ent_q == ev] * eq[ent_q == ev, None]).sum(axis=0)
        dof_q = (Gq / max(Gq - 1, 1)) * ((len(yq) - 1) / max(len(yq) - Xq.shape[1], 1))
        V_q = dof_q * (XtX_q @ (Sq.T @ Sq) @ XtX_q)
        # Joint Wald test of nonlinearity H0: b1 = b2 = 0 (constant response across initial tau)
        b_nl = bq[1:3]; V_nl = V_q[1:3, 1:3]
        wald_q = float(b_nl @ np.linalg.pinv(V_nl) @ b_nl)
        p_wald_q = float(1.0 - stats.chi2.cdf(wald_q, df=2))
        # Linear slope-only p-value
        p_lin_q = float(2.0 * (1.0 - stats.t.cdf(abs(bq[1]) / np.sqrt(max(V_q[1, 1], 1e-12)), df=Gq - 1)))

        # (2) Restricted natural cubic spline with 3 knots (k1, k2, k3):
        #     h_1(t) = t,  h_2(t) = ((t - k1)_+^3 - (t - k3)_+^3*(k3-k1)/(k3-k2) + ... ) standard Harrell RCS!
        k1, k2, k3 = knots
        def _rcs_basis(t_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            b1 = (t_arr - k2) / 10.0
            d1 = np.maximum(t_arr - k1, 0.0) ** 3
            d2 = np.maximum(t_arr - k2, 0.0) ** 3
            d3 = np.maximum(t_arr - k3, 0.0) ** 3
            b2 = (d1 - d2 * (k3 - k1) / (k3 - k2) + d3 * (k2 - k1) / (k3 - k2)) / ((k3 - k1) ** 2 * 10.0)
            return b1, b2

        r1, r2 = _rcs_basis(tau_c)
        sub["_r1"], sub["_r2"] = r1, r2
        sub["_s_r1"], sub["_s_r2"] = s_vec * r1, s_vec * r2
        reg_sp = ["gfa_tax_sd", "_s_r1", "_s_r2", "_r1", "_r2", "gfa_spend_sd"] + ctrls
        dm_s = _demean_twoway(sub, ["_dep10"] + reg_sp)
        ys, Xs = dm_s["_dep10"].to_numpy(float), dm_s[reg_sp].to_numpy(float)
        XtX_s = np.linalg.pinv(Xs.T @ Xs, rcond=1e-10)
        bs = XtX_s @ (Xs.T @ ys)
        es = ys - Xs @ bs
        Ss = np.zeros((Gq, Xs.shape[1]))
        for gi, ev in enumerate(u_e):
            Ss[gi] = (Xs[ent_q == ev] * es[ent_q == ev, None]).sum(axis=0)
        dof_s = (Gq / max(Gq - 1, 1)) * ((len(ys) - 1) / max(len(ys) - Xs.shape[1], 1))
        V_s = dof_s * (XtX_s @ (Ss.T @ Ss) @ XtX_s)
        wald_sp = float(bs[1:3] @ np.linalg.pinv(V_s[1:3, 1:3]) @ bs[1:3])
        p_wald_sp = float(1.0 - stats.chi2.cdf(wald_sp, df=2))

        grid_tau = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0]
        curve_quad, curve_spline = [], []
        t_crit = float(stats.t.ppf(0.95, df=max(Gq - 1, 1)))
        for tv in grid_tau:
            vq = np.array([1.0, (tv - t0) / 10.0, ((tv - t0) / 10.0) ** 2])
            est_q = float(vq @ bq[:3])
            se_q = float(np.sqrt(max(vq @ V_q[:3, :3] @ vq, 1e-12)))
            curve_quad.append({"tau_init_pct": tv, "D10": round(est_q, 3), "se_cl": round(se_q, 3), "ci90": [round(est_q - t_crit * se_q, 3), round(est_q + t_crit * se_q, 3)]})

            rb1, rb2 = _rcs_basis(np.array([tv]))
            vs = np.array([1.0, float(rb1[0]), float(rb2[0])])
            est_s = float(vs @ bs[:3])
            se_s = float(np.sqrt(max(vs @ V_s[:3, :3] @ vs, 1e-12)))
            curve_spline.append({"tau_init_pct": tv, "D10": round(est_s, 3), "se_cl": round(se_s, 3), "ci90": [round(est_s - t_crit * se_s, 3), round(est_s + t_crit * se_s, 3)]})

        return {
            "n_obs": int(len(sub)), "n_countries": int(Gq),
            "tau_init_quantiles_10_50_90": [round(float(np.quantile(tau_c, q)), 1) for q in (0.10, 0.50, 0.90)],
            "quadratic_joint_nonlin_wald": round(wald_q, 3),
            "quadratic_joint_nonlin_p": round(p_wald_q, 4),
            "quadratic_slope_at_25_per_10pp": round(float(bq[1]), 3),
            "quadratic_slope_p": round(p_lin_q, 4),
            "spline_knots_pct": list(knots),
            "spline_joint_nonlin_wald": round(wald_sp, 3),
            "spline_joint_nonlin_p": round(p_wald_sp, 4),
            "curve_quadratic": curve_quad,
            "curve_natural_cubic_spline": curve_spline,
        }

    res_6c = {
        "oecd_global_rs_s13_pure_tax": _continuous_spline_nonlin("log_grs_tax_pc", "grs_tax_l1", "d_grs_tax_l1", (15.0, 25.0, 35.0)),
        "imf_datamapper_total_rev": _continuous_spline_nonlin("log_imf_rev_pc", "imf_rev_l1", "d_imf_rev_l1", (18.0, 28.0, 42.0)),
    }

    # 6D. Stratified Random Validation Audit of N = 120 IMF GFA Source Quotes (AE/EM/LIC x hike/cut x b2/b3)
    aud_pool = cur[is_exog & (cur["tx_exog"].abs() > 0)].copy()
    aud_pool["ig"] = np.where(aud_pool["ae"] == 1, "AE", np.where(aud_pool["em"] == 1, "EM", "LIC"))
    aud_pool["dir_code"] = np.where(aud_pool["tx_exog"] > 0, "hike", "cut")
    aud_pool["b2_flag"] = has_b2.loc[aud_pool.index].astype(int)
    rng_a = np.random.default_rng(2026)
    sampled_parts = []
    for ig in ("AE", "EM", "LIC"):
        sub_ig = aud_pool[aud_pool["ig"] == ig]
        # Target 40 per income group, proportional across hike/cut with min 8 cuts if available
        hikes = sub_ig[sub_ig["dir_code"] == "hike"]
        cuts = sub_ig[sub_ig["dir_code"] == "cut"]
        n_c = min(len(cuts), 12)
        n_h = min(len(hikes), 40 - n_c)
        if n_c > 0:
            sampled_parts.append(cuts.iloc[rng_a.choice(len(cuts), size=n_c, replace=False)])
        if n_h > 0:
            sampled_parts.append(hikes.iloc[rng_a.choice(len(hikes), size=n_h, replace=False)])
    audit_df = pd.concat(sampled_parts, ignore_index=True)

    hike_re = re.compile(r"\b(increas|rais|hike|hiken|higher|new tax|introduc|surcharg|broaden|tighten|impos|levy|abolish.*exempt|remov.*exempt|eliminat.*deduct|windfall|solidarity)\w*", re.I)
    cut_re = re.compile(r"\b(cut|reduc|lower|exempt|rebat|relief|credit|deduct|abolish.*tax|scrap|holiday|concession|incentiv|slash|eas)\w*", re.I)
    vat_re = re.compile(r"\b(vat|value[- ]added|gst|sales tax|consumption tax|indirect tax)\b", re.I)
    pit_re = re.compile(r"\b(personal income|income tax|pit|payroll|social security|wage tax)\b", re.I)
    cit_re = re.compile(r"\b(corporate|cit|profit tax|business tax|company tax)\b", re.I)
    exc_re = re.compile(r"\b(excise|fuel|tobacco|alcohol|customs|tariff|import dut|carbon|energy tax)\b", re.I)
    prop_re = re.compile(r"\b(property|real estate|wealth|land tax|stamp dut|inheritance)\b", re.I)
    def_re = re.compile(r"\b(deficit|debt|consolidat|austerit|imf|fiscal gap|shortfall|revenue mobiliz|stabiliz|adjust)\w*", re.I)

    stats_by_ig = {}
    dir_match_all = 0
    dir_mixed_all = 0
    dir_mismatch_all = 0
    mot_b2_match = 0
    mot_b2_tot = 0
    sample_records = []
    for _, row in audit_df.iterrows():
        txt = " ".join(str(row.get(c, "") or "") for c in ("intensity_tax_quote", "tax_spending_measures_list", "relevant_fiscal_text", "motivation_quote"))
        has_h = bool(hike_re.search(txt))
        has_c = bool(cut_re.search(txt))
        coded_hike = row["dir_code"] == "hike"
        if (coded_hike and has_h and not has_c) or ((not coded_hike) and has_c and not has_h):
            verdict = "clear_match"
            dir_match_all += 1
        elif has_h and has_c:
            verdict = "mixed_package"
            dir_mixed_all += 1
        elif (coded_hike and has_h) or ((not coded_hike) and has_c):
            verdict = "clear_match"
            dir_match_all += 1
        else:
            verdict = "unconfirmed_or_mismatch"
            dir_mismatch_all += 1

        if row["b2_flag"] == 1:
            mot_b2_tot += 1
            if def_re.search(txt):
                mot_b2_match += 1

        ig = row["ig"]
        st = stats_by_ig.setdefault(ig, {"n": 0, "clear_match": 0, "mixed_package": 0, "unconfirmed": 0, "vat": 0, "pit": 0, "cit": 0, "excise_tariff": 0, "property": 0})
        st["n"] += 1
        st["clear_match" if verdict == "clear_match" else ("mixed_package" if verdict == "mixed_package" else "unconfirmed")] += 1
        st["vat"] += int(bool(vat_re.search(txt)))
        st["pit"] += int(bool(pit_re.search(txt)))
        st["cit"] += int(bool(cit_re.search(txt)))
        st["excise_tariff"] += int(bool(exc_re.search(txt)))
        st["property"] += int(bool(prop_re.search(txt)))
        if len(sample_records) < 12:
            sample_records.append({
                "iso3": str(row["iso3"]), "year": int(row["year"]), "ig": ig,
                "coded_dir": row["dir_code"], "tx_exog": float(row["tx_exog"]),
                "confidence": float(row["confidence_score"]) if pd.notna(row["confidence_score"]) else None,
                "verdict": verdict,
                "quote_excerpt": str(row.get("intensity_tax_quote") or row.get("tax_spending_measures_list") or "")[:180],
            })

    res_6d = {
        "n_audited_random_stratified": int(len(audit_df)),
        "direction_clear_match_n": int(dir_match_all),
        "direction_mixed_package_n": int(dir_mixed_all),
        "direction_unconfirmed_n": int(dir_mismatch_all),
        "direction_consistent_or_mixed_pct": round(100.0 * (dir_match_all + dir_mixed_all) / max(len(audit_df), 1), 1),
        "bucket2_deficit_lexical_concordance_pct": round(100.0 * mot_b2_match / max(mot_b2_tot, 1), 1),
        "by_income_group_composition": stats_by_ig,
        "sample_audited_quotes": sample_records,
    }

    return {
        "oecd_global_rs_overlap_summary": {
            "n_countries_grs_s13_total": int(grs_piv["iso3"].nunique()),
            "n_countries_overlap_with_gfa": int(gm.loc[gm["grs_tax_gdp"].notna(), "iso3"].nunique()),
            "n_AE_overlap": int(gm.loc[(gm["income_group"] == "AE") & gm["grs_tax_gdp"].notna(), "iso3"].nunique()),
            "n_EM_overlap": int(gm.loc[(gm["income_group"] == "EM") & gm["grs_tax_gdp"].notna(), "iso3"].nunique()),
            "n_LIC_overlap": int(gm.loc[(gm["income_group"] == "LIC") & gm["grs_tax_gdp"].notna(), "iso3"].nunique()),
        },
        "6a_harmonized_s13_vs_imf_by_group": res_6a,
        "6b_pooled_AE_vs_EM_sequential_controls": res_6b,
        "6c_continuous_nonlinear_initial_tax": res_6c,
        "6d_stratified_120_quote_audit": res_6d,
    }


def run_all_phase3(repo_root: Path) -> dict[str, Any]:
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    core16 = prepare_lp_controls(pd.read_csv(proc_dir / "causal_panel_16.csv"))
    oecd38 = prepare_lp_controls(pd.read_csv(proc_dir / "oecd_macro_panel.csv"))
    adler16, adler17 = _build_adler_oecd_panels(raw_dir, core16, oecd38)

    out = {
        "analysis_2a_weo_forecasts": run_analysis_2a_weo_forecasts(core16, adler16, adler17, raw_dir),
        "analysis_4_vat_waterfall": run_analysis_4_vat_waterfall(core16, oecd38, raw_dir),
        "analysis_6_global_harmonized": run_analysis_6_global_harmonized(oecd38, raw_dir),
    }
    res_path = repo_root / "results" / "jpube_phase3_identification.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Phase III results to {res_path}")
    return out
