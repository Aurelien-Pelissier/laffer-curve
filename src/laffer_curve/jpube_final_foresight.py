"""Priority 2 Final JPubE Analysis: Fiscal Foresight Timing & Propagation into Structural Models.

Part A — Information Timing, Announcement-vs-Implementation Forecasts & Balance:
  1. Recovers exact announcement years for every AFG plan directly from raw
     NewComponents1978-2014_final.xlsx (mapping a_t in year t back to its earliest
     announcement year t_ann <= t via a_{t-k, t}), constructing strictly PRE-ANNOUNCEMENT
     WEO forecasts (Fall of t_ann - 1, using MFPD h = 1..5) alongside pre-implementation
     WEO forecasts (Fall of t - 1).
  2. Compares progressive forecast-control LPs across:
       - All implemented shocks (u_t + a_t) with pre-implementation forecasts
       - All implemented shocks (u_t + a_t) with strictly pre-announcement forecasts
       - Unanticipated-only shocks u_t (where Fall-(t-1) WEO is strictly pre-announcement!)
       - Previously announced a_t vs. newly announced plans (u_t + f_t)
  3. Tests whether real-time IMF WEO forecast revisions around reform announcements
     (Fall_t - Spring_t and Fall_t - Fall_{t-1} for target years t and t+1) incorporate
     announced tax measures f_t and unanticipated shocks u_t.
  4. Audits propensity-score overlap, common-support share, Kish effective sample size N_eff,
     and pre- vs. post-IPTW covariate balance (standardized mean differences).
  5. Computes forecast-adjusted exact revenue accounting decomposition (Delta log R =
     Delta log tau + Delta log Y at T = 1, 5, 10).

Part B — Four Directly Comparable Nested Cut-Bayes Structural Models (A, B, C, D + C_unantic):
  Re-estimates full 35-dimensional joint LP impulse responses (tau, K, A, H, L) x 7 horizons
  and Ledoit-Wolf empirical 35x35 covariances for:
    - Model A: Original full-sample AFG-16 augmented (1978-2014)
    - Model B: Original augmented controls restricted to forecast-matched sample (1990-2014)
    - Model C: Real-time WEO forecast-adjusted responses on matched 1990-2014 sample
    - Model D: WEO forecast- AND fiscal-stress-adjusted responses on matched 1990-2014 sample
    - Model C_unantic: Forecast-adjusted unanticipated-only (u_t) on matched 1990-2014 sample
  Fits nested cut-Bayes NUTS models for each (4 chains, K=32 outer draws, Rhat & 0 divergences)
  and reports 10-yr mediated kernels, 30-yr Laffer curves, LP partial-ID bounds, and 16-country
  marginal revenue classifications (both parametric and over continuation box K).
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from .data import CORE_16
from .econometric_audits import WEBB_WEIGHTS, _compute_panel_D_T, _fit_panel_lp_single, webb_wild_cluster_pvalue
from .foundational_audits import AUG_CTRLS, _dphi_tilde_quad, _simulate_factor_irf_np
from .jpube_phase1 import _fit_direct_dep, cr2_bell_mccaffrey
from .jpube_phase3 import MFPD_NAME_TO_ISO3, _load_weo_mfpd_core
from .jpube_phase4 import _solve_lp_bounds_single, _toeplitz_lower
from .local_projections import (
    _demean_twoway,
    _ols_with_dk_and_cluster,
    compute_joint_irf_covariance,
    prepare_lp_controls,
    run_panel_lp,
)
from .theory import exact_dinkelbach_continuation_bounds


def _load_weo_full_vintages(raw_dir: Path) -> pd.DataFrame:
    """Load full MFPD WEO vintages (Rounds 1=Spring, 2=Fall; horizons h=0..5) for Core-16."""
    mf = pd.read_excel(raw_dir / "imf_weo_mfpd_forecasts.xlsx", sheet_name=0)
    mf["iso3"] = mf["country"].map(MFPD_NAME_TO_ISO3)
    mf = mf[mf["iso3"].isin(CORE_16)].copy()
    mf["year"] = mf["year"].astype(int)
    mf["target_year"] = mf["target_year"].astype(int)
    mf["Round"] = mf["Round"].astype(int)
    mf["h"] = mf["h"].astype(int)
    return mf


def _recover_afg_announcement_years(raw_dir: Path) -> pd.DataFrame:
    """Recover exact earliest announcement year t_ann for every Core-16 country-year's
    implemented tax measure directly from raw AFG NewComponents1978-2014_final.xlsx.

    If u_t != 0 and a_t == 0: t_ann = t (newly announced & implemented in year t).
    If a_t != 0: match back to earliest year t - k (k in 1..5) where a_{t-k, t} was
    nonzero in the same direction (or earliest nonzero plan start). For mixed rows
    with both u_t and a_t, record both the weighted announcement lag and earliest t_ann.
    """
    xlsx = raw_dir / "afg2019" / "NewComponents1978-2014_final.xlsx"
    g = pd.read_excel(xlsx, sheet_name="GDP", header=None)
    sub = g.iloc[2:].copy()
    df = pd.DataFrame({
        "iso3": sub.iloc[:, 0].astype(str).str.strip(),
        "year": pd.to_numeric(sub.iloc[:, 1], errors="coerce"),
        "u_t": pd.to_numeric(sub.iloc[:, 100], errors="coerce").fillna(0.0),
        "a_t": pd.to_numeric(sub.iloc[:, 101], errors="coerce").fillna(0.0),
        "a1": pd.to_numeric(sub.iloc[:, 102], errors="coerce").fillna(0.0),
        "a2": pd.to_numeric(sub.iloc[:, 103], errors="coerce").fillna(0.0),
        "a3": pd.to_numeric(sub.iloc[:, 104], errors="coerce").fillna(0.0),
        "a4": pd.to_numeric(sub.iloc[:, 105], errors="coerce").fillna(0.0),
        "a5": pd.to_numeric(sub.iloc[:, 106], errors="coerce").fillna(0.0),
    })
    df = df[df["iso3"].isin(CORE_16) & df["year"].notna()].copy()
    df["year"] = df["year"].astype(int)
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)

    ann_years = []
    ann_lags = []
    for iso, grp in df.groupby("iso3", sort=False):
        by_y = {int(r["year"]): r for _, r in grp.iterrows()}
        for _, r in grp.iterrows():
            y = int(r["year"])
            u, a = float(r["u_t"]), float(r["a_t"])
            if abs(a) > 1e-6:
                # Trace backwards k = 5, 4, 3, 2, 1 to find the earliest year announcing a leg targeting year y
                earliest = y
                for k in (5, 4, 3, 2, 1):
                    prev = by_y.get(y - k)
                    if prev is not None and abs(float(prev[f"a{k}"])) > 1e-6:
                        earliest = y - k
                        break
                t_ann = earliest if earliest < y else y - 1
            else:
                t_ann = y
            ann_years.append(t_ann)
            ann_lags.append(y - t_ann)
    df["t_ann"] = ann_years
    df["ann_lag"] = ann_lags
    return df[["iso3", "year", "t_ann", "ann_lag"]]


def _attach_pre_announcement_weo(
    core_w: pd.DataFrame, mf: pd.DataFrame, ann_df: pd.DataFrame
) -> pd.DataFrame:
    """Attach strictly PRE-ANNOUNCEMENT Fall WEO forecasts (origin = t_ann - 1, target = year t,
    so horizon h_ann = min(year - (t_ann - 1), 5)) alongside pre-implementation forecasts."""
    d = core_w.merge(ann_df, on=["iso3", "year"], how="left")
    d["t_ann"] = d["t_ann"].fillna(d["year"]).astype(int)
    d["ann_lag"] = d["ann_lag"].fillna(0).astype(int)

    # Index MFPD by (iso3, origin_year, target_year) preferring Fall (Round=2) over Spring (Round=1)
    mf_s = mf.sort_values(["iso3", "year", "target_year", "Round"], ascending=[True, True, True, False])
    mf_s = mf_s.drop_duplicates(["iso3", "year", "target_year"], keep="first")
    lookup = {
        (str(r["iso3"]), int(r["year"]), int(r["target_year"])): (
            float(r["Fngdp_rpch"]) if pd.notna(r["Fngdp_rpch"]) else np.nan,
            float(r["Fpcpi_pch"]) if pd.notna(r["Fpcpi_pch"]) else np.nan,
            float(r["Fbca_gdp"]) if pd.notna(r["Fbca_gdp"]) else np.nan,
        )
        for _, r in mf_s.iterrows()
    }

    fg_t, fg_t1, fc_t, fb_t = [], [], [], []
    n_pre_ann_shifted = 0
    for _, r in d.iterrows():
        iso = str(r["iso3"])
        y = int(r["year"])
        t_ann = int(r["t_ann"])
        orig = max(t_ann - 1, y - 5)  # MFPD horizon max = 5
        # Try strictly pre-announcement origin (t_ann - 1), falling back gracefully toward y - 1 only if pre-1990 missing
        val_t = (np.nan, np.nan, np.nan)
        used_orig = orig
        for cand_orig in range(orig, y):
            v = lookup.get((iso, cand_orig, y))
            if v is not None and np.isfinite(v[0]):
                val_t = v
                used_orig = cand_orig
                break
        if used_orig < y - 1:
            n_pre_ann_shifted += 1
        # Target year y+1 from same pre-announcement origin (capped at h <= 5)
        v1 = lookup.get((iso, used_orig, min(y + 1, used_orig + 5)))
        fg_t.append(val_t[0])
        fc_t.append(val_t[1])
        fb_t.append(val_t[2])
        fg_t1.append(v1[0] if (v1 is not None and np.isfinite(v1[0])) else np.nan)

    d["weo_preann_gdp_t"] = fg_t
    d["weo_preann_gdp_t1"] = fg_t1
    d["weo_preann_cpi_t"] = fc_t
    d["weo_preann_cab_t"] = fb_t
    d.attrs["n_pre_ann_shifted"] = n_pre_ann_shifted
    return d


def run_part_a_foresight_timing(
    core16: pd.DataFrame, raw_dir: Path
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Part A: Announcement-vs-implementation forecast timing, unanticipated-only checks,
    WEO forecast-revision incorporation test, IPTW balance/overlap, and forecast-adjusted accounting."""
    print("[Priority 2 - Part A] Running fiscal-foresight timing, announcement revisions, balance & accounting...")
    mf = _load_weo_full_vintages(raw_dir)
    weo = _load_weo_mfpd_core(raw_dir)
    ann = _recover_afg_announcement_years(raw_dir)

    d = core16.merge(weo, on=["iso3", "year"], how="left")
    d = _attach_pre_announcement_weo(d, mf, ann)
    d = d.sort_values(["iso3", "year"]).reset_index(drop=True)
    g = d.groupby("iso3", sort=False)
    d["d3_tax_pre"] = g["tax_total"].shift(1) - g["tax_total"].shift(4)
    d["d3_rev_pre"] = 100.0 * (g["log_rev_pc"].shift(1) - g["log_rev_pc"].shift(4))
    d["d3_debt_pre"] = g["debt_gdp"].shift(1) - g["debt_gdp"].shift(4)
    d["gov_int_gdp_l1"] = g["gov_int_gdp"].shift(1)
    d["gov_pb_gdp_l1"] = g["gov_pb_gdp"].shift(1)

    f_imp_ctrls = ["weo_f_gdp_t", "weo_f_gdp_t1", "weo_f_cpi_t", "weo_f_cab_t"]
    f_ann_ctrls = ["weo_preann_gdp_t", "weo_preann_gdp_t1", "weo_preann_cpi_t", "weo_preann_cab_t"]
    stress_ctrls = ["d3_tax_pre", "d3_rev_pre", "d3_debt_pre", "gov_int_gdp_l1", "gov_pb_gdp_l1"]

    # Common matched 1990-2014 sample requiring all pre-imp, pre-ann, and stress controls
    req_all = (
        ["afg_tax_total_imp", "afg_tax_total_u", "afg_tax_total_a", "afg_tax_total_fut", "afg_spend_total_imp"]
        + AUG_CTRLS + f_imp_ctrls + f_ann_ctrls + stress_ctrls
    )
    m_mask = d["year"].between(1990, 2014) & d[req_all].notna().all(axis=1)
    matched_idx = d.index[m_mask]
    d_m = d.copy()
    # Keep outcomes through 2019 intact while masking shocks outside matched 1990-2014 rows
    for sc in ("afg_tax_total_imp", "afg_tax_total_u", "afg_tax_total_a", "afg_tax_total_plan"):
        if sc in d_m.columns:
            d_m.loc[~d_m.index.isin(matched_idx) & d_m["year"].between(1990, 2014), sc] = np.nan

    # Count timing breakdown inside 1990-2014 matched sample
    sub_m = d.loc[matched_idx]
    n_tot_nz = int((sub_m["afg_tax_total_imp"].abs() > 1e-6).sum())
    n_u_nz = int((sub_m["afg_tax_total_u"].abs() > 1e-6).sum())
    n_a_nz = int((sub_m["afg_tax_total_a"].abs() > 1e-6).sum())
    n_shifted = int((sub_m["ann_lag"] > 0).sum())

    # 1. Compare (i) Baseline matched, (ii) Pre-implementation WEO, (iii) Strictly Pre-announcement WEO,
    #    (iv) Pre-announcement WEO + stress, (v) Unanticipated-only u_t (baseline vs +WEO vs +WEO+stress),
    #    (vi) Previously announced a_t vs newly announced plan (u_t + fut)!
    def _eval_spec(shock_cols: list[str], target: str, ctrls: list[str], seed0: int) -> dict[str, Any]:
        dt = _compute_panel_D_T(
            d_m, shock_cols, target, ctrls,
            shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019,
            n_boot=1499, seed=seed0,
        )
        gdp_r, tau_r = {}, {}
        for h in (1, 5, 10):
            fg = _fit_panel_lp_single(
                d_m, "log_y_pc", shock_cols, target, h, 100.0, ctrls,
                shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019,
            )
            ft = _fit_panel_lp_single(
                d_m, "tax_total", shock_cols, target, h, 1.0, ctrls,
                shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019,
            )
            if fg:
                wb = webb_wild_cluster_pvalue(fg["beta"], fg["se_cl"], fg["ent"], fg["infl"], fg["infl_r"], n_boot=999, seed=seed0 + h)
                gdp_r[str(h)] = {"beta": round(fg["beta"], 3), "se_cl": round(fg["se_cl"], 3), "p_webb": round(wb["p_webb_wcr"], 4)}
            if ft:
                tau_r[str(h)] = {"beta": round(ft["beta"], 3), "se_cl": round(ft["se_cl"], 3)}
        return {
            "gdp": gdp_r,
            "tax_gdp": tau_r,
            "D_T": {
                str(T): {
                    "est": round(float(dt[str(T)]["D_cum_pct_rev0"]), 3),
                    "ci90_webb": [round(float(x), 3) for x in dt[str(T)]["ci90_webb_cum"]],
                    "p_webb": round(float(dt[str(T)]["p_val_webb_wcr"]), 4),
                }
                for T in (1, 5, 10) if str(T) in dt
            },
        }

    sh_imp = ["afg_tax_total_imp", "afg_spend_total_imp"]
    sh_ua = ["afg_tax_total_u", "afg_tax_total_a", "afg_spend_total_imp"]
    # Newly announced plan = u_t + f_t (controlling for previously announced a_t and spending)
    d_m["afg_tax_newly_ann"] = d_m["afg_tax_total_u"] + d_m["afg_tax_total_fut"]
    sh_new = ["afg_tax_newly_ann", "afg_tax_total_a", "afg_spend_total_imp"]

    timing_comparison = {
        "implemented_baseline_matched": _eval_spec(sh_imp, "afg_tax_total_imp", AUG_CTRLS, 6100),
        "implemented_pre_impl_weo": _eval_spec(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_imp_ctrls, 6110),
        "implemented_pre_impl_weo_plus_stress": _eval_spec(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_imp_ctrls + stress_ctrls, 6115),
        "implemented_pre_ann_weo": _eval_spec(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_ann_ctrls, 6120),
        "implemented_pre_ann_weo_plus_stress": _eval_spec(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_ann_ctrls + stress_ctrls, 6130),
        "unanticipated_u_baseline_matched": _eval_spec(sh_ua, "afg_tax_total_u", AUG_CTRLS, 6140),
        "unanticipated_u_plus_weo": _eval_spec(sh_ua, "afg_tax_total_u", AUG_CTRLS + f_imp_ctrls, 6150),
        "unanticipated_u_plus_weo_stress": _eval_spec(sh_ua, "afg_tax_total_u", AUG_CTRLS + f_imp_ctrls + stress_ctrls, 6160),
        "previously_announced_a_baseline": _eval_spec(sh_ua, "afg_tax_total_a", AUG_CTRLS, 6170),
        "previously_announced_a_pre_impl_weo": _eval_spec(sh_ua, "afg_tax_total_a", AUG_CTRLS + f_imp_ctrls, 6180),
        "previously_announced_a_pre_ann_weo": _eval_spec(sh_ua, "afg_tax_total_a", AUG_CTRLS + f_ann_ctrls, 6190),
        "newly_announced_plan_baseline": _eval_spec(sh_new, "afg_tax_newly_ann", [c for c in AUG_CTRLS if c != "afg_tax_total_fut"], 6200),
        "newly_announced_plan_plus_weo": _eval_spec(sh_new, "afg_tax_newly_ann", [c for c in AUG_CTRLS if c != "afg_tax_total_fut"] + f_imp_ctrls, 6210),
    }

    # 1b. Direct Synchronized Wild-Cluster Bootstrap Contrast Tests (beta_A - beta_B)!
    #     Tests whether adding WEO forecasts (or switching pre-ann vs pre-impl vintages) produces
    #     a statistically significant shift in GDP responses (h=1,5,10) and cumulative revenue D_T (T=1,5,10).
    countries_sorted = sorted(d_m["iso3"].dropna().unique().tolist())
    G_c = len(countries_sorted)
    c_map = {c: i for i, c in enumerate(countries_sorted)}
    disc_10 = (0.96 * np.exp(0.015)) ** np.arange(11, dtype=float)

    def _cluster_infl_vec(fit_obj: dict[str, Any]) -> np.ndarray:
        v = np.zeros(G_c, dtype=float)
        if not fit_obj:
            return v
        ent_f = np.asarray(fit_obj["ent"])
        inf_f = np.asarray(fit_obj["infl"], dtype=float)
        for ci_name in np.unique(ent_f):
            if ci_name in c_map:
                v[c_map[ci_name]] = float(np.sum(inf_f[ent_f == ci_name]))
        return v

    def _contrast_pair(
        shock_cols: list[str], target: str, ctrls_A: list[str], ctrls_B: list[str], seed_c: int,
    ) -> dict[str, Any]:
        rng_c = np.random.default_rng(seed_c)
        W_c = rng_c.choice(WEBB_WEIGHTS, size=(1999, G_c))
        gdp_diff = {}
        for h in (1, 5, 10):
            fA = _fit_panel_lp_single(d_m, "log_y_pc", shock_cols, target, h, 100.0, ctrls_A, shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019)
            fB = _fit_panel_lp_single(d_m, "log_y_pc", shock_cols, target, h, 100.0, ctrls_B, shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019)
            if fA and fB:
                diff = float(fA["beta"] - fB["beta"])
                psi_d = _cluster_infl_vec(fA) - _cluster_infl_vec(fB)
                se_d = float(np.sqrt(np.sum(psi_d ** 2)))
                boot_d = W_c @ psi_d
                p_w = float((1 + np.sum(np.abs(boot_d) >= abs(diff))) / (len(boot_d) + 1))
                p_t = float(2.0 * (1.0 - stats.t.cdf(abs(diff) / max(se_d, 1e-12), df=max(G_c - 1, 1))))
                ci90 = [round(float(np.quantile(diff + boot_d, 0.05)), 3), round(float(np.quantile(diff + boot_d, 0.95)), 3)]
                gdp_diff[str(h)] = {
                    "est_A": round(float(fA["beta"]), 3),
                    "est_B": round(float(fB["beta"]), 3),
                    "diff_A_minus_B": round(diff, 3),
                    "se_cl_diff": round(se_d, 3),
                    "ci90_webb_diff": ci90,
                    "p_webb_diff": round(p_w, 4),
                    "p_t_df15": round(p_t, 4),
                }
        # Cumulative discounted revenue D_T contrast
        psi_rev_diff = np.zeros((G_c, 11), dtype=float)
        b_rev_A = np.zeros(11, dtype=float); b_rev_B = np.zeros(11, dtype=float)
        for h in range(11):
            rA = _fit_panel_lp_single(d_m, "log_rev_pc", shock_cols, target, h, 100.0, ctrls_A, shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019)
            rB = _fit_panel_lp_single(d_m, "log_rev_pc", shock_cols, target, h, 100.0, ctrls_B, shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019)
            if rA and rB:
                b_rev_A[h] = float(rA["beta"]); b_rev_B[h] = float(rB["beta"])
                psi_rev_diff[:, h] = _cluster_infl_vec(rA) - _cluster_infl_vec(rB)
        dt_diff = {}
        for T in (1, 5, 10):
            w_t = disc_10[: T + 1]
            eA = float(w_t @ b_rev_A[: T + 1])
            eB = float(w_t @ b_rev_B[: T + 1])
            diff = eA - eB
            psi_d = psi_rev_diff[:, : T + 1] @ w_t
            se_d = float(np.sqrt(np.sum(psi_d ** 2)))
            boot_d = W_c @ psi_d
            p_w = float((1 + np.sum(np.abs(boot_d) >= abs(diff))) / (len(boot_d) + 1))
            p_t = float(2.0 * (1.0 - stats.t.cdf(abs(diff) / max(se_d, 1e-12), df=max(G_c - 1, 1))))
            ci90 = [round(float(np.quantile(diff + boot_d, 0.05)), 3), round(float(np.quantile(diff + boot_d, 0.95)), 3)]
            dt_diff[str(T)] = {
                "est_A": round(eA, 3),
                "est_B": round(eB, 3),
                "diff_A_minus_B": round(diff, 3),
                "se_cl_diff": round(se_d, 3),
                "ci90_webb_diff": ci90,
                "p_webb_diff": round(p_w, 4),
                "p_t_df15": round(p_t, 4),
            }
        return {"gdp_diff": gdp_diff, "D_T_diff": dt_diff}

    forecast_adjustment_contrasts = {
        "impl_pre_impl_weo_minus_base": _contrast_pair(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_imp_ctrls, AUG_CTRLS, 6401),
        "impl_pre_ann_weo_minus_base": _contrast_pair(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_ann_ctrls, AUG_CTRLS, 6402),
        "impl_pre_impl_minus_pre_ann": _contrast_pair(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_imp_ctrls, AUG_CTRLS + f_ann_ctrls, 6403),
        "impl_pre_impl_stress_minus_base": _contrast_pair(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_imp_ctrls + stress_ctrls, AUG_CTRLS, 6404),
        "impl_pre_ann_stress_minus_base": _contrast_pair(sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_ann_ctrls + stress_ctrls, AUG_CTRLS, 6405),
        "unantic_u_weo_minus_base": _contrast_pair(sh_ua, "afg_tax_total_u", AUG_CTRLS + f_imp_ctrls, AUG_CTRLS, 6406),
        "prev_ann_a_pre_impl_minus_pre_ann": _contrast_pair(sh_ua, "afg_tax_total_a", AUG_CTRLS + f_imp_ctrls, AUG_CTRLS + f_ann_ctrls, 6407),
    }

    # 2. Direct Test of WEO Forecast Revisions Around Reform Announcements!
    #    Do IMF Fall_t - Spring_t (and Fall_t - Fall_{t-1}) forecasts for GDP growth in t and t+1
    #    incorporate unanticipated tax shocks u_t and newly announced future plans f_t?
    mf_piv = mf.pivot_table(index=["iso3", "year", "target_year"], columns="Round", values="Fngdp_rpch", aggfunc="first").reset_index()
    mf_piv.columns.name = None
    # Same-year Spring -> Fall revision for target year t (h=0) and t+1 (h=1)
    rev_t = mf_piv[mf_piv["target_year"] == mf_piv["year"]].copy()
    rev_t["weo_rev_sf_t"] = rev_t[2] - rev_t[1]
    rev_t1 = mf_piv[mf_piv["target_year"] == mf_piv["year"] + 1].copy()
    rev_t1["weo_rev_sf_t1"] = rev_t1[2] - rev_t1[1]
    # Annual Fall_{t} - Fall_{t-1} revision for target year t+1 (h=1 in year t minus h=2 in year t-1)
    f_h1 = mf[(mf["Round"] == 2) & (mf["h"] == 1)][["iso3", "year", "target_year", "Fngdp_rpch"]].rename(columns={"Fngdp_rpch": "f_fall_t_for_t1"})
    f_h2 = mf[(mf["Round"] == 2) & (mf["h"] == 2)][["iso3", "target_year", "Fngdp_rpch"]].rename(columns={"Fngdp_rpch": "f_fall_tm1_for_t1"})
    rev_ff = f_h1.merge(f_h2, on=["iso3", "target_year"], how="inner")
    rev_ff["weo_rev_ff_t1"] = rev_ff["f_fall_t_for_t1"] - rev_ff["f_fall_tm1_for_t1"]

    d_rev = (
        d.merge(rev_t[["iso3", "year", "weo_rev_sf_t"]], on=["iso3", "year"], how="left")
        .merge(rev_t1[["iso3", "year", "weo_rev_sf_t1"]], on=["iso3", "year"], how="left")
        .merge(rev_ff[["iso3", "year", "weo_rev_ff_t1"]], on=["iso3", "year"], how="left")
    )
    forecast_revision_tests = {}
    rev_ctrls = ["d_log_y_pc_l1", "d_tax_total_l1", "debt_gdp_l1", "afg_spend_total_u", "afg_spend_total_a", "afg_spend_total_fut"]
    rev_shocks = ["afg_tax_total_u", "afg_tax_total_a", "afg_tax_total_fut"]
    for rcol, rdesc in [
        ("weo_rev_sf_t", "Fall_t - Spring_t GDP forecast revision for year t"),
        ("weo_rev_sf_t1", "Fall_t - Spring_t GDP forecast revision for year t+1"),
        ("weo_rev_ff_t1", "Fall_t - Fall_{t-1} GDP forecast revision for year t+1"),
    ]:
        wsub = d_rev[d_rev["year"].between(1990, 2014)].copy()
        entry = {"description": rdesc}
        for tsh in rev_shocks:
            fr = _fit_direct_dep(wsub, rcol, rev_shocks, tsh, rev_ctrls, bw=3, n_boot=1999, seed=6300 + hash(rcol + tsh) % 53, add_breaks=False)
            if fr:
                entry[tsh] = {
                    "n_obs": fr["n_obs"],
                    "beta_pp": round(fr["beta"], 3),
                    "se_cr2": round(fr["se_cr2"], 3),
                    "p_cr2": round(fr["p_cr2"], 4),
                    "p_webb": round(fr["p_webb"], 4),
                }
        forecast_revision_tests[rcol] = entry

    # 3. Propensity-Score Overlap, Effective Sample Size (Kish N_eff) & Pre/Post-IPTW Covariate Balance!
    ps_vars = f_imp_ctrls + stress_ctrls
    ps_df = d.loc[matched_idx, ["iso3", "year", "afg_tax_total_imp"] + ps_vars].dropna().copy()
    yt = (ps_df["afg_tax_total_imp"] > 1e-6).astype(float).to_numpy()
    Xps = ps_df[ps_vars].to_numpy(float)
    Xps_z = (Xps - Xps.mean(axis=0)) / np.maximum(Xps.std(axis=0), 1e-6)
    cd = pd.get_dummies(ps_df["iso3"], drop_first=True, dtype=float).to_numpy()
    Zps = np.column_stack([np.ones(len(ps_df)), Xps_z, cd])

    def _nll(w):
        eta = np.clip(Zps @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        loss = -np.sum(yt * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - yt) * np.log(np.clip(1.0 - p, 1e-12, 1.0))) + 0.5 * np.sum(w[1:] ** 2)
        grad = Zps.T @ (p - yt); grad[1:] += w[1:]
        return float(loss), grad

    res_ps = minimize(_nll, np.zeros(Zps.shape[1]), jac=True, method="BFGS")
    phat = 1.0 / (1.0 + np.exp(-np.clip(Zps @ res_ps.x, -20.0, 20.0)))
    ptrim = np.clip(phat, 0.05, 0.95)
    pm = float(yt.mean())
    w_iptw = np.where(yt == 1, pm / ptrim, (1.0 - pm) / (1.0 - ptrim))

    def _kish_neff(w_arr: np.ndarray) -> float:
        return float((np.sum(w_arr) ** 2) / max(np.sum(w_arr ** 2), 1e-12))

    # Common support: [max(min_t, min_c), min(max_t, max_c)] and [0.05, 0.95] share
    p_tr, p_co = phat[yt == 1], phat[yt == 0]
    cs_lo, cs_hi = max(float(p_tr.min()), float(p_co.min())), min(float(p_tr.max()), float(p_co.max()))
    balance_rows = {}
    for j, cname in enumerate(ps_vars):
        x = Xps[:, j]
        sd_pool = np.sqrt(0.5 * (np.var(x[yt == 1]) + np.var(x[yt == 0])))
        smd_pre = float((np.mean(x[yt == 1]) - np.mean(x[yt == 0])) / max(sd_pool, 1e-8))
        w1, w0 = w_iptw[yt == 1], w_iptw[yt == 0]
        m1 = float(np.sum(w1 * x[yt == 1]) / np.sum(w1))
        m0 = float(np.sum(w0 * x[yt == 0]) / np.sum(w0))
        smd_post = float((m1 - m0) / max(sd_pool, 1e-8))
        balance_rows[cname] = {"smd_pre": round(smd_pre, 3), "smd_post_iptw": round(smd_post, 3)}

    propensity_diagnostics = {
        "n_obs": int(len(ps_df)),
        "n_treated": int(yt.sum()),
        "n_control": int((1.0 - yt).sum()),
        "roc_auc": round(float(np.mean(p_tr[:, None] > p_co[None, :]) + 0.5 * np.mean(p_tr[:, None] == p_co[None, :])), 4),
        "p_treated_quantiles_05_50_95": [round(float(np.quantile(p_tr, q)), 3) for q in (0.05, 0.50, 0.95)],
        "p_control_quantiles_05_50_95": [round(float(np.quantile(p_co, q)), 3) for q in (0.05, 0.50, 0.95)],
        "common_support_range": [round(cs_lo, 3), round(cs_hi, 3)],
        "frac_in_005_095": round(float(np.mean((phat >= 0.05) & (phat <= 0.95))), 4),
        "kish_neff_total": round(_kish_neff(w_iptw), 1),
        "kish_neff_treated": round(_kish_neff(w_iptw[yt == 1]), 1),
        "kish_neff_control": round(_kish_neff(w_iptw[yt == 0]), 1),
        "max_abs_smd_pre": round(max(abs(v["smd_pre"]) for v in balance_rows.values()), 3),
        "max_abs_smd_post": round(max(abs(v["smd_post_iptw"]) for v in balance_rows.values()), 3),
        "mean_abs_smd_pre": round(float(np.mean([abs(v["smd_pre"]) for v in balance_rows.values()])), 3),
        "mean_abs_smd_post": round(float(np.mean([abs(v["smd_post_iptw"]) for v in balance_rows.values()])), 3),
        "covariate_balance": balance_rows,
    }

    # 4. Forecast-Adjusted Exact Revenue Accounting Decomposition (Priority 6 item!)
    #    Delta log R_h = Delta log tau_h + Delta log Y_h summed over h = 0..T with (beta*e^g0)^h
    d_m["log_tau_share"] = np.log(np.clip(d_m["tax_total"] / 100.0, 1e-6, None))
    disc = (0.96 * np.exp(0.015)) ** np.arange(11, dtype=float)
    forecast_accounting = {}
    for snm, ctrls in [
        ("baseline_matched_1990_2014", AUG_CTRLS),
        ("plus_pre_impl_weo", AUG_CTRLS + f_imp_ctrls),
        ("plus_pre_ann_weo", AUG_CTRLS + f_ann_ctrls),
        ("plus_weo_and_stress", AUG_CTRLS + f_imp_ctrls + stress_ctrls),
    ]:
        b_rev, b_tau, b_y = np.zeros(11), np.zeros(11), np.zeros(11)
        for h in range(11):
            fr = _fit_panel_lp_single(d_m, "log_rev_pc", sh_imp, "afg_tax_total_imp", h, 100.0, ctrls, shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019)
            ft = _fit_panel_lp_single(d_m, "log_tau_share", sh_imp, "afg_tax_total_imp", h, 100.0, ctrls, shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019)
            fy = _fit_panel_lp_single(d_m, "log_y_pc", sh_imp, "afg_tax_total_imp", h, 100.0, ctrls, shock_year_min=1990, shock_year_max=2014, outcome_year_max=2019)
            b_rev[h] = fr["beta"] if fr else 0.0
            b_tau[h] = ft["beta"] if ft else 0.0
            b_y[h] = fy["beta"] if fy else 0.0
        forecast_accounting[snm] = {
            f"T{T}": {
                "D_rev_log": round(float(np.dot(disc[: T + 1], b_rev[: T + 1])), 3),
                "D_tau_rate_log": round(float(np.dot(disc[: T + 1], b_tau[: T + 1])), 3),
                "D_gdp_base_log": round(float(np.dot(disc[: T + 1], b_y[: T + 1])), 3),
                "identity_gap": round(float(np.dot(disc[: T + 1], b_rev[: T + 1] - b_tau[: T + 1] - b_y[: T + 1])), 6),
            }
            for T in (1, 5, 10)
        }

    part_a = {
        "matched_sample_counts": {
            "window": [1990, 2014],
            "n_matched_obs": int(len(matched_idx)),
            "n_nonzero_imp": n_tot_nz,
            "n_nonzero_u": n_u_nz,
            "n_nonzero_a": n_a_nz,
            "n_rows_with_earlier_announcement_lag": n_shifted,
            "n_rows_using_earlier_weo_origin": int(d.attrs.get("n_pre_ann_shifted", 0)),
        },
        "timing_comparison_lps": timing_comparison,
        "forecast_adjustment_contrasts": forecast_adjustment_contrasts,
        "weo_forecast_revision_tests": forecast_revision_tests,
        "propensity_overlap_and_balance": propensity_diagnostics,
        "forecast_adjusted_revenue_accounting": forecast_accounting,
    }
    return part_a, d_m


# ---------------------------------------------------------------------------
# Part B — Four Directly Comparable Nested Cut-Bayes Structural Models (A, B, C, D)
# ---------------------------------------------------------------------------

def _build_custom_lp_block(
    df_panel: pd.DataFrame,
    base_lp: dict[str, Any],
    shock_cols: list[str],
    target_shock: str,
    ctrl_cols: list[str],
    *,
    ymin: int,
    ymax: int,
    omax: int = 2019,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Estimate full 5-outcome (tax_gdp, K, A, H, L) LPs + 35x35 Ledoit-Wolf joint covariance
    + 22x22 (tax_gdp, gdp_pc) covariance for LP partial-ID, returning a drop-in lp_dict
    compatible with bayesian_model.build_causal_targets(..., source='afg_aug')."""
    lp_copy = copy.deepcopy(base_lp)
    h_full = list(range(0, 11))
    h_sel = [0, 1, 2, 3, 5, 8, 10]

    # Map factor/tax names to dataframe columns & scales
    out_specs = [
        ("tax_gdp", "tax_total", 1.0),
        ("capital_pc", "log_k_pc", 100.0),
        ("tfp", "log_tfp", 100.0),
        ("human_capital", "log_hc", 100.0),
        ("hours_pc", "log_l_pc", 100.0),
        ("gdp_pc", "log_y_pc", 100.0),
    ]
    headline_new: dict[str, Any] = {}
    for onm, col, sc in out_specs:
        res_lp = run_panel_lp(
            df_panel,
            outcome=col,
            shock_cols=shock_cols,
            horizons=h_full,
            control_cols=ctrl_cols,
            scale=sc,
            shock_year_min=ymin,
            shock_year_max=ymax,
            outcome_year_max=omax,
        )
        # Re-key target_shock to 'afg_tax_total_imp' so build_causal_targets('afg_aug') reads it seamlessly
        if target_shock != "afg_tax_total_imp":
            for hr in res_lp["horizons"]:
                if target_shock in hr["coefs"]:
                    hr["coefs"]["afg_tax_total_imp"] = hr["coefs"][target_shock]
        headline_new[onm] = res_lp

    jc_28 = compute_joint_irf_covariance(
        df_panel,
        [("log_k_pc", 100.0, "capital_pc"), ("log_tfp", 100.0, "tfp"), ("log_hc", 100.0, "human_capital"), ("log_l_pc", 100.0, "hours_pc")],
        shock_cols, target_shock, horizons=h_sel, control_cols=ctrl_cols,
        shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax,
    )
    jc_35 = compute_joint_irf_covariance(
        df_panel,
        [("tax_total", 1.0, "tax_gdp"), ("log_k_pc", 100.0, "capital_pc"), ("log_tfp", 100.0, "tfp"), ("log_hc", 100.0, "human_capital"), ("log_l_pc", 100.0, "hours_pc")],
        shock_cols, target_shock, horizons=h_sel, control_cols=ctrl_cols,
        shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax,
    )
    jc_22 = compute_joint_irf_covariance(
        df_panel,
        [("tax_total", 1.0, "tax_gdp"), ("log_y_pc", 100.0, "gdp_pc")],
        shock_cols, target_shock, horizons=h_full, control_cols=ctrl_cols,
        shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax,
    )

    lp_copy["headline_aug"] = headline_new
    lp_copy["joint_cov"]["afg_aug_tax"] = jc_28
    lp_copy["joint_cov"]["afg_aug_tax_fs5"] = jc_35
    return lp_copy, jc_22


def _fit_one_foresight_model(job: dict[str, Any]) -> dict[str, Any]:
    """Worker process fitting one nested cut-Bayes structural model + LP partial-ID + 16-country classifications."""
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    repo_root = Path(job["repo_root"])
    sys.path.insert(0, str(repo_root / "src"))

    from laffer_curve.bayesian_model import build_causal_targets, build_panel_tensors, fit_bayesian_model
    from laffer_curve.simulation import compute_laffer_suite

    t0 = time.time()
    name = job["name"]
    core_df = pd.read_csv(repo_root / "data" / "processed" / "causal_panel_16.csv")
    lp_d = json.loads(Path(job["lp_path"]).read_text())
    with open(job["s1_path"], "rb") as _f:
        s1 = pickle.load(_f)

    tensors, _ = build_panel_tensors(core_df, year_min=1972, year_max=2019)
    tgts = build_causal_targets(lp_d, tensors.countries, source="afg_aug", cov_mode="empirical_joint", fs_mode="joint_unrestricted")

    fit = fit_bayesian_model(
        tensors, tgts, s1,
        kind="quadratic",
        use_memory=True,
        memory_prior_scale=1.0,
        lambda_causal=1.0,
        obs_tax_weight=0.0,
        use_country_rel_irf=True,
        cut_mode="nested",
        n_cut_outer=job["n_cut_outer"],
        n_diag_outer=3,
        num_warmup=job["num_warmup"],
        num_samples=job["num_samples"],
        num_chains=4,
        seed=job["seed"],
        target_accept_prob=0.92,
    )
    ls = compute_laffer_suite(
        fit, tensors, core_df,
        n_draws=1200,
        seed=job["seed"] + 100,
        debt_spread_psi=job["psi_d"],
        base_real_rate=max(job["r0_mean"], 0.015),
    )

    smp = fit["samples"]
    if job.get("targeted_dir") is not None:
        # Keep exactly the joint draws used above, so comparisons pair the two horizons.
        keep = np.random.default_rng(job["seed"] + 100).choice(
            len(smp["gamma"]), size=1200, replace=False
        )
        keys = ("gamma", "phi_ar", "lam_conv", "rho", "theta_imp", "theta_mem",
                "theta_lvl", "gamma_imp", "gamma_mem")
        np.savez_compressed(Path(job["targeted_dir"]) / f"{name}.npz",
                            **{k: np.asarray(smp[k])[keep] for k in keys})
    rng = np.random.default_rng(job["seed"] + 300)
    n_tot = len(smp["gamma"])
    idx = rng.choice(n_tot, size=min(1200, n_tot), replace=False)
    dr = {k: np.asarray(smp[k])[idx] for k in ("phi_ar", "lam_conv", "rho", "theta_imp", "theta_mem", "theta_lvl", "gamma", "s_i") if k in smp}

    # 1. Compute 10-year mediated unit GDP loss kernel K(0..10) & weighted Kbar_10
    countries = sorted(core_df["iso3"].unique().tolist())
    alpha_c = (1.0 - core_df.groupby("iso3")["labsh"].mean()).reindex(countries).to_numpy(float)
    alpha_bar = float(np.mean(alpha_c))
    tau_2023 = core_df[core_df["year"] == 2023].set_index("iso3")["tax_total"].reindex(countries).to_numpy(float) / 100.0

    dphi_u = np.zeros(31, dtype=float); dphi_u[0] = 1.0
    fac30 = _simulate_factor_irf_np(
        dr["phi_ar"], dr["lam_conv"], dr["rho"], dr["theta_imp"], dr["theta_mem"], dr["theta_lvl"],
        dphi_u, s_scale=1.0,
    )  # (D, 31, 4)
    k_pooled = -(fac30[:, :, 1] + alpha_bar * fac30[:, :, 0] + (1.0 - alpha_bar) * (fac30[:, :, 2] + fac30[:, :, 3])) / 100.0
    disc10 = (0.96 * np.exp(0.015)) ** np.arange(11, dtype=float)
    w10 = disc10 / np.sum(disc10)
    kbar10_draws = k_pooled[:, :11] @ w10

    # 2. Country-level marginal revenue probabilities at T=30 (parametric AND exact Dinkelbach over K)
    disc30 = (0.96 * np.exp(0.015)) ** np.arange(31, dtype=float)
    dt20 = np.arange(1, 21, dtype=float)
    decay20 = np.exp(-(np.log(2.0) / 5.0) * dt20)
    drag20 = np.cumsum(0.82 ** np.arange(20, dtype=float))
    gamma = dr["gamma"]
    s_i = dr["s_i"]
    tau0 = 0.36

    country_probs = {}
    pos_p, amb_p, neg_p = 0, 0, 0
    pos_k, amb_k, neg_k = 0, 0, 0
    for ci, iso in enumerate(countries):
        ac = alpha_c[ci]
        tc = float(tau_2023[ci])
        kc = -s_i[:, ci:ci + 1] * (fac30[:, :, 1] + ac * fac30[:, :, 0] + (1.0 - ac) * (fac30[:, :, 2] + fac30[:, :, 3])) / 100.0
        dphi_c = 100.0 * ((tc - tau0) + 0.5 * gamma * (tc ** 2 - tau0 ** 2)) / (1.0 + gamma * tau0)
        dphi_p = _dphi_tilde_quad(tc, gamma, tau0=tau0)

        # Parametric T=30 score
        lw = np.log(disc30)[None, :] - dphi_c[:, None] * kc
        lw -= np.max(lw, axis=1, keepdims=True)
        wt = np.exp(lw); wt /= np.sum(wt, axis=1, keepdims=True)
        kbar_p = np.sum(wt * kc, axis=1)
        p_param = float(np.mean((1.0 - tc * dphi_p * kbar_p) > 0.0))

        # Exact Dinkelbach over continuation box K
        k10 = kc[:, 10:11]
        sl10 = np.maximum(0.5 * (kc[:, 10:11] - kc[:, 8:9]), 0.05 * np.abs(k10))
        lo_t = np.minimum(k10 * decay20[None, :], k10 + sl10 * drag20[None, :])
        hi_t = np.maximum(k10 * decay20[None, :], k10 + sl10 * drag20[None, :])
        kb_min = np.zeros(len(gamma)); kb_max = np.zeros(len(gamma))
        for di in range(len(gamma)):
            rd = exact_dinkelbach_continuation_bounds(kc[di, :11], lo_t[di], hi_t[di], float(dphi_c[di]), disc30)
            kb_min[di] = rd["kbar_min"]; kb_max[di] = rd["kbar_max"]
        p_k_lo = float(np.mean((1.0 - tc * dphi_p * kb_max) > 0.0))
        p_k_hi = float(np.mean((1.0 - tc * dphi_p * kb_min) > 0.0))

        if p_param >= 0.80: pos_p += 1
        elif p_param <= 0.20: neg_p += 1
        else: amb_p += 1
        if p_k_lo >= 0.80: pos_k += 1
        elif p_k_hi <= 0.20: neg_k += 1
        else: amb_k += 1

        country_probs[iso] = {
            "tau_2023_pct": round(100.0 * tc, 2),
            "p_param_T30": round(p_param, 4),
            "p_boxK_T30": [round(p_k_lo, 4), round(p_k_hi, 4)],
        }

    # 3. LP partial-identification bounds directly from this model's 22x22 empirical responses!
    jc22 = json.loads(Path(job["jc22_path"]).read_text())
    b22 = np.asarray(jc22["beta"], dtype=float)
    C22 = 0.5 * (np.asarray(jc22["cov_matrix"], dtype=float) + np.asarray(jc22["cov_matrix"], dtype=float).T)
    ev, evec = np.linalg.eigh(C22)
    C22_pd = (evec * np.maximum(ev, 1e-8)) @ evec.T
    dr22 = rng.multivariate_normal(b22, C22_pd, size=300)
    th_t, th_y = b22[:11], b22[11:]
    lp_bounds = {}
    for eps in (0.0, 0.25, 0.50):
        lo_p, hi_p, ok_p = _solve_lp_bounds_single(th_t, th_y, w10, class_name="persistent_box", eps=eps, k_box=(-3.0, 6.0), monotone_K=True)
        lo_ds, hi_ds = [], []
        for bi in range(len(dr22)):
            lb, hb, okb = _solve_lp_bounds_single(dr22[bi, :11], dr22[bi, 11:], w10, class_name="persistent_box", eps=eps, k_box=(-3.0, 6.0), monotone_K=True)
            if okb and np.isfinite(lb) and np.isfinite(hb):
                lo_ds.append(lb); hi_ds.append(hb)
        lp_bounds[f"eps_{eps:.2f}"] = {
            "point_Kbar10_set": [round(lo_p, 3), round(hi_p, 3)] if ok_p else None,
            "joint_ci90": [round(float(np.quantile(lo_ds, 0.05)), 3), round(float(np.quantile(hi_ds, 0.95)), 3)] if len(lo_ds) >= 20 else None,
            "P_SFR10_36_bounds": [
                round(float(np.mean((1.0 - 0.36 * np.asarray(hi_ds)) > 0.0)), 4),
                round(float(np.mean((1.0 - 0.36 * np.asarray(lo_ds)) > 0.0)), 4),
            ] if len(lo_ds) >= 20 else None,
            "n_valid_draws": int(len(lo_ds)),
        }

    p1 = ls["pooled_policies"]["transfers_or_debt"]["horizons"]["1"]
    p5 = ls["pooled_policies"]["transfers_or_debt"]["horizons"]["5"]
    p10 = ls["pooled_policies"]["transfers_or_debt"]["horizons"]["10"]
    p30 = ls["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]
    diag = fit["diagnostics"]
    print(
        f"  [Model {name}] {time.time()-t0:.1f}s | Kbar10={np.median(kbar10_draws):.2f} | "
        f"tau*30={100*p30['tau_star_median']:.1f}% [{100*p30['tau_star_q05']:.1f}, {100*p30['tau_star_q95']:.1f}] "
        f"(cens={100*p30['frac_at_upper_bound']:.1f}%) | param {pos_p}/{amb_p}/{neg_p} | boxK {pos_k}/{amb_k}/{neg_k} | "
        f"Rhat={diag.get('max_r_hat', np.nan):.4f} div={diag.get('n_divergences', 0)}",
        flush=True,
    )

    return {
        "name": name,
        "label": job["label"],
        "diagnostics": {
            "max_r_hat": round(float(diag.get("max_r_hat_multi_outer", diag.get("max_r_hat", 1.0))), 4),
            "n_divergences": int(diag.get("n_divergences", 0)),
            "min_ess_bulk": round(float(diag.get("min_ess_bulk", 0.0)), 1),
        },
        "empirical_inputs": {
            "tax_gdp_h0_h1_h5_h10": [round(float(b22[h]), 3) for h in (0, 1, 5, 10)],
            "gdp_pc_h0_h1_h5_h10": [round(float(b22[11 + h]), 3) for h in (0, 1, 5, 10)],
            "cond_T_tau": round(float(np.linalg.cond(_toeplitz_lower(th_t))), 2),
        },
        "mediated_kernel_K_median_0_10": [round(float(np.median(k_pooled[:, h])), 3) for h in range(11)],
        "mediated_kernel_K_q05_0_10": [round(float(np.quantile(k_pooled[:, h], 0.05)), 3) for h in range(11)],
        "mediated_kernel_K_q95_0_10": [round(float(np.quantile(k_pooled[:, h], 0.95)), 3) for h in range(11)],
        "Kbar10_median": round(float(np.median(kbar10_draws)), 3),
        "Kbar10_ci90": [round(float(np.quantile(kbar10_draws, 0.05)), 3), round(float(np.quantile(kbar10_draws, 0.95)), 3)],
        "laffer_peaks_pct": {
            "T1": round(100.0 * float(p1["tau_star_median"]), 1),
            "T5": round(100.0 * float(p5["tau_star_median"]), 1),
            "T10": round(100.0 * float(p10["tau_star_median"]), 1),
            "T30": round(100.0 * float(p30["tau_star_median"]), 1),
            "T30_ci90": [round(100.0 * float(p30["tau_star_q05"]), 1), round(100.0 * float(p30["tau_star_q95"]), 1)],
            "T30_cens_pct": round(100.0 * float(p30["frac_at_upper_bound"]), 1),
        },
        "lp_partial_id_bounds": lp_bounds,
        "country_classifications_T30_alpha80": {
            "parametric": {"pos": pos_p, "ambig": amb_p, "neg": neg_p},
            "continuation_box_K": {"pos": pos_k, "ambig": amb_k, "neg": neg_k},
            "by_country": country_probs,
        },
    }


def run_priority2_foresight_and_structural(repo_root: Path, *, targeted_dir: Path | None = None) -> dict[str, Any]:
    """Execute complete Priority 2 foresight timing + 4 directly comparable structural NUTS models (A, B, C, D + C_unantic)."""
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    res_dir = repo_root / "results"
    core16 = prepare_lp_controls(pd.read_csv(proc_dir / "causal_panel_16.csv"))
    base_lp = json.loads((res_dir / "local_projections.json").read_text())

    # Part A
    part_a, d_m = run_part_a_foresight_timing(core16, raw_dir)

    # Part B: Build exact 35x35 LP targets for Models A, B, C-preann, C, D, and C_unantic, fit Stage-1 once, then fit all 6 Stage-2 models!
    print("[Priority 2 - Part B] Fitting Stage-1 observational posterior and 6 comparable structural NUTS models (A, B, C_preann, C, D, C_unantic)...")
    f_imp_ctrls = ["weo_f_gdp_t", "weo_f_gdp_t1", "weo_f_cpi_t", "weo_f_cab_t"]
    f_ann_ctrls = ["weo_preann_gdp_t", "weo_preann_gdp_t1", "weo_preann_cpi_t", "weo_preann_cab_t"]
    stress_ctrls = ["d3_tax_pre", "d3_rev_pre", "d3_debt_pre", "gov_int_gdp_l1", "gov_pb_gdp_l1"]

    import tempfile
    from .bayesian_model import build_panel_tensors, fit_observational_panel_block

    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false"
    tensors, _ = build_panel_tensors(core16, year_min=1972, year_max=2019)
    s1_full = fit_observational_panel_block(tensors, num_warmup=600, num_samples=800, num_chains=4, seed=11)
    s1_prior = s1_full["stage1_prior"]

    psi_d = float(base_lp["debt_rate_sensitivity"].get("excess60_pp_per_1pp_debt", 0.0214))
    r0_mean = float(base_lp["debt_rate_sensitivity"].get("mean_real_debt_rate_pct", 2.0)) / 100.0

    sh_imp = ["afg_tax_total_imp", "afg_spend_total_imp"]
    sh_ua = ["afg_tax_total_u", "afg_tax_total_a", "afg_spend_total_imp"]

    model_defs = [
        ("A_full_sample_1978_2014", "Model A: Original full sample (1978-2014)", core16, sh_imp, "afg_tax_total_imp", AUG_CTRLS, 1978, 2014, 7201),
        ("B_matched_1990_2014_base", "Model B: Original controls, matched sample (1990-2014)", d_m, sh_imp, "afg_tax_total_imp", AUG_CTRLS, 1990, 2014, 7202),
        ("C_preann_1990_2014_weo", "Model C-preann: + Pre-announcement WEO forecasts (1990-2014)", d_m, sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_ann_ctrls, 1990, 2014, 7206),
        ("C_matched_1990_2014_weo", "Model C: + Pre-implementation WEO forecasts (1990-2014)", d_m, sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_imp_ctrls, 1990, 2014, 7203),
        ("D_matched_1990_2014_weo_stress", "Model D: + WEO forecasts & fiscal stress (1990-2014)", d_m, sh_imp, "afg_tax_total_imp", AUG_CTRLS + f_imp_ctrls + stress_ctrls, 1990, 2014, 7204),
        ("C_unantic_1990_2014_weo", "Model C-unantic: Unanticipated u_t + WEO forecasts (1990-2014)", d_m, sh_ua, "afg_tax_total_u", AUG_CTRLS + f_imp_ctrls, 1990, 2014, 7205),
    ]

    structural_models: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="laffer_foresight_") as tmpd:
        tmp_path = Path(tmpd)
        s1_path = tmp_path / "s1.pkl"
        with open(s1_path, "wb") as _f:
            pickle.dump(s1_prior, _f)

        jobs = []
        for nm, lbl, df_use, shc, tgt, ctrls, y0, y1, sd in model_defs:
            lp_m, jc22_m = _build_custom_lp_block(df_use, base_lp, shc, tgt, ctrls, ymin=y0, ymax=y1, omax=2019)
            lp_p = tmp_path / f"lp_{nm}.json"
            jc_p = tmp_path / f"jc22_{nm}.json"
            lp_p.write_text(json.dumps(lp_m))
            jc_p.write_text(json.dumps(jc22_m))
            jobs.append({
                "name": nm,
                "label": lbl,
                "targeted_dir": targeted_dir,
                "repo_root": str(repo_root),
                "lp_path": str(lp_p),
                "jc22_path": str(jc_p),
                "s1_path": str(s1_path),
                "n_cut_outer": 32,
                "num_warmup": 500,
                "num_samples": 500,
                "seed": sd,
                "psi_d": psi_d,
                "r0_mean": r0_mean,
            })

        with ProcessPoolExecutor(max_workers=min(int(os.environ.get("LAFFER_WORKERS","2")), min(6, os.cpu_count() or 4)), mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(_fit_one_foresight_model, j): j["name"] for j in jobs}
            for fut in as_completed(futs):
                res_m = fut.result()
                structural_models[res_m["name"]] = res_m

    # Sort deterministically in A, B, C, D, C_unantic order
    ordered_models = {nm: structural_models[nm] for nm, *_ in model_defs if nm in structural_models}

    out = {
        "part_a_foresight_timing": part_a,
        "part_b_structural_models_ABCD": ordered_models,
    }
    if targeted_dir is not None:
        return out  # Preserve the original release summaries.
    res_path = res_dir / "jpube_final_foresight.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Priority 2 foresight & structural results to {res_path}")
    return out
