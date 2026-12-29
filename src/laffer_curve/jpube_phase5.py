"""Phase V JPubE Local Welfare Reconstruction, Direct B7N-B6N In-Kind Test,
Complete Net Fiscal Financing, and Full Accounting & Reproducibility Audit.

Implements:
  7A. Reconstructed actual legislated tax liability schedules C^{leg}_{k,T} directly
      from raw AFG multi-year phased bills (u_t, a_t, a_{t,t+1..5}), quantifying
      temporary/sunsetting measures vs. permanent plans, PLUS exact line-by-line
      reconciliation of Main Revenue Table (Table 2) vs. Welfare Table (Table 5).
  7B. Economic vs. statutory tax incidence sensitivity (CIT capital/labor/consumer
      splits following Suarez Serrato & Zidar 2016 and Fuest, Peichl & Siegloch 2018;
      VAT pass-through; PIT; Property) across Saez-Stantcheva weights (nu = 0, 1, 2).
  7C. Direct common-sample, common-deflator, synchronized-Webb-bootstrap (B = 2,000)
      & CR2-Satterthwaite test of in-kind public-service cushioning (B7N_R - B6N_R
      and Table 14 common-deflator (B6G + D63) - B6G).
  7D. Complete net fiscal financing F_{k,T} = sum beta^h (Delta R_{k,h} - Delta E^{ind}_{k,h})
      jointly estimating induced social/transfer outlays, debt-interest expense, and
      primary expenditure (conditional on legislated spending consolidation shocks),
      generating harmonized local welfare frontiers for all instruments.
  8.  Full accounting & reproducibility audit:
      - GDP-deflator vs. CPI real-revenue check
      - Pure VAT (T_5111) vs. Total Goods (T_5000) pass-through & share check
      - General government (S13) vs. Central + SSC (S1311 + S1314) federal wedge check
      - Latest 2024 final & 2025 preliminary OECD Revenue Statistics descriptive snapshot
      - Independent reform counts, effective N, and prior/first-stage covariance checks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, stats

from .data import AFG_BLOCKS, CORE_16
from .econometric_audits import WEBB_WEIGHTS, _compute_panel_D_T, _fit_panel_lp_single, webb_wild_cluster_pvalue
from .foundational_audits import AUG_CTRLS
from .jpube_phase1 import _extract_consolidation_plans, _fit_direct_dep, _strip_arrays, cr2_bell_mccaffrey
from .local_projections import _demean_twoway, _ols_with_dk_and_cluster, prepare_lp_controls
from .prosperity_welfare import _fieller_ratio_ci, _saez_stantcheva_weights, build_welfare_panel


# ---------------------------------------------------------------------------
# 7A. Actual Legislated Liability Schedules & Main-vs-Welfare Table Reconciliation
# ---------------------------------------------------------------------------

def _extract_raw_afg_schedules(raw_dir: Path) -> pd.DataFrame:
    """Extract full 7-column legislated schedules (u_t, a_t, a_{t,t+1..5}) per tax block
    from raw AFG NewComponents1978-2014_final.xlsx."""
    xlsx = raw_dir / "afg2019" / "NewComponents1978-2014_final.xlsx"
    g = pd.read_excel(xlsx, sheet_name="GDP", header=None)
    sub = g.iloc[2:].copy()
    out = pd.DataFrame({
        "iso3": sub.iloc[:, 0].astype(str).str.strip(),
        "year": pd.to_numeric(sub.iloc[:, 1], errors="coerce"),
    })
    out = out[out["iso3"].isin(CORE_16) & out["year"].notna()].copy()
    sub = sub.loc[out.index]
    out["year"] = out["year"].astype(int)

    want = {"tax_total", "tax_income", "tax_property", "tax_personal", "tax_corporate", "tax_goods"}
    for col_idx, name in AFG_BLOCKS:
        if name not in want:
            continue
        out[f"{name}_u"] = pd.to_numeric(sub.iloc[:, col_idx], errors="coerce").fillna(0.0).to_numpy()
        out[f"{name}_a0"] = pd.to_numeric(sub.iloc[:, col_idx + 1], errors="coerce").fillna(0.0).to_numpy()
        out[f"{name}_imp"] = out[f"{name}_u"] + out[f"{name}_a0"]
        for k in range(1, 6):
            out[f"{name}_f{k}"] = pd.to_numeric(sub.iloc[:, col_idx + 1 + k], errors="coerce").fillna(0.0).to_numpy()
    # Direct = income + property; Indirect = goods
    for suf in ["u", "a0", "imp", "f1", "f2", "f3", "f4", "f5"]:
        out[f"tax_direct_{suf}"] = out[f"tax_income_{suf}"] + out[f"tax_property_{suf}"]
        out[f"tax_indirect_{suf}"] = out[f"tax_goods_{suf}"]
    return out.sort_values(["iso3", "year"]).reset_index(drop=True)


def run_analysis_7a_liability_and_reconciliation(
    core16: pd.DataFrame,
    welfare_df: pd.DataFrame,
    raw_dir: Path,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
) -> dict[str, Any]:
    """7A: Reconstruct actual AFG multi-year legislated liability schedules & reconcile Main vs Welfare tables."""
    print("[Phase V - 7A] Reconstructing AFG multi-year legislated liability schedules & table reconciliation...")
    sched = _extract_raw_afg_schedules(raw_dir)
    disc = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    flat_mech = {str(T): round(float(np.sum(disc[: T + 1])), 4) for T in (1, 5, 10)}

    # 1. Reconstruct actual multi-year liability schedule per +1% GDP contemporaneous shock for each tax head!
    # For a reform bill enacted at t with contemporaneous imp_t and announced future increments f1..f5,
    # cumulative statutory liability relative to pre-reform baseline at horizon h is:
    #   L_bill(h) = imp_t + sum_{k=1}^{min(h,5)} f_k  (and flat thereafter if permanent, or plus realized follow-on shocks!).
    # Regression-weighted average bill profile per +1% GDP initial shock (via OLS of f_k on imp_t with FE):
    sched_m = core16[["iso3", "year", "afg_spend_total_imp"]].merge(sched, on=["iso3", "year"], how="inner")
    bill_profiles: dict[str, Any] = {}
    for blk in ["tax_total", "tax_direct", "tax_indirect", "tax_personal", "tax_corporate", "tax_goods", "tax_property"]:
        imp_col = f"{blk}_imp"
        nz_pos = sched_m[sched_m[imp_col] > 1e-6]
        fut_sum = sum(nz_pos[f"{blk}_f{k}"] for k in range(1, 6))
        # Explicit temporary/sunsetting tax hikes: imp > 0 AND net scheduled future change < -0.05 pp
        n_pos = int(len(nz_pos))
        n_sunset = int((fut_sum < -0.05).sum())
        n_phasein = int((fut_sum > 0.05).sum())
        n_flat = n_pos - n_sunset - n_phasein

        # Estimate average scheduled incremental phase-in/sunset beta_k = E[f_k | imp_t = 1] from nonzero episodes
        # Using shock-weighted ratio sum(imp * f_k) / sum(imp^2) (exact zero-intercept OLS on legislated bills!)
        w_imp = sched_m[imp_col].to_numpy(float)
        denom = max(float(np.sum(w_imp ** 2)), 1e-12)
        inc_bill = [1.0]  # h = 0 is +1.0% GDP contemporaneous legislated shock
        for k in range(1, 6):
            fk = sched_m[f"{blk}_f{k}"].to_numpy(float)
            inc_bill.append(float(np.sum(w_imp * fk) / denom))
        # Cumulative scheduled bill liability path L_bill(h) for h = 0..10 (persists flat after year 5!)
        L_bill = np.zeros(11, dtype=float)
        running = 0.0
        for h in range(11):
            if h < len(inc_bill):
                running += inc_bill[h]
            L_bill[h] = running

        # Also estimate ACTUAL realized cumulative legislated liability path including subsequent bills s_{t+h}
        gs = sched_m.groupby("iso3", sort=False)
        inc_realized = [1.0]
        for h in range(1, 11):
            sh = gs[imp_col].shift(-h)
            valid = sh.notna() & (sched_m["year"] + h <= 2014)
            # Include all rows (zeros and nonzeros) in OLS slope of s_{t+h} on s_t
            xv = sched_m.loc[valid, imp_col].to_numpy(float)
            yv = sh.loc[valid].to_numpy(float)
            xm, ym = xv - xv.mean(), yv - yv.mean()
            bh = float(np.dot(xm, ym) / max(np.dot(xm, xm), 1e-12))
            inc_realized.append(bh)
        L_realized = np.cumsum(inc_realized)

        bill_profiles[blk] = {
            "n_positive_episodes": n_pos,
            "n_explicit_phasein": n_phasein,
            "n_explicit_sunset_or_reversal": n_sunset,
            "n_flat_permanent": n_flat,
            "pct_explicit_sunset": round(100.0 * n_sunset / max(n_pos, 1), 1),
            "L_bill_path_h0_h1_h5_h10": [round(float(L_bill[h]), 3) for h in (0, 1, 5, 10)],
            "L_realized_path_h0_h1_h5_h10": [round(float(L_realized[h]), 3) for h in (0, 1, 5, 10)],
            "C_flat_perm_pct_gdp": flat_mech,
            "C_leg_bill_pct_gdp": {str(T): round(float(np.dot(disc[: T + 1], L_bill[: T + 1])), 4) for T in (1, 5, 10)},
            "C_leg_realized_pct_gdp": {str(T): round(float(np.dot(disc[: T + 1], L_realized[: T + 1])), 4) for T in (1, 5, 10)},
            "ratio_bill_to_flat_T10": round(float(np.dot(disc, L_bill) / np.sum(disc)), 4),
            "ratio_realized_to_flat_T10": round(float(np.dot(disc, L_realized) / np.sum(disc)), 4),
        }

    # 2. Exact Line-by-Line Reconciliation: Main Table 2 vs. Legacy Welfare Table 5!
    tau0 = 0.36
    # Step A: Main Table 2 (econometric_audits._compute_panel_D_T: 16 AUG_CTRLS, outcomes <= 2019, horizon-by-horizon summed)
    dt_main = _compute_panel_D_T(
        core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS,
        shock_year_min=1978, shock_year_max=2014, outcome_year_max=2019, n_boot=1499, seed=9100,
    )

    # Helper for direct cumulative regression reconciliation steps
    def _direct_cum_rev(df_in: pd.DataFrame, ctrls: list[str], omax: int, require_cons: bool, include_breaks: bool) -> dict[str, Any]:
        d = df_in.sort_values(["iso3", "year"]).copy()
        if omax <= 2014:
            # Replicate legacy pre-shift truncation bug exactly to demonstrate reconciliation!
            d = d[d["year"].between(1978, 2014)].copy()
        g = d.groupby("iso3", sort=False)
        res = {}
        for T in (1, 5, 10):
            dep = np.zeros(len(d)); val = np.ones(len(d), dtype=bool)
            for h in range(T + 1):
                sh = 100.0 * (g["log_rev_pc"].shift(-h) - g["log_rev_pc"].shift(1))
                val &= sh.notna().to_numpy()
                if require_cons and "log_c_wdi_pc" in d.columns:
                    lc = d["log_c_wdi_pc"].fillna(d["log_c_pwt_pc"])
                    sc = lc.groupby(d["iso3"]).shift(-h) - lc.groupby(d["iso3"]).shift(1)
                    sl = g["log_l_pc"].shift(-h) - g["log_l_pc"].shift(1)
                    val &= sc.notna().to_numpy() & sl.notna().to_numpy()
                dep += disc[h] * sh.fillna(0.0).to_numpy()
            d["_dep_rev"] = np.where(val, dep, np.nan)
            if include_breaks:
                d["_brk_irl"] = g["irl_2015_level"].shift(-T) - g["irl_2015_level"].shift(1)
                d["_brk_deu"] = g["deu_1991_level"].shift(-T) - g["deu_1991_level"].shift(1)
            win = d["year"].between(1978, 2014) & ((d["year"] + T) <= omax)
            f = _fit_direct_dep(
                d[win], "_dep_rev", ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp",
                ctrls, bw=T + 1, n_boot=999, seed=9110 + T, add_breaks=include_breaks,
            )
            res[str(T)] = {
                "n_obs": f["n_obs"],
                "D_pct_rev0": round(f["beta"], 3),
                "D_pct_gdp0": round(tau0 * f["beta"], 3),
                "se_cl_gdp0": round(tau0 * f["se_cl"], 3),
                "se_cr2_gdp0": round(tau0 * f["se_cr2"], 3),
                "p_webb": round(f["p_webb"], 4),
            }
        return res

    wdf = prepare_lp_controls(welfare_df.copy())
    legacy_ctrls = [
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
        "d_tax_total_l1", "d_tax_total_l2",
        "debt_gdp_l1", "d_debt_gdp_l1",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    ]
    reconciliation = {
        "stepA_main_table_summed_LP_2019": {
            str(T): {
                "D_pct_rev0": round(float(dt_main[str(T)]["D_cum_pct_rev0"]), 3),
                "D_pct_gdp0": round(float(dt_main[str(T)]["D_cum_pct_gdp0"]), 3),
                "se_cl_gdp0": round(float(tau0 * dt_main[str(T)]["se_cl_cum"]), 3),
                "p_webb": round(float(dt_main[str(T)]["p_val_webb_wcr"]), 4),
            }
            for T in (1, 5, 10)
        },
        "stepB_harmonized_direct_cum_16ctrls_breaks_2019": _direct_cum_rev(wdf, AUG_CTRLS, 2019, False, True),
        "stepC_harmonized_plus_cons_hours_overlap_2019": _direct_cum_rev(wdf, AUG_CTRLS, 2019, True, True),
        "stepD_reduced_9ctrls_no_breaks_2019": _direct_cum_rev(wdf, legacy_ctrls, 2019, True, False),
        "stepE_legacy_pre2014_outcome_truncation": _direct_cum_rev(wdf, legacy_ctrls, 2014, True, False),
    }
    return {
        "afg_legislated_liability_schedules": bill_profiles,
        "main_vs_welfare_table_reconciliation": reconciliation,
    }


# ---------------------------------------------------------------------------
# 7B & 7D. Harmonized Complete Net Fiscal Financing & Economic Incidence Sensitivity
# ---------------------------------------------------------------------------

def run_analysis_7bd_harmonized_welfare_and_incidence(
    welfare_df: pd.DataFrame,
    meta: dict[str, Any],
    sched_res: dict[str, Any],
    *,
    beta: float = 0.96,
    g0: float = 0.015,
) -> dict[str, Any]:
    """7B + 7D: Harmonized local welfare analysis on the full 16-control, outcomes<=2019 spec with:
      - Complete net fiscal financing F_{k,T} = Delta R_{k,T} - Delta E^{ind}_{k,T}
        (jointly estimating induced social transfers, debt-interest outlays, and primary spending
         controlling for concurrent legislated spending consolidations!)
      - Reconstructed actual legislated liability schedules C^{leg}_{k,T}
      - Economic vs. statutory tax incidence sensitivity (CIT capital/labor/consumer splits,
        VAT consumer vs. producer shifting, PIT, Property) across Saez-Stantcheva weights."""
    print("[Phase V - 7B/7D] Estimating complete net fiscal financing (dR - dE) & economic incidence sensitivity...")
    dp = prepare_lp_controls(welfare_df.copy())
    # Construct real per-capita fiscal expenditure components (% of baseline GDP via baseline GDP share * delta!)
    # Express every fiscal component directly in % of pre-reform baseline GDP Y_{i,t-1}:
    #   Delta R_{t+h} / Y_{t-1} = (tau_{t+h} Y_{t+h} - tau_{t-1} Y_{t-1}) / Y_{t-1}
    #   Delta E_{t+h} / Y_{t-1} = (e_{t+h} Y_{t+h} - e_{t-1} Y_{t-1}) / Y_{t-1}
    # Exact national-accounts linear-additive units so F = Delta R - Delta E has ZERO approximation error!
    dp["y_pc_safe"] = dp["y_pc"].where(dp["y_pc"] > 0)
    dp["real_tax_pc"] = (dp["tax_total"] / 100.0) * dp["y_pc_safe"]
    dp["real_int_pc"] = (dp["gov_int_gdp"] / 100.0) * dp["y_pc_safe"]
    dp["real_prim_exp_pc"] = (dp["gov_prim_exp_gdp"] / 100.0) * dp["y_pc_safe"]
    # Cash social/transfer spending (% GDP -> real per capita): prefer OECD SOCX cash, fallback COFOG socprot
    soc_gdp = dp["socx_cash_gdp"].combine_first(dp["socprot_gdp"])
    dp["real_soc_pc"] = (soc_gdp / 100.0) * dp["y_pc_safe"]
    dp["real_tot_exp_pc"] = (dp["gov_exp_gdp"] / 100.0) * dp["y_pc_safe"]

    # Economic incidence sensitivity profiles (5-quintile vectors)
    c_q_pool = np.mean([np.asarray(v["distributional"]["disp_inc_shares"]) for v in meta["country_profiles"].values()], axis=0)
    inc_pit = np.mean([np.asarray(v["distributional"]["direct_tax_d5_shares"]) for v in meta["country_profiles"].values()], axis=0)
    inc_ssc = np.mean([np.asarray(v["distributional"]["ssc_d61_shares"]) for v in meta["country_profiles"].values()], axis=0)
    inc_vat = np.mean([np.asarray(v["distributional"]["actual_cons_shares"]) for v in meta["country_profiles"].values()], axis=0)
    inc_cap = np.mean([np.asarray(v["distributional"]["cap_inc_shares"]) for v in meta["country_profiles"].values()], axis=0)
    # Cash consumption P31 is more regressive than P41 (which includes equalizing in-kind health/educ) -> use disp_inc^0.85 proxy
    inc_cons_reg = (c_q_pool ** 0.85) / np.sum(c_q_pool ** 0.85)
    inc_lab = 0.50 * inc_pit + 0.50 * inc_ssc

    # Economic incidence variants per instrument (statutory baseline + literature low/high shifting!)
    econ_incidence_variants: dict[str, dict[str, np.ndarray]] = {
        "afg_tax_total_imp": {
            "statutory_base": 0.40 * inc_pit + 0.25 * inc_ssc + 0.25 * inc_vat + 0.10 * inc_cap,
            "econ_shifted_labor": 0.35 * inc_pit + 0.30 * inc_lab + 0.28 * inc_cons_reg + 0.07 * inc_cap,
        },
        "afg_tax_direct_imp": {
            "statutory_base": 0.72 * inc_pit + 0.28 * inc_cap,
            "econ_central_cit_shift": 0.72 * inc_pit + 0.28 * (0.50 * inc_cap + 0.35 * inc_lab + 0.15 * inc_cons_reg),
        },
        "afg_tax_personal_imp": {
            "statutory_base": inc_pit,
            "econ_80lab_20cap": 0.80 * inc_pit + 0.20 * inc_cap,
        },
        "afg_tax_corporate_imp": {
            "statutory_100cap": inc_cap,
            "econ_central_50cap_35lab_15cons": 0.50 * inc_cap + 0.35 * inc_lab + 0.15 * inc_cons_reg,
            "econ_highlab_30cap_50lab_20cons": 0.30 * inc_cap + 0.50 * inc_lab + 0.20 * inc_cons_reg,
        },
        "afg_tax_goods_imp": {
            "statutory_p41_cons": inc_vat,
            "econ_100_cash_cons_reg": inc_cons_reg,
            "econ_80cons_20cap": 0.80 * inc_cons_reg + 0.20 * inc_cap,
        },
        "afg_tax_property_imp": {
            "statutory_100cap": inc_cap,
            "econ_50cap_50housing_rent": 0.50 * inc_cap + 0.50 * inc_cons_reg,
        },
    }

    chi_sensitivity: dict[str, Any] = {}
    for scol, variants in econ_incidence_variants.items():
        chi_sensitivity[scol] = {}
        for vnm, svec in variants.items():
            s_norm = svec / np.sum(svec)
            chi_sensitivity[scol][vnm] = {
                st: round(float(np.dot(s_norm, _saez_stantcheva_weights(c_q_pool, st))), 4)
                for st in ("flat", "utilitarian", "ineq_averse")
            }

    # Jointly estimate Delta R, Delta E_int, Delta E_soc, Delta E_prim, and Net Fiscal Financing F = dR - dE
    # on the HARMONIZED 16-control, outcomes <= 2019 specification!
    disc = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    v_grid = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    blk_map = {
        "afg_tax_total_imp": "tax_total",
        "afg_tax_direct_imp": "tax_direct",
        "afg_tax_personal_imp": "tax_personal",
        "afg_tax_corporate_imp": "tax_corporate",
        "afg_tax_goods_imp": "tax_goods",
        "afg_tax_property_imp": "tax_property",
    }

    instruments_out: dict[str, Any] = {}
    for scol, blk in blk_map.items():
        d_r = dp.sort_values(["iso3", "year"]).copy()
        d_r[scol] = d_r[scol].fillna(0.0)
        d_r["afg_spend_total_imp"] = d_r["afg_spend_total_imp"].fillna(0.0)
        shocks = [scol, "afg_spend_total_imp"]
        if scol != "afg_tax_total_imp":
            d_r["_other_tax"] = d_r["afg_tax_total_imp"].fillna(0.0) - d_r[scol]
            shocks.append("_other_tax")
        g = d_r.groupby("iso3", sort=False)
        base_Y = g["y_pc_safe"].shift(1)

        by_T: dict[str, Any] = {}
        for T in (1, 5, 10):
            # Cumulative discounted fiscal flows (% of baseline annual GDP Y_{t-1})
            dR = np.zeros(len(d_r)); vR = np.ones(len(d_r), dtype=bool)
            dE_int = np.zeros(len(d_r)); vI = np.ones(len(d_r), dtype=bool)
            dE_soc = np.zeros(len(d_r)); vS = np.ones(len(d_r), dtype=bool)
            dE_prim = np.zeros(len(d_r)); vP = np.ones(len(d_r), dtype=bool)
            dR_log_gdp = np.zeros(len(d_r)); vRL = np.ones(len(d_r), dtype=bool)
            for h in range(T + 1):
                r_h = 100.0 * (g["real_tax_pc"].shift(-h) - g["real_tax_pc"].shift(1)) / base_Y
                rl_h = 0.36 * 100.0 * (g["log_rev_pc"].shift(-h) - g["log_rev_pc"].shift(1))
                ei_h = 100.0 * (g["real_int_pc"].shift(-h) - g["real_int_pc"].shift(1)) / base_Y
                es_h = 100.0 * (g["real_soc_pc"].shift(-h) - g["real_soc_pc"].shift(1)) / base_Y
                ep_h = 100.0 * (g["real_prim_exp_pc"].shift(-h) - g["real_prim_exp_pc"].shift(1)) / base_Y
                vR &= r_h.notna().to_numpy(); dR += disc[h] * r_h.fillna(0.0).to_numpy()
                vRL &= rl_h.notna().to_numpy(); dR_log_gdp += disc[h] * rl_h.fillna(0.0).to_numpy()
                vI &= ei_h.notna().to_numpy(); dE_int += disc[h] * ei_h.fillna(0.0).to_numpy()
                vS &= es_h.notna().to_numpy(); dE_soc += disc[h] * es_h.fillna(0.0).to_numpy()
                vP &= ep_h.notna().to_numpy(); dE_prim += disc[h] * ep_h.fillna(0.0).to_numpy()

            d_r["_dR_lvl_gdp"] = np.where(vR, dR, np.nan)
            d_r["_dR_log_gdp"] = np.where(vRL, dR_log_gdp, np.nan)
            d_r["_dE_int"] = np.where(vI, dE_int, np.nan)
            d_r["_dE_soc"] = np.where(vS, dE_soc, np.nan)
            d_r["_dE_prim"] = np.where(vP, dE_prim, np.nan)
            # Net fiscal financing F_auto_int = dR - dE_int - dE_soc (automatic transfers + interest!)
            d_r["_F_auto_int"] = np.where(vR & vI & vS, dR - dE_int - dE_soc, np.nan)
            # Net fiscal financing F_total = dR - dE_int - dE_prim (complete primary + interest net lending!)
            d_r["_F_total"] = np.where(vR & vI & vP, dR - dE_int - dE_prim, np.nan)
            d_r["_brk_irl"] = g["irl_2015_level"].shift(-T) - g["irl_2015_level"].shift(1)
            d_r["_brk_deu"] = g["deu_1991_level"].shift(-T) - g["deu_1991_level"].shift(1)

            win = d_r["year"].between(1978, 2014) & ((d_r["year"] + T) <= 2019)
            wdf = d_r[win]
            f_rev = _fit_direct_dep(wdf, "_dR_log_gdp", shocks, scol, AUG_CTRLS, bw=T + 1, n_boot=1499, seed=9200 + T)
            f_rlvl = _fit_direct_dep(wdf, "_dR_lvl_gdp", shocks, scol, AUG_CTRLS, bw=T + 1, n_boot=999, seed=9210 + T)
            f_int = _fit_direct_dep(wdf, "_dE_int", shocks, scol, AUG_CTRLS, bw=T + 1, n_boot=999, seed=9220 + T)
            f_soc = _fit_direct_dep(wdf, "_dE_soc", shocks, scol, AUG_CTRLS, bw=T + 1, n_boot=999, seed=9230 + T)
            f_prm = _fit_direct_dep(wdf, "_dE_prim", shocks, scol, AUG_CTRLS, bw=T + 1, n_boot=999, seed=9240 + T)
            f_fai = _fit_direct_dep(wdf, "_F_auto_int", shocks, scol, AUG_CTRLS, bw=T + 1, n_boot=1499, seed=9250 + T)
            f_ftot = _fit_direct_dep(wdf, "_F_total", shocks, scol, AUG_CTRLS, bw=T + 1, n_boot=1499, seed=9260 + T)

            # Evaluate harmonized local welfare criterion using BOTH:
            #  (i) Revenue-only D_{k,T} & Reconstructed Bill Liability C^{leg}_{k,T}
            # (ii) Complete Net Fiscal Financing F_{auto+int} & C^{leg}_{k,T}
            # across ALL economic incidence variants (statutory vs. economic shifted) and utilitarian nu=1!
            c_flat = float(sched_res["afg_legislated_liability_schedules"][blk]["C_flat_perm_pct_gdp"][str(T)])
            c_bill = float(sched_res["afg_legislated_liability_schedules"][blk]["C_leg_bill_pct_gdp"][str(T)])

            def _welfare_block(fit_f: dict[str, Any] | None, cost_base: float) -> dict[str, Any] | None:
                if fit_f is None:
                    return None
                D_val = float(fit_f["beta"])
                se_val = float(fit_f["se_cr2"])  # CR2 bias-reduced SE!
                df_val = max(float(fit_f["df_bm"]), 2.0)
                t_c90 = float(stats.t.ppf(0.95, df=df_val))
                out_inc = {}
                for vnm, st_dict in chi_sensitivity[scol].items():
                    chi_u = float(st_dict["utilitarian"])
                    chi_f = float(st_dict["flat"])
                    chi_i = float(st_dict["ineq_averse"])
                    c_u = chi_u * cost_base
                    v_star = round(c_u / D_val, 3) if D_val > 0.05 else None
                    f90 = _fieller_ratio_ci(c_u, D_val, 0.0, se_val ** 2, 0.0, z=t_c90)
                    p_v2 = round(float(stats.t.cdf((2.0 * D_val - c_u) / max(2.0 * se_val, 1e-12), df=df_val)), 4)
                    p_v5 = round(float(stats.t.cdf((5.0 * D_val - c_u) / max(5.0 * se_val, 1e-12), df=df_val)), 4)
                    # Also flat & inequality-averse break-evens
                    v_star_flat = round((chi_f * cost_base) / D_val, 3) if D_val > 0.05 else None
                    v_star_ineq = round((chi_i * cost_base) / D_val, 3) if D_val > 0.05 else None
                    out_inc[vnm] = {
                        "chi_util": chi_u,
                        "C_util_pct_gdp": round(c_u, 3),
                        "v_star_util": v_star,
                        "v_star_flat": v_star_flat,
                        "v_star_ineq_averse": v_star_ineq,
                        "fieller90_util_cr2": f90,
                        "P_pos_v2_util": p_v2,
                        "P_pos_v5_util": p_v5,
                    }
                return out_inc

            by_T[str(T)] = {
                "n_obs_rev": f_rev["n_obs"] if f_rev else 0,
                "C_flat_perm_pct_gdp": c_flat,
                "C_leg_bill_pct_gdp": c_bill,
                "D_rev_log_gdp": _strip_arrays(f_rev),
                "D_rev_lvl_gdp": _strip_arrays(f_rlvl),
                "induced_E_interest_gdp": _strip_arrays(f_int),
                "induced_E_social_gdp": _strip_arrays(f_soc),
                "induced_E_primary_gdp": _strip_arrays(f_prm),
                "net_F_auto_plus_int_gdp": _strip_arrays(f_fai),
                "net_F_total_primary_plus_int_gdp": _strip_arrays(f_ftot),
                "welfare_rev_with_bill_cost": _welfare_block(f_rev, c_bill),
                "welfare_rev_with_flat_cost": _welfare_block(f_rev, c_flat),
                "welfare_net_F_auto_int_with_bill_cost": _welfare_block(f_fai, c_bill),
            }
        instruments_out[scol] = by_T

    return {
        "economic_incidence_chi_table": chi_sensitivity,
        "harmonized_instruments_and_net_fiscal_financing": instruments_out,
        "euromod_note": "Full household-level microsimulation requires EU-SILC/EUROMOD restricted microdata; incidence ranges bound statutory vs. economic shifting using OECD EGDNA quintile accounts and empirical CIT/VAT pass-through estimates.",
    }


# ---------------------------------------------------------------------------
# 7C. Direct Common-Sample, Common-Deflator Synchronized-Bootstrap Test of B7N - B6N
# ---------------------------------------------------------------------------

def run_analysis_7c_inkind_direct_test(
    welfare_df: pd.DataFrame, raw_dir: Path
) -> dict[str, Any]:
    """7C: Direct common-sample, common-deflator, synchronized-Webb-bootstrap (B = 2,000)
    & CR2-Satterthwaite test of beta^{B7N}_h - beta^{B6N}_h (in-kind public-service cushioning!)."""
    print("[Phase V - 7C] Running direct common-sample, common-deflator synchronized-bootstrap test of B7N - B6N...")
    dp = prepare_lp_controls(welfare_df.copy())

    # Also build exact COMMON-DEFLATOR real B6G & B7G = B6G + D63 from OECD Table 14 (current-price XDC)
    # deflated by the EXACT SAME country GDP deflator (WDI NY.GDP.DEFL.ZS) so deflator differences are ZERO!
    t14 = pd.read_csv(raw_dir / "oecd_nasec_hh_gov.csv", low_memory=False)
    t14 = t14[(t14["REF_AREA"].isin(CORE_16)) & (t14["PRICE_BASE"] == "V")].copy()
    t14["year"] = pd.to_numeric(t14["TIME_PERIOD"], errors="coerce")
    t14["val"] = pd.to_numeric(t14["OBS_VALUE"], errors="coerce")
    t14 = t14.dropna(subset=["year", "val"])
    t14["year"] = t14["year"].astype(int)

    def _t14(tr: str, col: str) -> pd.DataFrame:
        s = t14[(t14["SECTOR"].isin(["S1M", "S14"])) & (t14["TRANSACTION"] == tr)].copy()
        s["sp"] = np.where(s["SECTOR"] == "S1M", 0, 1)
        s = s.sort_values(["REF_AREA", "year", "sp"]).drop_duplicates(["REF_AREA", "year"], keep="first")
        return s[["REF_AREA", "year", "val"]].rename(columns={"REF_AREA": "iso3", "val": col})

    t14_m = _t14("B6G", "t14_b6g").merge(_t14("B7G", "t14_b7g"), on=["iso3", "year"], how="outer").merge(
        _t14("D63", "t14_d63"), on=["iso3", "year"], how="left"
    )
    t14_m["t14_b7g_cons"] = t14_m["t14_b7g"].combine_first(t14_m["t14_b6g"] + t14_m["t14_d63"])
    wdi_x = pd.read_csv(raw_dir / "wdi_jpube_extra.csv")[["iso3", "year", "wdi_gdp_defl", "wdi_cpi"]]

    dp = dp.merge(t14_m, on=["iso3", "year"], how="left").merge(wdi_x, on=["iso3", "year"], how="left")
    # Common-deflator (GDP deflator) per-capita real B6G & B7G
    defl = dp["wdi_gdp_defl"].where(dp["wdi_gdp_defl"] > 0)
    dp["b6g_real_comm"] = np.where((dp["t14_b6g"] > 0) & defl.notna(), dp["t14_b6g"] / (defl * np.maximum(dp["pop"], 1e-9)), np.nan)
    dp["b7g_real_comm"] = np.where((dp["t14_b7g_cons"] > 0) & defl.notna(), dp["t14_b7g_cons"] / (defl * np.maximum(dp["pop"], 1e-9)), np.nan)
    dp["log_b6g_comm"] = 100.0 * np.log(dp["b6g_real_comm"].where(dp["b6g_real_comm"] > 0))
    dp["log_b7g_comm"] = 100.0 * np.log(dp["b7g_real_comm"].where(dp["b7g_real_comm"] > 0))

    # Also compute per-capita real NAAG levels (for exact common-level contrast!)
    dp["b6n_pc_naag"] = np.where(dp["hh_disp_real_xdc"] > 0, dp["hh_disp_real_xdc"] / np.maximum(dp["pop"], 1e-9), np.nan)
    dp["b7n_pc_naag"] = np.where(dp["hh_adj_disp_real_xdc"] > 0, dp["hh_adj_disp_real_xdc"] / np.maximum(dp["pop"], 1e-9), np.nan)

    # Shocks: test BOTH harmonized total-tax spec (afg_tax_total_imp, afg_spend_total_imp)
    # AND disaggregated-spending joint spec (afg_tax_total_imp + 4 spending components)
    joint_shocks = ["afg_tax_total_imp", "afg_spend_inv_imp", "afg_spend_cons_imp", "afg_spend_trans_imp", "afg_spend_other_imp"]
    for sc in joint_shocks + ["afg_spend_total_imp"]:
        if sc in dp.columns:
            dp[sc] = dp[sc].fillna(0.0)

    def _run_pair(col_ord: str, col_adj: str, lvl_ord: str, lvl_adj: str, shocks: list[str], seed0: int) -> dict[str, Any]:
        rows = []
        for h in [0, 1, 2, 3, 5, 8, 10]:
            dt = dp.sort_values(["iso3", "year"]).copy()
            gt = dt.groupby("iso3", sort=False)
            dt["_d_ord"] = gt[col_ord].shift(-h) - gt[col_ord].shift(1)
            dt["_d_adj"] = gt[col_adj].shift(-h) - gt[col_adj].shift(1)
            dt["_d_diff_log"] = dt["_d_adj"] - dt["_d_ord"]
            # Exact common-level contrast in % of baseline ordinary income!
            b6_base = gt[lvl_ord].shift(1)
            dt["_d_diff_lvl"] = 100.0 * ((gt[lvl_adj].shift(-h) - gt[lvl_adj].shift(1)) - (gt[lvl_ord].shift(-h) - gt[lvl_ord].shift(1))) / b6_base
            dt["_brk_irl"] = gt["irl_2015_level"].shift(-h) - gt["irl_2015_level"].shift(1)
            dt["_brk_deu"] = gt["deu_1991_level"].shift(-h) - gt["deu_1991_level"].shift(1)
            # STRICTLY IDENTICAL COMMON SAMPLE where BOTH ordinary and adjusted are non-missing!
            win = dt["year"].between(1978, 2014) & ((dt["year"] + h) <= 2019) & dt["_d_ord"].notna() & dt["_d_adj"].notna()
            wdf = dt[win].copy()
            f_ord = _fit_direct_dep(wdf, "_d_ord", shocks, "afg_tax_total_imp", AUG_CTRLS, bw=max(h + 1, 2), n_boot=2000, seed=seed0 + h)
            f_adj = _fit_direct_dep(wdf, "_d_adj", shocks, "afg_tax_total_imp", AUG_CTRLS, bw=max(h + 1, 2), n_boot=2000, seed=seed0 + h)
            f_dif = _fit_direct_dep(wdf, "_d_diff_log", shocks, "afg_tax_total_imp", AUG_CTRLS, bw=max(h + 1, 2), n_boot=2000, seed=seed0 + h)
            f_lvl = _fit_direct_dep(wdf, "_d_diff_lvl", shocks, "afg_tax_total_imp", AUG_CTRLS, bw=max(h + 1, 2), n_boot=2000, seed=seed0 + h)
            if f_ord is None or f_adj is None or f_dif is None:
                continue
            rows.append({
                "h": h,
                "n_obs_common": f_dif["n_obs"],
                "n_countries_common": f_dif["n_countries"],
                "beta_ordinary_pct": round(f_ord["beta"], 3),
                "se_cl_ordinary": round(f_ord["se_cl"], 3),
                "p_webb_ordinary": round(f_ord["p_webb"], 4),
                "beta_adjusted_pct": round(f_adj["beta"], 3),
                "se_cl_adjusted": round(f_adj["se_cl"], 3),
                "p_webb_adjusted": round(f_adj["p_webb"], 4),
                "diff_adj_minus_ord_log_pp": round(f_dif["beta"], 3),
                "se_diff_dk": round(f_dif["se_dk"], 3),
                "se_diff_cl": round(f_dif["se_cl"], 3),
                "se_diff_cr2": round(f_dif["se_cr2"], 3),
                "df_bm_diff": round(f_dif["df_bm"], 2),
                "p_diff_cr2": round(f_dif["p_cr2"], 4),
                "p_diff_webb_sync": round(f_dif["p_webb"], 4),
                "ci90_diff_webb": [round(x, 3) for x in f_dif["ci90_webb"]],
                "diff_common_level_pct_base_ord": round(f_lvl["beta"], 3) if f_lvl else None,
                "p_diff_lvl_webb": round(f_lvl["p_webb"], 4) if f_lvl else None,
            })
        return {"by_horizon": rows}

    return {
        "naag_B7N_vs_B6N_common_sample_joint_spend": _run_pair("log_yd_pc", "log_yad_pc", "b6n_pc_naag", "b7n_pc_naag", joint_shocks, 9300),
        "naag_B7N_vs_B6N_common_sample_agg_spend": _run_pair("log_yd_pc", "log_yad_pc", "b6n_pc_naag", "b7n_pc_naag", ["afg_tax_total_imp", "afg_spend_total_imp"], 9350),
        "table14_common_deflator_B7G_vs_B6G_joint_spend": _run_pair("log_b6g_comm", "log_b7g_comm", "b6g_real_comm", "b7g_real_comm", joint_shocks, 9400),
    }


# ---------------------------------------------------------------------------
# Audit 8: Full Accounting & Reproducibility Audit
# ---------------------------------------------------------------------------

def run_analysis_8_accounting_audit(
    core16: pd.DataFrame, raw_dir: Path
) -> dict[str, Any]:
    """Audit 8:
      8.1 GDP deflator vs. CPI real-revenue deflator sensitivity
      8.2 Pure VAT (T_5111) vs. Total Goods (T_5000) pass-through & composition audit
      8.3 General government (S13) vs. Central + SSC (S1311 + S1314) federal wedge check
      8.4 Updated 2024 final & 2025 preliminary OECD Revenue Statistics descriptive snapshot
      8.5 Effective sample sizes & independent plan counts by tax instrument."""
    print("[Phase V - Audit 8] Running deflator, pure-VAT, S13-vs-central, and 2024/2025 accounting audits...")
    wdi_x = pd.read_csv(raw_dir / "wdi_jpube_extra.csv")[["iso3", "year", "wdi_cpi", "wdi_gdp_defl"]]
    rev26 = pd.read_csv(raw_dir / "oecd_revenue_stats_2026.csv", low_memory=False)
    rev26["year"] = pd.to_numeric(rev26["TIME_PERIOD"], errors="coerce")
    rev26["val"] = pd.to_numeric(rev26["OBS_VALUE"], errors="coerce")
    rev26 = rev26.dropna(subset=["year", "val"])
    rev26["year"] = rev26["year"].astype(int)

    # 8.1 GDP-deflator vs. CPI-deflated real tax revenue!
    # Real revenue (GDP deflator): log_rev_pc = log(tau * RGDP_pc)
    # Real revenue (CPI deflator): log_rev_cpi_pc = log(tau * RGDP_pc * (GDP_defl / CPI))
    d = core16.merge(wdi_x, on=["iso3", "year"], how="left").sort_values(["iso3", "year"]).reset_index(drop=True)
    d["log_rev_cpi_pc"] = d["log_rev_pc"] + np.log(
        np.where((d["wdi_gdp_defl"] > 0) & (d["wdi_cpi"] > 0), d["wdi_gdp_defl"] / d["wdi_cpi"], np.nan)
    )
    # Compare D_1, D_5, D_10 on identical non-missing overlap of GDP-deflated vs CPI-deflated real revenue!
    d_cpi = d.copy()
    d_cpi["log_rev_pc"] = d_cpi["log_rev_cpi_pc"]
    dt_gdp_def = _compute_panel_D_T(
        d[d["log_rev_cpi_pc"].notna() | (~d["year"].between(1978, 2019))].copy(),
        ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, n_boot=1499, seed=9501,
    )
    dt_cpi_def = _compute_panel_D_T(
        d_cpi, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, n_boot=1499, seed=9502,
    )
    deflator_audit = {
        "n_core16_1978_2019_with_cpi_and_defl": int(d[d["year"].between(1978, 2019)]["log_rev_cpi_pc"].notna().sum()),
        "D_T_gdp_deflator": {str(T): {"D_cum": round(float(dt_gdp_def[str(T)]["D_cum_pct_rev0"]), 3), "ci90": [round(float(x), 3) for x in dt_gdp_def[str(T)]["ci90_webb_cum"]]} for T in (1, 5, 10)},
        "D_T_cpi_deflator": {str(T): {"D_cum": round(float(dt_cpi_def[str(T)]["D_cum_pct_rev0"]), 3), "ci90": [round(float(x), 3) for x in dt_cpi_def[str(T)]["ci90_webb_cum"]]} for T in (1, 5, 10)},
    }

    # 8.2 Pure VAT (T_5111) vs. Total Goods (T_5000) in Core-16
    r16 = rev26[rev26["REF_AREA"].isin(CORE_16)].copy()
    s13_piv = (
        r16[(r16["SECTOR"] == "S13") & (r16["STANDARD_REVENUE"].isin(["_T", "T_5000", "T_5111"]))]
        .groupby(["REF_AREA", "year", "STANDARD_REVENUE"], as_index=False)["val"].mean()
        .pivot(index=["REF_AREA", "year"], columns="STANDARD_REVENUE", values="val")
        .reset_index().rename(columns={"REF_AREA": "iso3", "_T": "s13_tot", "T_5000": "s13_goods", "T_5111": "s13_vat"})
    )
    s13_piv.columns.name = None
    d_vat = core16.merge(s13_piv, on=["iso3", "year"], how="left")
    vat_sh_23 = s13_piv[(s13_piv["year"] == 2023) & (s13_piv["s13_vat"].notna())]
    vat_share_of_goods = float((vat_sh_23["s13_vat"] / vat_sh_23["s13_goods"]).mean())

    # Compare AFG goods-shock pass-through onto pure VAT (T_5111) vs total goods (T_5000) at h=0,1,3,5
    vat_vs_goods_pt = {}
    for h in (0, 1, 3, 5):
        fv = _fit_panel_lp_single(d_vat, "s13_vat", ["afg_tax_goods_imp", "afg_tax_direct_imp", "afg_spend_total_imp"], "afg_tax_goods_imp", h, 1.0, AUG_CTRLS)
        fg = _fit_panel_lp_single(d_vat, "s13_goods", ["afg_tax_goods_imp", "afg_tax_direct_imp", "afg_spend_total_imp"], "afg_tax_goods_imp", h, 1.0, AUG_CTRLS)
        vat_vs_goods_pt[str(h)] = {
            "pure_vat_T5111_pp": round(fv["beta"], 3) if fv else None,
            "pure_vat_se_cl": round(fv["se_cl"], 3) if fv else None,
            "total_goods_T5000_pp": round(fg["beta"], 3) if fg else None,
            "total_goods_se_cl": round(fg["se_cl"], 3) if fg else None,
        }

    # 8.3 General Government (S13) vs. Central + SSC (S1311 + S1314) coverage check!
    sec_piv = (
        r16[r16["STANDARD_REVENUE"] == "_T"]
        .groupby(["REF_AREA", "year", "SECTOR"], as_index=False)["val"].mean()
        .pivot(index=["REF_AREA", "year"], columns="SECTOR", values="val")
        .reset_index().rename(columns={"REF_AREA": "iso3"})
    )
    sec_piv.columns.name = None
    sec_piv["central_plus_ssc"] = sec_piv["S1311"].fillna(0.0) + sec_piv["S1314"].fillna(0.0)
    sec_piv.loc[sec_piv["S1311"].isna(), "central_plus_ssc"] = np.nan
    sec_piv["subnational_wedge_pp"] = sec_piv["S13"] - sec_piv["central_plus_ssc"]
    wedge_2023 = (
        sec_piv[sec_piv["year"] == 2023].set_index("iso3")[["S13", "central_plus_ssc", "subnational_wedge_pp"]]
        .round(2).to_dict(orient="index")
    )
    d_cen = core16.merge(sec_piv[["iso3", "year", "central_plus_ssc"]], on=["iso3", "year"], how="left")
    d_cen["log_rev_pc"] = d_cen["log_y_pc"] + np.log(np.where(d_cen["central_plus_ssc"] > 0, d_cen["central_plus_ssc"] / 100.0, np.nan))
    dt_central = _compute_panel_D_T(
        d_cen, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, n_boot=1499, seed=9550,
    )
    sector_audit = {
        "mean_subnational_wedge_2023_pp": round(float(sec_piv[sec_piv["year"] == 2023]["subnational_wedge_pp"].mean()), 2),
        "max_subnational_wedge_2023": max(
            ((iso, v["subnational_wedge_pp"]) for iso, v in wedge_2023.items() if pd.notna(v["subnational_wedge_pp"])),
            key=lambda x: x[1],
        ),
        "wedge_by_country_2023": wedge_2023,
        "D_T_central_plus_ssc": {
            str(T): {
                "D_cum": round(float(dt_central[str(T)]["D_cum_pct_rev0"]), 3),
                "ci90": [round(float(x), 3) for x in dt_central[str(T)]["ci90_webb_cum"]],
            }
            for T in (1, 5, 10)
        },
    }

    # 8.4 Updated 2024 final & 2025 preliminary OECD Revenue Statistics descriptive snapshot
    snap_rows = {}
    for iso in CORE_16:
        si = s13_piv[s13_piv["iso3"] == iso].set_index("year")["s13_tot"]
        sv = s13_piv[s13_piv["iso3"] == iso].set_index("year")["s13_vat"]
        snap_rows[iso] = {
            "tau_2023_pct": round(float(si.get(2023, np.nan)), 2) if pd.notna(si.get(2023, np.nan)) else None,
            "tau_2024_pct": round(float(si.get(2024, np.nan)), 2) if pd.notna(si.get(2024, np.nan)) else None,
            "tau_2025_prelim_pct": round(float(si.get(2025, np.nan)), 2) if pd.notna(si.get(2025, np.nan)) else None,
            "pure_vat_2023_pct": round(float(sv.get(2023, np.nan)), 2) if pd.notna(sv.get(2023, np.nan)) else None,
            "pure_vat_2024_pct": round(float(sv.get(2024, np.nan)), 2) if pd.notna(sv.get(2024, np.nan)) else None,
        }
    vals_23 = [v["tau_2023_pct"] for v in snap_rows.values() if v["tau_2023_pct"] is not None]
    vals_24 = [v["tau_2024_pct"] for v in snap_rows.values() if v["tau_2024_pct"] is not None]
    vals_25 = [v["tau_2025_prelim_pct"] for v in snap_rows.values() if v["tau_2025_prelim_pct"] is not None]

    # 8.5 Instrument effective sample sizes & independent plan inventory
    inst_counts = {}
    w_afg = core16[core16["year"].between(1978, 2014)]
    for nm, col in [
        ("total_tax", "afg_tax_total_imp"), ("direct_tax", "afg_tax_direct_imp"),
        ("indirect_tax", "afg_tax_indirect_imp"), ("pit", "afg_tax_personal_imp"),
        ("cit", "afg_tax_corporate_imp"), ("goods_vat", "afg_tax_goods_imp"), ("property", "afg_tax_property_imp"),
    ]:
        pls = _extract_consolidation_plans(core16, col, gap_max=1)
        nz = w_afg[col].fillna(0.0).abs() > 1e-6
        inst_counts[nm] = {
            "nonzero_country_years": int(nz.sum()),
            "countries": int(w_afg.loc[nz, "iso3"].nunique()),
            "independent_plans": int(len(pls)),
            "mean_abs_shock_pct_gdp": round(float(w_afg.loc[nz, col].abs().mean()), 3) if nz.any() else 0.0,
        }

    return {
        "8_1_gdp_vs_cpi_deflator": deflator_audit,
        "8_2_pure_vat_T5111_vs_goods_T5000": {
            "core15_mean_vat_share_of_T5000_2023": round(vat_share_of_goods, 3),
            "afg_goods_shock_passthrough": vat_vs_goods_pt,
        },
        "8_3_general_S13_vs_central_plus_SSC": sector_audit,
        "8_4_oecd_2024_2025_descriptive_update": {
            "core16_mean_2023_pct": round(float(np.mean(vals_23)), 2),
            "core16_mean_2024_pct": round(float(np.mean(vals_24)), 2) if vals_24 else None,
            "core16_n_with_2024": len(vals_24),
            "core16_mean_2025_prelim_pct": round(float(np.mean(vals_25)), 2) if vals_25 else None,
            "core16_n_with_2025": len(vals_25),
            "by_country": snap_rows,
        },
        "8_5_instrument_effective_samples": inst_counts,
    }


def run_all_phase5(repo_root: Path) -> dict[str, Any]:
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    core16 = prepare_lp_controls(pd.read_csv(proc_dir / "causal_panel_16.csv"))
    welfare_df, meta = build_welfare_panel()

    res_7a = run_analysis_7a_liability_and_reconciliation(core16, welfare_df, raw_dir)
    res_7bd = run_analysis_7bd_harmonized_welfare_and_incidence(welfare_df, meta, res_7a)
    res_7c = run_analysis_7c_inkind_direct_test(welfare_df, raw_dir)
    res_8 = run_analysis_8_accounting_audit(core16, raw_dir)

    out = {
        "analysis_7a_liability_and_reconciliation": res_7a,
        "analysis_7bd_harmonized_welfare_and_incidence": res_7bd,
        "analysis_7c_inkind_direct_test": res_7c,
        "analysis_8_accounting_audit": res_8,
    }
    res_path = repo_root / "results" / "jpube_phase5_welfare.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Phase V results to {res_path}")
    return out
