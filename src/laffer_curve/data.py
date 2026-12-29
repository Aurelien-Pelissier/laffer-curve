"""Data harmonization and panel construction for the dynamic Laffer curve project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OECD_38 = [
    "AUS", "AUT", "BEL", "CAN", "CHL", "COL", "CRI", "CZE", "DNK", "EST",
    "FIN", "FRA", "DEU", "GRC", "HUN", "ISL", "IRL", "ISR", "ITA", "JPN",
    "KOR", "LVA", "LTU", "LUX", "MEX", "NLD", "NZL", "NOR", "POL", "PRT",
    "SVK", "SVN", "ESP", "SWE", "CHE", "TUR", "GBR", "USA",
]

CORE_16 = [
    "AUS", "AUT", "BEL", "CAN", "DEU", "DNK", "ESP", "FIN",
    "FRA", "GBR", "IRL", "ITA", "JPN", "PRT", "SWE", "USA",
]

COUNTRY_REGIME = {
    "AUS": "Anglo-Saxon",
    "CAN": "Anglo-Saxon",
    "GBR": "Anglo-Saxon",
    "IRL": "Anglo-Saxon",
    "USA": "Anglo-Saxon",
    "DNK": "Nordic",
    "FIN": "Nordic",
    "SWE": "Nordic",
    "AUT": "Continental",
    "BEL": "Continental",
    "DEU": "Continental",
    "FRA": "Continental",
    "ESP": "Southern",
    "ITA": "Southern",
    "PRT": "Southern",
    "JPN": "East Asian",
}

COUNTRY_NAME = {
    "AUS": "Australia",
    "AUT": "Austria",
    "BEL": "Belgium",
    "CAN": "Canada",
    "DEU": "Germany",
    "DNK": "Denmark",
    "ESP": "Spain",
    "FIN": "Finland",
    "FRA": "France",
    "GBR": "United Kingdom",
    "IRL": "Ireland",
    "ITA": "Italy",
    "JPN": "Japan",
    "PRT": "Portugal",
    "SWE": "Sweden",
    "USA": "United States",
    "NLD": "Netherlands",
}

AFG_BLOCKS = [
    (2, "tax_income"),
    (9, "tax_property"),
    (16, "tax_personal"),
    (23, "tax_corporate"),
    (30, "tax_goods"),
    (37, "tax_nyc_pc"),
    (44, "tax_nyc"),
    (51, "tax_other"),
    (58, "spend_cons"),
    (65, "spend_sal"),
    (72, "spend_inv"),
    (79, "spend_trans"),
    (86, "spend_nyc"),
    (93, "spend_other"),
    (100, "tax_total"),
    (107, "spend_total"),
]


def load_pwt(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_stata(raw_dir / "pwt110.dta")
    df = df[df["countrycode"].isin(OECD_38)].copy()
    keep = [
        "countrycode", "country", "year",
        "rgdpna", "rgdpo", "rgdpe", "rnna", "rkna", "delta",
        "rtfpna", "ctfp", "hc", "emp", "avh", "pop", "labsh",
        "csh_i", "csh_g", "csh_c", "csh_x", "csh_m", "irr",
    ]
    keep = [c for c in keep if c in df.columns]
    df = df[keep].rename(columns={"countrycode": "iso3", "country": "country_name"})
    df["year"] = df["year"].astype(int)
    # Per-capita & intensive state variables (log units)
    df["y_pc"] = df["rgdpna"] / df["pop"]
    df["k_pc"] = df["rnna"] / df["pop"]
    # Labor input per capita: total hours per capita (emp * avh / pop); also keep emp / pop
    df["emp_pc"] = df["emp"] / df["pop"]
    df["hours_pc"] = (df["emp"] * df["avh"]) / df["pop"]
    df["log_y"] = np.log(df["rgdpna"].where(df["rgdpna"] > 0))
    df["log_y_pc"] = np.log(df["y_pc"].where(df["y_pc"] > 0))
    df["log_k"] = np.log(df["rnna"].where(df["rnna"] > 0))
    df["log_k_pc"] = np.log(df["k_pc"].where(df["k_pc"] > 0))
    df["log_tfp"] = np.log(df["rtfpna"].where(df["rtfpna"] > 0))
    df["log_hc"] = np.log(df["hc"].where(df["hc"] > 0))
    df["log_l_pc"] = np.log(df["hours_pc"].where(df["hours_pc"] > 0))
    df["log_emp_pc"] = np.log(df["emp_pc"].where(df["emp_pc"] > 0))
    df["log_pop"] = np.log(df["pop"].where(df["pop"] > 0))
    df["alpha_k"] = 1.0 - df["labsh"]
    return df


def load_oecd_revenue(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "oecd_revenue_stats.csv", low_memory=False)
    df = df[df["SECTOR"] == "S13"].copy()
    code_map = {
        "_T": "tax_total",
        "T_1000": "tax_1000_income",
        "T_1100": "tax_pit",
        "T_1200": "tax_cit",
        "T_2000": "tax_ssc",
        "T_3000": "tax_payroll",
        "T_4000": "tax_property",
        "T_5000": "tax_goods",
        "T_6000": "tax_other",
    }
    df = df[df["STANDARD_REVENUE"].isin(code_map)].copy()
    df["col"] = df["STANDARD_REVENUE"].map(code_map)
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df["TIME_PERIOD"] = pd.to_numeric(df["TIME_PERIOD"], errors="coerce")
    df = df.dropna(subset=["TIME_PERIOD"])
    df["year"] = df["TIME_PERIOD"].astype(int)
    piv = (
        df.groupby(["REF_AREA", "year", "col"], as_index=False)["OBS_VALUE"]
        .mean()
        .pivot(index=["REF_AREA", "year"], columns="col", values="OBS_VALUE")
        .reset_index()
        .rename(columns={"REF_AREA": "iso3"})
    )
    piv.columns.name = None
    # Convert from percentage points (e.g. 34.2) to shares? Keep in % of GDP cleanly
    # and compute direct vs indirect revenue decomposition
    piv["tax_direct"] = piv["tax_1000_income"].fillna(0) + piv["tax_ssc"].fillna(0) + piv["tax_payroll"].fillna(0)
    piv.loc[piv["tax_1000_income"].isna() & piv["tax_ssc"].isna(), "tax_direct"] = np.nan
    piv["tax_labor_eff"] = piv["tax_pit"].fillna(0) + piv["tax_ssc"].fillna(0) + piv["tax_payroll"].fillna(0)
    piv.loc[piv["tax_pit"].isna(), "tax_labor_eff"] = np.nan
    piv["tax_capital_eff"] = piv["tax_cit"].fillna(0) + piv["tax_property"].fillna(0)
    piv.loc[piv["tax_cit"].isna(), "tax_capital_eff"] = np.nan
    return piv


def load_oecd_statutory_rates(raw_dir: Path) -> pd.DataFrame:
    cit = pd.read_csv(raw_dir / "oecd_statutory_cit.csv", low_memory=False)
    cit["OBS_VALUE"] = pd.to_numeric(cit["OBS_VALUE"], errors="coerce")
    cit = cit[cit["MEASURE"] == "CIT_C"].copy()
    cit["year"] = cit["TIME_PERIOD"].astype(int)
    cit_agg = (
        cit.groupby(["REF_AREA", "year"], as_index=False)["OBS_VALUE"]
        .mean()
        .rename(columns={"REF_AREA": "iso3", "OBS_VALUE": "stat_cit_rate"})
    )

    pit = pd.read_csv(raw_dir / "oecd_avg_pit.csv", low_memory=False)
    pit["OBS_VALUE"] = pd.to_numeric(pit["OBS_VALUE"], errors="coerce")
    pit = pit[pit["INCOME_PRINCIPAL"] == "AW100"].copy()
    pit["year"] = pit["TIME_PERIOD"].astype(int)
    pit_agg = (
        pit.groupby(["REF_AREA", "year"], as_index=False)["OBS_VALUE"]
        .mean()
        .rename(columns={"REF_AREA": "iso3", "OBS_VALUE": "avg_pit_ssc_aw100"})
    )
    out = cit_agg.merge(pit_agg, on=["iso3", "year"], how="outer")

    marg_path = raw_dir / "oecd_marg_pit.csv"
    if marg_path.exists():
        mp = pd.read_csv(marg_path, low_memory=False)
        mp["OBS_VALUE"] = pd.to_numeric(mp["OBS_VALUE"], errors="coerce")
        mp = mp[(mp["INCOME_PRINCIPAL"] == "AW100") & (mp["MEASURE"] == "PIT_EESSC")].copy()
        mp["year"] = mp["TIME_PERIOD"].astype(int)
        mp_agg = (
            mp.groupby(["REF_AREA", "year"], as_index=False)["OBS_VALUE"]
            .mean()
            .rename(columns={"REF_AREA": "iso3", "OBS_VALUE": "marg_pit_ssc_aw100"})
        )
        out = out.merge(mp_agg, on=["iso3", "year"], how="outer")
        out["pit_progressivity_wedge"] = out["marg_pit_ssc_aw100"] - out["avg_pit_ssc_aw100"]
        out["pit_marg_avg_ratio"] = out["marg_pit_ssc_aw100"] / out["avg_pit_ssc_aw100"].where(
            out["avg_pit_ssc_aw100"] > 1.0
        )

    top_path = raw_dir / "oecd_top_pit.csv"
    if top_path.exists():
        tp = pd.read_csv(top_path, low_memory=False)
        tp["OBS_VALUE"] = pd.to_numeric(tp["OBS_VALUE"], errors="coerce")
        tp["year"] = tp["TIME_PERIOD"].astype(int)
        for meas, cname in [("TS_PIT", "top_stat_pit_rate"), ("PIT_SSC_R_TH", "top_pit_ssc_rate")]:
            sub_tp = tp[tp["MEASURE"] == meas]
            if len(sub_tp) > 0:
                agg_tp = (
                    sub_tp.groupby(["REF_AREA", "year"], as_index=False)["OBS_VALUE"]
                    .mean()
                    .rename(columns={"REF_AREA": "iso3", "OBS_VALUE": cname})
                )
                out = out.merge(agg_tp, on=["iso3", "year"], how="outer")

    tf_path = raw_dir / "taxfoundation_cit_hist.csv"
    if tf_path.exists():
        tf = pd.read_csv(tf_path, low_memory=False)
        tf["rate"] = pd.to_numeric(tf["rate"], errors="coerce")
        tf["year"] = pd.to_numeric(tf["year"], errors="coerce")
        tf = tf.dropna(subset=["iso_3", "year"]).copy()
        tf["year"] = tf["year"].astype(int)
        tf_agg = (
            tf.groupby(["iso_3", "year"], as_index=False)["rate"]
            .mean()
            .rename(columns={"iso_3": "iso3", "rate": "stat_cit_rate_tf"})
        )
        out = out.merge(tf_agg, on=["iso3", "year"], how="outer")
        out["stat_cit_rate_hist"] = out["stat_cit_rate"].combine_first(out["stat_cit_rate_tf"])
    else:
        out["stat_cit_rate_hist"] = out["stat_cit_rate"]
    return out


def load_oecd_msti(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "oecd_msti_rd.csv", low_memory=False)
    mmap = {
        "G": "rd_gerd",
        "B": "rd_berd",
        "H": "rd_herd",
        "GV": "rd_gov_perf",
        "G_FG": "rd_gov_funded",
        "G_FB": "rd_bus_funded",
    }
    df = df[df["MEASURE"].isin(mmap)].copy()
    df["col"] = df["MEASURE"].map(mmap)
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df["year"] = df["TIME_PERIOD"].astype(int)
    piv = (
        df.groupby(["REF_AREA", "year", "col"], as_index=False)["OBS_VALUE"]
        .mean()
        .pivot(index=["REF_AREA", "year"], columns="col", values="OBS_VALUE")
        .reset_index()
        .rename(columns={"REF_AREA": "iso3"})
    )
    piv.columns.name = None
    return piv


def load_oecd_cofog(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "oecd_cofog_spending.csv", low_memory=False)
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df["year"] = df["TIME_PERIOD"].astype(int)
    # Prefer consolidated total S13; take mean across duplicate counterpart tags only after selecting _T/S1
    if "COUNTERPART_SECTOR" in df.columns:
        pref = df[df["COUNTERPART_SECTOR"].isin(["S1", "_Z", "_T"])]
        if len(pref) > 0:
            df = pref.copy()
    # Pivot OTE by COFOG function in XDC
    ote = (
        df[df["TRANSACTION"] == "OTE"]
        .groupby(["REF_AREA", "year", "EXPENDITURE"], as_index=False)["OBS_VALUE"]
        .max()
        .pivot(index=["REF_AREA", "year"], columns="EXPENDITURE", values="OBS_VALUE")
        .reset_index()
        .rename(columns={"REF_AREA": "iso3"})
    )
    ote.columns.name = None
    tot = ote["_T"].where(ote["_T"] > 0)
    out = ote[["iso3", "year"]].copy()
    for code, name in [
        ("GF01", "cofog_sh_genpub"),
        ("GF02", "cofog_sh_defense"),
        ("GF03", "cofog_sh_safety"),
        ("GF04", "cofog_sh_econ"),
        ("GF05", "cofog_sh_env"),
        ("GF06", "cofog_sh_housing"),
        ("GF07", "cofog_sh_health"),
        ("GF08", "cofog_sh_culture"),
        ("GF09", "cofog_sh_educ"),
        ("GF10", "cofog_sh_socprot"),
    ]:
        if code in ote.columns:
            out[name] = ote[code] / tot

    # Gross fixed capital formation (public investment) as share of total OTE
    p51g = (
        df[(df["TRANSACTION"] == "P51G") & (df["EXPENDITURE"] == "_T")]
        .groupby(["REF_AREA", "year"], as_index=False)["OBS_VALUE"]
        .max()
        .rename(columns={"REF_AREA": "iso3", "OBS_VALUE": "p51g_xdc"})
    )
    out = out.merge(p51g, on=["iso3", "year"], how="left")
    out["cofog_sh_pubinv"] = out["p51g_xdc"] / tot
    out = out.drop(columns=["p51g_xdc"])
    # Productive public spending share (Kneller, Bleaney & Gemmell 1999 classification:
    # economic affairs/infrastructure + education + health + housing)
    out["cofog_sh_productive"] = (
        out["cofog_sh_econ"].fillna(0)
        + out["cofog_sh_educ"].fillna(0)
        + out["cofog_sh_health"].fillna(0)
    )
    out.loc[
        out["cofog_sh_econ"].isna() | out["cofog_sh_educ"].isna() | out["cofog_sh_health"].isna(),
        "cofog_sh_productive",
    ] = np.nan
    # Narrow core productive share: economic affairs/infrastructure + education
    out["cofog_sh_prod_narrow"] = out["cofog_sh_econ"] + out["cofog_sh_educ"]
    # Sanity clamp shares strictly to [0, 1]
    for c in out.columns:
        if c.startswith("cofog_sh_"):
            out.loc[(out[c] < 0) | (out[c] > 1), c] = np.nan
    return out


def load_imf(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "imf_fiscal.csv")
    piv = (
        df.groupby(["iso3", "year", "indicator"], as_index=False)["value"]
        .mean()
        .pivot(index=["iso3", "year"], columns="indicator", values="value")
        .reset_index()
    )
    piv.columns.name = None
    # Unified gross debt (% GDP): prefer WEO GGXWDG_NGDP where available, backfill with PFMH d
    piv["debt_gdp"] = piv["imf_GGXWDG_NGDP"].combine_first(piv["imf_d"])
    piv["gov_exp_gdp"] = piv["imf_exp"]
    piv["gov_prim_exp_gdp"] = piv["imf_prim_exp"]
    piv["gov_rev_gdp"] = piv["imf_rev"]
    piv["gov_int_gdp"] = piv["imf_ie"]
    piv["gov_pb_gdp"] = piv["imf_pb"]
    # Implicit effective interest rate on public debt: ie_t / d_{t-1}
    piv = piv.sort_values(["iso3", "year"])
    d_lag = piv.groupby("iso3")["debt_gdp"].shift(1)
    piv["implicit_debt_rate"] = np.where(d_lag > 5.0, piv["gov_int_gdp"] / d_lag, np.nan)
    return piv


def load_wdi(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "world_bank_wdi.csv")
    piv = (
        df.groupby(["iso3", "year", "indicator"], as_index=False)["value"]
        .mean()
        .pivot(index=["iso3", "year"], columns="indicator", values="value")
        .reset_index()
    )
    piv.columns.name = None
    return piv


def load_afg2019_shocks(raw_dir: Path) -> pd.DataFrame:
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

    for col_idx, name in AFG_BLOCKS:
        u = pd.to_numeric(sub.iloc[:, col_idx], errors="coerce").fillna(0.0)
        a = pd.to_numeric(sub.iloc[:, col_idx + 1], errors="coerce").fillna(0.0)
        fut = sum(
            pd.to_numeric(sub.iloc[:, col_idx + k], errors="coerce").fillna(0.0)
            for k in range(2, 7)
        )
        out[f"afg_{name}_u"] = u.values
        out[f"afg_{name}_a"] = a.values
        out[f"afg_{name}_imp"] = (u + a).values  # contemporaneous implemented shock (% GDP_{t-1})
        out[f"afg_{name}_fut"] = fut.values      # announced for t+1..t+5 (% GDP_{t-1})
        out[f"afg_{name}_plan"] = (u + fut).values  # total new plan innovation at t

    # Direct vs indirect aggregated tax shocks (also cross-checked with eviews_hierarchical)
    out["afg_tax_direct_imp"] = (
        out["afg_tax_income_imp"] + out["afg_tax_property_imp"]
    )
    out["afg_tax_direct_u"] = out["afg_tax_income_u"] + out["afg_tax_property_u"]
    out["afg_tax_indirect_imp"] = out["afg_tax_goods_imp"]
    out["afg_tax_indirect_u"] = out["afg_tax_goods_u"]

    # Also cross-check hierarchical eviews sheet totals and bring in plan dummies + cost of debt
    eh = pd.read_excel(xlsx, sheet_name="eviews_hierarchical")
    eh = eh[eh["Country"].isin(CORE_16)].copy()
    eh = eh.rename(columns={"Country": "iso3", "Year": "year"})
    eh["year"] = eh["year"].astype(int)
    eh_keep = eh[[
        "iso3", "year",
        "IMF_TAX_UT", "IMF_TAX_ATT", "IMF_TAX_TOT",
        "IMF_SPND_UT", "IMF_SPND_ATT", "IMF_SPND_TOT",
        "IMF_TB", "IMF_EB", "IMF_DB", "IMF_IB", "IMF_CB", "IMF_TRB",
        "r_lo", "r_sh",
    ]].rename(columns={
        "IMF_TAX_UT": "afg_eh_tax_u",
        "IMF_TAX_ATT": "afg_eh_tax_a",
        "IMF_TAX_TOT": "afg_eh_tax_tot",
        "IMF_SPND_UT": "afg_eh_spend_u",
        "IMF_SPND_ATT": "afg_eh_spend_a",
        "IMF_SPND_TOT": "afg_eh_spend_tot",
        "IMF_TB": "afg_dummy_tb",
        "IMF_EB": "afg_dummy_eb",
        "IMF_DB": "afg_dummy_db",
        "IMF_IB": "afg_dummy_ib",
        "IMF_CB": "afg_dummy_cb",
        "IMF_TRB": "afg_dummy_trb",
        "r_lo": "afg_long_rate",
        "r_sh": "afg_short_rate",
    })
    out = out.merge(eh_keep, on=["iso3", "year"], how="left")
    out["in_afg_window"] = 1
    return out


def load_imf_ext_shocks(raw_dir: Path) -> pd.DataFrame | None:
    path = raw_dir / "imf_consolidation_ext.dta"
    if not path.exists():
        return None
    df = pd.read_stata(path)
    df = df.rename(columns={"ccode": "iso3"})
    df["year"] = df["year"].astype(int)
    # When TOTAL == 0, share_spend_cons is NaN; impute split as 0 when TOTAL == 0
    tot = df["TOTAL"].fillna(0.0)
    sh_sp = df["share_spend_cons"]
    df["ext_consol_total"] = tot
    df["ext_spend_shock"] = np.where(tot == 0, 0.0, tot * sh_sp)
    df["ext_tax_shock"] = np.where(tot == 0, 0.0, tot * (1.0 - sh_sp))
    return df[["iso3", "year", "ext_consol_total", "ext_tax_shock", "ext_spend_shock", "OGAP", "RYIELD"]].rename(
        columns={"OGAP": "ext_output_gap", "RYIELD": "ext_real_yield"}
    )


def build_us_ramey_panel(raw_dir: Path, pwt_df: pd.DataFrame, rev_df: pd.DataFrame) -> pd.DataFrame:
    ram = pd.read_csv(raw_dir / "ramey2016_us_tax.csv")
    ram["date"] = pd.to_datetime(ram["date"])
    ram["year"] = ram["date"].dt.year
    # Sum quarterly exogenous Romer & Romer (2010) tax liability changes (% GDP) to annual
    ann = (
        ram.groupby("year", as_index=False)
        .agg(
            rr_exog_tax=("exogenrratio", lambda s: s.sum(min_count=1)),
            rr_endog_tax=("endognrratio", lambda s: s.sum(min_count=1)),
            rr_unantic_tax=("rrtaxu", lambda s: s.sum(min_count=1)),
            rr_tax_news=("taxnews", lambda s: s.sum(min_count=1)),
            us_rgdp_q=("rgdp", "mean"),
            us_rinv_q=("rinv", "mean"),
            us_tothours_q=("tothours", "mean"),
            us_nfedtax_gdp=("nfedtaxrev", "mean"),
            us_ngdp=("ngdp", "mean"),
            n_quarters=("date", "count"),
        )
    )
    ann["rr_nfedtax_pct_gdp"] = 100.0 * ann["us_nfedtax_gdp"] / ann["us_ngdp"]
    ann["rr_log_rgdp"] = np.log(ann["us_rgdp_q"].where(ann["us_rgdp_q"] > 0))
    ann["rr_log_rinv"] = np.log(ann["us_rinv_q"].where(ann["us_rinv_q"] > 0))
    ann["rr_log_hours"] = np.log(ann["us_tothours_q"].where(ann["us_tothours_q"] > 0))
    pwt_us = pwt_df[pwt_df["iso3"] == "USA"].drop(columns=["iso3", "country_name"])
    rev_us = rev_df[rev_df["iso3"] == "USA"].drop(columns=["iso3"])
    merged = ann.merge(pwt_us, on="year", how="outer").merge(rev_us, on="year", how="left")
    merged["iso3"] = "USA"
    merged = merged.sort_values("year").reset_index(drop=True)
    return merged


def build_all_panels(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pwt = load_pwt(raw_dir)
    rev = load_oecd_revenue(raw_dir)
    stat = load_oecd_statutory_rates(raw_dir)
    msti = load_oecd_msti(raw_dir)
    cofog = load_oecd_cofog(raw_dir)
    imf = load_imf(raw_dir)
    wdi = load_wdi(raw_dir)
    afg = load_afg2019_shocks(raw_dir)
    ext = load_imf_ext_shocks(raw_dir)

    panel = (
        pwt[pwt["year"].between(1960, 2023)]
        .merge(rev, on=["iso3", "year"], how="left")
        .merge(stat, on=["iso3", "year"], how="left")
        .merge(msti, on=["iso3", "year"], how="left")
        .merge(cofog, on=["iso3", "year"], how="left")
        .merge(imf, on=["iso3", "year"], how="left")
        .merge(wdi, on=["iso3", "year"], how="left")
        .merge(afg, on=["iso3", "year"], how="left")
    )
    if ext is not None:
        panel = panel.merge(ext, on=["iso3", "year"], how="left")

    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    panel["in_afg_window"] = panel["in_afg_window"].fillna(0).astype(int)
    panel["is_core16"] = panel["iso3"].isin(CORE_16).astype(int)
    panel["regime"] = panel["iso3"].map(COUNTRY_REGIME).fillna("Other OECD")

    # Unified R&D % GDP: prefer OECD MSTI GERD, fallback to WDI GB.XPD.RSDV.GD.ZS
    panel["rd_pct_gdp"] = panel["rd_gerd"].combine_first(panel["wb_rd_pct_gdp"])
    panel["log_rd_intensity"] = np.log(panel["rd_pct_gdp"].where(panel["rd_pct_gdp"] > 0))
    panel["patents_res_per_mn"] = panel["wb_patents_res"] / panel["pop"]  # pop in millions in PWT
    panel["log_patents_pc"] = np.log(panel["patents_res_per_mn"].where(panel["patents_res_per_mn"] > 0))

    # Real tax revenue per capita (using OECD total tax share * real GDP per capita)
    panel["tau_total"] = panel["tax_total"] / 100.0
    panel["rev_real_pc"] = panel["tau_total"] * panel["y_pc"]
    panel["log_rev_pc"] = np.log(panel["rev_real_pc"].where(panel["rev_real_pc"] > 0))

    # Productive public spending (% GDP) = COFOG productive share * IMF total government expenditure (% GDP)
    panel["prod_spend_gdp"] = panel["cofog_sh_productive"] * panel["gov_exp_gdp"]
    panel["pub_inv_gdp"] = panel["cofog_sh_pubinv"] * panel["gov_exp_gdp"]
    panel["socprot_gdp"] = panel["cofog_sh_socprot"] * panel["gov_exp_gdp"]

    # First differences (annual growth rates, in percentage points = 100 * dlog)
    g = panel.groupby("iso3", sort=False)
    for col, dcol in [
        ("log_y", "d_log_y"),
        ("log_y_pc", "d_log_y_pc"),
        ("log_k", "d_log_k"),
        ("log_k_pc", "d_log_k_pc"),
        ("log_tfp", "d_log_tfp"),
        ("log_hc", "d_log_hc"),
        ("log_l_pc", "d_log_l_pc"),
        ("log_emp_pc", "d_log_emp_pc"),
        ("log_rev_pc", "d_log_rev_pc"),
        ("log_rd_intensity", "d_log_rd"),
        ("log_patents_pc", "d_log_patents"),
        ("tax_total", "d_tax_total"),
        ("tax_pit", "d_tax_pit"),
        ("tax_cit", "d_tax_cit"),
        ("tax_ssc", "d_tax_ssc"),
        ("tax_goods", "d_tax_goods"),
        ("tax_property", "d_tax_property"),
        ("debt_gdp", "d_debt_gdp"),
        ("gov_exp_gdp", "d_gov_exp_gdp"),
        ("rd_pct_gdp", "d_rd_pct_gdp"),
        ("rd_berd", "d_rd_berd"),
    ]:
        panel[dcol] = g[col].diff()

    # Record Germany reunification / Ireland 2015 IP-relocation outlier flags explicitly
    panel["flag_deu_1991"] = ((panel["iso3"] == "DEU") & (panel["year"] == 1991)).astype(int)
    panel["flag_irl_2015"] = ((panel["iso3"] == "IRL") & (panel["year"] == 2015)).astype(int)
    panel["flag_covid"] = panel["year"].isin([2020, 2021]).astype(int)

    # Save full OECD-38 panel (1965-2023) and core 16 causal panel (1970-2023)
    oecd_out = panel[panel["year"].between(1965, 2023)].copy()
    core_out = panel[(panel["iso3"].isin(CORE_16)) & (panel["year"].between(1970, 2023))].copy()
    us_ramey = build_us_ramey_panel(raw_dir, pwt, rev)

    oecd_out.to_csv(out_dir / "oecd_macro_panel.csv", index=False)
    core_out.to_csv(out_dir / "causal_panel_16.csv", index=False)
    us_ramey.to_csv(out_dir / "us_ramey_panel.csv", index=False)

    # Compute transparent audit summary
    key_cols = [
        "y_pc", "k_pc", "rtfpna", "hc", "hours_pc", "labsh",
        "tax_total", "tax_pit", "tax_cit", "tax_ssc", "tax_goods", "tax_property",
        "debt_gdp", "gov_exp_gdp", "gov_int_gdp",
        "rd_pct_gdp", "rd_berd", "patents_res_per_mn",
        "cofog_sh_productive", "cofog_sh_pubinv", "cofog_sh_socprot",
        "stat_cit_rate", "avg_pit_ssc_aw100",
    ]
    core_afg = core_out[core_out["year"].between(1978, 2014)]
    core_modern = core_out[core_out["year"].between(1978, 2019)]

    audit: dict[str, Any] = {
        "oecd_panel_rows": int(len(oecd_out)),
        "oecd_countries": int(oecd_out["iso3"].nunique()),
        "oecd_years": [int(oecd_out["year"].min()), int(oecd_out["year"].max())],
        "core16_panel_rows": int(len(core_out)),
        "core16_countries": sorted(core_out["iso3"].unique().tolist()),
        "core16_years": [int(core_out["year"].min()), int(core_out["year"].max())],
        "afg_shock_window": [1978, 2014],
        "afg_country_years": int(len(core_afg)),
        "afg_nonzero_counts": {
            "tax_total_imp": int((core_afg["afg_tax_total_imp"].fillna(0) != 0).sum()),
            "tax_total_u": int((core_afg["afg_tax_total_u"].fillna(0) != 0).sum()),
            "tax_total_positive": int((core_afg["afg_tax_total_imp"].fillna(0) > 0).sum()),
            "tax_total_negative": int((core_afg["afg_tax_total_imp"].fillna(0) < 0).sum()),
            "tax_direct_imp": int((core_afg["afg_tax_direct_imp"].fillna(0) != 0).sum()),
            "tax_personal_imp": int((core_afg["afg_tax_personal_imp"].fillna(0) != 0).sum()),
            "tax_corporate_imp": int((core_afg["afg_tax_corporate_imp"].fillna(0) != 0).sum()),
            "tax_goods_imp": int((core_afg["afg_tax_goods_imp"].fillna(0) != 0).sum()),
            "tax_property_imp": int((core_afg["afg_tax_property_imp"].fillna(0) != 0).sum()),
            "spend_total_imp": int((core_afg["afg_spend_total_imp"].fillna(0) != 0).sum()),
            "spend_inv_imp": int((core_afg["afg_spend_inv_imp"].fillna(0) != 0).sum()),
            "spend_trans_imp": int((core_afg["afg_spend_trans_imp"].fillna(0) != 0).sum()),
            "spend_cons_imp": int((core_afg["afg_spend_cons_imp"].fillna(0) != 0).sum()),
        },
        "afg_cross_check_max_abs_diff_u": float(
            (core_afg["afg_tax_total_u"] - core_afg["afg_eh_tax_u"]).abs().max()
        ),
        "afg_cross_check_max_abs_diff_a": float(
            (core_afg["afg_tax_total_a"] - core_afg["afg_eh_tax_a"]).abs().max()
        ),
        "missing_pct_core16_1970_2023": {
            c: round(100.0 * float(core_out[c].isna().mean()), 2) for c in key_cols if c in core_out.columns
        },
        "missing_pct_core16_1978_2019": {
            c: round(100.0 * float(core_modern[c].isna().mean()), 2) for c in key_cols if c in core_modern.columns
        },
        "missing_pct_oecd38_1965_2023": {
            c: round(100.0 * float(oecd_out[c].isna().mean()), 2) for c in key_cols if c in oecd_out.columns
        },
        "us_ramey_years": [
            int(us_ramey.loc[us_ramey["rr_exog_tax"].notna(), "year"].min()),
            int(us_ramey.loc[us_ramey["rr_exog_tax"].notna(), "year"].max()),
        ],
        "us_ramey_nonzero_years": int((us_ramey["rr_exog_tax"].fillna(0) != 0).sum()),
        "us_ramey_cuts_years": int((us_ramey["rr_exog_tax"].fillna(0) < 0).sum()),
        "us_ramey_hikes_years": int((us_ramey["rr_exog_tax"].fillna(0) > 0).sum()),
        "outliers_flagged": {
            "irl_2015_dlog_y_pct": round(
                100.0 * float(core_out.loc[(core_out["iso3"] == "IRL") & (core_out["year"] == 2015), "d_log_y"].iloc[0]), 2
            ),
            "deu_1991_dlog_y_pct": round(
                100.0 * float(core_out.loc[(core_out["iso3"] == "DEU") & (core_out["year"] == 1991), "d_log_y"].iloc[0]), 2
            ),
        },
        "country_latest_2023_snapshot": {},
    }
    for iso in CORE_16:
        sub = core_out[core_out["iso3"] == iso].sort_values("year")
        s_pre = sub[sub["year"].between(2015, 2023)]
        audit["country_latest_2023_snapshot"][iso] = {
            "name": COUNTRY_NAME[iso],
            "regime": COUNTRY_REGIME[iso],
            "tax_total_2023": round(float(sub["tax_total"].dropna().iloc[-1]), 2),
            "tax_total_mean_1978_2023": round(float(sub[sub["year"] >= 1978]["tax_total"].mean()), 2),
            "debt_gdp_2023": round(float(sub["debt_gdp"].dropna().iloc[-1]), 1),
            "rd_pct_gdp_recent": round(float(s_pre["rd_pct_gdp"].dropna().iloc[-1]), 2) if s_pre["rd_pct_gdp"].notna().any() else None,
            "cofog_sh_prod_mean": round(float(sub["cofog_sh_productive"].mean()), 3) if sub["cofog_sh_productive"].notna().any() else None,
            "cofog_sh_pubinv_mean": round(float(sub["cofog_sh_pubinv"].mean()), 3) if sub["cofog_sh_pubinv"].notna().any() else None,
            "alpha_k_mean": round(float(sub["alpha_k"].mean()), 3),
            "n_afg_tax_shocks": int((sub.loc[sub["in_afg_window"] == 1, "afg_tax_total_imp"].fillna(0) != 0).sum()),
        }

    (out_dir / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit
