"""Expanded international external validation using official IMF working-paper archives.

Implements:
  A. Adler, Allen, Ganelli & Leigh (2024, IMF WP/24/210):
     Full 31-country action-based consolidation panel with EXACT separate Tax and Spend
     (% of GDP) shocks across 17 OECD countries (Table_A1, 242 episode rows, 1978-2020)
     and 14 Latin American & Caribbean countries (Table_A2, 82 episode rows, 1989-2019).
  B. IMF Global Fiscal Actions (GFA, Ahir et al., Oct 2026, IMF WP/26/221):
     142-country AI/LLM-extracted narrative panel from EIU quarterly reports (1990-2025;
     primary estimation restricted to global coverage 1990-2019, preserving distinction from
     447 pre-1990 U.S. records). Includes explicit QC audit of the 133 sign-inverted rows
     (tax_effect == 'Negative' with intensity_tax < 0), bridge calibration to % of GDP
     against AFG and Adler (2024), global/AE/EM/LIC/non-European splits, initial revenue
     nonlinearity, tax-hike vs. tax-cut sign asymmetry, and robustness across debt-only
     (bucket 2), enacted-only, and high-confidence (>=80) subsamples.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .econometric_audits import (
    _compute_panel_D_T,
    _fit_panel_lp_single,
    fieller_ratio_set,
    webb_wild_cluster_pvalue,
)
from .local_projections import _demean_twoway, _ols_with_dk_and_cluster

LAC_14 = [
    "ARG", "BOL", "BRA", "CHL", "COL", "CRI", "DOM",
    "ECU", "GTM", "JAM", "MEX", "PER", "PRY", "URY",
]
OECD_17 = [
    "AUS", "AUT", "BEL", "CAN", "DEU", "DNK", "ESP", "FIN", "FRA",
    "GBR", "IRL", "ITA", "JPN", "NLD", "PRT", "SWE", "USA",
]
EURO_ISO3 = {
    "AUT", "BEL", "BGR", "CHE", "CYP", "CZE", "DEU", "DNK", "ESP", "EST",
    "FIN", "FRA", "GBR", "GRC", "HRV", "HUN", "IRL", "ISL", "ITA", "LTU",
    "LUX", "LVA", "MLT", "NLD", "NOR", "POL", "PRT", "ROU", "SVK", "SVN",
    "SWE",
}


# ---------------------------------------------------------------------------
# A. Adler, Allen, Ganelli & Leigh (2024, IMF WP/24/210) parser & LPs
# ---------------------------------------------------------------------------

def parse_adler2024_workbook(xlsx_path: Path) -> pd.DataFrame:
    """Parse all repeated side-by-side (Country, Year, Total, Tax, Spend) blocks
    from ``Table_A1`` (17 OECD) and ``Table_A2`` (14 LAC) of WP/24/210."""
    records: list[dict[str, Any]] = []
    valid_oecd = set(OECD_17)
    valid_lac = set(LAC_14)
    for sheet, group, valid_set in [
        ("Table_A1", "OECD17", valid_oecd),
        ("Table_A2", "LAC14", valid_lac),
    ]:
        raw = pd.read_excel(xlsx_path, sheet_name=sheet, header=None)
        nrows, ncols = raw.shape
        for c in range(ncols - 4):
            for r in range(nrows):
                val = raw.iat[r, c]
                if isinstance(val, str):
                    code = val.strip().upper()
                    if code in valid_set:
                        yr = raw.iat[r, c + 1]
                        tot = raw.iat[r, c + 2]
                        tax = raw.iat[r, c + 3]
                        spd = raw.iat[r, c + 4]
                        try:
                            y_int = int(round(float(yr)))
                            if not (1970 <= y_int <= 2025):
                                continue
                            t_f = float(tot)
                            tx_f = float(tax)
                            sp_f = float(spd)
                        except (TypeError, ValueError):
                            continue
                        if np.isnan(t_f) or np.isnan(tx_f) or np.isnan(sp_f):
                            continue
                        records.append({
                            "iso3": code,
                            "year": y_int,
                            "group": group,
                            "adler_total": t_f,
                            "adler_tax": tx_f,
                            "adler_spend": sp_f,
                        })
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"Failed to parse records from {xlsx_path}")
    assert not df.duplicated(subset=["iso3", "year"]).any(), "Duplicate Adler country-years found!"
    n_oecd = int((df["group"] == "OECD17").sum())
    n_lac = int((df["group"] == "LAC14").sum())
    assert n_oecd == 242, f"Expected 242 OECD rows in Table_A1, got {n_oecd}"
    assert n_lac == 82, f"Expected 82 LAC rows in Table_A2, got {n_lac}"
    max_disc = float(np.max(np.abs(df["adler_total"] - df["adler_tax"] - df["adler_spend"])))
    assert max_disc <= 0.002, f"Unexpected Total - (Tax + Spend) discrepancy: {max_disc}"
    return df.sort_values(["iso3", "year"]).reset_index(drop=True)


def _load_global_macro_panel(raw_dir: Path, oecd38_df: pd.DataFrame) -> pd.DataFrame:
    """Build rectangular annual macro+fiscal panel combining PWT 11.0 (185 countries),
    IMF DataMapper global general-government series (219 economies), and OECD Revenue Statistics."""
    pwt = pd.read_stata(
        raw_dir / "pwt110.dta",
        columns=["countrycode", "year", "rgdpna", "rnna", "rtfpna", "hc", "emp", "pop"],
    ).rename(columns={"countrycode": "iso3"})
    pwt["year"] = pwt["year"].astype(int)
    pwt = pwt[pwt["year"].between(1970, 2023)].copy()
    pwt["log_y_pc"] = np.log(np.where((pwt["rgdpna"] > 0) & (pwt["pop"] > 0), pwt["rgdpna"] / pwt["pop"], np.nan))
    pwt["log_k_pc"] = np.log(np.where((pwt["rnna"] > 0) & (pwt["pop"] > 0), pwt["rnna"] / pwt["pop"], np.nan))
    pwt["log_tfp"] = np.log(np.where(pwt["rtfpna"] > 0, pwt["rtfpna"], np.nan))
    pwt["log_hc"] = np.log(np.where(pwt["hc"] > 0, pwt["hc"], np.nan))
    pwt["log_emp_pc"] = np.log(np.where((pwt["emp"] > 0) & (pwt["pop"] > 0), pwt["emp"] / pwt["pop"], np.nan))

    imf = pd.read_csv(raw_dir / "imf_datamapper_global.csv")
    imf["year"] = imf["year"].astype(int)
    imf["imf_debt_gdp"] = imf["d"].combine_first(imf["GGXWDG_NGDP"])
    imf = imf.rename(columns={"rev": "imf_rev_gdp", "exp": "imf_exp_gdp"})[
        ["iso3", "year", "imf_rev_gdp", "imf_exp_gdp", "imf_debt_gdp"]
    ]

    panel = pwt.merge(imf, on=["iso3", "year"], how="left")
    # Attach OECD exact tax_total where available (38 OECD)
    ot = oecd38_df[["iso3", "year", "tax_total"]].drop_duplicates(["iso3", "year"])
    panel = panel.merge(ot, on=["iso3", "year"], how="left")

    # Real per-capita general government revenue (IMF) and OECD tax revenue
    panel["log_imf_rev_pc"] = panel["log_y_pc"] + np.log(
        np.where(panel["imf_rev_gdp"] > 0, panel["imf_rev_gdp"] / 100.0, np.nan)
    )
    panel["log_oecd_rev_pc"] = panel["log_y_pc"] + np.log(
        np.where(panel["tax_total"] > 0, panel["tax_total"] / 100.0, np.nan)
    )
    panel["irl_2015_level"] = ((panel["iso3"] == "IRL") & (panel["year"] >= 2015)).astype(float)
    panel["deu_1991_level"] = ((panel["iso3"] == "DEU") & (panel["year"] >= 1991)).astype(float)
    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    g = panel.groupby("iso3", sort=False)
    panel["d_log_y_pc"] = g["log_y_pc"].diff()
    panel["d_log_y_pc_l1"] = g["d_log_y_pc"].shift(1)
    panel["d_log_y_pc_l2"] = g["d_log_y_pc"].shift(2)
    panel["d_imf_rev"] = g["imf_rev_gdp"].diff()
    panel["d_imf_rev_l1"] = g["d_imf_rev"].shift(1)
    panel["d_tax_total"] = g["tax_total"].diff()
    panel["d_tax_total_l1"] = g["d_tax_total"].shift(1)
    panel["debt_l1"] = g["imf_debt_gdp"].shift(1)
    panel["d_debt_l1"] = g["imf_debt_gdp"].diff().shift(1)
    return panel


def _run_lp_series(
    df: pd.DataFrame,
    outcome: str,
    shock_cols: list[str],
    target: str,
    ctrls: list[str],
    horizons: tuple[int, ...],
    *,
    scale: float,
    ymin: int,
    ymax: int,
    omax: int,
    seed: int = 2026,
    do_webb: bool = True,
) -> list[dict[str, Any]]:
    rows = []
    for h in horizons:
        f = _fit_panel_lp_single(
            df, outcome, shock_cols, target, h, scale, ctrls,
            shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax,
        )
        if f is None:
            continue
        p_dk = float(2.0 * (1.0 - norm.cdf(abs(f["beta"]) / max(f["se_dk"], 1e-12))))
        rec = {
            "h": int(h),
            "n_obs": int(f["n_obs"]),
            "n_countries": int(len(np.unique(f["ent"]))),
            "beta": round(float(f["beta"]), 3),
            "se_dk": round(float(f["se_dk"]), 3),
            "se_cl": round(float(f["se_cl"]), 3),
            "p_dk": round(p_dk, 4),
        }
        if do_webb:
            wb = webb_wild_cluster_pvalue(f["beta"], f["se_cl"], f["ent"], f["infl_r"], n_boot=1999, seed=seed + h)
            rec["p_webb"] = round(float(wb["p_webb_wcr"]), 4)
            rec["freq_pos_webb"] = round(float(wb["prob_pos_webb"]), 3)
        rows.append(rec)
    return rows


def _two_group_interaction_lp(
    df: pd.DataFrame,
    outcome: str,
    shock_col: str,
    group_mask: pd.Series,
    extra_shocks: list[str],
    ctrls: list[str],
    horizons: tuple[int, ...],
    *,
    lbl_a: str,
    lbl_b: str,
    scale: float,
    ymin: int,
    ymax: int,
    omax: int,
    seed: int = 3030,
) -> list[dict[str, Any]]:
    d = df.sort_values(["iso3", "year"]).copy()
    mask_al = group_mask.reindex(d.index, fill_value=False)
    d["_sa"] = np.where(mask_al, d[shock_col].fillna(0.0), 0.0)
    d["_sb"] = np.where(~mask_al, d[shock_col].fillna(0.0), 0.0)
    g = d.groupby("iso3", sort=False)
    rows = []
    for h in horizons:
        d["_dep"] = scale * (g[outcome].shift(-h) - g[outcome].shift(1))
        d["_oy"] = d["year"] + h
        d["_b_irl"] = g["irl_2015_level"].shift(-h) - g["irl_2015_level"].shift(1)
        d["_b_deu"] = g["deu_1991_level"].shift(-h) - g["deu_1991_level"].shift(1)
        regs = ["_sa", "_sb"] + extra_shocks + ctrls + ["_b_irl", "_b_deu"]
        sub = d[d["year"].between(ymin, ymax) & (d["_oy"] <= omax)][["iso3", "year", "_dep"] + regs].dropna()
        if len(sub) < len(regs) + 20:
            continue
        active = [c for c in regs if sub[c].std() > 1e-12]
        if "_sa" not in active or "_sb" not in active:
            continue
        dm = _demean_twoway(sub, ["_dep"] + active)
        y, X = dm["_dep"].to_numpy(float), dm[active].to_numpy(float)
        ent, yrs = sub["iso3"].to_numpy(), sub["year"].to_numpy(int)
        bw = max(h + 1, 2)
        b, sdk, scl = _ols_with_dk_and_cluster(y, X, ent, yrs, bandwidth=bw)
        ia, ib = active.index("_sa"), active.index("_sb")
        cv = np.zeros(X.shape[1]); cv[ia] = 1.0; cv[ib] = -1.0
        diff = float(cv @ b)
        XtX_inv = np.linalg.pinv(X.T @ X, rcond=1e-10)
        res = y - X @ b
        dof = len(y) / max(len(y) - X.shape[1], 1)
        u_e = np.unique(ent); G = len(u_e)
        infl = (X @ (XtX_inv @ cv)) * res * np.sqrt(dof)
        se_cl_d = float(np.sqrt(max(sum(infl[ent == e].sum() ** 2 for e in u_e) * (G / max(G - 1, 1)), 1e-18)))
        wb = webb_wild_cluster_pvalue(diff, se_cl_d, ent, infl, n_boot=1999, seed=seed + h)
        # DK diff SE
        S = X * res[:, None]
        ut = np.sort(np.unique(yrs))
        ht = np.zeros((len(ut), X.shape[1]))
        tmap = {tv: ii for ii, tv in enumerate(ut)}
        for ri, tv in enumerate(yrs):
            ht[tmap[tv]] += S[ri]
        om = ht.T @ ht
        for lag in range(1, min(bw, len(ut) - 1) + 1):
            wl = 1.0 - lag / (bw + 1.0)
            gl = ht[lag:].T @ ht[:-lag]
            om += wl * (gl + gl.T)
        se_dk_d = float(np.sqrt(max(dof * (cv @ XtX_inv @ om @ XtX_inv @ cv), 1e-18)))
        p_dk_d = float(2.0 * (1.0 - norm.cdf(abs(diff) / se_dk_d)))
        rows.append({
            "h": int(h),
            "n_obs": int(len(sub)),
            "n_countries": int(G),
            lbl_a: {"beta": round(float(b[ia]), 3), "se_dk": round(float(sdk[ia]), 3), "se_cl": round(float(scl[ia]), 3), "n_nz": int((sub["_sa"] != 0).sum())},
            lbl_b: {"beta": round(float(b[ib]), 3), "se_dk": round(float(sdk[ib]), 3), "se_cl": round(float(scl[ib]), 3), "n_nz": int((sub["_sb"] != 0).sum())},
            "diff_a_minus_b": round(diff, 3),
            "se_dk_diff": round(se_dk_d, 3),
            "p_dk_diff": round(p_dk_d, 4),
            "p_webb_diff": round(float(wb["p_webb_wcr"]), 4),
        })
    return rows


def _pretrend_t7_t4(
    df: pd.DataFrame,
    outcome: str,
    shock_cols: list[str],
    target: str,
    ctrls: list[str],
    *,
    scale: float,
    ymin: int,
    ymax: int,
) -> dict[str, Any]:
    """Strictly non-overlapping cumulative pre-window drift y_{t-4} - y_{t-7}."""
    d = df.sort_values(["iso3", "year"]).copy()
    g = d.groupby("iso3", sort=False)
    d["_dep"] = scale * (g[outcome].shift(4) - g[outcome].shift(7))
    regs = shock_cols + ctrls
    sub = d[d["year"].between(ymin, ymax)][["iso3", "year", "_dep"] + regs].dropna()
    active = [c for c in regs if sub[c].std() > 1e-12]
    dm = _demean_twoway(sub, ["_dep"] + active)
    y, X = dm["_dep"].to_numpy(float), dm[active].to_numpy(float)
    ent, yrs = sub["iso3"].to_numpy(), sub["year"].to_numpy(int)
    b, sdk, scl = _ols_with_dk_and_cluster(y, X, ent, yrs, bandwidth=3)
    j = active.index(target)
    p_dk = float(2.0 * (1.0 - norm.cdf(abs(b[j]) / max(sdk[j], 1e-12))))
    p_cl = float(2.0 * (1.0 - norm.cdf(abs(b[j]) / max(scl[j], 1e-12))))
    return {
        "n_obs": int(len(sub)),
        "beta": round(float(b[j]), 3),
        "se_dk": round(float(sdk[j]), 3),
        "se_cl": round(float(scl[j]), 3),
        "p_dk": round(p_dk, 4),
        "p_cl": round(p_cl, 4),
    }


def _compute_panel_fieller(
    df: pd.DataFrame,
    num_col: str,
    den_col: str,
    shock_cols: list[str],
    target: str,
    ctrls: list[str],
    *,
    ymin: int,
    ymax: int,
    omax: int,
    beta: float = 0.96,
    g0: float = 0.015,
    horizons_T: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """Local linearized Fieller (1954) 90% confidence set for (sum w_h b_num) / (-sum w_h b_den)."""
    disc = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    out = {}
    for T in horizons_T:
        n_fits, d_fits = [], []
        for h in range(0, T + 1):
            fn = _fit_panel_lp_single(df, num_col, shock_cols, target, h, 1.0, ctrls, shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax)
            fd = _fit_panel_lp_single(df, den_col, shock_cols, target, h, 100.0, ctrls, shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax)
            if fn is None or fd is None:
                n_fits = []
                break
            n_fits.append(fn); d_fits.append(fd)
        if not n_fits:
            continue
        N_hat = sum(disc[h] * n_fits[h]["beta"] for h in range(T + 1))
        D_hat = -sum(disc[h] * d_fits[h]["beta"] for h in range(T + 1))
        # Country-cluster bivariate covariance over summed influence functions
        all_e = sorted(set(n_fits[0]["ent"]))
        u_n = np.zeros(len(all_e))
        u_d = np.zeros(len(all_e))
        for ei, e in enumerate(all_e):
            for h in range(T + 1):
                u_n[ei] += disc[h] * float(n_fits[h]["infl_r"][n_fits[h]["ent"] == e].sum())
                u_d[ei] -= disc[h] * float(d_fits[h]["infl_r"][d_fits[h]["ent"] == e].sum())
        G = len(all_e)
        sc = G / max(G - 1, 1)
        var_n = float(sc * np.sum(u_n ** 2))
        var_d = float(sc * np.sum(u_d ** 2))
        cov_nd = float(sc * np.sum(u_n * u_d))
        fset = fieller_ratio_set(N_hat, D_hat, var_n, var_d, cov_nd, alpha=0.10, df=max(G - 1, 5))
        out[str(T)] = {
            "G_clusters": G,
            "point_ratio_pct": round(float(fset["point_ratio_pct"]), 1),
            "ci_lo_pct": None if fset["ci_lo_pct"] is None else round(float(fset["ci_lo_pct"]), 1),
            "ci_hi_pct": None if fset["ci_hi_pct"] is None else round(float(fset["ci_hi_pct"]), 1),
            "topology": fset["topology"],
            "F_num": round(float((N_hat ** 2) / max(var_n, 1e-12)), 2),
            "F_den": round(float((D_hat ** 2) / max(var_d, 1e-12)), 2),
        }
    return out


def _compute_direct_DT_custom(
    df: pd.DataFrame,
    rev_log_col: str,
    shock_cols: list[str],
    target: str,
    ctrls: list[str],
    *,
    ymin: int,
    ymax: int,
    omax: int,
    beta: float = 0.96,
    g0: float = 0.015,
    horizons_T: tuple[int, ...] = (1, 3, 5, 8, 10),
    seed: int = 5050,
) -> dict[str, Any]:
    """Direct cumulative discounted real revenue D_T using arbitrary log real revenue column."""
    tmp = df.copy()
    tmp["log_rev_pc"] = tmp[rev_log_col]
    res = _compute_panel_D_T(
        tmp, shock_cols, target, ctrls,
        shock_year_min=ymin, shock_year_max=ymax, outcome_year_max=omax,
        beta=beta, g0=g0, n_boot=1999, seed=seed,
    )
    return {
        str(T): {
            "D_cum_pct": round(float(res[str(T)]["D_cum_pct_rev0"]), 2),
            "ci90_webb": [round(float(x), 2) for x in res[str(T)]["ci90_webb_cum"]],
            "freq_pos_webb": round(float(res[str(T)]["prob_pos_webb"]), 3),
        }
        for T in horizons_T if str(T) in res
    }


def run_adler2024_31country_validation(
    raw_dir: Path,
    macro: pd.DataFrame,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
) -> dict[str, Any]:
    """Run full 31-country Adler et al. (2024, WP/24/210) exact Tax & Spend validation."""
    adler = parse_adler2024_workbook(raw_dir / "adler2024_wp24210.xlsx")
    all31 = sorted(OECD_17 + LAC_14)
    p = macro[macro["iso3"].isin(all31)].copy()
    p = p.merge(adler[["iso3", "year", "adler_total", "adler_tax", "adler_spend"]], on=["iso3", "year"], how="left")
    for c in ("adler_total", "adler_tax", "adler_spend"):
        p[c] = p[c].fillna(0.0)
    p["is_oecd17"] = p["iso3"].isin(OECD_17).astype(int)
    p = p.sort_values(["iso3", "year"]).reset_index(drop=True)
    gp = p.groupby("iso3", sort=False)
    p["adler_tax_l1"] = gp["adler_tax"].shift(1)
    p["adler_spend_l1"] = gp["adler_spend"].shift(1)

    hs = (0, 1, 2, 3, 5, 8, 10)
    sh = ["adler_tax", "adler_spend"]
    ctrls_imf = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_imf_rev_l1", "debt_l1", "adler_tax_l1", "adler_spend_l1"]
    ctrls_oecd = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "debt_l1", "adler_tax_l1", "adler_spend_l1"]

    p_oecd = p[p["iso3"].isin(OECD_17)].copy()
    p_lac = p[p["iso3"].isin(LAC_14)].copy()

    # Episode counts inside estimation windows (through 2019 pre-COVID)
    def _cnt(sub: pd.DataFrame, ymin: int, ymax: int) -> dict[str, int]:
        s = sub[sub["year"].between(ymin, ymax)]
        return {
            "n_countries": int(s["iso3"].nunique()),
            "n_country_years": int(len(s)),
            "n_nz_total": int((s["adler_total"] != 0).sum()),
            "n_nz_tax": int((s["adler_tax"] != 0).sum()),
            "n_tax_hikes": int((s["adler_tax"] > 0).sum()),
            "n_tax_cuts": int((s["adler_tax"] < 0).sum()),
            "n_nz_spend": int((s["adler_spend"] != 0).sum()),
        }

    # 1. OECD-17 exact Tax (1978-2019, both OECD tax_total & IMF rev)
    oecd17 = {
        "counts_1978_2019": _cnt(p_oecd, 1978, 2019),
        "nld_nz_tax_shocks": int(((p_oecd["iso3"] == "NLD") & (p_oecd["year"].between(1978, 2019)) & (p_oecd["adler_tax"] != 0)).sum()),
        "pretrend_t7_t4_gdp": _pretrend_t7_t4(p_oecd, "log_y_pc", sh, "adler_tax", ctrls_oecd, scale=100.0, ymin=1978, ymax=2019),
        "pretrend_t7_t4_tax": _pretrend_t7_t4(p_oecd, "tax_total", sh, "adler_tax", ctrls_oecd, scale=1.0, ymin=1978, ymax=2019),
        "tax_irfs": {
            "gdp_pc": _run_lp_series(p_oecd, "log_y_pc", sh, "adler_tax", ctrls_oecd, hs, scale=100.0, ymin=1978, ymax=2019, omax=2019, seed=6100),
            "capital_pc": _run_lp_series(p_oecd, "log_k_pc", sh, "adler_tax", ctrls_oecd, hs, scale=100.0, ymin=1978, ymax=2019, omax=2019, seed=6120),
            "tfp": _run_lp_series(p_oecd, "log_tfp", sh, "adler_tax", ctrls_oecd, hs, scale=100.0, ymin=1978, ymax=2019, omax=2019, seed=6140),
            "tax_total_gdp": _run_lp_series(p_oecd, "tax_total", sh, "adler_tax", ctrls_oecd, hs, scale=1.0, ymin=1978, ymax=2019, omax=2019, seed=6160),
            "oecd_real_rev_pc": _run_lp_series(p_oecd, "log_oecd_rev_pc", sh, "adler_tax", ctrls_oecd, hs, scale=100.0, ymin=1978, ymax=2019, omax=2019, seed=6180),
            "imf_rev_gdp": _run_lp_series(p_oecd, "imf_rev_gdp", sh, "adler_tax", ctrls_imf, hs, scale=1.0, ymin=1978, ymax=2019, omax=2019, seed=6200),
        },
        "spend_cut_gdp_irf": _run_lp_series(p_oecd, "log_y_pc", sh, "adler_spend", ctrls_oecd, (0, 1, 3, 5, 10), scale=100.0, ymin=1978, ymax=2019, omax=2019, seed=6220),
        "direct_D_T_oecd_taxrev": _compute_direct_DT_custom(p_oecd, "log_oecd_rev_pc", sh, "adler_tax", ctrls_oecd, ymin=1978, ymax=2019, omax=2019, beta=beta, g0=g0, seed=6240),
        "direct_D_T_imf_govrev": _compute_direct_DT_custom(p_oecd, "log_imf_rev_pc", sh, "adler_tax", ctrls_imf, ymin=1978, ymax=2019, omax=2019, beta=beta, g0=g0, seed=6260),
        "fieller_oecd_tax": _compute_panel_fieller(p_oecd, "tax_total", "log_y_pc", sh, "adler_tax", ctrls_oecd, ymin=1978, ymax=2019, omax=2019, beta=beta, g0=g0),
    }

    # 2. LAC-14 exact Tax (1989-2019, IMF rev + PWT 11.0; note Table_A2 starts in 1989)
    lac14 = {
        "counts_1989_2019": _cnt(p_lac, 1989, 2019),
        "mean_imf_rev_gdp_pct": round(float(p_lac[p_lac["year"].between(1989, 2019)]["imf_rev_gdp"].mean()), 2),
        "pretrend_t7_t4_gdp": _pretrend_t7_t4(p_lac, "log_y_pc", sh, "adler_tax", ctrls_imf, scale=100.0, ymin=1989, ymax=2019),
        "pretrend_t7_t4_rev": _pretrend_t7_t4(p_lac, "imf_rev_gdp", sh, "adler_tax", ctrls_imf, scale=1.0, ymin=1989, ymax=2019),
        "tax_irfs": {
            "gdp_pc": _run_lp_series(p_lac, "log_y_pc", sh, "adler_tax", ctrls_imf, hs, scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6300),
            "capital_pc": _run_lp_series(p_lac, "log_k_pc", sh, "adler_tax", ctrls_imf, hs, scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6320),
            "tfp": _run_lp_series(p_lac, "log_tfp", sh, "adler_tax", ctrls_imf, hs, scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6340),
            "imf_rev_gdp": _run_lp_series(p_lac, "imf_rev_gdp", sh, "adler_tax", ctrls_imf, hs, scale=1.0, ymin=1989, ymax=2019, omax=2019, seed=6360),
            "imf_real_rev_pc": _run_lp_series(p_lac, "log_imf_rev_pc", sh, "adler_tax", ctrls_imf, hs, scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6380),
        },
        "spend_cut_gdp_irf": _run_lp_series(p_lac, "log_y_pc", sh, "adler_spend", ctrls_imf, (0, 1, 3, 5, 10), scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6400),
        "direct_D_T_imf_govrev": _compute_direct_DT_custom(p_lac, "log_imf_rev_pc", sh, "adler_tax", ctrls_imf, ymin=1989, ymax=2019, omax=2019, beta=beta, g0=g0, seed=6420),
        "fieller_imf_rev": _compute_panel_fieller(p_lac, "imf_rev_gdp", "log_y_pc", sh, "adler_tax", ctrls_imf, ymin=1989, ymax=2019, omax=2019, beta=beta, g0=g0),
    }

    # 3. Pooled 31-country (OECD-17 1978-2019 + LAC-14 1989-2019, keeping only each group's native active sample!)
    p_pool = p[((p["is_oecd17"] == 1) & (p["year"] >= 1978)) | ((p["is_oecd17"] == 0) & (p["year"] >= 1989))].copy()
    # Keep lags intact by building dep vars on full p, then masking sample via shock_year_min=1989 for common overlap
    pooled31_common = {
        "counts_1989_2019": _cnt(p, 1989, 2019),
        "tax_irfs": {
            "gdp_pc": _run_lp_series(p, "log_y_pc", sh, "adler_tax", ctrls_imf, hs, scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6500),
            "imf_rev_gdp": _run_lp_series(p, "imf_rev_gdp", sh, "adler_tax", ctrls_imf, hs, scale=1.0, ymin=1989, ymax=2019, omax=2019, seed=6520),
            "imf_real_rev_pc": _run_lp_series(p, "log_imf_rev_pc", sh, "adler_tax", ctrls_imf, hs, scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6540),
        },
        "direct_D_T_imf_govrev": _compute_direct_DT_custom(p, "log_imf_rev_pc", sh, "adler_tax", ctrls_imf, ymin=1989, ymax=2019, omax=2019, beta=beta, g0=g0, seed=6560),
        "fieller_imf_rev": _compute_panel_fieller(p, "imf_rev_gdp", "log_y_pc", sh, "adler_tax", ctrls_imf, ymin=1989, ymax=2019, omax=2019, beta=beta, g0=g0),
        "oecd_vs_lac_gdp_test": _two_group_interaction_lp(
            p, "log_y_pc", "adler_tax", p["is_oecd17"] == 1, ["adler_spend"], ctrls_imf, (0, 1, 3, 5, 8, 10),
            lbl_a="oecd17", lbl_b="lac14", scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6580,
        ),
        "oecd_vs_lac_rev_test": _two_group_interaction_lp(
            p, "log_imf_rev_pc", "adler_tax", p["is_oecd17"] == 1, ["adler_spend"], ctrls_imf, (0, 1, 3, 5, 8, 10),
            lbl_a="oecd17", lbl_b="lac14", scale=100.0, ymin=1989, ymax=2019, omax=2019, seed=6600,
        ),
    }

    # Include COVID extension (shocks <= 2020, outcomes <= 2023) sensitivity
    covid_check_oecd = _compute_direct_DT_custom(
        p_oecd, "log_oecd_rev_pc", sh, "adler_tax", ctrls_oecd,
        ymin=1978, ymax=2020, omax=2023, beta=beta, g0=g0, horizons_T=(1, 5, 10), seed=6640,
    )
    covid_check_lac = _compute_direct_DT_custom(
        p_lac, "log_imf_rev_pc", sh, "adler_tax", ctrls_imf,
        ymin=1989, ymax=2020, omax=2023, beta=beta, g0=g0, horizons_T=(1, 5, 10), seed=6660,
    )

    return {
        "source": "Adler, Allen, Ganelli & Leigh (2024), IMF WP/24/210 (Table_A1: 17 OECD, 242 rows; Table_A2: 14 LAC, 82 rows)",
        "max_abs_total_minus_tax_spend": round(float(np.max(np.abs(adler["adler_total"] - adler["adler_tax"] - adler["adler_spend"]))), 4),
        "oecd17_exact_tax": oecd17,
        "lac14_exact_tax": lac14,
        "pooled31_common_1989_2019": pooled31_common,
        "incl_2020_2023_sensitivity": {"oecd17_D_T": covid_check_oecd, "lac14_D_T": covid_check_lac},
    }


# ---------------------------------------------------------------------------
# B. IMF Global Fiscal Actions (GFA, WP/26/221, Ahir et al. Oct 2026)
# ---------------------------------------------------------------------------

def _has_bucket_digit(val: Any, digits: set[str]) -> bool:
    if pd.isna(val):
        return False
    toks = [t.strip() for t in str(val).replace(",", ";").split(";") if t.strip()]
    return any(t[0] in digits for t in toks)


def run_imf_gfa_142country_validation(
    raw_dir: Path,
    macro: pd.DataFrame,
    core16_df: pd.DataFrame,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
) -> dict[str, Any]:
    """Run 138/142-country IMF GFA (WP/26/221) narrative fiscal-action validation (1990-2019)."""
    usecols = [
        "iso3", "year", "quarter", "timing_scope", "fiscal_mentioned",
        "motivation_buckets", "status_action", "tax_effect", "spend_effect",
        "intensity_tax", "intensity_spend", "confidence_score",
        "ae", "em", "emde", "lic",
    ]
    gfa = pd.read_csv(raw_dir / "imf_gfa_2026.csv", usecols=usecols, low_memory=False)
    n_total_rows = int(len(gfa))
    n_pre1990 = int((gfa["year"] < 1990).sum())
    n_pre1990_usa = int(((gfa["year"] < 1990) & (gfa["iso3"] == "USA")).sum())

    # Preserve global coverage distinction: restrict strictly to year >= 1990
    g90 = gfa[gfa["year"] >= 1990].copy()
    cur_all = g90[(g90["timing_scope"] == "Current") & (g90["fiscal_mentioned"] == "Yes")].copy()
    fut_all = g90[(g90["timing_scope"] == "Future") & (g90["fiscal_mentioned"] == "Yes")].copy()

    # Country income classification metadata from GFA
    meta_c = g90.groupby("iso3", as_index=False)[["ae", "em", "emde", "lic"]].max()

    # QC audit: identify sign-inverted LLM rows where tax_effect=='Negative' but intensity_tax < 0
    disc_neg = (cur_all["tax_effect"] == "Negative") & (cur_all["intensity_tax"] < 0)
    disc_pos = (cur_all["tax_effect"] == "Positive") & (cur_all["intensity_tax"] > 0)
    n_disc_neg = int(disc_neg.sum())
    n_disc_pos = int(disc_pos.sum())

    # Active status filter (drop Suspended / Withdrawn / Expired)
    active_st = ~cur_all["status_action"].fillna("").str.contains("Suspended|Withdrawn|Expired", case=False)
    enacted_st = cur_all["status_action"].isin(["Implemented", "Parliament_Passed", "Signed", "Cabinet_Approved"])
    has_b1 = cur_all["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"1"}))
    has_b2 = cur_all["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"2"}))
    has_b3 = cur_all["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"3"}))

    # Contractionary tax-hike intensity: s_tax = -intensity_tax (+ = tax hike, - = tax cut)
    raw_tx = -cur_all["intensity_tax"].fillna(0.0)
    raw_sp = -cur_all["intensity_spend"].fillna(0.0)
    # QC-dropped: zero out the 133 sign-inverted rows
    qc_tx = np.where(disc_neg | disc_pos, 0.0, raw_tx)
    # QC-flipped: assign -|intensity_tax| to tax_effect=='Negative' discordant rows (all inspected are genuine tax cuts)
    flip_tx = np.where(disc_neg, -np.abs(cur_all["intensity_tax"].fillna(0.0)), raw_tx)

    m_ex23 = active_st & (has_b2 | has_b3) & (~has_b1)
    m_ex2 = active_st & has_b2 & (~has_b1)
    m_end1 = active_st & has_b1
    m_enac = m_ex23 & enacted_st
    m_conf = m_ex23 & (cur_all["confidence_score"].fillna(0.0) >= 80.0)

    cur_all["tx_ex23_qc"] = np.where(m_ex23, qc_tx, 0.0)
    cur_all["tx_ex23_raw"] = np.where(m_ex23, raw_tx, 0.0)
    cur_all["tx_ex23_flip"] = np.where(m_ex23, flip_tx, 0.0)
    cur_all["tx_ex2_qc"] = np.where(m_ex2, qc_tx, 0.0)
    cur_all["tx_enac_qc"] = np.where(m_enac, qc_tx, 0.0)
    cur_all["tx_conf_qc"] = np.where(m_conf, qc_tx, 0.0)
    cur_all["sp_ex23"] = np.where(m_ex23, raw_sp, 0.0)
    cur_all["sp_ex2"] = np.where(m_ex2, raw_sp, 0.0)
    cur_all["tx_end1"] = np.where(m_end1, qc_tx, 0.0)
    cur_all["sp_end1"] = np.where(m_end1, raw_sp, 0.0)
    # Quarterly hike/cut decomposition before annual summation!
    cur_all["tx_ex23_hike"] = np.where(m_ex23 & (qc_tx > 0), qc_tx, 0.0)
    cur_all["tx_ex23_cut_signed"] = np.where(m_ex23 & (qc_tx < 0), qc_tx, 0.0)

    # Future anticipation control (timing_scope == 'Future')
    f_ok = ~fut_all["status_action"].fillna("").str.contains("Suspended|Withdrawn|Expired", case=False)
    f_disc = (fut_all["tax_effect"] == "Negative") & (fut_all["intensity_tax"] < 0)
    fut_all["tx_fut"] = np.where(f_ok & (~f_disc), -fut_all["intensity_tax"].fillna(0.0), 0.0)
    fut_all["sp_fut"] = np.where(f_ok, -fut_all["intensity_spend"].fillna(0.0), 0.0)

    # Track observed GFA country-years (only countries/years with EIU report coverage!)
    cov = g90[g90["timing_scope"] == "Current"].groupby(["iso3", "year"], as_index=False).size().rename(columns={"size": "n_quarters"})
    ann_c = cur_all.groupby(["iso3", "year"], as_index=False)[
        ["tx_ex23_qc", "tx_ex23_raw", "tx_ex23_flip", "tx_ex2_qc", "tx_enac_qc", "tx_conf_qc",
         "sp_ex23", "sp_ex2", "tx_end1", "sp_end1", "tx_ex23_hike", "tx_ex23_cut_signed"]
    ].sum()
    ann_f = fut_all.groupby(["iso3", "year"], as_index=False)[["tx_fut", "sp_fut"]].sum()

    gfa_ann = cov.merge(ann_c, on=["iso3", "year"], how="left").merge(ann_f, on=["iso3", "year"], how="left")
    sum_cols = [c for c in gfa_ann.columns if c not in ("iso3", "year", "n_quarters")]
    gfa_ann[sum_cols] = gfa_ann[sum_cols].fillna(0.0)
    gfa_ann["in_gfa_cov"] = 1

    # Merge onto global macro panel
    gfa_isos = set(g90["iso3"].unique())
    p = macro[macro["iso3"].isin(gfa_isos)].merge(meta_c, on="iso3", how="left")
    p = p.merge(gfa_ann, on=["iso3", "year"], how="left")
    p["in_gfa_cov"] = p["in_gfa_cov"].fillna(0).astype(int)
    for c in sum_cols:
        p[c] = np.where(p["in_gfa_cov"] == 1, p[c].fillna(0.0), np.nan)
    p["is_euro"] = p["iso3"].isin(EURO_ISO3).astype(int)
    p = p.sort_values(["iso3", "year"]).reset_index(drop=True)
    gp = p.groupby("iso3", sort=False)
    p["tx_ex23_qc_l1"] = gp["tx_ex23_qc"].shift(1).fillna(0.0)
    p["sp_ex23_l1"] = gp["sp_ex23"].shift(1).fillna(0.0)
    p["imf_rev_l1"] = gp["imf_rev_gdp"].shift(1)

    # Standardize note: record SD of nonzero & all annual tx_ex23_qc over 1990-2019
    s90 = p[(p["year"].between(1990, 2019)) & (p["in_gfa_cov"] == 1)]
    sd_all = float(s90["tx_ex23_qc"].std())
    mean_pos_ann = float(s90.loc[s90["tx_ex23_qc"] > 0, "tx_ex23_qc"].mean())
    # Create clean 1-SD normalized shock (and keep raw intensity slope for exact bridge scaling)
    # Actually keep units = per +1 SD of annual exogenous tax-hike intensity (or +4 intensity pts, approx 1 typical action!)
    # Even cleaner: bridge-calibrate against AFG & Adler-31 on overlapping country-years first!
    adler = parse_adler2024_workbook(raw_dir / "adler2024_wp24210.xlsx")
    ov_afg = core16_df[core16_df["year"].between(1990, 2014)][["iso3", "year", "afg_tax_total_imp"]].merge(
        gfa_ann[["iso3", "year", "tx_ex23_qc", "tx_ex2_qc"]], on=["iso3", "year"], how="inner"
    )
    dm_a = _demean_twoway(ov_afg, ["afg_tax_total_imp", "tx_ex23_qc", "tx_ex2_qc"])
    slope_afg_23 = float(np.dot(dm_a["tx_ex23_qc"], dm_a["afg_tax_total_imp"]) / max(np.dot(dm_a["tx_ex23_qc"], dm_a["tx_ex23_qc"]), 1e-12))
    r_afg_23 = float(np.corrcoef(ov_afg["tx_ex23_qc"], ov_afg["afg_tax_total_imp"])[0, 1])
    r_afg_2 = float(np.corrcoef(ov_afg["tx_ex2_qc"], ov_afg["afg_tax_total_imp"])[0, 1])

    ov_adl = p[p["iso3"].isin(OECD_17 + LAC_14) & p["year"].between(1990, 2019) & (p["in_gfa_cov"] == 1)][
        ["iso3", "year", "tx_ex23_qc", "tx_ex2_qc"]
    ].merge(adler[["iso3", "year", "adler_tax"]], on=["iso3", "year"], how="left")
    ov_adl["adler_tax"] = ov_adl["adler_tax"].fillna(0.0)
    dm_d = _demean_twoway(ov_adl, ["adler_tax", "tx_ex23_qc"])
    slope_adl_23 = float(np.dot(dm_d["tx_ex23_qc"], dm_d["adler_tax"]) / max(np.dot(dm_d["tx_ex23_qc"], dm_d["tx_ex23_qc"]), 1e-12))
    r_adl_23 = float(np.corrcoef(ov_adl["tx_ex23_qc"], ov_adl["adler_tax"])[0, 1])
    r_adl_2 = float(np.corrcoef(ov_adl["tx_ex2_qc"], ov_adl["adler_tax"])[0, 1])

    # Unit of LP: +4 intensity points (= 1 median single-quarter/annual substantive exogenous tax hike, close to 1 SD!)
    # Divide shock columns by 4.0? Better: scale by sd_all so every LP is per +1 SD annual GFA tax-hike intensity!
    sc_unit = sd_all
    for c in ("tx_ex23_qc", "tx_ex23_raw", "tx_ex23_flip", "tx_ex2_qc", "tx_enac_qc", "tx_conf_qc",
              "sp_ex23", "sp_ex2", "tx_end1", "sp_end1", "tx_ex23_hike", "tx_ex23_cut_signed",
              "tx_fut", "sp_fut", "tx_ex23_qc_l1", "sp_ex23_l1"):
        p[c + "_sd"] = p[c] / sc_unit

    hs = (0, 1, 2, 3, 5, 8, 10)
    sh_base = ["tx_ex23_qc_sd", "sp_ex23_sd"]
    ctrls_gdp = ["tx_end1_sd", "sp_end1_sd", "tx_fut_sd", "sp_fut_sd", "d_log_y_pc_l1", "d_log_y_pc_l2", "tx_ex23_qc_l1_sd", "sp_ex23_l1_sd"]
    ctrls_fis = ctrls_gdp + ["d_imf_rev_l1", "debt_l1"]

    # 1. Global all-country LPs (GDP/factors on ~138 countries; fiscal rev on ~118 countries)
    # Note: G >= 118 clusters -> cluster SE is well-powered; also run Webb bootstrap for full consistency!
    glob_irfs = {
        "gdp_pc_all": _run_lp_series(p, "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, hs, scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7100),
        "gdp_pc_fis_sample": _run_lp_series(p, "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, hs, scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7120),
        "capital_pc": _run_lp_series(p, "log_k_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, (0, 1, 3, 5, 8, 10), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7140),
        "tfp": _run_lp_series(p, "log_tfp", sh_base, "tx_ex23_qc_sd", ctrls_gdp, (0, 1, 3, 5, 8, 10), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7160),
        "emp_pc": _run_lp_series(p, "log_emp_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, (0, 1, 3, 5, 8, 10), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7180),
        "imf_rev_gdp": _run_lp_series(p, "imf_rev_gdp", sh_base, "tx_ex23_qc_sd", ctrls_fis, hs, scale=1.0, ymin=1990, ymax=2019, omax=2019, seed=7200),
        "imf_real_rev_pc": _run_lp_series(p, "log_imf_rev_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, hs, scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7220),
    }
    glob_DT = _compute_direct_DT_custom(p, "log_imf_rev_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, ymin=1990, ymax=2019, omax=2019, beta=beta, g0=g0, seed=7240)
    glob_fieller = _compute_panel_fieller(p, "imf_rev_gdp", "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, ymin=1990, ymax=2019, omax=2019, beta=beta, g0=g0)

    # 2. Income-group subgroups: AE vs EM vs LIC / EMDE
    p_ae = p[p["ae"] == 1].copy()
    p_emde = p[p["emde"] == 1].copy()
    p_em = p[p["em"] == 1].copy()
    p_lic = p[p["lic"] == 1].copy()
    p_noneu = p[p["is_euro"] == 0].copy()

    subgroups = {
        "AE": {
            "n_countries_gdp": int(p_ae.loc[p_ae["year"].between(1990, 2019) & p_ae["log_y_pc"].notna(), "iso3"].nunique()),
            "gdp_pc": _run_lp_series(p_ae, "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, (0, 1, 3, 5, 8, 10), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7300),
            "imf_rev_gdp": _run_lp_series(p_ae, "imf_rev_gdp", sh_base, "tx_ex23_qc_sd", ctrls_fis, (0, 1, 3, 5, 8, 10), scale=1.0, ymin=1990, ymax=2019, omax=2019, seed=7310),
            "direct_D_T": _compute_direct_DT_custom(p_ae, "log_imf_rev_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, ymin=1990, ymax=2019, omax=2019, beta=beta, g0=g0, seed=7320),
        },
        "EMDE": {
            "n_countries_gdp": int(p_emde.loc[p_emde["year"].between(1990, 2019) & p_emde["log_y_pc"].notna(), "iso3"].nunique()),
            "gdp_pc": _run_lp_series(p_emde, "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, (0, 1, 3, 5, 8, 10), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7340),
            "imf_rev_gdp": _run_lp_series(p_emde, "imf_rev_gdp", sh_base, "tx_ex23_qc_sd", ctrls_fis, (0, 1, 3, 5, 8, 10), scale=1.0, ymin=1990, ymax=2019, omax=2019, seed=7350),
            "direct_D_T": _compute_direct_DT_custom(p_emde, "log_imf_rev_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, ymin=1990, ymax=2019, omax=2019, beta=beta, g0=g0, seed=7360),
        },
        "EM": {
            "gdp_pc": _run_lp_series(p_em, "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, (0, 1, 3, 5, 8), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7370, do_webb=False),
            "direct_D_T": _compute_direct_DT_custom(p_em, "log_imf_rev_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, ymin=1990, ymax=2019, omax=2019, beta=beta, g0=g0, horizons_T=(1, 5, 10), seed=7380),
        },
        "LIC": {
            "gdp_pc": _run_lp_series(p_lic, "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, (0, 1, 3, 5, 8), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7390, do_webb=False),
            "direct_D_T": _compute_direct_DT_custom(p_lic, "log_imf_rev_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, ymin=1990, ymax=2019, omax=2019, beta=beta, g0=g0, horizons_T=(1, 5, 10), seed=7400),
        },
        "non_europe_all": {
            "n_countries_gdp": int(p_noneu.loc[p_noneu["year"].between(1990, 2019) & p_noneu["log_y_pc"].notna(), "iso3"].nunique()),
            "gdp_pc": _run_lp_series(p_noneu, "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, (0, 1, 3, 5, 8, 10), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7410),
            "direct_D_T": _compute_direct_DT_custom(p_noneu, "log_imf_rev_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, ymin=1990, ymax=2019, omax=2019, beta=beta, g0=g0, horizons_T=(1, 5, 10), seed=7420),
        },
    }

    # 3. Formal interaction tests: AE vs EMDE, Europe vs Non-Europe, High vs Low initial rev/GDP (median ~27%, and 30%)
    med_rev = float(s90["imf_rev_l1"].median())
    interactions = {
        "ae_vs_emde_gdp": _two_group_interaction_lp(
            p, "log_y_pc", "tx_ex23_qc_sd", p["ae"] == 1, ["sp_ex23_sd"], ctrls_gdp, (0, 1, 3, 5, 8, 10),
            lbl_a="AE", lbl_b="EMDE", scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7500,
        ),
        "ae_vs_emde_rev": _two_group_interaction_lp(
            p, "log_imf_rev_pc", "tx_ex23_qc_sd", p["ae"] == 1, ["sp_ex23_sd"], ctrls_fis, (0, 1, 3, 5, 8, 10),
            lbl_a="AE", lbl_b="EMDE", scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7520,
        ),
        "euro_vs_noneuro_gdp": _two_group_interaction_lp(
            p, "log_y_pc", "tx_ex23_qc_sd", p["is_euro"] == 1, ["sp_ex23_sd"], ctrls_gdp, (0, 1, 3, 5, 8, 10),
            lbl_a="Europe", lbl_b="NonEurope", scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7540,
        ),
        "high_vs_low_rev_gdp_thr30": _two_group_interaction_lp(
            p, "log_y_pc", "tx_ex23_qc_sd", p["imf_rev_l1"] >= 30.0, ["sp_ex23_sd"], ctrls_fis, (0, 1, 3, 5, 8, 10),
            lbl_a="rev_ge_30", lbl_b="rev_lt_30", scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7560,
        ),
        "high_vs_low_rev_realrev_thr30": _two_group_interaction_lp(
            p, "log_imf_rev_pc", "tx_ex23_qc_sd", p["imf_rev_l1"] >= 30.0, ["sp_ex23_sd"], ctrls_fis, (0, 1, 3, 5, 8, 10),
            lbl_a="rev_ge_30", lbl_b="rev_lt_30", scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7580,
        ),
        "median_init_rev_gdp_pct": round(med_rev, 2),
    }

    # 4. Large-sample exogenous tax HIKES vs tax CUTS asymmetry (same sign convention: effect per +1 SD hike-equivalent)
    sh_hc = ["tx_ex23_hike_sd", "tx_ex23_cut_signed_sd", "sp_ex23_sd"]
    hc_rows_gdp = []
    hc_rows_rev = []
    for outcome, cset, target_list in [("log_y_pc", ctrls_gdp, hc_rows_gdp), ("log_imf_rev_pc", ctrls_fis, hc_rows_rev)]:
        d = p.sort_values(["iso3", "year"]).copy()
        gd = d.groupby("iso3", sort=False)
        for h in (0, 1, 3, 5, 8, 10):
            d["_dep"] = 100.0 * (gd[outcome].shift(-h) - gd[outcome].shift(1))
            d["_oy"] = d["year"] + h
            d["_b_irl"] = gd["irl_2015_level"].shift(-h) - gd["irl_2015_level"].shift(1)
            d["_b_deu"] = gd["deu_1991_level"].shift(-h) - gd["deu_1991_level"].shift(1)
            regs = sh_hc + cset + ["_b_irl", "_b_deu"]
            sub = d[d["year"].between(1990, 2019) & (d["_oy"] <= 2019)][["iso3", "year", "_dep"] + regs].dropna()
            active = [c for c in regs if sub[c].std() > 1e-12]
            dm = _demean_twoway(sub, ["_dep"] + active)
            y, X = dm["_dep"].to_numpy(float), dm[active].to_numpy(float)
            ent, yrs = sub["iso3"].to_numpy(), sub["year"].to_numpy(int)
            bw = max(h + 1, 2)
            b, sdk, scl = _ols_with_dk_and_cluster(y, X, ent, yrs, bandwidth=bw)
            ih, ic = active.index("tx_ex23_hike_sd"), active.index("tx_ex23_cut_signed_sd")
            cv = np.zeros(X.shape[1]); cv[ih] = 1.0; cv[ic] = -1.0
            diff = float(cv @ b)
            XtX_inv = np.linalg.pinv(X.T @ X, rcond=1e-10)
            res = y - X @ b
            dof = len(y) / max(len(y) - X.shape[1], 1)
            u_e = np.unique(ent); G = len(u_e)
            infl = (X @ (XtX_inv @ cv)) * res * np.sqrt(dof)
            se_cl_d = float(np.sqrt(max(sum(infl[ent == e].sum() ** 2 for e in u_e) * (G / max(G - 1, 1)), 1e-18)))
            wb = webb_wild_cluster_pvalue(diff, se_cl_d, ent, infl, n_boot=1999, seed=7700 + h)
            target_list.append({
                "h": int(h), "n_obs": int(len(sub)), "n_countries": int(G),
                "hike_beta": round(float(b[ih]), 3), "hike_se_dk": round(float(sdk[ih]), 3), "hike_se_cl": round(float(scl[ih]), 3),
                "cut_signed_beta": round(float(b[ic]), 3), "cut_signed_se_dk": round(float(sdk[ic]), 3), "cut_signed_se_cl": round(float(scl[ic]), 3),
                "diff_hike_minus_cut": round(diff, 3), "p_webb_diff": round(float(wb["p_webb_wcr"]), 4),
            })

    # 5. Specification & QC robustness at h = 1, 3, 5, 10 (GDP & D_T)
    robustness = {}
    for rname, tcol, scol in [
        ("qc_drop_primary", "tx_ex23_qc_sd", "sp_ex23_sd"),
        ("qc_flip_133", "tx_ex23_flip_sd", "sp_ex23_sd"),
        ("raw_unfiltered", "tx_ex23_raw_sd", "sp_ex23_sd"),
        ("debt_only_bucket2", "tx_ex2_qc_sd", "sp_ex2_sd"),
        ("enacted_only", "tx_enac_qc_sd", "sp_ex23_sd"),
        ("high_conf_ge80", "tx_conf_qc_sd", "sp_ex23_sd"),
    ]:
        robustness[rname] = {
            "gdp_pc": _run_lp_series(p, "log_y_pc", [tcol, scol], tcol, ctrls_gdp, (0, 1, 3, 5, 10), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=7800, do_webb=False),
            "direct_D_T": _compute_direct_DT_custom(p, "log_imf_rev_pc", [tcol, scol], tcol, ctrls_fis, ymin=1990, ymax=2019, omax=2019, beta=beta, g0=g0, horizons_T=(1, 5, 10), seed=7820),
        }

    # 6. Non-overlapping pre-trend check (t-7 -> t-4)
    pretrends = {
        "gdp_pc": _pretrend_t7_t4(p, "log_y_pc", sh_base, "tx_ex23_qc_sd", ctrls_gdp, scale=100.0, ymin=1990, ymax=2019),
        "imf_rev_gdp": _pretrend_t7_t4(p, "imf_rev_gdp", sh_base, "tx_ex23_qc_sd", ctrls_fis, scale=1.0, ymin=1990, ymax=2019),
        "imf_real_rev_pc": _pretrend_t7_t4(p, "log_imf_rev_pc", sh_base, "tx_ex23_qc_sd", ctrls_fis, scale=100.0, ymin=1990, ymax=2019),
    }

    return {
        "source": "IMF Global Fiscal Actions (GFA), Ahir et al. (Oct 2026), IMF WP/26/221",
        "qc_and_counts": {
            "total_csv_rows": n_total_rows,
            "total_countries": int(gfa["iso3"].nunique()),
            "pre_1990_rows_excluded": n_pre1990,
            "pre_1990_usa_rows": n_pre1990_usa,
            "current_mentioned_ge1990_rows": int(len(cur_all)),
            "sign_inverted_negative_rows": n_disc_neg,
            "sign_inverted_positive_rows": n_disc_pos,
            "sign_inverted_share_pct": round(100.0 * n_disc_neg / max(len(cur_all), 1), 2),
            "exog23_quarter_hikes_qc": int((m_ex23 & (qc_tx > 0)).sum()),
            "exog23_quarter_cuts_qc": int((m_ex23 & (qc_tx < 0)).sum()),
            "exog23_quarter_hikes_flip": int((m_ex23 & (flip_tx > 0)).sum()),
            "exog23_quarter_cuts_flip": int((m_ex23 & (flip_tx < 0)).sum()),
            "exog2_quarter_hikes_qc": int((m_ex2 & (qc_tx > 0)).sum()),
            "exog2_quarter_cuts_qc": int((m_ex2 & (qc_tx < 0)).sum()),
            "countries_matched_pwt_gdp": int(p.loc[p["year"].between(1990, 2019) & (p["in_gfa_cov"] == 1) & p["log_y_pc"].notna(), "iso3"].nunique()),
            "countries_matched_imf_rev": int(p.loc[p["year"].between(1990, 2019) & (p["in_gfa_cov"] == 1) & p["imf_rev_gdp"].notna(), "iso3"].nunique()),
            "annual_sd_intensity_1990_2019": round(sd_all, 3),
            "annual_mean_positive_intensity": round(mean_pos_ann, 3),
        },
        "bridge_calibration_to_pct_gdp": {
            "overlap_afg_n": int(len(ov_afg)),
            "corr_afg_exog23": round(r_afg_23, 3),
            "corr_afg_exog2_debt": round(r_afg_2, 3),
            "pct_gdp_per_1_intensity_afg_fe": round(slope_afg_23, 4),
            "pct_gdp_per_1sd_afg_fe": round(slope_afg_23 * sd_all, 3),
            "overlap_adler31_n": int(len(ov_adl)),
            "corr_adler31_exog23": round(r_adl_23, 3),
            "corr_adler31_exog2_debt": round(r_adl_2, 3),
            "pct_gdp_per_1_intensity_adler_fe": round(slope_adl_23, 4),
            "pct_gdp_per_1sd_adler_fe": round(slope_adl_23 * sd_all, 3),
        },
        "pretrends_t7_t4_per_1sd": pretrends,
        "global_irfs_per_1sd": glob_irfs,
        "global_direct_D_T_per_1sd": glob_DT,
        "global_fieller_local_breakeven": glob_fieller,
        "subgroups_per_1sd": subgroups,
        "interactions_per_1sd": interactions,
        "hike_vs_cut_asymmetry_per_1sd": {"gdp_pc": hc_rows_gdp, "imf_real_rev_pc": hc_rows_rev},
        "qc_and_spec_robustness": robustness,
    }


def run_all_imf_global_validation(repo_root: Path) -> dict[str, Any]:
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    res_dir = repo_root / "results"

    oecd38_df = pd.read_csv(proc_dir / "oecd_macro_panel.csv")
    core16_df = pd.read_csv(proc_dir / "causal_panel_16.csv")
    print("Loading global macro panel (PWT 11.0 185 countries + IMF DataMapper 219 economies) ...")
    macro = _load_global_macro_panel(raw_dir, oecd38_df)

    print("A. Running Adler et al. (2024, WP/24/210) 31-country exact Tax & Spend validation ...")
    adler_res = run_adler2024_31country_validation(raw_dir, macro)

    print("B. Running IMF GFA (2026, WP/26/221) 138/142-country global narrative validation ...")
    gfa_res = run_imf_gfa_142country_validation(raw_dir, macro, core16_df)

    payload = {
        "adler_2024_wp24210": adler_res,
        "imf_gfa_2026_wp26221": gfa_res,
    }
    out = res_dir / "imf_global_validation.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")
    return payload
