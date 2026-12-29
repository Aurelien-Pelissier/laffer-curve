"""Priority 1 Final JPubE Analysis: International Revenue Nonlinearity — Economic vs. Mechanical?

Systematically tests whether the estimated decline in 10-year fiscal returns with
initial tax-to-GDP across harmonized OECD Global Revenue Statistics (S13) × IMF GFA
(96 economies, 1990–2019) is a genuine economic pattern or an artifact of baseline-revenue
normalization (Delta R / R_0 = (Delta R / Y_0) / tau_0):

  1. Four alternative revenue normalizations on the exact same matched sample:
       (a) GDP-normalized cumulative additional real tax revenue:
             D_10^GDP = sum_{h=0}^{10} beta^h * 100 * (R_{t+h} - R_{t-1}) / Y_{t-1}  (% of pre-reform GDP)
       (b) Cumulative discounted tax-to-GDP change (pp of GDP) & Year-10 level (tau_{t+10} - tau_{t-1})
       (c) Real per-capita tax receipts: log (%) AND real PPP level change (scaled by 2015 USD / GDP_pc)
       (d) Baseline-revenue-normalized D_10^rev = sum_{h=0}^{10} (beta*e^g0)^h * 100 * log(R_{t+h}/R_{t-1})
  2. Predetermined initial tax burdens to distinguish heterogeneity from regression-to-the-mean:
       - Immediate lag tau_{i,t-1}
       - Predetermined 3-year average bar{tau}_{i,t-3:t-1}
       - Predetermined 5-year average bar{tau}_{i,t-5:t-1}
  3. Within-country vs. between-country decomposition (Mundlak / centered decomposition):
       tau_{i,t-1} = bar{tau}_i + (tau_{i,t-1} - bar{tau}_i), testing separate between vs. within slopes.
  4. Covariate-controlled nonlinear splines (controlling simultaneously for shock x development,
     governance, informality, natural-resource rents, and reform mix).
  5. Common global reform-intensity normalization vs. within-income-group SD normalization.
  6. Alternative spline specifications & knot locations ((15,25,35), (12,22,32), (14,24,38),
     4-knot (12,20,28,38), piecewise linear at 20% & 25%) + Montiel Olea–Plagborg-Moller (2019)
     simultaneous sup-t confidence bands over tau in [10%, 45%].
  7. Leave-one-region-out (income tiers + geographic regions) & influential-country (LOCO) audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .econometric_audits import WEBB_WEIGHTS
from .imf_global_validation import _has_bucket_digit, _load_global_macro_panel
from .jpube_phase1 import _fit_direct_dep, cr2_bell_mccaffrey
from .local_projections import _demean_twoway, prepare_lp_controls


# Broad geographic mapping for leave-one-region-out checks (ISO3 -> macro-region)
ISO_TO_REGION: dict[str, str] = {
    # Europe & Central Asia (incl. EU + OECD Europe)
    **{c: "Europe" for c in [
        "ALB", "ARM", "AUT", "AZE", "BEL", "BGR", "BIH", "BLR", "CHE", "CYP", "CZE", "DEU",
        "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "GEO", "GRC", "HRV", "HUN", "IRL", "ISL",
        "ITA", "KAZ", "KGZ", "LTU", "LUX", "LVA", "MDA", "MKD", "MLT", "MNE", "NLD", "NOR",
        "POL", "PRT", "ROU", "RUS", "SRB", "SVK", "SVN", "SWE", "TUR", "UKR", "UZB",
    ]},
    # Latin America & Caribbean
    **{c: "LAC" for c in [
        "ARG", "ATG", "BHS", "BLZ", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "CUB", "DMA",
        "DOM", "ECU", "GRD", "GTM", "GUY", "HND", "HTI", "JAM", "KNA", "LCA", "MEX", "NIC",
        "PAN", "PER", "PRY", "SLV", "SUR", "TTO", "URY", "VCT", "VEN",
    ]},
    # Sub-Saharan Africa
    **{c: "SSA" for c in [
        "AGO", "BDI", "BEN", "BFA", "BWA", "CAF", "CIV", "CMR", "COD", "COG", "COM", "CPV",
        "ETH", "GAB", "GHA", "GIN", "GMB", "GNB", "GNQ", "KEN", "LBR", "LSO", "MDG", "MLI",
        "MOZ", "MRT", "MUS", "MWI", "NAM", "NER", "NGA", "RWA", "SDN", "SEN", "SLE", "STP",
        "SWZ", "SYC", "TCD", "TGO", "TZA", "UGA", "ZAF", "ZMB", "ZWE",
    ]},
    # Asia & Pacific
    **{c: "Asia_Pacific" for c in [
        "AUS", "BGD", "BRN", "BTN", "CHN", "FJI", "HKG", "IDN", "IND", "JPN", "KHM", "KOR",
        "LAO", "LKA", "MAC", "MDV", "MMR", "MNG", "MYS", "NPL", "NZL", "PAK", "PHL", "PNG",
        "SGP", "SLB", "THA", "TLS", "TON", "TWN", "VNM", "VUT", "WSM",
    ]},
    # MENA
    **{c: "MENA" for c in [
        "ARE", "BHR", "DJI", "DZA", "EGY", "IRN", "IRQ", "ISR", "JOR", "KWT", "LBN", "LBY",
        "MAR", "OMN", "PSE", "QAT", "SAU", "SYR", "TUN", "YEM",
    ]},
    # North America
    **{c: "North_America" for c in ["CAN", "USA"]},
}


def _build_global_harmonized_panel(oecd38: pd.DataFrame, raw_dir: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Reproduce exact OECD Global RS (S13) × IMF GFA harmonized panel and construct all four
    outcome normalizations + predetermined 1-, 3-, and 5-year initial tax burdens."""
    grs = pd.read_csv(raw_dir / "oecd_global_rev_stats.csv", low_memory=False)
    grs_s13 = grs[(grs["SECTOR"] == "S13") & (grs["STANDARD_REVENUE"] == "_T")].copy()
    grs_s13["year"] = pd.to_numeric(grs_s13["TIME_PERIOD"], errors="coerce")
    grs_s13["val"] = pd.to_numeric(grs_s13["OBS_VALUE"], errors="coerce")
    grs_s13 = grs_s13.dropna(subset=["year", "val"])
    grs_s13["year"] = grs_s13["year"].astype(int)
    grs_piv = (
        grs_s13.groupby(["REF_AREA", "year"], as_index=False)["val"].mean()
        .rename(columns={"REF_AREA": "iso3", "val": "grs_tax_gdp"})
    )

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

    macro = _load_global_macro_panel(raw_dir, oecd38)
    wdi_r = pd.read_csv(raw_dir / "wdi_global_tax_and_rents.csv")
    wdi_x = pd.read_csv(raw_dir / "wdi_jpube_extra.csv")
    wgi_ge = pd.read_csv(raw_dir / "wgi_global_goveff.csv").groupby(["iso3", "year"], as_index=False)["wgi_gov_eff"].mean()

    gm = (
        macro.merge(grs_piv, on=["iso3", "year"], how="left")
        .merge(wdi_r, on=["iso3", "year"], how="left")
        .merge(wdi_x[["iso3", "year", "wdi_self_emp_pct", "wdi_urban_pct", "wdi_trade_gdp"]], on=["iso3", "year"], how="left")
        .merge(wgi_ge, on=["iso3", "year"], how="left")
        .merge(ann, on=["iso3", "year"], how="inner")
        .sort_values(["iso3", "year"]).reset_index(drop=True)
    )

    sd_global = float(gm["tx_exog"].std())
    sd_by_ig = {ig: float(gm.loc[gm["income_group"] == ig, "tx_exog"].std()) for ig in ("AE", "EM", "LIC")}
    gm["gfa_tax_sd"] = gm["tx_exog"] / max(sd_global, 1e-6)
    gm["gfa_spend_sd"] = gm["sp_exog"] / max(sd_global, 1e-6)
    gm["gfa_tax_groupsd"] = gm["tx_exog"] / gm["income_group"].map(sd_by_ig).clip(lower=1e-6)
    gm["gfa_spend_groupsd"] = gm["sp_exog"] / gm["income_group"].map(sd_by_ig).clip(lower=1e-6)
    gm["region"] = gm["iso3"].map(ISO_TO_REGION).fillna("Other")

    # Country-level descriptors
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

    # Real per-capita GDP and pure tax receipts (PWT rgdpna/pop = y_pc; R_pc = y_pc * tau / 100)
    gm["y_pc"] = np.exp(gm["log_y_pc"])
    gm["grs_tax_pc"] = gm["y_pc"] * np.where(gm["grs_tax_gdp"] > 0, gm["grs_tax_gdp"] / 100.0, np.nan)
    gm["log_grs_tax_pc"] = np.log(np.where(gm["grs_tax_pc"] > 0, gm["grs_tax_pc"], np.nan))

    gg = gm.groupby("iso3", sort=False)
    gm["gfa_tax_sd_l1"] = gg["gfa_tax_sd"].shift(1)
    gm["gfa_spend_sd_l1"] = gg["gfa_spend_sd"].shift(1)
    gm["gfa_tax_groupsd_l1"] = gg["gfa_tax_groupsd"].shift(1)
    gm["gfa_spend_groupsd_l1"] = gg["gfa_spend_groupsd"].shift(1)
    gm["d_grs_tax_l1"] = gg["grs_tax_gdp"].diff().shift(1)
    gm["log_y_pc_l1"] = gg["log_y_pc"].shift(1)
    gm["_brk_irl"] = gg["irl_2015_level"].shift(-10) - gg["irl_2015_level"].shift(1)

    # Predetermined initial tax burdens: 1-year lag, 3-year avg (t-3..t-1), 5-year avg (t-5..t-1)
    gm["tau_l1"] = gg["grs_tax_gdp"].shift(1)
    gm["tau_avg3"] = gg["grs_tax_gdp"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    gm["tau_avg5"] = gg["grs_tax_gdp"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())

    # Construct the FOUR cumulative 10-year outcomes on the exact same horizon loop h = 0..10:
    beta_pure = 0.96
    disc_pure = beta_pure ** np.arange(11, dtype=float)
    disc_gr = (0.96 * np.exp(0.015)) ** np.arange(11, dtype=float)

    dep_rev_log = np.zeros(len(gm)); ok_rev = np.ones(len(gm), dtype=bool)
    dep_gdp_pct = np.zeros(len(gm)); ok_gdp = np.ones(len(gm), dtype=bool)
    dep_gdp_gr = np.zeros(len(gm))
    dep_tau_cum = np.zeros(len(gm)); ok_tau = np.ones(len(gm), dtype=bool)
    dep_pc_usd = np.zeros(len(gm))

    r_base = gg["grs_tax_pc"].shift(1).to_numpy(float)
    y_base = gg["y_pc"].shift(1).to_numpy(float)
    t_base = gg["grs_tax_gdp"].shift(1).to_numpy(float)
    lr_base = gg["log_grs_tax_pc"].shift(1).to_numpy(float)

    for h in range(11):
        rh = gg["grs_tax_pc"].shift(-h).to_numpy(float)
        lrh = gg["log_grs_tax_pc"].shift(-h).to_numpy(float)
        th = gg["grs_tax_gdp"].shift(-h).to_numpy(float)

        # (d) Baseline-revenue-normalized log cumulative (%)
        d_log = 100.0 * (lrh - lr_base)
        ok_rev &= np.isfinite(d_log)
        dep_rev_log += disc_gr[h] * np.where(np.isfinite(d_log), d_log, 0.0)

        # (a) GDP-normalized cumulative additional real tax revenue: 100 * (R_{t+h} - R_{t-1}) / Y_{t-1}
        #     Completely independent of 1 / tau_0 mechanical denominator!
        d_gdp = 100.0 * (rh - r_base) / np.where(y_base > 0, y_base, np.nan)
        ok_gdp &= np.isfinite(d_gdp)
        dep_gdp_pct += disc_pure[h] * np.where(np.isfinite(d_gdp), d_gdp, 0.0)
        dep_gdp_gr += disc_gr[h] * np.where(np.isfinite(d_gdp), d_gdp, 0.0)

        # (b) Cumulative discounted tax-to-GDP change (pp of GDP)
        d_tau = th - t_base
        ok_tau &= np.isfinite(d_tau)
        dep_tau_cum += disc_pure[h] * np.where(np.isfinite(d_tau), d_tau, 0.0)

        # (c2) Real per-capita PPP USD cumulative tax change (in $100s per capita)
        d_pc = (rh - r_base) / 100.0
        dep_pc_usd += disc_pure[h] * np.where(np.isfinite(d_pc), d_pc, 0.0)

    gm["dep10_rev_log"] = np.where(ok_rev, dep_rev_log, np.nan)
    gm["dep10_gdp_pct"] = np.where(ok_gdp, dep_gdp_pct, np.nan)
    gm["dep10_gdp_pct_gr"] = np.where(ok_gdp, dep_gdp_gr, np.nan)
    gm["dep10_tau_cum_pp"] = np.where(ok_tau, dep_tau_cum, np.nan)
    gm["dep10_tau_h10_pp"] = gg["grs_tax_gdp"].shift(-10) - gg["grs_tax_gdp"].shift(1)
    gm["dep10_pc_100usd"] = np.where(ok_gdp, dep_pc_usd, np.nan)
    # Real per-capita log change at h=10 (year 10 level, %)
    gm["dep10_rev_h10_log"] = 100.0 * (gg["log_grs_tax_pc"].shift(-10) - gg["log_grs_tax_pc"].shift(1))
    # Year-10 GDP-normalized level change: 100 * (R_{t+10} - R_{t-1}) / Y_{t-1}
    gm["dep10_gdp_h10_pct"] = 100.0 * (gg["grs_tax_pc"].shift(-10) - gg["grs_tax_pc"].shift(1)) / np.where(y_base > 0, y_base, np.nan)
    # 10-year cumulative real GDP loss (% of Y_{t-1}) for mechanism clarity
    dep_y = np.zeros(len(gm)); ok_y = np.ones(len(gm), dtype=bool)
    ly_base = gg["log_y_pc"].shift(1).to_numpy(float)
    for h in range(11):
        dy = 100.0 * (gg["log_y_pc"].shift(-h).to_numpy(float) - ly_base)
        ok_y &= np.isfinite(dy)
        dep_y += disc_gr[h] * np.where(np.isfinite(dy), dy, 0.0)
    gm["dep10_gdp_cum"] = np.where(ok_y, dep_y, np.nan)

    return gm, {"sd_global": sd_global, **sd_by_ig}


def _rcs_basis(t_arr: np.ndarray, knots: tuple[float, ...]) -> list[np.ndarray]:
    """Harrell restricted natural cubic spline basis for 3 or 4 knots (linear beyond boundary knots)."""
    k = list(knots)
    k_last = k[-1]
    k_prev = k[-2]
    denom = (k_last - k[0]) ** 2 * 10.0
    cols = [(t_arr - k[1]) / 10.0]
    for j in range(len(k) - 2):
        kj = k[j]
        term = (
            np.maximum(t_arr - kj, 0.0) ** 3
            - np.maximum(t_arr - k_prev, 0.0) ** 3 * (k_last - kj) / (k_last - k_prev)
            + np.maximum(t_arr - k_last, 0.0) ** 3 * (k_prev - kj) / (k_last - k_prev)
        ) / denom
        cols.append(term)
    return cols


def _fit_spline_model(
    df: pd.DataFrame,
    dep_col: str,
    init_col: str,
    *,
    shock_col: str = "gfa_tax_sd",
    spend_col: str = "gfa_spend_sd",
    lag_shock_col: str = "gfa_tax_sd_l1",
    lag_spend_col: str = "gfa_spend_sd_l1",
    knots: tuple[float, ...] = (15.0, 25.0, 35.0),
    spec_type: str = "rcs",
    extra_moderators: list[str] | None = None,
    grid_tau: list[float] | None = None,
    n_sim_draws: int = 4000,
    seed: int = 9400,
) -> dict[str, Any]:
    """Estimate continuous nonlinear 10-year response curve with country-clustered & CR2 covariance,
    joint nonlinearity Wald test, and Montiel Olea–Plagborg-Moller (2019) simultaneous sup-t bands."""
    if grid_tau is None:
        grid_tau = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0]
    base_ctrls = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_grs_tax_l1", lag_shock_col, lag_spend_col, "_brk_irl"]
    req = ["iso3", "year", dep_col, shock_col, spend_col, init_col] + base_ctrls
    if extra_moderators:
        req = req + extra_moderators
    sub = df[df["year"].between(1990, 2009)][list(dict.fromkeys(req))].dropna().copy()
    tau_c = sub[init_col].to_numpy(float)
    s_vec = sub[shock_col].to_numpy(float)

    if spec_type == "rcs":
        basis = _rcs_basis(tau_c, knots)
        basis_grid_fn = lambda tv: [float(b[0]) for b in _rcs_basis(np.array([tv]), knots)]
    elif spec_type == "quadratic":
        t0 = 25.0
        basis = [(tau_c - t0) / 10.0, ((tau_c - t0) / 10.0) ** 2]
        basis_grid_fn = lambda tv: [(tv - t0) / 10.0, ((tv - t0) / 10.0) ** 2]
    elif spec_type.startswith("pwlin_"):
        kink = float(spec_type.split("_")[1])
        basis = [(tau_c - kink) / 10.0, np.maximum(tau_c - kink, 0.0) / 10.0]
        basis_grid_fn = lambda tv: [(tv - kink) / 10.0, max(tv - kink, 0.0) / 10.0]
    else:
        raise ValueError(f"Unknown spec_type {spec_type}")

    n_b = len(basis)
    s_b_cols, l_b_cols = [], []
    for j, bj in enumerate(basis):
        sub[f"_b{j}"] = bj
        sub[f"_sb{j}"] = s_vec * bj
        l_b_cols.append(f"_b{j}")
        s_b_cols.append(f"_sb{j}")

    extra_inter, extra_lvl = [], []
    if extra_moderators:
        for mc in extra_moderators:
            z = (sub[mc].to_numpy(float) - float(sub[mc].mean())) / max(float(sub[mc].std()), 1e-6)
            sub[f"_z_{mc}"] = z
            sub[f"_sz_{mc}"] = s_vec * z
            extra_inter.append(f"_sz_{mc}")
            if mc in ("log_y_pc_l1", "d_log_y_pc_l1"):
                extra_lvl.append(f"_z_{mc}")

    reg_cols = [shock_col] + s_b_cols + l_b_cols + [spend_col] + extra_inter + base_ctrls + extra_lvl
    dm = _demean_twoway(sub, [dep_col] + reg_cols)
    y = dm[dep_col].to_numpy(float)
    X = dm[reg_cols].to_numpy(float)
    ent = sub["iso3"].to_numpy()
    u_e = np.unique(ent)
    G = len(u_e)

    XtX = np.linalg.pinv(X.T @ X, rcond=1e-10)
    b = XtX @ (X.T @ y)
    e = y - X @ b
    S = np.zeros((G, X.shape[1]))
    for gi, ev in enumerate(u_e):
        S[gi] = (X[ent == ev] * e[ent == ev, None]).sum(axis=0)
    dof = (G / max(G - 1, 1)) * ((len(y) - 1) / max(len(y) - X.shape[1], 1))
    V_cl = dof * (XtX @ (S.T @ S) @ XtX)

    # Joint Wald test of H0: all nonlinear/slope interaction terms == 0
    b_nl = b[1 : 1 + n_b]
    V_nl = V_cl[1 : 1 + n_b, 1 : 1 + n_b]
    wald = float(b_nl @ np.linalg.pinv(V_nl) @ b_nl)
    p_wald = float(1.0 - stats.chi2.cdf(wald, df=n_b))
    # Also finite-sample F version (F_{n_b, G-1})
    f_stat = wald / n_b
    p_f = float(1.0 - stats.f.cdf(f_stat, n_b, max(G - 1, 1)))

    # Evaluate across grid_tau & compute Montiel Olea–Plagborg-Moller (2019) simultaneous sup-t critical value
    V_sub = V_cl[: 1 + n_b, : 1 + n_b]
    V_sub = 0.5 * (V_sub + V_sub.T)
    ev_v, evec_v = np.linalg.eigh(V_sub)
    V_sub_pd = (evec_v * np.maximum(ev_v, 1e-12)) @ evec_v.T

    A_grid = np.array([[1.0] + basis_grid_fn(tv) for tv in grid_tau], dtype=float)
    est_grid = A_grid @ b[: 1 + n_b]
    cov_grid = A_grid @ V_sub_pd @ A_grid.T
    se_grid = np.sqrt(np.maximum(np.diag(cov_grid), 1e-12))

    # Simultaneous sup-t critical value via multivariate-t (or normal) draws on the grid covariance
    rng = np.random.default_rng(seed)
    L_g = np.linalg.cholesky(cov_grid + 1e-10 * np.eye(len(grid_tau)))
    Z_g = rng.standard_normal((n_sim_draws, len(grid_tau))) @ L_g.T
    # Studentize with chi-square df = G - 1 for small-cluster t calibration
    chi_draw = np.sqrt(rng.chisquare(max(G - 1, 2), size=n_sim_draws) / max(G - 1, 2))
    T_max = np.max(np.abs(Z_g / se_grid[None, :]) / chi_draw[:, None], axis=1)
    c_supt90 = float(np.quantile(T_max, 0.90))
    t_pt90 = float(stats.t.ppf(0.95, df=max(G - 1, 1)))

    # Formal difference test: tau = 10% vs. tau = 30% (and tau = 15% vs. tau = 35%)
    v_10_30 = A_grid[0] - A_grid[4]  # grid[0]=10, grid[4]=30
    diff_10_30 = float(v_10_30 @ b[: 1 + n_b])
    se_10_30 = float(np.sqrt(max(v_10_30 @ V_sub_pd @ v_10_30, 1e-12)))
    p_10_30 = float(2.0 * (1.0 - stats.t.cdf(abs(diff_10_30) / se_10_30, df=max(G - 1, 1))))

    v_15_35 = A_grid[1] - A_grid[5]  # grid[1]=15, grid[5]=35
    diff_15_35 = float(v_15_35 @ b[: 1 + n_b])
    se_15_35 = float(np.sqrt(max(v_15_35 @ V_sub_pd @ v_15_35, 1e-12)))
    p_15_35 = float(2.0 * (1.0 - stats.t.cdf(abs(diff_15_35) / se_15_35, df=max(G - 1, 1))))

    # Also simple linear slope test across initial tau (b_linear per +10 pp initial tax/GDP)
    sub["_t10"] = (tau_c - 25.0) / 10.0
    sub["_st10"] = s_vec * sub["_t10"]
    reg_lin = [shock_col, "_st10", "_t10", spend_col] + extra_inter + base_ctrls + extra_lvl
    dm_l = _demean_twoway(sub, [dep_col] + reg_lin)
    yl, Xl = dm_l[dep_col].to_numpy(float), dm_l[reg_lin].to_numpy(float)
    cr2_lin = cr2_bell_mccaffrey(yl, Xl, ent, 1)
    cr2_int = cr2_bell_mccaffrey(yl, Xl, ent, 0)

    curve = []
    for k_i, tv in enumerate(grid_tau):
        est_i = float(est_grid[k_i])
        se_i = float(se_grid[k_i])
        curve.append({
            "tau_init_pct": float(tv),
            "est": round(est_i, 3),
            "se_cl": round(se_i, 3),
            "ci90_pt": [round(est_i - t_pt90 * se_i, 3), round(est_i + t_pt90 * se_i, 3)],
            "ci90_supt": [round(est_i - c_supt90 * se_i, 3), round(est_i + c_supt90 * se_i, 3)],
        })

    return {
        "n_obs": int(len(sub)),
        "n_countries": int(G),
        "spec_type": spec_type,
        "knots": list(knots) if spec_type == "rcs" else None,
        "joint_nonlin_wald": round(wald, 3),
        "joint_nonlin_p_chi2": round(p_wald, 4),
        "joint_nonlin_p_F": round(p_f, 4),
        "linear_slope_per_10pp": round(float(cr2_lin["beta"]), 3),
        "linear_slope_se_cr2": round(float(cr2_lin["se_cr2"]), 3),
        "linear_slope_p_cr2": round(float(cr2_lin["p_cr2"]), 4),
        "mean_effect_at_25pct": round(float(cr2_int["beta"]), 3),
        "diff_tau10_minus_tau30": round(diff_10_30, 3),
        "se_diff_10_30": round(se_10_30, 3),
        "p_diff_10_30": round(p_10_30, 4),
        "diff_tau15_minus_tau35": round(diff_15_35, 3),
        "se_diff_15_35": round(se_15_35, 3),
        "p_diff_15_35": round(p_15_35, 4),
        "sup_t_crit_90": round(c_supt90, 3),
        "curve": curve,
    }


def _within_vs_between_decomposition(
    df: pd.DataFrame,
    dep_col: str,
    init_col: str,
    *,
    shock_col: str = "gfa_tax_sd",
    spend_col: str = "gfa_spend_sd",
    seed: int = 9500,
) -> dict[str, Any]:
    """Mundlak/centered decomposition: tau_{i,t-1} = bar{tau}_i + (tau_{i,t-1} - bar{tau}_i).
    Separates between-country tax-level slope from within-country time-varying slope."""
    base_ctrls = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_grs_tax_l1", "gfa_tax_sd_l1", "gfa_spend_sd_l1", "_brk_irl"]
    req = ["iso3", "year", dep_col, shock_col, spend_col, init_col] + base_ctrls
    sub = df[df["year"].between(1990, 2009)][req].dropna().copy()
    c_mean = sub.groupby("iso3")[init_col].transform("mean")
    grand_mean = float(sub[init_col].mean())
    sub["_tau_between_10pp"] = (c_mean - grand_mean) / 10.0
    sub["_tau_within_10pp"] = (sub[init_col] - c_mean) / 10.0
    sub["_s_x_between"] = sub[shock_col] * sub["_tau_between_10pp"]
    sub["_s_x_within"] = sub[shock_col] * sub["_tau_within_10pp"]

    shocks = [shock_col, "_s_x_between", "_s_x_within", spend_col]
    ctrls = base_ctrls + ["_tau_within_10pp"]

    f_main = _fit_direct_dep(sub, dep_col, shocks, shock_col, ctrls, bw=11, n_boot=1999, seed=seed, add_breaks=False)
    f_bet = _fit_direct_dep(sub, dep_col, shocks, "_s_x_between", ctrls, bw=11, n_boot=1999, seed=seed + 10, add_breaks=False)
    f_wit = _fit_direct_dep(sub, dep_col, shocks, "_s_x_within", ctrls, bw=11, n_boot=1999, seed=seed + 20, add_breaks=False)

    # Also compute within-country SD vs between-country SD of init_col
    sd_bet = float(sub.groupby("iso3")[init_col].mean().std())
    sd_wit = float((sub[init_col] - c_mean).std())
    # Test equality of between vs. within slopes using cluster covariance
    reg = shocks + ctrls
    dm = _demean_twoway(sub, [dep_col] + reg)
    y, X = dm[dep_col].to_numpy(float), dm[reg].to_numpy(float)
    ent = sub["iso3"].to_numpy(); u_e = np.unique(ent); G = len(u_e)
    XtX = np.linalg.pinv(X.T @ X, rcond=1e-10)
    b = XtX @ (X.T @ y); e = y - X @ b
    S = np.array([(X[ent == ev] * e[ent == ev, None]).sum(axis=0) for ev in u_e])
    dof = (G / max(G - 1, 1)) * ((len(y) - 1) / max(len(y) - X.shape[1], 1))
    V = dof * (XtX @ (S.T @ S) @ XtX)
    diff_bw = float(b[1] - b[2])
    se_bw = float(np.sqrt(max(V[1, 1] + V[2, 2] - 2.0 * V[1, 2], 1e-12)))
    p_eq_bw = float(2.0 * (1.0 - stats.t.cdf(abs(diff_bw) / se_bw, df=max(G - 1, 1))))

    return {
        "n_obs": int(len(sub)),
        "n_countries": int(G),
        "sd_between_tau_pp": round(sd_bet, 2),
        "sd_within_tau_pp": round(sd_wit, 2),
        "main_effect_at_mean": round(f_main["beta"], 3),
        "between_slope_per_10pp": round(f_bet["beta"], 3),
        "between_se_cr2": round(f_bet["se_cr2"], 3),
        "between_p_cr2": round(f_bet["p_cr2"], 4),
        "between_p_webb": round(f_bet["p_webb"], 4),
        "within_slope_per_10pp": round(f_wit["beta"], 3),
        "within_se_cr2": round(f_wit["se_cr2"], 3),
        "within_p_cr2": round(f_wit["p_cr2"], 4),
        "within_p_webb": round(f_wit["p_webb"], 4),
        "p_equality_between_vs_within": round(p_eq_bw, 4),
    }


def run_priority1_global_nonlinearity(repo_root: Path) -> dict[str, Any]:
    """Execute complete Priority 1 international revenue normalization & heterogeneity suite."""
    print("[Priority 1] Running international normalization, predetermined lags, within/between & sensitivity suite...")
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    oecd38 = prepare_lp_controls(pd.read_csv(proc_dir / "oecd_macro_panel.csv"))

    gm, sd_meta = _build_global_harmonized_panel(oecd38, raw_dir)

    # 1. Exact four-outcome comparison on the IDENTICAL matched sample (G = 96, N = 1,251)
    #    comparing both immediate lag tau_{t-1} and predetermined 3-yr / 5-yr averages!
    outcomes = [
        ("gdp_normalized_pct_Y0", "dep10_gdp_pct", "% of pre-reform GDP (beta=0.96)"),
        ("gdp_normalized_pct_Y0_gr", "dep10_gdp_pct_gr", "% of pre-reform GDP (beta*e^g0)"),
        ("tax_gdp_cum_pp", "dep10_tau_cum_pp", "Cumulative discounted tax/GDP (pp)"),
        ("tax_gdp_h10_pp", "dep10_tau_h10_pp", "Year-10 tax/GDP change (pp)"),
        ("real_pc_100usd", "dep10_pc_100usd", "Cumulative real tax per capita ($100 PPP)"),
        ("rev_normalized_log_pct", "dep10_rev_log", "% of baseline tax revenue (current)"),
        ("rev_h10_log_pct", "dep10_rev_h10_log", "Year-10 real tax revenue log (%)"),
        ("gdp_cum_loss_pct", "dep10_gdp_cum", "Cumulative real GDP response (%)"),
    ]

    # Build strict common sample across all 4 core outcomes for immediate lag tau_l1
    req_core = ["dep10_gdp_pct", "dep10_tau_cum_pp", "dep10_rev_log", "dep10_pc_100usd", "tau_l1",
                "gfa_tax_sd", "gfa_spend_sd", "d_log_y_pc_l1", "d_log_y_pc_l2", "d_grs_tax_l1",
                "gfa_tax_sd_l1", "gfa_spend_sd_l1", "_brk_irl"]
    gm_common = gm[gm["year"].between(1990, 2009) & gm[req_core].notna().all(axis=1)].copy()

    # Income-group average 10-year effects under GDP-normalized vs. revenue-normalized vs. tax/GDP pp!
    group_comparison = {}
    base_ctrls_g = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_grs_tax_l1", "gfa_tax_sd_l1", "gfa_spend_sd_l1", "_brk_irl"]
    for gnm, mask in [
        ("Global", pd.Series(True, index=gm_common.index)),
        ("AE", gm_common["income_group"] == "AE"),
        ("EM", gm_common["income_group"] == "EM"),
        ("LIC", gm_common["income_group"] == "LIC"),
        ("Non_resource", gm_common["c_rents_mean"].fillna(0.0) < 10.0),
    ]:
        sub_g = gm_common[mask]
        group_comparison[gnm] = {
            "n_obs": int(len(sub_g)),
            "n_countries": int(sub_g["iso3"].nunique()),
            "mean_init_tau_pct": round(float(sub_g["tau_l1"].mean()), 2),
        }
        for onm, ocol in [
            ("gdp_pct", "dep10_gdp_pct"),
            ("tau_cum_pp", "dep10_tau_cum_pp"),
            ("tau_h10_pp", "dep10_tau_h10_pp"),
            ("rev_log_pct", "dep10_rev_log"),
            ("pc_100usd", "dep10_pc_100usd"),
            ("gdp_cum_pct", "dep10_gdp_cum"),
        ]:
            f = _fit_direct_dep(sub_g, ocol, ["gfa_tax_sd", "gfa_spend_sd"], "gfa_tax_sd", base_ctrls_g, bw=11, n_boot=1999, seed=9100 + hash(gnm + onm) % 97, add_breaks=False)
            if f:
                group_comparison[gnm][onm] = {
                    "est": round(f["beta"], 3),
                    "se_cl": round(f["se_cl"], 3),
                    "se_cr2": round(f["se_cr2"], 3),
                    "ci90_webb": [round(x, 3) for x in f["ci90_webb"]],
                    "p_webb": round(f["p_webb"], 4),
                    "freq_pos": round(f["prob_pos_webb"], 4),
                }

    # Spline curves across all outcomes (immediate lag tau_l1 on common sample)
    by_outcome_lag1 = {}
    for onm, ocol, odesc in outcomes:
        res = _fit_spline_model(gm_common, ocol, "tau_l1", knots=(15.0, 25.0, 35.0), spec_type="rcs", seed=9200)
        res["description"] = odesc
        by_outcome_lag1[onm] = res

    # 2. Predetermined 3-year and 5-year average initial tax burdens (rules out regression-to-the-mean!)
    predetermined_lags = {}
    for init_nm, init_col in [("lag1_tau", "tau_l1"), ("avg3_predet_tau", "tau_avg3"), ("avg5_predet_tau", "tau_avg5")]:
        predetermined_lags[init_nm] = {
            "gdp_normalized_pct_Y0": _fit_spline_model(gm, "dep10_gdp_pct", init_col, knots=(15.0, 25.0, 35.0), spec_type="rcs", seed=9250),
            "tax_gdp_cum_pp": _fit_spline_model(gm, "dep10_tau_cum_pp", init_col, knots=(15.0, 25.0, 35.0), spec_type="rcs", seed=9260),
            "rev_normalized_log_pct": _fit_spline_model(gm, "dep10_rev_log", init_col, knots=(15.0, 25.0, 35.0), spec_type="rcs", seed=9270),
        }

    # 3. Within-country vs. between-country decomposition (Mundlak) across outcomes & lags
    within_between = {}
    for onm, ocol in [
        ("gdp_normalized_pct_Y0", "dep10_gdp_pct"),
        ("tax_gdp_cum_pp", "dep10_tau_cum_pp"),
        ("real_pc_100usd", "dep10_pc_100usd"),
        ("rev_normalized_log_pct", "dep10_rev_log"),
    ]:
        within_between[onm] = {
            "lag1_tau": _within_vs_between_decomposition(gm_common, ocol, "tau_l1", seed=9300),
            "avg3_predet_tau": _within_vs_between_decomposition(gm, ocol, "tau_avg3", seed=9350),
        }

    # 4. Covariate-controlled nonlinear splines (development, governance, informality, rents, reform mix)
    full_mods = ["c_goveff_mean", "log_y_pc_l1", "d_log_y_pc_l1", "c_rents_mean", "c_selfemp_mean", "c_b2_frac", "c_hike_frac"]
    covariate_controlled = {}
    for onm, ocol in [
        ("gdp_normalized_pct_Y0", "dep10_gdp_pct"),
        ("tax_gdp_cum_pp", "dep10_tau_cum_pp"),
        ("rev_normalized_log_pct", "dep10_rev_log"),
    ]:
        # First fit unadjusted on the exact covariate-matched sample so comparison is apples-to-apples!
        gm_cov = gm_common.dropna(subset=full_mods).copy()
        covariate_controlled[onm] = {
            "matched_no_moderators": _fit_spline_model(gm_cov, ocol, "tau_l1", knots=(15.0, 25.0, 35.0), spec_type="rcs", seed=9400),
            "with_all_7_moderators": _fit_spline_model(gm_cov, ocol, "tau_l1", knots=(15.0, 25.0, 35.0), spec_type="rcs", extra_moderators=full_mods, seed=9410),
        }

    # 5. Common global SD vs. within-income-group SD intensity normalization
    intensity_norm = {}
    for onm, ocol in [("gdp_normalized_pct_Y0", "dep10_gdp_pct"), ("rev_normalized_log_pct", "dep10_rev_log")]:
        intensity_norm[onm] = {
            "common_global_sd": _fit_spline_model(gm_common, ocol, "tau_l1", shock_col="gfa_tax_sd", spend_col="gfa_spend_sd", seed=9450),
            "within_income_group_sd": _fit_spline_model(
                gm_common, ocol, "tau_l1",
                shock_col="gfa_tax_groupsd", spend_col="gfa_spend_groupsd",
                lag_shock_col="gfa_tax_groupsd_l1", lag_spend_col="gfa_spend_groupsd_l1",
                seed=9460,
            ),
        }

    # 6. Alternative spline specifications & knot locations (both GDP-normalized and rev-normalized)
    alt_specs = {}
    spec_grid = [
        ("rcs_15_25_35", "rcs", (15.0, 25.0, 35.0)),
        ("rcs_12_22_32", "rcs", (12.0, 22.0, 32.0)),
        ("rcs_14_24_38", "rcs", (14.0, 24.0, 38.0)),
        ("rcs4_12_20_28_38", "rcs", (12.0, 20.0, 28.0, 38.0)),
        ("quadratic", "quadratic", (15.0, 25.0, 35.0)),
        ("pwlin_20", "pwlin_20", (15.0, 25.0, 35.0)),
        ("pwlin_25", "pwlin_25", (15.0, 25.0, 35.0)),
    ]
    for onm, ocol in [("gdp_normalized_pct_Y0", "dep10_gdp_pct"), ("rev_normalized_log_pct", "dep10_rev_log")]:
        alt_specs[onm] = {}
        for snm, stype, kn in spec_grid:
            r = _fit_spline_model(gm_common, ocol, "tau_l1", knots=kn, spec_type=stype, seed=9500)
            alt_specs[onm][snm] = {
                "wald": r["joint_nonlin_wald"],
                "p_chi2": r["joint_nonlin_p_chi2"],
                "p_F": r["joint_nonlin_p_F"],
                "est_tau10": r["curve"][0]["est"],
                "est_tau15": r["curve"][1]["est"],
                "est_tau20": r["curve"][2]["est"],
                "est_tau30": r["curve"][4]["est"],
                "diff_10_30": r["diff_tau10_minus_tau30"],
                "p_diff_10_30": r["p_diff_10_30"],
                "sup_t_crit_90": r["sup_t_crit_90"],
            }

    # 7. Leave-one-region-out & influential-country (LOCO) audit
    loro = {}
    for drop_lbl, mask_keep in [
        ("drop_LIC", gm_common["income_group"] != "LIC"),
        ("drop_AE", gm_common["income_group"] != "AE"),
        ("drop_EM", gm_common["income_group"] != "EM"),
        ("drop_SSA", gm_common["region"] != "SSA"),
        ("drop_LAC", gm_common["region"] != "LAC"),
        ("drop_Europe", gm_common["region"] != "Europe"),
        ("drop_Asia_Pacific", gm_common["region"] != "Asia_Pacific"),
        ("drop_MENA", gm_common["region"] != "MENA"),
        ("drop_high_resource_rents", gm_common["c_rents_mean"].fillna(0.0) < 10.0),
    ]:
        sub_r = gm_common[mask_keep]
        rg = _fit_spline_model(sub_r, "dep10_gdp_pct", "tau_l1", knots=(15.0, 25.0, 35.0), spec_type="rcs", seed=9600)
        rr = _fit_spline_model(sub_r, "dep10_rev_log", "tau_l1", knots=(15.0, 25.0, 35.0), spec_type="rcs", seed=9610)
        loro[drop_lbl] = {
            "n_countries": rg["n_countries"],
            "gdp_pct_wald": rg["joint_nonlin_wald"],
            "gdp_pct_p": rg["joint_nonlin_p_chi2"],
            "gdp_pct_slope10pp": rg["linear_slope_per_10pp"],
            "gdp_pct_p_slope": rg["linear_slope_p_cr2"],
            "gdp_pct_diff_10_30": rg["diff_tau10_minus_tau30"],
            "rev_log_wald": rr["joint_nonlin_wald"],
            "rev_log_p": rr["joint_nonlin_p_chi2"],
            "rev_log_slope10pp": rr["linear_slope_per_10pp"],
            "rev_log_p_slope": rr["linear_slope_p_cr2"],
            "rev_log_diff_10_30": rr["diff_tau10_minus_tau30"],
        }

    # Leave-one-country-out across all 96 countries (checking slope & Wald stability!)
    loco_rows = []
    for iso in sorted(gm_common["iso3"].unique()):
        sub_c = gm_common[gm_common["iso3"] != iso]
        rg = _fit_spline_model(sub_c, "dep10_gdp_pct", "tau_l1", knots=(15.0, 25.0, 35.0), spec_type="rcs", n_sim_draws=200, seed=9700)
        rr = _fit_spline_model(sub_c, "dep10_rev_log", "tau_l1", knots=(15.0, 25.0, 35.0), spec_type="rcs", n_sim_draws=200, seed=9701)
        loco_rows.append({
            "dropped_iso3": str(iso),
            "gdp_pct_slope10pp": rg["linear_slope_per_10pp"],
            "gdp_pct_wald": rg["joint_nonlin_wald"],
            "gdp_pct_p": rg["joint_nonlin_p_chi2"],
            "rev_log_slope10pp": rr["linear_slope_per_10pp"],
            "rev_log_wald": rr["joint_nonlin_wald"],
            "rev_log_p": rr["joint_nonlin_p_chi2"],
        })
    loco_df = pd.DataFrame(loco_rows)
    loco_summary = {
        "n_countries_tested": int(len(loco_df)),
        "gdp_pct_slope10pp_range": [round(float(loco_df["gdp_pct_slope10pp"].min()), 3), round(float(loco_df["gdp_pct_slope10pp"].max()), 3)],
        "gdp_pct_wald_range": [round(float(loco_df["gdp_pct_wald"].min()), 3), round(float(loco_df["gdp_pct_wald"].max()), 3)],
        "gdp_pct_max_p": round(float(loco_df["gdp_pct_p"].max()), 4),
        "gdp_most_influential_low_wald": str(loco_df.loc[loco_df["gdp_pct_wald"].idxmin(), "dropped_iso3"]),
        "rev_log_slope10pp_range": [round(float(loco_df["rev_log_slope10pp"].min()), 3), round(float(loco_df["rev_log_slope10pp"].max()), 3)],
        "rev_log_wald_range": [round(float(loco_df["rev_log_wald"].min()), 3), round(float(loco_df["rev_log_wald"].max()), 3)],
        "rev_log_max_p": round(float(loco_df["rev_log_p"].max()), 4),
        "rev_most_influential_low_wald": str(loco_df.loc[loco_df["rev_log_wald"].idxmin(), "dropped_iso3"]),
        "top_5_influential_gdp": loco_df.sort_values("gdp_pct_wald").head(5).to_dict(orient="records"),
    }

    # 8. Direct formal between-group contrasts (LIC vs. AE, LIC vs. EM, LIC vs. AE+EM)
    #    via pooled interaction regressions with country + year FE, CR2-Satterthwaite, and Webb bootstrap!
    between_group_contrasts: dict[str, Any] = {}
    for onm, dcol in [
        ("gdp_normalized_pct_Y0", "dep10_gdp_pct"),
        ("tax_gdp_cum_pp", "dep10_tau_cum_pp"),
        ("real_pc_100usd", "dep10_pc_100usd"),
        ("rev_normalized_log_pct", "dep10_rev_log"),
    ]:
        c_res = {}
        for cname, g_a, g_b_list in [
            ("LIC_minus_AE", "LIC", ["AE"]),
            ("LIC_minus_EM", "LIC", ["EM"]),
            ("LIC_minus_AE_EM", "LIC", ["AE", "EM"]),
            ("EM_minus_AE", "EM", ["AE"]),
        ]:
            sub_g = gm_common[gm_common["income_group"].isin([g_a] + g_b_list)].copy()
            sub_g["_is_a"] = (sub_g["income_group"] == g_a).astype(float)
            sub_g["_tx_x_a"] = sub_g["gfa_tax_sd"] * sub_g["_is_a"]
            sub_g["_sp_x_a"] = sub_g["gfa_spend_sd"] * sub_g["_is_a"]
            reg_c = ["gfa_tax_sd", "_tx_x_a", "gfa_spend_sd", "_sp_x_a", "tx_endog", "tx_fut", "d_log_y_pc_l1", "d_grs_tax_l1", "gfa_tax_sd_l1", "gfa_spend_sd_l1", "_brk_irl"]
            req_c = [c for c in reg_c if c in sub_g.columns]
            sub_c = sub_g[["iso3", "year", dcol] + req_c].dropna().copy()
            dm_c = _demean_twoway(sub_c, [dcol] + req_c)
            y_c = dm_c[dcol].to_numpy(float)
            X_c = dm_c[req_c].to_numpy(float)
            ent_c = sub_c["iso3"].to_numpy()
            idx_diff = req_c.index("_tx_x_a")
            cr2_c = cr2_bell_mccaffrey(y_c, X_c, ent_c, idx_diff)
            # Exact cluster-score Webb wild-cluster bootstrap for the between-group interaction contrast!
            XtX_c = np.linalg.pinv(X_c.T @ X_c, rcond=1e-10)
            b_u = XtX_c @ (X_c.T @ y_c); r_u = y_c - X_c @ b_u
            Gc = len(np.unique(ent_c))
            dof_c = np.sqrt((Gc / max(Gc - 1, 1)) * ((len(y_c) - 1) / max(len(y_c) - X_c.shape[1], 1)))
            c_infl = np.array([dof_c * float(XtX_c[idx_diff] @ (X_c[ent_c == u].T @ r_u[ent_c == u])) for u in np.unique(ent_c)])
            W_b = np.random.default_rng(9870 + hash(onm + cname) % 97).choice(WEBB_WEIGHTS, size=(1999, Gc))
            draws_d = float(cr2_c["beta"]) + W_b @ c_infl
            p_w = float(2.0 * min(np.mean(draws_d <= 0.0), np.mean(draws_d >= 0.0)))
            c_res[cname] = {
                "n_obs": int(len(sub_c)),
                "n_countries": int(Gc),
                "diff_est": round(float(cr2_c["beta"]), 3),
                "se_cr2": round(float(cr2_c["se_cr2"]), 3),
                "p_cr2": round(float(cr2_c["p_cr2"]), 4),
                "p_webb": round(float(min(max(p_w, 0.0005), 1.0)), 4),
                "ci90_webb": [round(float(np.quantile(draws_d, 0.05)), 3), round(float(np.quantile(draws_d, 0.95)), 3)],
            }
        between_group_contrasts[onm] = c_res

    out = {
        "meta": {
            "n_obs_common": int(len(gm_common)),
            "n_countries_common": int(gm_common["iso3"].nunique()),
            "intensity_sd_by_group": {k: round(v, 3) for k, v in sd_meta.items()},
        },
        "group_comparison_all_normalizations": group_comparison,
        "between_group_contrasts": between_group_contrasts,
        "by_outcome_lag1_common_sample": by_outcome_lag1,
        "predetermined_initial_burdens": predetermined_lags,
        "within_vs_between_decomposition": within_between,
        "covariate_controlled_splines": covariate_controlled,
        "intensity_normalization_check": intensity_norm,
        "alternative_spline_specs": alt_specs,
        "leave_one_region_out": loro,
        "leave_one_country_out_96": loco_summary,
    }

    res_path = repo_root / "results" / "jpube_final_global.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Priority 1 global normalization results to {res_path}")
    return out
