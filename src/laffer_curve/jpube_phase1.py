"""Phase I JPubE identification & empirical audits on existing narrative panels.

Implements:
  1A. Direct statistical test of revenue attenuation A_{T,S} = D_T - D_S
      (and annualized-return attenuation) across 7 narrative specifications using
      joint HAC covariance, CR1, Bell-McCaffrey / Pustejovsky-Tipton CR2 with
      Satterthwaite degrees of freedom, synchronized Webb (2023) 6-point wild-cluster
      bootstrap (B = 2,000), and Montiel Olea & Plagborg-Moller (2019) simultaneous
      sup-t confidence bands.
  1B. Common-sample cumulative local projections on a strictly balanced reform panel
      (identical country-year observations across all h = 0..10), comparing direct
      level-based cumulative revenue Q_{i,t,T} = sum beta^h (R_{t+h}/R_{t-1} - 1)
      against common-sample log-summed and unbalanced specifications in AFG-16 and
      Adler (2024) OECD-16/17.
  1C. Exact revenue accounting decomposition (exact log identity, exact level
      rate + base + interaction decomposition, follow-on legislative tax shock
      dynamics / reversals, and additive real-revenue contributions by tax head:
      PIT, CIT, SSC, Goods/VAT, Property, Other).
  2C. Influence, overlapping reforms, crisis exclusions, announcement timing, and
      small-cluster/simultaneous inference comparison: LOCO (16 countries), LOPO
      (all multi-year consolidation plans + dedicated property-tax package audit &
      LOCO/LOPO), GFC/Euro and 1990-1993 crisis exclusions, announcement-date specs,
      isolated vs. clustered reform sequences, and DK/CR1/CR2/Webb/sup-t comparison.
  2B. State-dependent cumulative revenue local projections (with formal interaction
      difference tests) across deficit vs. structural motivation (IMF GFA buckets
      2 vs. 3), hikes vs. cuts, high-debt / fiscal-stress / recession vs. normal
      conditions, and multi-year vs. one-shot reforms; plus the Goncalves, Herrera,
      Kilian & Pesavento (2024, J. Econometrics) endogenous-state & shock-size test.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .econometric_audits import (
    WEBB_WEIGHTS,
    _compute_panel_D_T,
    _fit_panel_lp_single,
    run_jorda_taylor_ipwra_lp,
    webb_wild_cluster_pvalue,
)
from .foundational_audits import AUG_CTRLS
from .imf_global_validation import (
    OECD_17,
    _has_bucket_digit,
    _load_global_macro_panel,
    parse_adler2024_workbook,
)
from .local_projections import _demean_twoway, _ols_with_dk_and_cluster, prepare_lp_controls

BASE_CTRLS = [
    "d_log_y_pc_l1", "d_log_y_pc_l2",
    "d_tax_total_l1", "d_tax_total_l2",
    "debt_gdp_l1",
    "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    "afg_tax_total_fut", "afg_spend_total_fut",
]

UNANTIC_CTRLS = [
    "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
    "d_tax_total_l1", "d_tax_total_l2",
    "debt_gdp_l1", "d_debt_gdp_l1", "d_debt_gdp_l2",
    "d_log_l_pc_l1", "d_log_l_pc_l2",
    "d_log_k_pc_l1", "d_log_tfp_l1",
    "afg_tax_total_u_l1", "afg_spend_total_u_l1",
    "afg_tax_total_a", "afg_spend_total_a",
    "afg_tax_total_fut", "afg_spend_total_fut",
]

ADLER_MATCHED_CTRLS = [
    "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
    "d_tax_total_l1", "d_tax_total_l2",
    "debt_gdp_l1", "d_debt_gdp_l1", "d_debt_gdp_l2",
    "d_log_l_pc_l1", "d_log_l_pc_l2",
    "d_log_k_pc_l1", "d_log_tfp_l1",
    "adler_tax_l1", "adler_spend_l1",
]

ADLER_NATIVE_CTRLS = [
    "d_log_y_pc_l1", "d_log_y_pc_l2",
    "d_tax_total_l1", "debt_gdp_l1", "d_debt_gdp_l1",
    "adler_tax_l1", "adler_spend_l1",
]


# ---------------------------------------------------------------------------
# Exact Bell-McCaffrey (2002) / Pustejovsky-Tipton (2018) CR2 + Satterthwaite df
# ---------------------------------------------------------------------------

def cr2_bell_mccaffrey(
    y: np.ndarray,
    X: np.ndarray,
    ent: np.ndarray,
    j: int,
) -> dict[str, float]:
    """Compute CR2 bias-reduced cluster-robust SE and Satterthwaite effective df
    for coefficient ``j`` (Bell & McCaffrey 2002; Pustejovsky & Tipton 2018, JBES)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X, rcond=1e-10)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    ell = np.zeros(k, dtype=float)
    ell[j] = 1.0
    v_j = XtX_inv @ ell  # (k,)

    clusters = np.sort(np.unique(ent))
    G = len(clusters)
    if G < 3:
        return {"beta": float(beta[j]), "se_cr2": float("nan"), "df_bm": float("nan"), "p_cr2": float("nan")}

    # Precompute cluster CR2 adjustment matrices A_g = (I - H_gg)^{-1/2}
    # and Satterthwaite projection vectors g_g = (I - H)_{., g} A_g X_g (X'X)^{-1} ell
    u_g_list = []
    B_cols = np.zeros((n, G), dtype=float)
    XV = X @ XtX_inv  # (n, k)

    for gi, cl in enumerate(clusters):
        idx = np.where(ent == cl)[0]
        Xg = X[idx]  # (n_g, k)
        eg = resid[idx]
        H_gg = Xg @ XtX_inv @ Xg.T
        H_gg = 0.5 * (H_gg + H_gg.T)
        eigvals, eigvecs = np.linalg.eigh(np.eye(len(idx)) - H_gg)
        # Guard against zero eigenvalues in saturated / absorbed directions
        inv_sqrt = np.where(eigvals > 1e-6, 1.0 / np.sqrt(np.maximum(eigvals, 1e-6)), 0.0)
        A_g = (eigvecs * inv_sqrt) @ eigvecs.T
        a_g = A_g @ (Xg @ v_j)  # (n_g,)
        u_g_list.append(float(a_g @ eg))
        # Exact (I - H)_{., g} a_g = e_g(a_g) - X (X'X)^{-1} X_g' a_g
        col_g = -(XV @ (Xg.T @ a_g))
        col_g[idx] += a_g
        B_cols[:, gi] = col_g

    var_cr2 = float(np.sum(np.square(u_g_list)))
    se_cr2 = float(np.sqrt(max(var_cr2, 1e-18)))

    # Exact Bell-McCaffrey / Satterthwaite df: M = B'B (G x G), df = (tr M)^2 / tr(M^2)
    M = B_cols.T @ B_cols
    tr_M = float(np.trace(M))
    tr_M2 = float(np.sum(M * M))
    df_bm = float((tr_M * tr_M) / max(tr_M2, 1e-18))
    df_bm = float(np.clip(df_bm, 1.0, max(G - 1.0, 1.0)))

    t_stat = abs(float(beta[j])) / se_cr2
    p_cr2 = float(2.0 * (1.0 - stats.t.cdf(t_stat, df=df_bm)))
    t90 = float(stats.t.ppf(0.95, df=df_bm))
    return {
        "beta": float(beta[j]),
        "se_cr2": se_cr2,
        "df_bm": df_bm,
        "p_cr2": p_cr2,
        "ci90_lo_cr2": float(beta[j] - t90 * se_cr2),
        "ci90_hi_cr2": float(beta[j] + t90 * se_cr2),
    }


def simultaneous_sup_t_bands(
    est: np.ndarray,
    boot_centered: np.ndarray,
    se: np.ndarray,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Montiel Olea & Plagborg-Moller (2019, JAE) simultaneous sup-t confidence bands."""
    se_safe = np.maximum(np.asarray(se, dtype=float), 1e-12)
    t_mat = np.abs(boot_centered) / se_safe[None, :]
    sup_t = np.max(t_mat, axis=1)
    c_sup = float(np.quantile(sup_t, 1.0 - alpha))
    c_pt = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "alpha": float(alpha),
        "c_sup_t": c_sup,
        "c_pointwise_norm": c_pt,
        "lo": [float(e - c_sup * s) for e, s in zip(est, se_safe)],
        "hi": [float(e + c_sup * s) for e, s in zip(est, se_safe)],
    }


def _fit_direct_dep(
    df: pd.DataFrame,
    dep_col: str,
    shock_cols: list[str],
    target_shock: str,
    control_cols: list[str],
    *,
    bw: int = 6,
    weights_col: str | None = None,
    n_boot: int = 1999,
    seed: int = 2026,
    add_breaks: bool = True,
) -> dict[str, Any] | None:
    """Fit a single TWFE panel regression on an already-constructed dependent variable ``dep_col``
    returning DK, CR1, CR2-Satterthwaite, and Webb (2023) 6-point WCR inference."""
    reg_cols = list(shock_cols) + [c for c in control_cols if c in df.columns and c not in shock_cols]
    if add_breaks:
        for bcol in ("_brk_irl", "_brk_deu"):
            if bcol in df.columns and bcol not in reg_cols:
                reg_cols.append(bcol)
    keep = ["iso3", "year", dep_col] + reg_cols + ([weights_col] if weights_col else [])
    sub = df[keep].dropna()
    active = [c for c in reg_cols if sub[c].std() > 1e-12]
    if len(sub) < len(active) + 15 or target_shock not in active or sub["iso3"].nunique() < 4:
        return None
    dm = _demean_twoway(sub, [dep_col] + active)
    y = dm[dep_col].to_numpy(dtype=float)
    X = dm[active].to_numpy(dtype=float)
    if weights_col is not None:
        sw = np.sqrt(np.clip(sub[weights_col].to_numpy(dtype=float), 0.1, 20.0))
        y = y * sw
        X = X * sw[:, None]
    ent = sub["iso3"].to_numpy()
    yrs = sub["year"].to_numpy(dtype=int)
    beta, se_dk, se_cl = _ols_with_dk_and_cluster(y, X, ent, yrs, bandwidth=bw)
    j = active.index(target_shock)
    cr2 = cr2_bell_mccaffrey(y, X, ent, j)

    XtX_inv = np.linalg.pinv(X.T @ X, rcond=1e-10)
    resid = y - X @ beta
    w_row = X @ XtX_inv[:, j]
    dof = np.sqrt(len(y) / max(len(y) - X.shape[1], 1))
    infl = w_row * resid * dof
    other = [k for k in range(X.shape[1]) if k != j]
    Xr = X[:, other]
    br = np.linalg.lstsq(Xr, y, rcond=None)[0] if other else np.zeros(0)
    resid_r = y - (Xr @ br if other else 0.0)
    infl_r = w_row * resid_r * dof
    wb = webb_wild_cluster_pvalue(float(beta[j]), float(se_cl[j]), ent, infl, infl_r, n_boot=n_boot, seed=seed)

    return {
        "n_obs": int(len(y)),
        "n_countries": int(len(np.unique(ent))),
        "beta": float(beta[j]),
        "se_dk": float(se_dk[j]),
        "se_cl": float(se_cl[j]),
        "se_cr2": float(cr2["se_cr2"]),
        "df_bm": float(cr2["df_bm"]),
        "p_dk": float(2.0 * (1.0 - stats.norm.cdf(abs(float(beta[j])) / max(float(se_dk[j]), 1e-12)))),
        "p_cl": float(2.0 * (1.0 - stats.t.cdf(abs(float(beta[j])) / max(float(se_cl[j]), 1e-12), df=max(len(np.unique(ent)) - 1, 1)))),
        "p_cr2": float(cr2["p_cr2"]),
        "p_webb": float(wb["p_webb_wcr"]),
        "ci90_cr2": [float(cr2["ci90_lo_cr2"]), float(cr2["ci90_hi_cr2"])],
        "ci90_webb": [float(wb["ci90_lo"]), float(wb["ci90_hi"])],
        "prob_pos_webb": float(wb["prob_pos_webb"]),
        "ent": ent,
        "yrs": yrs,
        "infl": infl,
        "infl_r": infl_r,
    }


def _strip_arrays(d: dict[str, Any] | None) -> dict[str, Any] | None:
    if d is None:
        return None
    return {k: v for k, v in d.items() if k not in ("ent", "yrs", "infl", "infl_r")}


# ---------------------------------------------------------------------------
# Helpers to load harmonized Adler-24 OECD-16/17 and EU-12 panels
# ---------------------------------------------------------------------------

def _build_adler_oecd_panels(raw_dir: Path, core16: pd.DataFrame, oecd38: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    adler = parse_adler2024_workbook(raw_dir / "adler2024_wp24210.xlsx")
    a_oecd = adler[adler["group"] == "OECD17"][["iso3", "year", "adler_total", "adler_tax", "adler_spend"]].copy()

    def _merge(base_df: pd.DataFrame) -> pd.DataFrame:
        m = base_df.merge(a_oecd, on=["iso3", "year"], how="left").sort_values(["iso3", "year"]).reset_index(drop=True)
        for col in ("adler_total", "adler_tax", "adler_spend"):
            m[col] = np.where(m["year"].between(1978, 2020), m[col].fillna(0.0), np.nan)
        m = prepare_lp_controls(m)
        g = m.groupby("iso3", sort=False)
        for c in ("adler_tax", "adler_spend"):
            m[f"{c}_l1"] = g[c].shift(1)
            m[f"{c}_l2"] = g[c].shift(2)
        return m

    p16 = _merge(core16)
    p17 = _merge(oecd38[oecd38["iso3"].isin(OECD_17)].copy())
    return p16, p17


def _build_eu12_panel(raw_dir: Path, oecd38: pd.DataFrame) -> pd.DataFrame:
    eu = pd.read_stata(raw_dir / "heimberger_fiscalmacroEU.dta")
    # Identify country/year/tax/spend columns cleanly
    iso_col = "ccode" if "ccode" in eu.columns else ("iso3" if "iso3" in eu.columns else "country")
    eu = eu.rename(columns={iso_col: "iso3"})
    eu["year"] = pd.to_numeric(eu["year"], errors="coerce").astype("Int64")
    eu = eu.dropna(subset=["year"]).copy()
    eu["year"] = eu["year"].astype(int)
    tcol = "TAX" if "TAX" in eu.columns else "tax"
    scol = "SPEND" if "SPEND" in eu.columns else "spend"
    eu_sub = eu[["iso3", "year", tcol, scol]].rename(columns={tcol: "eu_tax", scol: "eu_spend"})
    eu_isos = sorted(eu_sub["iso3"].dropna().unique().tolist())
    m = oecd38[oecd38["iso3"].isin(eu_isos)].merge(eu_sub, on=["iso3", "year"], how="left")
    m = m.sort_values(["iso3", "year"]).reset_index(drop=True)
    m["eu_tax"] = np.where(m["year"].between(1980, 2019), m["eu_tax"].fillna(0.0), np.nan)
    m["eu_spend"] = np.where(m["year"].between(1980, 2019), m["eu_spend"].fillna(0.0), np.nan)
    m = prepare_lp_controls(m)
    g = m.groupby("iso3", sort=False)
    m["eu_tax_l1"] = g["eu_tax"].shift(1)
    m["eu_spend_l1"] = g["eu_spend"].shift(1)
    return m


# ---------------------------------------------------------------------------
# Analysis 1A: Direct test of revenue attenuation A_{T,S} = D_T - D_S
# ---------------------------------------------------------------------------

def _attenuation_for_spec(
    df: pd.DataFrame,
    shock_cols: list[str],
    target_shock: str,
    control_cols: list[str],
    *,
    shock_year_min: int = 1978,
    shock_year_max: int = 2014,
    outcome_year_max: int = 2019,
    weights_col: str | None = None,
    beta: float = 0.96,
    g0: float = 0.015,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Estimate D_T (T=1,3,5,8,10), attenuation contrasts A_{T,1} = D_T - D_1 & A_{10,5},
    and annualized-return attenuation Dbar_T - Dbar_1 with synchronized Webb (2023)
    wild-cluster bootstrap, joint HAC/CR1 SEs, and Montiel Olea & Plagborg-Moller (2019)
    simultaneous 90% sup-t confidence bands."""
    hs = list(range(0, 11))
    fits = [
        _fit_panel_lp_single(
            df, "log_rev_pc", shock_cols, target_shock, h, 100.0, control_cols,
            shock_year_min=shock_year_min, shock_year_max=shock_year_max,
            outcome_year_max=outcome_year_max, weights_col=weights_col,
        )
        for h in hs
    ]
    all_ents = sorted(df["iso3"].dropna().unique().tolist())
    G = len(all_ents)
    emap = {e: i for i, e in enumerate(all_ents)}
    all_yrs = sorted(df[df["year"].between(shock_year_min, shock_year_max)]["year"].unique().tolist())
    T_y = len(all_yrs)
    ymap = {int(y): i for i, y in enumerate(all_yrs)}

    b_vec = np.zeros(11)
    n_obs_h = []
    Psi_e = np.zeros((G, 11))
    Psi_er = np.zeros((G, 11))
    Psi_t = np.zeros((T_y, 11))
    for i, f in enumerate(fits):
        if f is None:
            n_obs_h.append(0)
            continue
        b_vec[i] = f["beta"]
        n_obs_h.append(int(f["n_obs"]))
        for ev, iv, ivr in zip(f["ent"], f["infl"], f["infl_r"]):
            Psi_e[emap[str(ev)], i] += iv
            Psi_er[emap[str(ev)], i] += ivr
        for yv, iv in zip(f["yrs"], f["infl"]):
            Psi_t[ymap[int(yv)], i] += iv

    L_hac = min(4, T_y - 1)
    C_hac = Psi_t.T @ Psi_t
    for lag in range(1, L_hac + 1):
        w_l = 1.0 - lag / (L_hac + 1.0)
        gl = Psi_t[lag:].T @ Psi_t[:-lag]
        C_hac += w_l * (gl + gl.T)
    C_cl = (G / max(G - 1.0, 1.0)) * (Psi_e.T @ Psi_e)

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB_WEIGHTS, size=(n_boot, G))
    scale_g = np.sqrt(G / max(G - 1.0, 1.0))
    db_boot = (W @ Psi_e) * scale_g  # (n_boot, 11)

    disc_gr = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    disc_raw = beta ** np.arange(11, dtype=float)

    def _eval_linear(vec_w: np.ndarray) -> dict[str, Any]:
        est = float(vec_w @ b_vec)
        se_hac = float(np.sqrt(max(vec_w @ C_hac @ vec_w, 1e-14)))
        se_cl = float(np.sqrt(max(vec_w @ C_cl @ vec_w, 1e-14)))
        se_cons = max(se_hac, se_cl)
        boot_c = db_boot @ vec_w  # centered around 0
        draws = est + boot_c
        # Restricted score wild bootstrap (WCR) for H0: w'beta = 0
        # For linear contrast c = w'beta, null-imposed cluster scores use centered cluster scores
        # projected orthogonal to c (Wait: for multi-horizon sums, WCU studentized / WCR score test)
        c_scores_u = Psi_e @ vec_w
        c_scores_c = c_scores_u - np.mean(c_scores_u)
        cm = W * c_scores_c[None, :]
        cm_c = cm - cm.mean(axis=1, keepdims=True)
        den = np.sqrt(np.maximum((G / max(G - 1.0, 1.0)) * np.sum(cm_c ** 2, axis=1), 1e-14))
        t_boot = np.abs(cm.sum(axis=1) / den)
        t_obs = abs(est) / max(se_cl, 1e-12)
        p_webb = float((1.0 + np.sum(t_boot >= t_obs)) / (n_boot + 1.0))
        return {
            "est": round(est, 4),
            "se_hac": round(se_hac, 4),
            "se_cl": round(se_cl, 4),
            "se_cons": round(se_cons, 4),
            "ci90_webb": [round(float(np.quantile(draws, 0.05)), 4), round(float(np.quantile(draws, 0.95)), 4)],
            "ci95_webb": [round(float(np.quantile(draws, 0.025)), 4), round(float(np.quantile(draws, 0.975)), 4)],
            "p_webb_two_sided": round(p_webb, 4),
            "p_cl_t": round(float(2.0 * (1.0 - stats.t.cdf(t_obs, df=max(G - 1, 1)))), 4),
            "p_hac_norm": round(float(2.0 * (1.0 - stats.norm.cdf(abs(est) / max(se_hac, 1e-12)))), 4),
            "freq_pos_webb": round(float(np.mean(draws > 0.0)), 4),
            "freq_neg_webb": round(float(np.mean(draws < 0.0)), 4),
            "_boot_c": boot_c,
            "_se_cl": se_cl,
            "_est": est,
        }

    # 1. Cumulative D_T
    Ts = [1, 3, 5, 8, 10]
    D_res, D_boot, D_se, D_est = {}, [], [], []
    for T in Ts:
        w = np.zeros(11)
        w[: T + 1] = disc_gr[: T + 1]
        r = _eval_linear(w)
        r["D_beta_only"] = round(float(disc_raw[: T + 1] @ b_vec[: T + 1]), 4)
        D_boot.append(r.pop("_boot_c"))
        D_se.append(r.pop("_se_cl"))
        D_est.append(r.pop("_est"))
        D_res[str(T)] = r
    sup_D = simultaneous_sup_t_bands(np.array(D_est), np.column_stack(D_boot), np.array(D_se), alpha=0.10)
    for idx_t, T in enumerate(Ts):
        D_res[str(T)]["sim_ci90_supt"] = [round(sup_D["lo"][idx_t], 4), round(sup_D["hi"][idx_t], 4)]

    # 2. Cumulative attenuation A_{T,S} = D_T - D_S (post-year-S revenue contribution!)
    pairs = [(3, 1), (5, 1), (8, 1), (10, 1), (10, 5)]
    A_res, A_boot, A_se, A_est = {}, [], [], []
    for T, S in pairs:
        w = np.zeros(11)
        w[S + 1 : T + 1] = disc_gr[S + 1 : T + 1]
        r = _eval_linear(w)
        A_boot.append(r.pop("_boot_c"))
        A_se.append(r.pop("_se_cl"))
        A_est.append(r.pop("_est"))
        A_res[f"A_{T}_{S}"] = r
    # Simultaneous sup-t across the 4 attenuation horizons from year 1: A_{3,1}, A_{5,1}, A_{8,1}, A_{10,1}
    sup_A = simultaneous_sup_t_bands(
        np.array(A_est[:4]), np.column_stack(A_boot[:4]), np.array(A_se[:4]), alpha=0.10
    )
    for idx_p, (T, S) in enumerate(pairs[:4]):
        A_res[f"A_{T}_{S}"]["sim_ci90_supt"] = [round(sup_A["lo"][idx_p], 4), round(sup_A["hi"][idx_p], 4)]

    # 3. Annualized-return attenuation Dbar_T - Dbar_1 (average annual % rev change!)
    Abar_res, Abar_boot, Abar_se, Abar_est = {}, [], [], []
    w1 = np.zeros(11)
    w1[:2] = disc_gr[:2] / np.sum(disc_gr[:2])
    for T in [3, 5, 8, 10]:
        wT = np.zeros(11)
        wT[: T + 1] = disc_gr[: T + 1] / np.sum(disc_gr[: T + 1])
        r = _eval_linear(wT - w1)
        Abar_boot.append(r.pop("_boot_c"))
        Abar_se.append(r.pop("_se_cl"))
        Abar_est.append(r.pop("_est"))
        Abar_res[f"Abar_{T}_1"] = r
    sup_Abar = simultaneous_sup_t_bands(
        np.array(Abar_est), np.column_stack(Abar_boot), np.array(Abar_se), alpha=0.10
    )
    for idx_t, T in enumerate([3, 5, 8, 10]):
        Abar_res[f"Abar_{T}_1"]["sim_ci90_supt"] = [round(sup_Abar["lo"][idx_t], 4), round(sup_Abar["hi"][idx_t], 4)]

    # Joint Wald chi2 / F test that all post-year-1 cumulative contributions = 0 (or declining)
    # Using exact 4-element vector (A_{3,1}, A_{5,1}, A_{8,1}, A_{10,1})
    return {
        "n_countries": G,
        "n_obs_by_h": n_obs_h,
        "beta_rev_by_h": [round(float(x), 4) for x in b_vec],
        "D_T": D_res,
        "sup_t_crit_D_90": round(sup_D["c_sup_t"], 4),
        "attenuation_cum_A_TS": A_res,
        "sup_t_crit_A_90": round(sup_A["c_sup_t"], 4),
        "attenuation_annualized_Abar_T1": Abar_res,
        "sup_t_crit_Abar_90": round(sup_Abar["c_sup_t"], 4),
    }


def run_analysis_1a_attenuation(
    core16: pd.DataFrame,
    adler16: pd.DataFrame,
    adler17: pd.DataFrame,
    eu12: pd.DataFrame,
) -> dict[str, Any]:
    """Analysis 1A: Direct test of revenue attenuation across 7 narrative specifications."""
    print("[Phase I - 1A] Direct statistical tests of revenue attenuation A_{T,S} = D_T - D_S...")
    # Build IPWRA weights on core16 (matching econometric_audits.py)
    ipw_res = run_jorda_taylor_ipwra_lp(core16, AUG_CTRLS, horizons=[0, 1])
    # Recompute stabilized weights column cleanly onto core16
    base = core16.sort_values(["iso3", "year"]).copy()
    ps_cols = [
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_l_pc_l1",
        "debt_gdp_l1", "d_debt_gdp_l1", "tax_total_l1", "d_tax_total_l1",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    ]
    sub_ps = base[base["year"].between(1978, 2014)].copy()
    sub_ps["_treat"] = (sub_ps["afg_tax_total_imp"] > 1e-6).astype(float)
    valid = sub_ps[["iso3", "year", "_treat"] + ps_cols].dropna().copy()
    Xp = valid[ps_cols].to_numpy(dtype=float)
    Xp_z = (Xp - Xp.mean(axis=0)) / np.maximum(Xp.std(axis=0), 1e-6)
    cd = pd.get_dummies(valid["iso3"], drop_first=True, dtype=float).to_numpy()
    Z = np.column_stack([np.ones(len(valid)), Xp_z, cd])
    y_t = valid["_treat"].to_numpy(dtype=float)
    from scipy.optimize import minimize
    def _nll(w):
        eta = np.clip(Z @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        loss = -np.sum(y_t * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_t) * np.log(np.clip(1.0 - p, 1e-12, 1.0))) + 0.25 * np.sum(w[1:] ** 2)
        grad = Z.T @ (p - y_t)
        grad[1:] += 0.5 * w[1:]
        return float(loss), grad
    res = minimize(_nll, np.zeros(Z.shape[1]), jac=True, method="BFGS")
    p_trim = np.clip(1.0 / (1.0 + np.exp(-np.clip(Z @ res.x, -20.0, 20.0))), 0.05, 0.95)
    pm = float(y_t.mean())
    valid["_ipw_stab"] = np.where(y_t == 1, pm / p_trim, (1.0 - pm) / (1.0 - p_trim))
    core16_ipw = base.merge(valid[["iso3", "year", "_ipw_stab"]], on=["iso3", "year"], how="left")

    eu_ctrls = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "debt_gdp_l1", "eu_tax_l1", "eu_spend_l1"]

    specs = [
        ("afg_aug", core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, 1978, 2014, None),
        ("afg_base", core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", BASE_CTRLS, 1978, 2014, None),
        ("afg_unantic", core16, ["afg_tax_total_u", "afg_spend_total_u"], "afg_tax_total_u", UNANTIC_CTRLS, 1978, 2014, None),
        ("afg_ipwra", core16_ipw, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, 1978, 2014, "_ipw_stab"),
        ("adler_oecd16", adler16, ["adler_tax", "adler_spend"], "adler_tax", ADLER_MATCHED_CTRLS, 1978, 2019, None),
        ("adler_oecd17", adler17, ["adler_tax", "adler_spend"], "adler_tax", ADLER_NATIVE_CTRLS, 1978, 2019, None),
        ("eu12_tax", eu12, ["eu_tax", "eu_spend"], "eu_tax", eu_ctrls, 1980, 2019, None),
    ]
    out = {}
    for idx, (nm, d, sc, ts, ctrls, y0, y1, wcol) in enumerate(specs):
        out[nm] = _attenuation_for_spec(
            d, sc, ts, ctrls,
            shock_year_min=y0, shock_year_max=y1, outcome_year_max=2019,
            weights_col=wcol, n_boot=2000, seed=2026 + 100 * idx,
        )
    return out


# ---------------------------------------------------------------------------
# Analysis 1B: Strictly Common-Sample Cumulative Local Projections
# ---------------------------------------------------------------------------

def _common_sample_cumulative_spec(
    df: pd.DataFrame,
    shock_cols: list[str],
    target_shock: str,
    control_cols: list[str],
    *,
    shock_year_min: int = 1978,
    shock_year_max: int = 2014,
    outcome_year_max: int = 2019,
    beta: float = 0.96,
    g0: float = 0.015,
    seed: int = 3100,
) -> dict[str, Any]:
    """Build strictly balanced common-sample panel where every observation (i,t) has valid
    outcomes for ALL h = 0..10 (so t + 10 <= outcome_year_max), and directly regress:
      - Q_lvl_beta(T) = sum_{h=0}^T beta^h * 100 * (R_{t+h}/R_{t-1} - 1)
      - Q_lvl_gr(T)   = sum_{h=0}^T (beta*e^{g0})^h * 100 * (R_{t+h}/R_{t-1} - 1)
      - Q_log_gr(T)   = sum_{h=0}^T (beta*e^{g0})^h * 100 * log(R_{t+h}/R_{t-1})
    plus exact attenuation contrasts Q(10) - Q(1) and annualized Qbar(10) - Qbar(1)."""
    d = df.sort_values(["iso3", "year"]).copy()
    g = d.groupby("iso3", sort=False)
    # Use rev_real_pc = (tax_total/100) * y_pc; ensure present
    if "rev_real_pc" not in d.columns:
        d["rev_real_pc"] = (d["tax_total"] / 100.0) * d["y_pc"]
    base_R = g["rev_real_pc"].shift(1)
    base_lR = g["log_rev_pc"].shift(1)

    disc_raw = beta ** np.arange(11, dtype=float)
    disc_gr = (beta * np.exp(g0)) ** np.arange(11, dtype=float)

    lvl_h = {}
    log_h = {}
    all_valid = (
        d["year"].between(shock_year_min, min(shock_year_max, outcome_year_max - 10))
        & base_R.notna()
        & (base_R > 0)
    )
    for h in range(11):
        rh = g["rev_real_pc"].shift(-h)
        lrh = g["log_rev_pc"].shift(-h)
        lvl_h[h] = 100.0 * (rh / base_R - 1.0)
        log_h[h] = 100.0 * (lrh - base_lR)
        all_valid &= lvl_h[h].notna() & log_h[h].notna()

    # Step breaks spanning the full 10-year window [t-1, t+10]
    d["_brk_irl"] = g["irl_2015_level"].shift(-10) - g["irl_2015_level"].shift(1)
    d["_brk_deu"] = g["deu_1991_level"].shift(-10) - g["deu_1991_level"].shift(1)

    reg_cols = list(shock_cols) + [c for c in control_cols if c in d.columns and c not in shock_cols] + ["_brk_irl", "_brk_deu"]
    for c in reg_cols:
        all_valid &= d[c].notna()

    for T in [1, 3, 5, 8, 10]:
        d[f"Q_lvl_beta_{T}"] = sum(disc_raw[h] * lvl_h[h] for h in range(T + 1))
        d[f"Q_lvl_gr_{T}"] = sum(disc_gr[h] * lvl_h[h] for h in range(T + 1))
        d[f"Q_log_gr_{T}"] = sum(disc_gr[h] * log_h[h] for h in range(T + 1))
        d[f"Qbar_lvl_beta_{T}"] = d[f"Q_lvl_beta_{T}"] / float(np.sum(disc_raw[: T + 1]))
        d[f"Qbar_log_gr_{T}"] = d[f"Q_log_gr_{T}"] / float(np.sum(disc_gr[: T + 1]))

    # Exact attenuation dependent variables on the identical common sample
    for T in [3, 5, 8, 10]:
        d[f"A_lvl_beta_{T}_1"] = d[f"Q_lvl_beta_{T}"] - d["Q_lvl_beta_1"]
        d[f"A_lvl_gr_{T}_1"] = d[f"Q_lvl_gr_{T}"] - d["Q_lvl_gr_1"]
        d[f"A_log_gr_{T}_1"] = d[f"Q_log_gr_{T}"] - d["Q_log_gr_1"]
        d[f"Abar_lvl_beta_{T}_1"] = d[f"Qbar_lvl_beta_{T}"] - d["Qbar_lvl_beta_1"]
        d[f"Abar_log_gr_{T}_1"] = d[f"Qbar_log_gr_{T}"] - d["Qbar_log_gr_1"]

    common = d[all_valid].copy()
    nz_common = int((common[target_shock].abs() > 1e-6).sum())

    res_Q_lvl_beta, res_Q_lvl_gr, res_Q_log_gr = {}, {}, {}
    for T in [1, 3, 5, 8, 10]:
        bw = max(T + 1, 2)
        res_Q_lvl_beta[str(T)] = _strip_arrays(_fit_direct_dep(common, f"Q_lvl_beta_{T}", shock_cols, target_shock, control_cols, bw=bw, seed=seed + T))
        res_Q_lvl_gr[str(T)] = _strip_arrays(_fit_direct_dep(common, f"Q_lvl_gr_{T}", shock_cols, target_shock, control_cols, bw=bw, seed=seed + 20 + T))
        res_Q_log_gr[str(T)] = _strip_arrays(_fit_direct_dep(common, f"Q_log_gr_{T}", shock_cols, target_shock, control_cols, bw=bw, seed=seed + 40 + T))

    # Also verify horizon-by-horizon log LPs on the exact same common sample sum to Q_log_gr_T!
    h_betas_common = []
    for h in range(11):
        common[f"_log_h{h}"] = log_h[h].loc[common.index]
        fh = _fit_direct_dep(common, f"_log_h{h}", shock_cols, target_shock, control_cols, bw=max(h + 1, 2), n_boot=499, seed=seed + 200 + h)
        h_betas_common.append(fh["beta"] if fh is not None else np.nan)
    summed_check_10 = float(np.dot(disc_gr, h_betas_common))

    atten = {}
    for key in [
        "A_lvl_beta_5_1", "A_lvl_beta_10_1",
        "A_lvl_gr_5_1", "A_lvl_gr_10_1",
        "A_log_gr_5_1", "A_log_gr_10_1",
        "Abar_lvl_beta_5_1", "Abar_lvl_beta_10_1",
        "Abar_log_gr_5_1", "Abar_log_gr_10_1",
    ]:
        atten[key] = _strip_arrays(_fit_direct_dep(common, key, shock_cols, target_shock, control_cols, bw=11, seed=seed + 300 + hash(key) % 97))

    return {
        "common_n_obs": int(len(common)),
        "common_n_countries": int(common["iso3"].nunique()),
        "common_year_span": [int(common["year"].min()), int(common["year"].max())],
        "common_nonzero_shocks": nz_common,
        "Q_level_beta096": res_Q_lvl_beta,
        "Q_level_beta_eg0": res_Q_lvl_gr,
        "Q_log_beta_eg0": res_Q_log_gr,
        "common_h_betas_log": [round(float(x), 4) for x in h_betas_common],
        "common_summed_vs_direct_Q10_diff": round(abs(summed_check_10 - res_Q_log_gr["10"]["beta"]), 8),
        "common_attenuation_tests": atten,
    }


def run_analysis_1b_common_sample(
    core16: pd.DataFrame, adler16: pd.DataFrame, adler17: pd.DataFrame
) -> dict[str, Any]:
    """Analysis 1B: Strictly common-sample cumulative LPs across AFG-16 & Adler-24."""
    print("[Phase I - 1B] Running strictly common-sample cumulative LPs (level Q_T vs. log D_T)...")
    return {
        "afg_aug": _common_sample_cumulative_spec(
            core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS,
            shock_year_min=1978, shock_year_max=2014, outcome_year_max=2019, seed=3100,
        ),
        "adler_oecd16": _common_sample_cumulative_spec(
            adler16, ["adler_tax", "adler_spend"], "adler_tax", ADLER_MATCHED_CTRLS,
            shock_year_min=1978, shock_year_max=2019, outcome_year_max=2019, seed=3400,
        ),
        "adler_oecd17": _common_sample_cumulative_spec(
            adler17, ["adler_tax", "adler_spend"], "adler_tax", ADLER_NATIVE_CTRLS,
            shock_year_min=1978, shock_year_max=2019, outcome_year_max=2019, seed=3700,
        ),
    }


# ---------------------------------------------------------------------------
# Analysis 1C: Exact Revenue Accounting Decomposition
# ---------------------------------------------------------------------------

def run_analysis_1c_decomposition(core16: pd.DataFrame) -> dict[str, Any]:
    """Analysis 1C: Decompose real revenue responses into:
      1. Exact log identity: d log R_h = d log tau_h + d log Y_h
      2. Exact level identity: (R_{t+h}/R_{t-1}-1) = (tau_{t+h}/tau_{t-1}-1) + (Y_{t+h}/Y_{t-1}-1) + cross_h
      3. Follow-on legislative tax shocks (s_{t+h} & cumulative sum_{j=1}^h s_{t+j}) -> policy reversals/persistence
      4. Additive real-revenue contributions by tax head (PIT, CIT, SSC, Goods/VAT, Property, Other):
         100 * (R_{c,t+h} - R_{c,t-1}) / R_{total,t-1} (exact sum = total level revenue change!)
    """
    print("[Phase I - 1C] Running exact revenue accounting & tax-head decomposition...")
    d = core16.sort_values(["iso3", "year"]).copy()
    d["log_tau"] = np.log(np.where(d["tax_total"] > 0, d["tax_total"] / 100.0, np.nan))
    if "rev_real_pc" not in d.columns:
        d["rev_real_pc"] = (d["tax_total"] / 100.0) * d["y_pc"]

    # Build exact additive tax-head real revenues (per capita)
    tax_heads = [
        ("pit", "tax_pit"),
        ("cit", "tax_cit"),
        ("ssc", "tax_ssc"),
        ("goods", "tax_goods"),
        ("property", "tax_property"),
    ]
    d["tax_residual"] = d["tax_total"] - (
        d["tax_pit"].fillna(0) + d["tax_cit"].fillna(0) + d["tax_ssc"].fillna(0)
        + d["tax_goods"].fillna(0) + d["tax_property"].fillna(0)
    )
    tax_heads.append(("other_residual", "tax_residual"))
    for nm, col in tax_heads:
        d[f"rev_pc_{nm}"] = (d[col] / 100.0) * d["y_pc"]

    g = d.groupby("iso3", sort=False)
    base_R = g["rev_real_pc"].shift(1)
    base_tau = g["tax_total"].shift(1)
    base_Y = g["y_pc"].shift(1)

    shock_cols = ["afg_tax_total_imp", "afg_spend_total_imp"]
    target = "afg_tax_total_imp"
    disc_gr = (0.96 * np.exp(0.015)) ** np.arange(11, dtype=float)

    by_h_log = []
    by_h_lvl = []
    by_h_follow = []
    by_h_heads = []

    for h in range(11):
        sub_d = d.copy()
        gs = sub_d.groupby("iso3", sort=False)
        sub_d["_brk_irl"] = gs["irl_2015_level"].shift(-h) - gs["irl_2015_level"].shift(1)
        sub_d["_brk_deu"] = gs["deu_1991_level"].shift(-h) - gs["deu_1991_level"].shift(1)
        win = sub_d["year"].between(1978, 2014) & ((sub_d["year"] + h) <= 2019)

        # 1. Log identity
        sub_d["_d_log_R"] = 100.0 * (gs["log_rev_pc"].shift(-h) - gs["log_rev_pc"].shift(1))
        sub_d["_d_log_tau"] = 100.0 * (gs["log_tau"].shift(-h) - gs["log_tau"].shift(1))
        sub_d["_d_log_Y"] = 100.0 * (gs["log_y_pc"].shift(-h) - gs["log_y_pc"].shift(1))
        sub_d["_d_tau_pp"] = gs["tax_total"].shift(-h) - gs["tax_total"].shift(1)
        wdf = sub_d[win].copy()
        fR = _fit_direct_dep(wdf, "_d_log_R", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=999, seed=4100 + h)
        fT = _fit_direct_dep(wdf, "_d_log_tau", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=999, seed=4120 + h)
        fY = _fit_direct_dep(wdf, "_d_log_Y", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=999, seed=4140 + h)
        fTpp = _fit_direct_dep(wdf, "_d_tau_pp", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=999, seed=4160 + h)
        by_h_log.append({
            "h": h,
            "n_obs": fR["n_obs"],
            "d_log_R_pct": round(fR["beta"], 4),
            "se_R_cl": round(fR["se_cl"], 4),
            "d_log_tau_pct": round(fT["beta"], 4),
            "se_tau_cl": round(fT["se_cl"], 4),
            "d_log_Y_pct": round(fY["beta"], 4),
            "se_Y_cl": round(fY["se_cl"], 4),
            "d_tau_pp": round(fTpp["beta"], 4),
            "identity_gap": round(abs(fR["beta"] - (fT["beta"] + fY["beta"])), 8),
        })

        # 2. Exact level identity
        gtau = gs["tax_total"].shift(-h) / base_tau - 1.0
        gY = gs["y_pc"].shift(-h) / base_Y - 1.0
        gR = gs["rev_real_pc"].shift(-h) / base_R - 1.0
        sub_d["_lvl_R"] = 100.0 * gR
        sub_d["_lvl_tau"] = 100.0 * gtau
        sub_d["_lvl_Y"] = 100.0 * gY
        sub_d["_lvl_cross"] = 100.0 * gtau * gY
        wdf2 = sub_d[win].copy()
        flR = _fit_direct_dep(wdf2, "_lvl_R", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=499, seed=4200 + h)
        flT = _fit_direct_dep(wdf2, "_lvl_tau", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=499, seed=4220 + h)
        flY = _fit_direct_dep(wdf2, "_lvl_Y", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=499, seed=4240 + h)
        flX = _fit_direct_dep(wdf2, "_lvl_cross", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=499, seed=4260 + h)
        by_h_lvl.append({
            "h": h,
            "lvl_R_pct": round(flR["beta"], 4),
            "lvl_rate_pct": round(flT["beta"], 4),
            "lvl_base_pct": round(flY["beta"], 4),
            "lvl_cross_pct": round(flX["beta"], 4),
            "identity_gap": round(abs(flR["beta"] - (flT["beta"] + flY["beta"] + flX["beta"])), 8),
        })

        # 3. Follow-on legislated tax shocks (policy persistence vs. reversals!)
        # Note: use AFG window t+h <= 2014 where afg_tax_total_imp is observed
        if h >= 1:
            sub_d["_fut_s"] = gs["afg_tax_total_imp"].shift(-h)
            cum_s = sum(gs["afg_tax_total_imp"].shift(-j) for j in range(1, h + 1))
            sub_d["_cum_fut_s"] = cum_s
            win_s = sub_d["year"].between(1978, 2014) & ((sub_d["year"] + h) <= 2014)
            # Exclude afg_tax_total_fut from controls? Report BOTH with and without afg_tax_total_fut!
            ctrls_nofut = [c for c in AUG_CTRLS if c not in ("afg_tax_total_fut", "afg_spend_total_fut")]
            ff = _fit_direct_dep(sub_d[win_s], "_fut_s", shock_cols, target, ctrls_nofut, bw=max(h + 1, 2), n_boot=499, seed=4300 + h)
            fc = _fit_direct_dep(sub_d[win_s], "_cum_fut_s", shock_cols, target, ctrls_nofut, bw=max(h + 1, 2), n_boot=499, seed=4320 + h)
            # Also check unanticipated future shock u_{t+h} (true policy reversals / new legislated packages!)
            sub_d["_fut_u"] = gs["afg_tax_total_u"].shift(-h)
            fu = _fit_direct_dep(sub_d[win_s], "_fut_u", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=499, seed=4340 + h)
            by_h_follow.append({
                "h": h,
                "n_obs": ff["n_obs"] if ff else 0,
                "beta_follow_imp": round(ff["beta"], 4) if ff else None,
                "se_follow_imp_cl": round(ff["se_cl"], 4) if ff else None,
                "beta_cum_follow_imp": round(fc["beta"], 4) if fc else None,
                "se_cum_follow_cl": round(fc["se_cl"], 4) if fc else None,
                "beta_follow_unantic_u": round(fu["beta"], 4) if fu else None,
                "se_follow_u_cl": round(fu["se_cl"], 4) if fu else None,
            })

        # 4. Additive tax-head contributions to real total revenue (same non-missing head sample!)
        head_cols_dep = []
        for nm, _ in tax_heads:
            col_dep = f"_head_{nm}"
            sub_d[col_dep] = 100.0 * (gs[f"rev_pc_{nm}"].shift(-h) - gs[f"rev_pc_{nm}"].shift(1)) / base_R
            head_cols_dep.append((nm, col_dep))
        sub_d["_head_tot"] = 100.0 * (gs["rev_real_pc"].shift(-h) - base_R) / base_R
        # Restrict to common non-missing across all heads so OLS linearity makes components sum EXACTLY!
        req_cols = [c for _, c in head_cols_dep] + ["_head_tot"]
        wdf_h = sub_d[win].dropna(subset=req_cols).copy()
        row_hd: dict[str, Any] = {"h": h}
        ftot = _fit_direct_dep(wdf_h, "_head_tot", shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=299, seed=4400 + h)
        row_hd["n_obs"] = ftot["n_obs"]
        row_hd["total_lvl_pct"] = round(ftot["beta"], 4)
        s_comp = 0.0
        for nm, cdep in head_cols_dep:
            fh = _fit_direct_dep(wdf_h, cdep, shock_cols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=299, seed=4410 + h)
            row_hd[nm] = round(fh["beta"], 4)
            row_hd[f"{nm}_se_cl"] = round(fh["se_cl"], 4)
            s_comp += fh["beta"]
        row_hd["sum_gap"] = round(abs(ftot["beta"] - s_comp), 8)
        by_h_heads.append(row_hd)

    # Discounted cumulative accounting summary at T = 1, 5, 10 and attenuation A_{10,1}
    cum_summary = {}
    for label, idxs in [("T1", range(0, 2)), ("T5", range(0, 6)), ("T10", range(0, 11)), ("A_10_1", range(2, 11))]:
        w = disc_gr[list(idxs)]
        cum_summary[label] = {
            "log_total_R": round(float(sum(w[k] * by_h_log[h]["d_log_R_pct"] for k, h in enumerate(idxs))), 3),
            "log_rate_tau": round(float(sum(w[k] * by_h_log[h]["d_log_tau_pct"] for k, h in enumerate(idxs))), 3),
            "log_base_Y": round(float(sum(w[k] * by_h_log[h]["d_log_Y_pct"] for k, h in enumerate(idxs))), 3),
            "lvl_total_R": round(float(sum(w[k] * by_h_lvl[h]["lvl_R_pct"] for k, h in enumerate(idxs))), 3),
            "lvl_rate_tau": round(float(sum(w[k] * by_h_lvl[h]["lvl_rate_pct"] for k, h in enumerate(idxs))), 3),
            "lvl_base_Y": round(float(sum(w[k] * by_h_lvl[h]["lvl_base_pct"] for k, h in enumerate(idxs))), 3),
            "lvl_cross": round(float(sum(w[k] * by_h_lvl[h]["lvl_cross_pct"] for k, h in enumerate(idxs))), 3),
            "by_tax_head": {
                nm: round(float(sum(w[k] * by_h_heads[h][nm] for k, h in enumerate(idxs))), 3)
                for nm, _ in tax_heads
            },
        }

    return {
        "by_horizon_log_identity": by_h_log,
        "by_horizon_level_identity": by_h_lvl,
        "follow_on_tax_shocks": by_h_follow,
        "by_horizon_tax_heads": by_h_heads,
        "discounted_cumulative_accounting": cum_summary,
    }


# ---------------------------------------------------------------------------
# Analysis 2C: Influence (LOCO/LOPO), Crisis Exclusions, Timing, Sequences, Inference
# ---------------------------------------------------------------------------

def _extract_consolidation_plans(df: pd.DataFrame, shock_col: str, gap_max: int = 1) -> list[dict[str, Any]]:
    """Group nonzero shock years per country into contiguous consolidation plans (gap <= gap_max)."""
    plans = []
    sub = df[df["year"].between(1978, 2014)].sort_values(["iso3", "year"])
    for iso, grp in sub.groupby("iso3"):
        nz = grp[grp[shock_col].fillna(0.0).abs() > 1e-6]
        if nz.empty:
            continue
        cur_yrs, cur_vals = [], []
        for yr, val in zip(nz["year"].astype(int), nz[shock_col].astype(float)):
            if not cur_yrs or (yr - cur_yrs[-1]) <= gap_max:
                cur_yrs.append(yr)
                cur_vals.append(val)
            else:
                plans.append({
                    "plan_id": f"{iso}_{cur_yrs[0]}_{cur_yrs[-1]}",
                    "iso3": str(iso),
                    "start_year": int(cur_yrs[0]),
                    "end_year": int(cur_yrs[-1]),
                    "years": list(cur_yrs),
                    "n_years": len(cur_yrs),
                    "cum_shock_pct_gdp": round(float(sum(cur_vals)), 3),
                    "abs_cum_shock": round(float(sum(abs(v) for v in cur_vals)), 3),
                })
                cur_yrs, cur_vals = [yr], [val]
        if cur_yrs:
            plans.append({
                "plan_id": f"{iso}_{cur_yrs[0]}_{cur_yrs[-1]}",
                "iso3": str(iso),
                "start_year": int(cur_yrs[0]),
                "end_year": int(cur_yrs[-1]),
                "years": list(cur_yrs),
                "n_years": len(cur_yrs),
                "cum_shock_pct_gdp": round(float(sum(cur_vals)), 3),
                "abs_cum_shock": round(float(sum(abs(v) for v in cur_vals)), 3),
            })
    plans.sort(key=lambda r: r["abs_cum_shock"], reverse=True)
    return plans


def _quick_summary_DT(
    df: pd.DataFrame,
    shock_cols: list[str],
    target: str,
    ctrls: list[str],
    *,
    shock_year_min: int = 1978,
    shock_year_max: int = 2014,
    outcome_year_max: int = 2019,
    n_boot: int = 999,
    seed: int = 5000,
) -> dict[str, Any]:
    """Fast summary returning GDP_1, GDP_5, tau_1, tau_10, D_1, D_5, D_10, A_{10,1}."""
    dt = _compute_panel_D_T(
        df, shock_cols, target, ctrls,
        shock_year_min=shock_year_min, shock_year_max=shock_year_max,
        outcome_year_max=outcome_year_max, n_boot=n_boot, seed=seed,
    )
    fg1 = _fit_panel_lp_single(df, "log_y_pc", shock_cols, target, 1, 100.0, ctrls,
                               shock_year_min=shock_year_min, shock_year_max=shock_year_max, outcome_year_max=outcome_year_max)
    fg5 = _fit_panel_lp_single(df, "log_y_pc", shock_cols, target, 5, 100.0, ctrls,
                               shock_year_min=shock_year_min, shock_year_max=shock_year_max, outcome_year_max=outcome_year_max)
    return {
        "n_obs_h1": int(fg1["n_obs"]) if fg1 else 0,
        "gdp_h1": round(float(fg1["beta"]), 3) if fg1 else None,
        "gdp_h1_se_cl": round(float(fg1["se_cl"]), 3) if fg1 else None,
        "gdp_h5": round(float(fg5["beta"]), 3) if fg5 else None,
        "D_1": round(float(dt["1"]["D_cum_pct_rev0"]), 3),
        "D_1_ci90": [round(float(x), 3) for x in dt["1"]["ci90_webb_cum"]],
        "D_1_p_webb": round(float(dt["1"]["p_val_webb_wcr"]), 4),
        "D_5": round(float(dt["5"]["D_cum_pct_rev0"]), 3),
        "D_5_ci90": [round(float(x), 3) for x in dt["5"]["ci90_webb_cum"]],
        "D_10": round(float(dt["10"]["D_cum_pct_rev0"]), 3),
        "D_10_ci90": [round(float(x), 3) for x in dt["10"]["ci90_webb_cum"]],
        "D_10_p_webb": round(float(dt["10"]["p_val_webb_wcr"]), 4),
        "A_10_1": round(float(dt["10"]["D_cum_pct_rev0"] - dt["1"]["D_cum_pct_rev0"]), 3),
    }


def run_analysis_2c_influence_and_inference(core16: pd.DataFrame) -> dict[str, Any]:
    """Analysis 2C: LOCO, LOPO, Property-tax package audit, crisis exclusions, announcement timing,
    isolated vs. clustered reform sequences, and small-cluster/simultaneous inference comparison."""
    print("[Phase I - 2C] Running LOCO, LOPO, crisis exclusions, timing, sequences & CR2/sup-t inference...")
    scols = ["afg_tax_total_imp", "afg_spend_total_imp"]
    target = "afg_tax_total_imp"
    countries = sorted(core16["iso3"].unique().tolist())

    # 1. Leave-one-country-out (all 16 countries)
    loco_rows = []
    for idx, iso in enumerate(countries):
        sub = core16[core16["iso3"] != iso].copy()
        r = _quick_summary_DT(sub, scols, target, AUG_CTRLS, n_boot=799, seed=5100 + idx)
        r["dropped_iso3"] = iso
        loco_rows.append(r)
    loco_summary = {
        "D_1_range": [min(r["D_1"] for r in loco_rows), max(r["D_1"] for r in loco_rows)],
        "D_5_range": [min(r["D_5"] for r in loco_rows), max(r["D_5"] for r in loco_rows)],
        "D_10_range": [min(r["D_10"] for r in loco_rows), max(r["D_10"] for r in loco_rows)],
        "gdp_h1_range": [min(r["gdp_h1"] for r in loco_rows), max(r["gdp_h1"] for r in loco_rows)],
        "most_influential_D10_low": min(loco_rows, key=lambda r: r["D_10"])["dropped_iso3"],
        "most_influential_D10_high": max(loco_rows, key=lambda r: r["D_10"])["dropped_iso3"],
        "by_country": loco_rows,
    }

    # 2. Independent consolidation-plan inventory across ALL tax instruments + LOPO
    inst_plan_inventory = {}
    for nm, col in [
        ("total_tax", "afg_tax_total_imp"),
        ("direct_tax", "afg_tax_direct_imp"),
        ("indirect_tax", "afg_tax_indirect_imp"),
        ("pit", "afg_tax_personal_imp"),
        ("cit", "afg_tax_corporate_imp"),
        ("goods_vat", "afg_tax_goods_imp"),
        ("property", "afg_tax_property_imp"),
    ]:
        pls = _extract_consolidation_plans(core16, col, gap_max=1)
        sub_w = core16[core16["year"].between(1978, 2014)]
        nz_mask = sub_w[col].fillna(0.0).abs() > 1e-6
        inst_plan_inventory[nm] = {
            "n_nonzero_country_years": int(nz_mask.sum()),
            "n_positive_years": int((sub_w[col].fillna(0.0) > 1e-6).sum()),
            "n_negative_years": int((sub_w[col].fillna(0.0) < -1e-6).sum()),
            "n_countries_with_shocks": int(sub_w.loc[nz_mask, "iso3"].nunique()),
            "n_independent_plans": int(len(pls)),
            "top_5_plans": pls[:5],
        }

    # Aggregate LOPO over ALL distinct tax consolidation plans
    all_tax_plans = _extract_consolidation_plans(core16, target, gap_max=1)
    lopo_rows = []
    for idx, pl in enumerate(all_tax_plans):
        sub = core16.copy()
        mask = (sub["iso3"] == pl["iso3"]) & (sub["year"].isin(pl["years"]))
        sub.loc[mask, ["afg_tax_total_imp", "afg_tax_total_u", "afg_tax_total_a", "afg_tax_total_fut"]] = np.nan
        # Fast point D_1, D_5, D_10 across ALL plans (boot on top 15)
        nb = 499 if idx < 15 else 199
        r = _quick_summary_DT(sub, scols, target, AUG_CTRLS, n_boot=nb, seed=5200 + idx)
        r["plan_id"] = pl["plan_id"]
        r["cum_shock_pct_gdp"] = pl["cum_shock_pct_gdp"]
        r["n_years"] = pl["n_years"]
        lopo_rows.append(r)
    lopo_summary = {
        "n_total_plans": len(all_tax_plans),
        "D_1_range": [min(r["D_1"] for r in lopo_rows), max(r["D_1"] for r in lopo_rows)],
        "D_5_range": [min(r["D_5"] for r in lopo_rows), max(r["D_5"] for r in lopo_rows)],
        "D_10_range": [min(r["D_10"] for r in lopo_rows), max(r["D_10"] for r in lopo_rows)],
        "most_influential_plan_D10_low": min(lopo_rows, key=lambda r: r["D_10"])["plan_id"],
        "most_influential_plan_D10_high": max(lopo_rows, key=lambda r: r["D_10"])["plan_id"],
        "top_15_plans_lopo": lopo_rows[:15],
    }

    # Dedicated Property-tax package robustness (LOCO + LOPO on 5-year revenue & GDP!)
    prop_plans = _extract_consolidation_plans(core16, "afg_tax_property_imp", gap_max=1)
    prop_shocks = ["afg_tax_property_imp", "_other_tax_prop", "afg_spend_total_imp"]
    cp_prop = core16.copy()
    cp_prop["_other_tax_prop"] = cp_prop["afg_tax_total_imp"].fillna(0.0) - cp_prop["afg_tax_property_imp"].fillna(0.0)
    prop_full = _quick_summary_DT(cp_prop, prop_shocks, "afg_tax_property_imp", AUG_CTRLS, n_boot=999, seed=5300)
    prop_countries = sorted(cp_prop.loc[cp_prop["year"].between(1978, 2014) & (cp_prop["afg_tax_property_imp"].abs() > 1e-6), "iso3"].unique().tolist())
    prop_loco = []
    for idx, iso in enumerate(prop_countries):
        r = _quick_summary_DT(cp_prop[cp_prop["iso3"] != iso].copy(), prop_shocks, "afg_tax_property_imp", AUG_CTRLS, n_boot=399, seed=5310 + idx)
        r["dropped_iso3"] = iso
        prop_loco.append(r)
    prop_lopo = []
    for idx, pl in enumerate(prop_plans[:10]):
        sub = cp_prop.copy()
        m = (sub["iso3"] == pl["iso3"]) & (sub["year"].isin(pl["years"]))
        sub.loc[m, "afg_tax_property_imp"] = np.nan
        r = _quick_summary_DT(sub, prop_shocks, "afg_tax_property_imp", AUG_CTRLS, n_boot=399, seed=5350 + idx)
        r["plan_id"] = pl["plan_id"]
        r["cum_shock_pct_gdp"] = pl["cum_shock_pct_gdp"]
        prop_lopo.append(r)
    property_audit = {
        "n_nonzero_years": inst_plan_inventory["property"]["n_nonzero_country_years"],
        "n_countries": len(prop_countries),
        "countries": prop_countries,
        "n_independent_plans": len(prop_plans),
        "full_sample": prop_full,
        "loco_D1_range": [min(r["D_1"] for r in prop_loco), max(r["D_1"] for r in prop_loco)],
        "loco_D5_range": [min(r["D_5"] for r in prop_loco), max(r["D_5"] for r in prop_loco)],
        "loco_D10_range": [min(r["D_10"] for r in prop_loco), max(r["D_10"] for r in prop_loco)],
        "lopo_top10_D5_range": [min(r["D_5"] for r in prop_lopo), max(r["D_5"] for r in prop_lopo)],
        "loco_by_country": prop_loco,
        "lopo_top10": prop_lopo,
    }

    # 3. Crisis exclusions
    crisis_specs = {}
    # (a) Drop GFC & Eurozone crisis shocks (2008-2014)
    crisis_specs["excl_gfc_euro_shocks_2008_2014"] = _quick_summary_DT(
        core16, scols, target, AUG_CTRLS, shock_year_min=1978, shock_year_max=2007, outcome_year_max=2019, n_boot=999, seed=5401
    )
    # (b) Drop GFC & Eurozone shocks AND outcomes >= 2008 (strictly pre-GFC!)
    crisis_specs["strictly_pre_gfc_outcomes_le_2007"] = _quick_summary_DT(
        core16, scols, target, AUG_CTRLS, shock_year_min=1978, shock_year_max=2007, outcome_year_max=2007, n_boot=999, seed=5402
    )
    # (c) Drop 1990-1993 ERM / Nordic banking crisis shock years
    no_90s = core16.copy()
    no_90s.loc[no_90s["year"].between(1990, 1993), target] = np.nan
    crisis_specs["excl_1990_1993_crisis_shocks"] = _quick_summary_DT(
        no_90s, scols, target, AUG_CTRLS, shock_year_min=1978, shock_year_max=2014, outcome_year_max=2019, n_boot=999, seed=5403
    )
    # (d) Drop BOTH 1990-1993 and 2008-2014 shock windows
    crisis_specs["excl_both_1990_93_and_2008_14"] = _quick_summary_DT(
        no_90s, scols, target, AUG_CTRLS, shock_year_min=1978, shock_year_max=2007, outcome_year_max=2019, n_boot=999, seed=5404
    )

    # 4. Alternative announcement-date / anticipation specifications
    ctrls_nofut = [c for c in AUG_CTRLS if c not in ("afg_tax_total_fut", "afg_spend_total_fut")]
    announcement_specs = {
        "implemented_u_plus_a_with_fut": _quick_summary_DT(core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, n_boot=999, seed=5501),
        "unanticipated_only_u": _quick_summary_DT(core16, ["afg_tax_total_u", "afg_spend_total_u"], "afg_tax_total_u", UNANTIC_CTRLS, n_boot=999, seed=5502),
        "previously_announced_a": _quick_summary_DT(core16, ["afg_tax_total_a", "afg_spend_total_a"], "afg_tax_total_a",
                                                    [c for c in AUG_CTRLS if c != "afg_tax_total_a"] + ["afg_tax_total_u", "afg_spend_total_u"], n_boot=999, seed=5503),
        "newly_announced_plan_u_plus_fut": _quick_summary_DT(core16, ["afg_tax_total_plan", "afg_spend_total_plan"], "afg_tax_total_plan", ctrls_nofut, n_boot=999, seed=5504),
        "implemented_without_fut_controls": _quick_summary_DT(core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", ctrls_nofut, n_boot=999, seed=5505),
    }

    # 5. Isolated reforms vs. clustered reform sequences (NOT controlling away future shocks!)
    d_seq = core16.sort_values(["iso3", "year"]).copy()
    g = d_seq.groupby("iso3", sort=False)
    fut_sum_3 = sum(g["afg_tax_total_imp"].shift(-k).fillna(0.0).abs() for k in (1, 2, 3))
    d_seq["_is_isolated"] = ((d_seq["afg_tax_total_imp"].abs() > 1e-6) & (fut_sum_3 < 1e-6)).astype(int)
    d_seq["_is_clustered"] = ((d_seq["afg_tax_total_imp"].abs() > 1e-6) & (fut_sum_3 >= 1e-6)).astype(int)
    d_seq["_s_iso"] = np.where(fut_sum_3 < 1e-6, d_seq["afg_tax_total_imp"].fillna(0.0), 0.0)
    d_seq["_s_clu"] = np.where(fut_sum_3 >= 1e-6, d_seq["afg_tax_total_imp"].fillna(0.0), 0.0)
    w_afg = d_seq["year"].between(1978, 2014)
    n_iso_yr = int(d_seq.loc[w_afg, "_is_isolated"].sum())
    n_clu_yr = int(d_seq.loc[w_afg, "_is_clustered"].sum())

    # Compare cumulative discounted revenue D_1, D_5, D_10 for isolated vs. clustered (with formal diff test!)
    disc_gr = (0.96 * np.exp(0.015)) ** np.arange(11, dtype=float)
    seq_compare = {"n_isolated_shock_years": n_iso_yr, "n_clustered_shock_years": n_clu_yr, "by_T": {}}
    for T in [1, 5, 10]:
        dep = np.zeros(len(d_seq))
        val = np.ones(len(d_seq), dtype=bool)
        for h in range(T + 1):
            sh = 100.0 * (g["log_rev_pc"].shift(-h) - g["log_rev_pc"].shift(1))
            val &= sh.notna().to_numpy()
            dep += disc_gr[h] * sh.fillna(0.0).to_numpy()
        d_seq["_dep_T"] = np.where(val, dep, np.nan)
        d_seq["_brk_irl"] = g["irl_2015_level"].shift(-T) - g["irl_2015_level"].shift(1)
        d_seq["_brk_deu"] = g["deu_1991_level"].shift(-T) - g["deu_1991_level"].shift(1)
        sub_s = d_seq[d_seq["year"].between(1978, 2014) & ((d_seq["year"] + T) <= 2019)].copy()
        reg_s = ["_s_iso", "_s_clu", "afg_spend_total_imp"] + ctrls_nofut + ["_brk_irl", "_brk_deu"]
        sub_s = sub_s[["iso3", "year", "_dep_T"] + reg_s].dropna()
        active = [c for c in reg_s if sub_s[c].std() > 1e-12]
        dm = _demean_twoway(sub_s, ["_dep_T"] + active)
        y_v, X_m = dm["_dep_T"].to_numpy(float), dm[active].to_numpy(float)
        ent_s, yrs_s = sub_s["iso3"].to_numpy(), sub_s["year"].to_numpy(int)
        b_s, sdk_s, scl_s = _ols_with_dk_and_cluster(y_v, X_m, ent_s, yrs_s, bandwidth=T + 1)
        i_iso, i_clu = active.index("_s_iso"), active.index("_s_clu")
        # Formal difference test (isolated - clustered) via Webb bootstrap
        cv = np.zeros(X_m.shape[1]); cv[i_iso] = 1.0; cv[i_clu] = -1.0
        diff_val = float(cv @ b_s)
        XtX_inv = np.linalg.pinv(X_m.T @ X_m, rcond=1e-10)
        res_s = y_v - X_m @ b_s
        dof_s = np.sqrt(len(y_v) / max(len(y_v) - X_m.shape[1], 1))
        infl_d = (X_m @ (XtX_inv @ cv)) * res_s * dof_s
        u_e = np.unique(ent_s); G_s = len(u_e)
        se_d = float(np.sqrt(max((G_s / max(G_s - 1, 1)) * sum(infl_d[ent_s == e].sum() ** 2 for e in u_e), 1e-16)))
        wb_d = webb_wild_cluster_pvalue(diff_val, se_d, ent_s, infl_d, n_boot=1999, seed=5600 + T)
        seq_compare["by_T"][str(T)] = {
            "n_obs": int(len(sub_s)),
            "isolated_D_T": round(float(b_s[i_iso]), 3),
            "isolated_se_cl": round(float(scl_s[i_iso]), 3),
            "clustered_D_T": round(float(b_s[i_clu]), 3),
            "clustered_se_cl": round(float(scl_s[i_clu]), 3),
            "diff_iso_minus_clu": round(diff_val, 3),
            "se_diff_cl": round(se_d, 3),
            "p_diff_webb": round(float(wb_d["p_webb_wcr"]), 4),
        }

    # 6. Small-cluster & simultaneous inference comparison across h = 0..10 (GDP, tax/GDP, real revenue)
    inf_table = {}
    for col, sc, nm in [("log_y_pc", 100.0, "gdp_pc"), ("tax_total", 1.0, "tax_gdp"), ("log_rev_pc", 100.0, "real_rev_pc")]:
        rows_h = []
        all_ents = sorted(core16["iso3"].unique().tolist())
        G = len(all_ents)
        emap = {e: i for i, e in enumerate(all_ents)}
        Psi_e = np.zeros((G, 11))
        est_h = np.zeros(11)
        se_cr2_h = np.zeros(11)
        for h in range(11):
            d_tmp = core16.sort_values(["iso3", "year"]).copy()
            g_tmp = d_tmp.groupby("iso3", sort=False)
            d_tmp["_dep"] = sc * (g_tmp[col].shift(-h) - g_tmp[col].shift(1))
            d_tmp["_brk_irl"] = g_tmp["irl_2015_level"].shift(-h) - g_tmp["irl_2015_level"].shift(1)
            d_tmp["_brk_deu"] = g_tmp["deu_1991_level"].shift(-h) - g_tmp["deu_1991_level"].shift(1)
            wdf = d_tmp[d_tmp["year"].between(1978, 2014) & ((d_tmp["year"] + h) <= 2019)]
            f = _fit_direct_dep(wdf, "_dep", scols, target, AUG_CTRLS, bw=max(h + 1, 2), n_boot=1999, seed=5700 + 20 * h)
            est_h[h] = f["beta"]
            se_cr2_h[h] = f["se_cr2"]
            for ev, iv in zip(f["ent"], f["infl"]):
                Psi_e[emap[str(ev)], h] += iv
            rows_h.append({
                "h": h, "n_obs": f["n_obs"],
                "beta": round(f["beta"], 4),
                "se_dk": round(f["se_dk"], 4),
                "se_cl": round(f["se_cl"], 4),
                "se_cr2": round(f["se_cr2"], 4),
                "df_bm": round(f["df_bm"], 2),
                "p_dk": round(f["p_dk"], 4),
                "p_cl": round(f["p_cl"], 4),
                "p_cr2": round(f["p_cr2"], 4),
                "p_webb": round(f["p_webb"], 4),
                "ci90_cr2": [round(x, 4) for x in f["ci90_cr2"]],
                "ci90_webb": [round(x, 4) for x in f["ci90_webb"]],
            })
        rng = np.random.default_rng(5800 + hash(nm) % 97)
        W = rng.choice(WEBB_WEIGHTS, size=(2000, G))
        db = (W @ Psi_e) * np.sqrt(G / max(G - 1.0, 1.0))
        sup = simultaneous_sup_t_bands(est_h, db, se_cr2_h, alpha=0.10)
        for h in range(11):
            rows_h[h]["sim_ci90_supt_cr2"] = [round(sup["lo"][h], 4), round(sup["hi"][h], 4)]
        inf_table[nm] = {"sup_t_crit_90": round(sup["c_sup_t"], 4), "by_horizon": rows_h}

    return {
        "loco_16_countries": loco_summary,
        "instrument_plan_inventory": inst_plan_inventory,
        "lopo_aggregate_plans": lopo_summary,
        "property_tax_package_audit": property_audit,
        "crisis_exclusions": crisis_specs,
        "announcement_timing_specs": announcement_specs,
        "isolated_vs_clustered_sequences": seq_compare,
        "inference_comparison_dk_cr1_cr2_webb_supt": inf_table,
    }


# ---------------------------------------------------------------------------
# Analysis 2B: State-Dependent Cumulative Revenue LPs + Goncalves et al. (2024)
# ---------------------------------------------------------------------------

def _two_state_cum_rev_lp(
    df: pd.DataFrame,
    outcome_col: str,
    shock_col: str,
    extra_shocks: list[str],
    ctrls: list[str],
    state_mask: pd.Series,
    *,
    lbl_a: str,
    lbl_b: str,
    ymin: int = 1978,
    ymax: int = 2014,
    omax: int = 2019,
    beta: float = 0.96,
    g0: float = 0.015,
    seed: int = 6000,
) -> dict[str, Any]:
    """Direct cumulative discounted revenue LP with two mutually exclusive regimes
    + formal Webb wild-cluster & CR2 interaction difference test at T = 1, 5, 10."""
    d = df.sort_values(["iso3", "year"]).copy()
    mask_al = state_mask.reindex(d.index, fill_value=False).astype(bool)
    d["_sa"] = np.where(mask_al, d[shock_col].fillna(0.0), 0.0)
    d["_sb"] = np.where(~mask_al, d[shock_col].fillna(0.0), 0.0)
    d["_st_ind"] = mask_al.astype(float)
    g = d.groupby("iso3", sort=False)
    disc_gr = (beta * np.exp(g0)) ** np.arange(11, dtype=float)

    win_m = d["year"].between(ymin, ymax)
    n_a = int((d.loc[win_m, "_sa"].abs() > 1e-6).sum())
    n_b = int((d.loc[win_m, "_sb"].abs() > 1e-6).sum())

    by_T = {}
    for T in [1, 5, 10]:
        dep = np.zeros(len(d))
        val = np.ones(len(d), dtype=bool)
        for h in range(T + 1):
            sh = 100.0 * (g[outcome_col].shift(-h) - g[outcome_col].shift(1))
            val &= sh.notna().to_numpy()
            dep += disc_gr[h] * sh.fillna(0.0).to_numpy()
        d["_dep"] = np.where(val, dep, np.nan)
        d["_brk_irl"] = g["irl_2015_level"].shift(-T) - g["irl_2015_level"].shift(1)
        d["_brk_deu"] = g["deu_1991_level"].shift(-T) - g["deu_1991_level"].shift(1)
        regs = ["_sa", "_sb", "_st_ind"] + list(extra_shocks) + [c for c in ctrls if c in d.columns] + ["_brk_irl", "_brk_deu"]
        sub = d[d["year"].between(ymin, ymax) & ((d["year"] + T) <= omax)][["iso3", "year", "_dep"] + regs].dropna()
        active = [c for c in regs if sub[c].std() > 1e-12]
        if len(sub) < len(active) + 15 or "_sa" not in active or "_sb" not in active or sub["iso3"].nunique() < 4:
            continue
        dm = _demean_twoway(sub, ["_dep"] + active)
        y_v, X_m = dm["_dep"].to_numpy(float), dm[active].to_numpy(float)
        ent, yrs = sub["iso3"].to_numpy(), sub["year"].to_numpy(int)
        b, sdk, scl = _ols_with_dk_and_cluster(y_v, X_m, ent, yrs, bandwidth=T + 1)
        ia, ib = active.index("_sa"), active.index("_sb")
        cr2_a = cr2_bell_mccaffrey(y_v, X_m, ent, ia)
        cr2_b = cr2_bell_mccaffrey(y_v, X_m, ent, ib)
        # Difference test (a - b) via Webb wild-cluster bootstrap
        cv = np.zeros(X_m.shape[1]); cv[ia] = 1.0; cv[ib] = -1.0
        diff = float(cv @ b)
        XtX_inv = np.linalg.pinv(X_m.T @ X_m, rcond=1e-10)
        res = y_v - X_m @ b
        dof = np.sqrt(len(y_v) / max(len(y_v) - X_m.shape[1], 1))
        infl_d = (X_m @ (XtX_inv @ cv)) * res * dof
        u_e = np.unique(ent); G = len(u_e)
        se_d = float(np.sqrt(max((G / max(G - 1, 1)) * sum(infl_d[ent == e].sum() ** 2 for e in u_e), 1e-16)))
        wb = webb_wild_cluster_pvalue(diff, se_d, ent, infl_d, n_boot=1999, seed=seed + T)
        by_T[str(T)] = {
            "n_obs": int(len(sub)), "n_countries": int(G),
            f"D_{lbl_a}": round(float(b[ia]), 3),
            f"se_cl_{lbl_a}": round(float(scl[ia]), 3),
            f"se_cr2_{lbl_a}": round(float(cr2_a["se_cr2"]), 3),
            f"D_{lbl_b}": round(float(b[ib]), 3),
            f"se_cl_{lbl_b}": round(float(scl[ib]), 3),
            f"se_cr2_{lbl_b}": round(float(cr2_b["se_cr2"]), 3),
            "diff_a_minus_b": round(diff, 3),
            "se_diff_cl": round(se_d, 3),
            "p_diff_webb": round(float(wb["p_webb_wcr"]), 4),
            "ci90_diff_webb": [round(float(wb["ci90_lo"]), 3), round(float(wb["ci90_hi"]), 3)],
        }
    return {"n_shocks_a": n_a, "n_shocks_b": n_b, "labels": [lbl_a, lbl_b], "by_T": by_T}


def run_analysis_2b_state_dep_and_goncalves(
    core16: pd.DataFrame,
    oecd38: pd.DataFrame,
    raw_dir: Path,
) -> dict[str, Any]:
    """Analysis 2B: State-dependent cumulative revenue LPs (motivation, sign, debt, fiscal stress,
    multi-year vs. one-shot) + Goncalves et al. (2024, J. Econometrics) endogenous-state & shock-size check."""
    print("[Phase I - 2B] Running state-dependent revenue LPs & Goncalves et al. (2024) diagnostics...")
    d = core16.sort_values(["iso3", "year"]).copy()
    g = d.groupby("iso3", sort=False)
    d["gov_pb_l1"] = g["gov_pb_gdp"].shift(1)
    d["short_rate_l1"] = g["afg_short_rate"].shift(1)

    state_rev: dict[str, Any] = {}
    # 1. AFG High debt (>=70% GDP) vs. Lower debt (<70%)
    state_rev["afg_high_vs_low_debt70"] = _two_state_cum_rev_lp(
        d, "log_rev_pc", "afg_tax_total_imp", ["afg_spend_total_imp"], AUG_CTRLS,
        d["debt_gdp_l1"] >= 70.0, lbl_a="high_debt", lbl_b="low_debt", seed=6100,
    )
    # 2. AFG Fiscal stress (primary deficit < -1.5% GDP) vs. Ordinary
    state_rev["afg_fiscal_stress_pb"] = _two_state_cum_rev_lp(
        d, "log_rev_pc", "afg_tax_total_imp", ["afg_spend_total_imp"], AUG_CTRLS,
        d["gov_pb_l1"] < -1.5, lbl_a="fiscal_stress", lbl_b="normal_pb", seed=6150,
    )
    # 3. AFG Slack / Slow growth (lagged GDP growth < 1%) vs. Expansion
    state_rev["afg_slack_vs_expansion"] = _two_state_cum_rev_lp(
        d, "log_rev_pc", "afg_tax_total_imp", ["afg_spend_total_imp"], AUG_CTRLS,
        d["d_log_y_pc_l1"] < 0.01, lbl_a="slack", lbl_b="expansion", seed=6200,
    )
    # 4. AFG Tax hikes vs. Tax cuts (note: cuts flip sign so coefficient is response per +1pp hike vs -1pp cut,
    #    i.e. identical sign convention under symmetry: response per +1pp increase in shock!)
    state_rev["afg_hikes_vs_cuts"] = _two_state_cum_rev_lp(
        d, "log_rev_pc", "afg_tax_total_imp", ["afg_spend_total_imp"], AUG_CTRLS,
        d["afg_tax_total_imp"] > 0.0, lbl_a="hikes", lbl_b="cuts", seed=6250,
    )
    # 5. AFG Multi-year phased plans (afg_tax_total_fut > 0) vs. Single-year measures (fut == 0)
    ctrls_nofut = [c for c in AUG_CTRLS if c not in ("afg_tax_total_fut", "afg_spend_total_fut")]
    state_rev["afg_multiyear_vs_singleyear"] = _two_state_cum_rev_lp(
        d, "log_rev_pc", "afg_tax_total_imp", ["afg_spend_total_imp"], ctrls_nofut,
        d["afg_tax_total_fut"].fillna(0.0).abs() > 1e-6, lbl_a="multiyear", lbl_b="singleyear", seed=6300,
    )

    # 6. IMF GFA Motivation split (Bucket 2 deficit/debt consolidation vs. Bucket 3 structural/long-run),
    #    plus GFA Multi-year vs. Single-year, matching exact sign/QC conventions of imf_global_validation.py!
    gfa_raw = pd.read_csv(raw_dir / "imf_gfa_2026.csv", low_memory=False)
    g90 = gfa_raw[(gfa_raw["year"] >= 1990) & (gfa_raw["year"] <= 2019)].copy()
    cov = g90[g90["timing_scope"] == "Current"].groupby(["iso3", "year"], as_index=False).size().rename(columns={"size": "n_quarters"})
    meta_c = g90.groupby("iso3", as_index=False)[["ae", "em", "lic"]].max()
    cur = g90[(g90["timing_scope"] == "Current") & (g90["fiscal_mentioned"] == "Yes")].copy()
    active_st = ~cur["status_action"].fillna("").str.contains("Suspended|Withdrawn|Expired", case=False)
    disc_neg = (cur["tax_effect"] == "Negative") & (cur["intensity_tax"] < 0)
    itax = pd.to_numeric(cur["intensity_tax"], errors="coerce").fillna(0.0)
    ispend = pd.to_numeric(cur["intensity_spend"], errors="coerce").fillna(0.0)
    # Contractionary tax-hike convention: + = tax hike, - = tax cut (sign-realigned for 133 discordant rows)
    flip_tx = np.where(disc_neg, -np.abs(itax), -itax)
    raw_sp = -ispend
    has_b1 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"1"}))
    has_b2 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"2"}))
    has_b3 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"3"}))
    is_exog = active_st & (has_b2 | has_b3) & (~has_b1)
    is_multi = cur["multi_year"].astype(str).str.strip().str.lower().isin({"yes", "true", "1", "1.0"})

    cur["tax_b2"] = np.where(active_st & has_b2 & (~has_b1) & (~has_b3), flip_tx, 0.0)
    cur["tax_b3"] = np.where(active_st & has_b3 & (~has_b1) & (~has_b2), flip_tx, 0.0)
    cur["tax_exog_all"] = np.where(is_exog, flip_tx, 0.0)
    cur["tax_exog_multi"] = np.where(is_exog & is_multi, flip_tx, 0.0)
    cur["tax_exog_single"] = np.where(is_exog & (~is_multi), flip_tx, 0.0)
    cur["spend_exog_all"] = np.where(is_exog, raw_sp, 0.0)

    ann_c = (
        cur.groupby(["iso3", "year"], as_index=False)
        .agg(
            gfa_tax_b2=("tax_b2", "sum"),
            gfa_tax_b3=("tax_b3", "sum"),
            gfa_tax_exog=("tax_exog_all", "sum"),
            gfa_tax_multi=("tax_exog_multi", "sum"),
            gfa_tax_single=("tax_exog_single", "sum"),
            gfa_spend_exog=("spend_exog_all", "sum"),
        )
    )
    ann = cov.merge(ann_c, on=["iso3", "year"], how="left").merge(meta_c, on="iso3", how="left")
    for c in ("gfa_tax_b2", "gfa_tax_b3", "gfa_tax_exog", "gfa_tax_multi", "gfa_tax_single", "gfa_spend_exog"):
        ann[c] = ann[c].fillna(0.0)
    ann["income_group"] = np.where(ann["ae"] == 1, "AE", np.where(ann["em"] == 1, "EM", "LIC"))
    gpanel = _load_global_macro_panel(raw_dir, oecd38)
    gm = gpanel.merge(ann, on=["iso3", "year"], how="inner").sort_values(["iso3", "year"]).reset_index(drop=True)
    sd_glob = float(gm["gfa_tax_exog"].std())
    for c in ("gfa_tax_b2", "gfa_tax_b3", "gfa_tax_exog", "gfa_tax_multi", "gfa_tax_single", "gfa_spend_exog"):
        gm[c] = gm[c] / max(sd_glob, 1e-6)
    gg = gm.groupby("iso3", sort=False)
    gm["gfa_tax_l1"] = gg["gfa_tax_exog"].shift(1)
    gm["gfa_spend_l1"] = gg["gfa_spend_exog"].shift(1)
    gfa_ctrls = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_imf_rev_l1", "gfa_tax_l1", "gfa_spend_l1"]

    # Direct joint LP comparing Bucket 2 (deficit) vs. Bucket 3 (structural) on cumulative IMF real revenue
    def _gfa_joint_two(sub_df: pd.DataFrame, col_a: str, col_b: str, la: str, lb: str, seed0: int) -> dict[str, Any]:
        dg = sub_df.sort_values(["iso3", "year"]).copy()
        gg2 = dg.groupby("iso3", sort=False)
        disc_gr = (0.96 * np.exp(0.015)) ** np.arange(11, dtype=float)
        res_t = {}
        for T in [1, 5, 10]:
            dep = np.zeros(len(dg))
            val = np.ones(len(dg), dtype=bool)
            for h in range(T + 1):
                sh = 100.0 * (gg2["log_imf_rev_pc"].shift(-h) - gg2["log_imf_rev_pc"].shift(1))
                val &= sh.notna().to_numpy()
                dep += disc_gr[h] * sh.fillna(0.0).to_numpy()
            dg["_dep"] = np.where(val, dep, np.nan)
            dg["_brk_irl"] = gg2["irl_2015_level"].shift(-T) - gg2["irl_2015_level"].shift(1)
            regs = [col_a, col_b, "gfa_spend_exog"] + gfa_ctrls + ["_brk_irl"]
            ss = dg[dg["year"].between(1990, 2019) & ((dg["year"] + T) <= 2019)][["iso3", "year", "_dep"] + regs].dropna()
            active = [c for c in regs if ss[c].std() > 1e-12]
            if len(ss) < len(active) + 30 or col_a not in active or col_b not in active:
                continue
            dm = _demean_twoway(ss, ["_dep"] + active)
            yv, Xm = dm["_dep"].to_numpy(float), dm[active].to_numpy(float)
            ent, yrs = ss["iso3"].to_numpy(), ss["year"].to_numpy(int)
            b, sdk, scl = _ols_with_dk_and_cluster(yv, Xm, ent, yrs, bandwidth=T + 1)
            ia, ib = active.index(col_a), active.index(col_b)
            cv = np.zeros(Xm.shape[1]); cv[ia] = 1.0; cv[ib] = -1.0
            diff = float(cv @ b)
            XtX_inv = np.linalg.pinv(Xm.T @ Xm, rcond=1e-10)
            resid = yv - Xm @ b
            dof = np.sqrt(len(yv) / max(len(yv) - Xm.shape[1], 1))
            infl_d = (Xm @ (XtX_inv @ cv)) * resid * dof
            u_e = np.unique(ent); G = len(u_e)
            se_d = float(np.sqrt(max((G / max(G - 1, 1)) * sum(infl_d[ent == e].sum() ** 2 for e in u_e), 1e-16)))
            wb = webb_wild_cluster_pvalue(diff, se_d, ent, infl_d, n_boot=1999, seed=seed0 + T)
            res_t[str(T)] = {
                "n_obs": int(len(ss)), "n_countries": int(G),
                f"D_{la}": round(float(b[ia]), 3), f"se_cl_{la}": round(float(scl[ia]), 3),
                f"D_{lb}": round(float(b[ib]), 3), f"se_cl_{lb}": round(float(scl[ib]), 3),
                "diff_a_minus_b": round(diff, 3), "se_diff_cl": round(se_d, 3),
                "p_diff_webb": round(float(wb["p_webb_wcr"]), 4),
            }
        return {
            "n_nz_a": int((sub_df[col_a].abs() > 1e-6).sum()),
            "n_nz_b": int((sub_df[col_b].abs() > 1e-6).sum()),
            "by_T": res_t,
        }

    state_rev["gfa_global_deficit_vs_structural"] = _gfa_joint_two(gm, "gfa_tax_b2", "gfa_tax_b3", "deficit_b2", "structural_b3", 6400)
    state_rev["gfa_AE_deficit_vs_structural"] = _gfa_joint_two(gm[gm["income_group"] == "AE"], "gfa_tax_b2", "gfa_tax_b3", "deficit_b2", "structural_b3", 6420)
    state_rev["gfa_EM_deficit_vs_structural"] = _gfa_joint_two(gm[gm["income_group"] == "EM"], "gfa_tax_b2", "gfa_tax_b3", "deficit_b2", "structural_b3", 6440)
    state_rev["gfa_global_multiyear_vs_single"] = _gfa_joint_two(gm, "gfa_tax_multi", "gfa_tax_single", "multiyear", "singleyear", 6460)

    # 7. Goncalves, Herrera, Kilian & Pesavento (2024, Journal of Econometrics) Diagnostic:
    # (a) Does the conditioning state Z_{i,t+h} respond endogenously to the narrative tax shock s_{i,t}?
    endog_states = {}
    for st_col, st_nm, sc in [
        ("debt_gdp", "debt_gdp_pp", 1.0),
        ("d_log_y_pc", "annual_gdp_growth_pp", 100.0),
        ("afg_short_rate", "short_interest_rate_pp", 1.0),
        ("tax_total", "tax_gdp_pp", 1.0),
        ("gov_pb_gdp", "primary_balance_pp", 1.0),
    ]:
        if st_col not in d.columns:
            continue
        rows_st = []
        for h in [0, 1, 2, 3, 5, 8]:
            d_tmp = d.copy()
            gt = d_tmp.groupby("iso3", sort=False)
            d_tmp["_dep"] = sc * (gt[st_col].shift(-h) - gt[st_col].shift(1))
            d_tmp["_brk_irl"] = gt["irl_2015_level"].shift(-h) - gt["irl_2015_level"].shift(1)
            d_tmp["_brk_deu"] = gt["deu_1991_level"].shift(-h) - gt["deu_1991_level"].shift(1)
            wdf = d_tmp[d_tmp["year"].between(1978, 2014) & ((d_tmp["year"] + h) <= 2019)]
            f = _fit_direct_dep(wdf, "_dep", ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, bw=max(h + 1, 2), n_boot=999, seed=6500 + h)
            if f:
                rows_st.append({
                    "h": h, "n_obs": f["n_obs"],
                    "beta": round(f["beta"], 3), "se_cl": round(f["se_cl"], 3),
                    "p_webb": round(f["p_webb"], 4), "p_cr2": round(f["p_cr2"], 4),
                })
        endog_states[st_nm] = rows_st

    # (b) Small vs. large shock nonlinearity (|s| < 1% GDP vs. >= 1% GDP) & quadratic s*|s| test
    d_sz = d.copy()
    d_sz["_s_small"] = np.where(d_sz["afg_tax_total_imp"].abs() < 1.0, d_sz["afg_tax_total_imp"].fillna(0.0), 0.0)
    d_sz["_s_large"] = np.where(d_sz["afg_tax_total_imp"].abs() >= 1.0, d_sz["afg_tax_total_imp"].fillna(0.0), 0.0)
    d_sz["_s_quad"] = d_sz["afg_tax_total_imp"].fillna(0.0) * d_sz["afg_tax_total_imp"].fillna(0.0).abs()

    size_nonlin = {
        "n_small_shocks_lt_1pp": int((d_sz.loc[d_sz["year"].between(1978, 2014), "_s_small"].abs() > 1e-6).sum()),
        "n_large_shocks_ge_1pp": int((d_sz.loc[d_sz["year"].between(1978, 2014), "_s_large"].abs() > 1e-6).sum()),
        "gdp_small_vs_large": {},
        "cum_rev_small_vs_large": {},
        "quadratic_term_test": {},
    }
    gsz = d_sz.groupby("iso3", sort=False)
    for h in [1, 3, 5, 10]:
        d_sz["_dep_y"] = 100.0 * (gsz["log_y_pc"].shift(-h) - gsz["log_y_pc"].shift(1))
        d_sz["_brk_irl"] = gsz["irl_2015_level"].shift(-h) - gsz["irl_2015_level"].shift(1)
        d_sz["_brk_deu"] = gsz["deu_1991_level"].shift(-h) - gsz["deu_1991_level"].shift(1)
        wdf = d_sz[d_sz["year"].between(1978, 2014) & ((d_sz["year"] + h) <= 2019)]
        # Small vs large formal diff
        regs = ["_s_small", "_s_large", "afg_spend_total_imp"] + AUG_CTRLS + ["_brk_irl", "_brk_deu"]
        ss = wdf[["iso3", "year", "_dep_y"] + regs].dropna()
        active = [c for c in regs if ss[c].std() > 1e-12]
        dm = _demean_twoway(ss, ["_dep_y"] + active)
        yv, Xm = dm["_dep_y"].to_numpy(float), dm[active].to_numpy(float)
        ent, yrs = ss["iso3"].to_numpy(), ss["year"].to_numpy(int)
        b, sdk, scl = _ols_with_dk_and_cluster(yv, Xm, ent, yrs, bandwidth=h + 1)
        i1, i2 = active.index("_s_small"), active.index("_s_large")
        cv = np.zeros(Xm.shape[1]); cv[i1] = 1.0; cv[i2] = -1.0
        diff = float(cv @ b)
        XtX_inv = np.linalg.pinv(Xm.T @ Xm, rcond=1e-10)
        res = yv - Xm @ b
        infl_d = (Xm @ (XtX_inv @ cv)) * res * np.sqrt(len(yv) / max(len(yv) - Xm.shape[1], 1))
        u_e = np.unique(ent); G = len(u_e)
        se_d = float(np.sqrt(max((G / max(G - 1, 1)) * sum(infl_d[ent == e].sum() ** 2 for e in u_e), 1e-16)))
        wb = webb_wild_cluster_pvalue(diff, se_d, ent, infl_d, n_boot=1999, seed=6600 + h)
        size_nonlin["gdp_small_vs_large"][str(h)] = {
            "small_beta": round(float(b[i1]), 3), "small_se_cl": round(float(scl[i1]), 3),
            "large_beta": round(float(b[i2]), 3), "large_se_cl": round(float(scl[i2]), 3),
            "diff_small_minus_large": round(diff, 3), "p_diff_webb": round(float(wb["p_webb_wcr"]), 4),
        }
        fq = _fit_direct_dep(wdf, "_dep_y", ["afg_tax_total_imp", "_s_quad", "afg_spend_total_imp"], "_s_quad", AUG_CTRLS, bw=h + 1, n_boot=999, seed=6650 + h)
        size_nonlin["quadratic_term_test"][f"gdp_h{h}"] = {
            "beta_quad": round(fq["beta"], 3), "se_cl": round(fq["se_cl"], 3), "p_webb": round(fq["p_webb"], 4),
        }

    size_nonlin["cum_rev_small_vs_large"] = _two_state_cum_rev_lp(
        d, "log_rev_pc", "afg_tax_total_imp", ["afg_spend_total_imp"], AUG_CTRLS,
        d["afg_tax_total_imp"].abs() < 1.0, lbl_a="small_lt1", lbl_b="large_ge1", seed=6700,
    )

    return {
        "state_dependent_cumulative_revenue": state_rev,
        "goncalves2024_endogenous_state_responses": endog_states,
        "goncalves2024_shock_size_nonlinearity": size_nonlin,
    }


def run_all_phase1(repo_root: Path) -> dict[str, Any]:
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    core16 = prepare_lp_controls(pd.read_csv(proc_dir / "causal_panel_16.csv"))
    oecd38 = prepare_lp_controls(pd.read_csv(proc_dir / "oecd_macro_panel.csv"))
    adler16, adler17 = _build_adler_oecd_panels(raw_dir, core16, oecd38)
    eu12 = _build_eu12_panel(raw_dir, oecd38)

    out = {
        "analysis_1a_attenuation": run_analysis_1a_attenuation(core16, adler16, adler17, eu12),
        "analysis_1b_common_sample": run_analysis_1b_common_sample(core16, adler16, adler17),
        "analysis_1c_decomposition": run_analysis_1c_decomposition(core16),
        "analysis_2c_influence_and_inference": run_analysis_2c_influence_and_inference(core16),
        "analysis_2b_state_dep_and_goncalves": run_analysis_2b_state_dep_and_goncalves(core16, oecd38, raw_dir),
    }
    res_path = repo_root / "results" / "jpube_phase1_attenuation.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Phase I results to {res_path}")
    return out
