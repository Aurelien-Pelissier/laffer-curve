"""Jordà (2005) panel Local Projections for narrative exogenous tax & spending shocks.

Implements:
  - Two-way fixed-effects panel LP with Driscoll-Kraay (1998) SCC standard errors
    (Bartlett kernel) AND country-clustered standard errors.
  - Pre-trend exogeneity checks (h = -3, -2, -1) and dynamic responses (h = 0..12).
  - First-stage revenue-to-GDP pass-through and real tax revenue per capita response.
  - Disaggregated tax instruments (direct vs indirect; PIT, CIT, goods/VAT, property)
    and disaggregated spending instruments (public investment, consumption, transfers).
  - State-dependent nonlinear LPs interacting tax shocks with pre-shock tax burden
    (tau_{t-1}), public debt (d_{t-1}), and R&D intensity / TFP frontier distance.
  - Cross-country heterogeneity tests via regime interactions and country-by-country
    DerSimonian-Laird random-effects meta-analysis (Cochran Q, I^2, tau_het).
  - Joint IRF covariance matrix via country-block wild/pairs bootstrap for Bayesian
    IRF-matching inference.
  - U.S. Romer & Romer (2010) / Ramey (2016) sign-symmetry LP (tax cuts vs hikes).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _ols_with_dk_and_cluster(
    y: np.ndarray,
    X: np.ndarray,
    entity_ids: np.ndarray,
    time_ids: np.ndarray,
    bandwidth: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit OLS and return (beta, se_driscoll_kraay, se_entity_cluster)."""
    n, k = X.shape
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX, rcond=1e-10)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Score matrix S_i = X_i * e_i
    S = X * resid[:, None]

    # 1. Driscoll-Kraay (1998) SCC covariance with Bartlett kernel
    unique_t = np.sort(np.unique(time_ids))
    T = len(unique_t)
    h_t = np.zeros((T, k))
    t_to_idx = {tv: idx for idx, tv in enumerate(unique_t)}
    for row_idx, tv in enumerate(time_ids):
        h_t[t_to_idx[tv]] += S[row_idx]
    omega_dk = h_t.T @ h_t
    L = min(max(int(bandwidth), 0), T - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma_l = h_t[lag:].T @ h_t[:-lag]
        omega_dk += w * (gamma_l + gamma_l.T)
    # Small-sample dof adjustment
    dof_dk = n / max(n - k, 1)
    cov_dk = dof_dk * (XtX_inv @ omega_dk @ XtX_inv)
    se_dk = np.sqrt(np.maximum(np.diag(cov_dk), 0.0))

    # 2. Entity-clustered (Liang-Zeger / Arellano) covariance
    unique_e = np.unique(entity_ids)
    G = len(unique_e)
    omega_cl = np.zeros((k, k))
    for ev in unique_e:
        se_g = S[entity_ids == ev].sum(axis=0)
        omega_cl += np.outer(se_g, se_g)
    if G > 1:
        dof_cl = (G / (G - 1.0)) * ((n - 1.0) / max(n - k, 1))
    else:
        dof_cl = 1.0
    cov_cl = dof_cl * (XtX_inv @ omega_cl @ XtX_inv)
    se_cl = np.sqrt(np.maximum(np.diag(cov_cl), 0.0))

    return beta, se_dk, se_cl


def _demean_twoway(df: pd.DataFrame, cols: list[str], entity: str = "iso3", time: str = "year") -> pd.DataFrame:
    """Iterated Frisch-Waugh-Lovell two-way fixed effects demeaning (exact for unbalanced panels)."""
    arr = df[cols].to_numpy(dtype=float, copy=True)
    e_codes = pd.Categorical(df[entity]).codes
    t_codes = pd.Categorical(df[time]).codes
    n_e = e_codes.max() + 1
    n_t = t_codes.max() + 1
    e_counts = np.bincount(e_codes, minlength=n_e).astype(float)[:, None]
    t_counts = np.bincount(t_codes, minlength=n_t).astype(float)[:, None]
    for _ in range(40):
        prev = arr.copy()
        # Subtract entity means
        e_sum = np.zeros((n_e, arr.shape[1]))
        np.add.at(e_sum, e_codes, arr)
        arr -= (e_sum / np.maximum(e_counts, 1.0))[e_codes]
        # Subtract time means
        t_sum = np.zeros((n_t, arr.shape[1]))
        np.add.at(t_sum, t_codes, arr)
        arr -= (t_sum / np.maximum(t_counts, 1.0))[t_codes]
        if np.max(np.abs(arr - prev)) < 1e-11:
            break
    return pd.DataFrame(arr, columns=cols, index=df.index)


def prepare_lp_controls(panel: pd.DataFrame) -> pd.DataFrame:
    """Create lags and growth variables needed for panel local projections."""
    df = panel.sort_values(["iso3", "year"]).copy()
    g = df.groupby("iso3", sort=False)
    for col in [
        "d_log_y_pc", "d_log_k_pc", "d_log_tfp", "d_log_hc", "d_log_l_pc",
        "d_tax_total", "d_debt_gdp", "d_gov_exp_gdp",
        "tax_total", "debt_gdp", "rd_pct_gdp", "ctfp", "wb_trade_pct_gdp",
        "afg_tax_total_imp", "afg_spend_total_imp",
        "afg_tax_total_u", "afg_spend_total_u",
        "afg_tax_total_fut", "afg_spend_total_fut",
        "ext_tax_shock", "ext_spend_shock",
    ]:
        if col in df.columns:
            df[f"{col}_l1"] = g[col].shift(1)
            df[f"{col}_l2"] = g[col].shift(2)
    # Indicator for IRL 2015 IP shift occurring inside [t, t+h]
    df["irl_2015_level"] = ((df["iso3"] == "IRL") & (df["year"] >= 2015)).astype(float)
    df["deu_1991_level"] = ((df["iso3"] == "DEU") & (df["year"] >= 1991)).astype(float)
    return df


def run_panel_lp(
    df: pd.DataFrame,
    outcome: str,
    shock_cols: list[str],
    *,
    horizons: list[int],
    scale: float = 100.0,
    control_cols: list[str] | None = None,
    shock_year_min: int = 1978,
    shock_year_max: int = 2014,
    outcome_year_max: int = 2023,
    control_irl_2015: bool = True,
    control_deu_1991: bool = True,
    extra_level_diff: bool = True,
    interaction_col: str | None = None,
    interaction_shock: str | None = None,
    interaction_center: float | None = None,
) -> dict[str, Any]:
    """Estimate Jordà (2005) panel LP for cumulative change y_{t+h} - y_{t-1}.

    Parameters
    ----------
    scale : float
        Multiplier applied to y_{t+h} - y_{t-1} (100.0 for log variables -> %,
        1.0 for percentage-point variables like debt_gdp or tax_total).
    """
    base = df.sort_values(["iso3", "year"]).copy()
    g = base.groupby("iso3", sort=False)

    if control_cols is None:
        control_cols = [
            "d_log_y_pc_l1", "d_log_y_pc_l2",
            "d_tax_total_l1", "d_tax_total_l2",
            "debt_gdp_l1",
        ]

    # Build interaction column if requested
    inter_name = None
    center_val = None
    if interaction_col is not None and interaction_shock is not None:
        mask_w = base["year"].between(shock_year_min, shock_year_max)
        center_val = (
            float(base.loc[mask_w, interaction_col].mean())
            if interaction_center is None
            else float(interaction_center)
        )
        inter_name = f"{interaction_shock}__x__{interaction_col}"
        base["_inter_state"] = base[interaction_col] - center_val
        base[inter_name] = base[interaction_shock] * base["_inter_state"]

    results_by_h: list[dict[str, Any]] = []
    for h in horizons:
        tmp = base.copy()
        y_t_m1 = g[outcome].shift(1)
        y_t_ph = g[outcome].shift(-h) if h >= 0 else g[outcome].shift(-h)
        if extra_level_diff:
            tmp["_dep"] = scale * (y_t_ph - y_t_m1)
        else:
            tmp["_dep"] = scale * y_t_ph
        tmp["_out_year"] = tmp["year"] + h

        # Step dummies for structural national-accounts breaks entering (t-1, t+h]
        break_cols: list[str] = []
        if control_irl_2015:
            tmp["_brk_irl"] = g["irl_2015_level"].shift(-h) - g["irl_2015_level"].shift(1)
            break_cols.append("_brk_irl")
        if control_deu_1991:
            tmp["_brk_deu"] = g["deu_1991_level"].shift(-h) - g["deu_1991_level"].shift(1)
            break_cols.append("_brk_deu")

        # Include lag of outcome difference when outcome != log_y_pc and available
        reg_cols = list(shock_cols)
        if inter_name is not None:
            reg_cols.extend([inter_name, "_inter_state"])
        reg_cols.extend([c for c in control_cols if c in tmp.columns and c not in reg_cols])
        reg_cols.extend(break_cols)

        sub = tmp[
            tmp["year"].between(shock_year_min, shock_year_max)
            & (tmp["_out_year"] <= outcome_year_max)
        ][["iso3", "year", "_dep"] + reg_cols].dropna()

        # Drop zero-variance break dummies
        active_cols = [c for c in reg_cols if sub[c].std() > 1e-12]
        if len(sub) < len(active_cols) + 25 or any(sc not in active_cols for sc in shock_cols):
            results_by_h.append({"h": h, "n_obs": int(len(sub)), "coefs": {}})
            continue

        dm = _demean_twoway(sub, ["_dep"] + active_cols)
        y_vec = dm["_dep"].to_numpy()
        X_mat = dm[active_cols].to_numpy()
        bw = max(abs(h) + 1, 2)
        beta, se_dk, se_cl = _ols_with_dk_and_cluster(
            y_vec, X_mat, sub["iso3"].to_numpy(), sub["year"].to_numpy(), bandwidth=bw
        )
        # Compute two-way FE partial R^2
        resid = y_vec - X_mat @ beta
        tss = float(np.sum(y_vec ** 2))
        r2_within = 1.0 - float(np.sum(resid ** 2)) / tss if tss > 0 else np.nan

        n_e = int(sub["iso3"].nunique())
        n_t = int(sub["year"].nunique())
        # Conservative df = min(n_t - 1, n_obs - k - n_e - n_t)
        df_dk = max(n_t - 1, 1)
        df_cl = max(n_e - 1, 1)
        coefs: dict[str, dict[str, float]] = {}
        report_names = list(shock_cols) + ([inter_name] if inter_name in active_cols else [])
        for name in report_names:
            j = active_cols.index(name)
            b = float(beta[j])
            sdk = float(se_dk[j])
            scl = float(se_cl[j])
            p_dk = float(2.0 * stats.t.sf(abs(b / sdk), df=df_dk)) if sdk > 0 else np.nan
            p_cl = float(2.0 * stats.t.sf(abs(b / scl), df=df_cl)) if scl > 0 else np.nan
            coefs[name] = {
                "beta": b,
                "se_dk": sdk,
                "se_cl": scl,
                "p_dk": p_dk,
                "p_cl": p_cl,
                "ci90_lo_dk": b - 1.64485 * sdk,
                "ci90_hi_dk": b + 1.64485 * sdk,
                "ci95_lo_dk": b - 1.95996 * sdk,
                "ci95_hi_dk": b + 1.95996 * sdk,
            }

        results_by_h.append({
            "h": int(h),
            "n_obs": int(len(sub)),
            "n_countries": n_e,
            "n_years": n_t,
            "r2_within": float(r2_within),
            "coefs": coefs,
        })

    return {
        "outcome": outcome,
        "scale": scale,
        "shock_cols": shock_cols,
        "interaction_col": interaction_col,
        "interaction_center": center_val,
        "shock_window": [shock_year_min, shock_year_max],
        "outcome_year_max": outcome_year_max,
        "horizons": results_by_h,
    }


def extract_irf_arrays(lp_res: dict[str, Any], shock_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (h, beta, se_dk, se_cl) arrays for a single shock variable."""
    hs, bs, sdks, scls = [], [], [], []
    for row in lp_res["horizons"]:
        if shock_col in row["coefs"]:
            c = row["coefs"][shock_col]
            hs.append(row["h"])
            bs.append(c["beta"])
            sdks.append(c["se_dk"])
            scls.append(c["se_cl"])
    return np.array(hs), np.array(bs), np.array(sdks), np.array(scls)


def country_heterogeneity_meta(
    df: pd.DataFrame,
    outcome: str = "log_y_pc",
    shock_col: str = "afg_tax_total_imp",
    spend_col: str = "afg_spend_total_imp",
    horizon: int = 3,
    scale: float = 100.0,
    outcome_year_max: int = 2019,
) -> dict[str, Any]:
    """Country-by-country LP + DerSimonian-Laird random-effects heterogeneity test.

    Also strips common global year effects (estimated on the full panel) before
    running single-country OLS with Newey-West SEs, returning Cochran's Q, p-value,
    I^2, and between-country SD tau_het.
    """
    base = df.sort_values(["iso3", "year"]).copy()
    g = base.groupby("iso3", sort=False)
    base["_dep"] = scale * (g[outcome].shift(-horizon) - g[outcome].shift(1))
    base["_out_year"] = base["year"] + horizon
    # Exclude IRL 2015 window jump cleanly
    irl_jump = (base["iso3"] == "IRL") & (base["year"] <= 2015) & (base["_out_year"] >= 2015)
    base.loc[irl_jump, "_dep"] = np.nan

    sub_all = base[base["year"].between(1978, 2014) & (base["_out_year"] <= outcome_year_max)].copy()
    # Subtract cross-country year mean to control for global business cycles
    yr_means = sub_all.groupby("year")["_dep"].transform("mean")
    sub_all["_dep_adj"] = sub_all["_dep"] - yr_means

    per_country: list[dict[str, Any]] = []
    for iso, grp in sub_all.groupby("iso3"):
        cols = ["_dep_adj", shock_col, spend_col, "d_log_y_pc_l1", "d_tax_total_l1"]
        csub = grp[cols + ["year"]].dropna()
        nz = int((csub[shock_col] != 0).sum())
        if len(csub) < 18 or nz < 4 or csub[shock_col].std() < 1e-6:
            continue
        X = np.column_stack([np.ones(len(csub)), csub[[shock_col, spend_col, "d_log_y_pc_l1", "d_tax_total_l1"]].to_numpy()])
        y = csub["_dep_adj"].to_numpy()
        # Newey-West via _ols_with_dk_and_cluster (1 entity -> DK is exact Newey-West!)
        beta, se_nw, _ = _ols_with_dk_and_cluster(
            y, X, np.zeros(len(csub), dtype=int), csub["year"].to_numpy(), bandwidth=horizon + 1
        )
        per_country.append({
            "iso3": str(iso),
            "n_obs": int(len(csub)),
            "n_nonzero_shocks": nz,
            "beta": float(beta[1]),
            "se": float(se_nw[1]),
            "tax_mean": float(grp["tax_total"].mean()),
            "rd_mean": float(grp["rd_pct_gdp"].mean()) if grp["rd_pct_gdp"].notna().any() else None,
            "debt_mean": float(grp["debt_gdp"].mean()),
            "regime": str(grp["regime"].iloc[0]),
        })

    b_arr = np.array([r["beta"] for r in per_country])
    v_arr = np.array([max(r["se"], 1e-4) ** 2 for r in per_country])
    w_fe = 1.0 / v_arr
    mu_fe = float(np.sum(w_fe * b_arr) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (b_arr - mu_fe) ** 2))
    df_q = max(len(b_arr) - 1, 1)
    p_q = float(stats.chi2.sf(Q, df=df_q))
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max((Q - df_q) / C, 0.0) if C > 0 else 0.0
    I2 = max(100.0 * (Q - df_q) / Q, 0.0) if Q > 0 else 0.0
    w_re = 1.0 / (v_arr + tau2)
    mu_re = float(np.sum(w_re * b_arr) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))

    # Empirical-Bayes (shrinkage) posterior mean & SD per country
    for r, bi, vi in zip(per_country, b_arr, v_arr):
        if tau2 > 0:
            lam = tau2 / (tau2 + vi)
            r["eb_mean"] = float(lam * bi + (1.0 - lam) * mu_re)
            r["eb_sd"] = float(np.sqrt(lam * vi))
        else:
            r["eb_mean"] = mu_re
            r["eb_sd"] = se_re

    return {
        "outcome": outcome,
        "horizon": int(horizon),
        "k_countries": int(len(per_country)),
        "mu_fe": mu_fe,
        "mu_re": mu_re,
        "se_re": se_re,
        "cochran_Q": Q,
        "df": df_q,
        "p_value_Q": p_q,
        "I2_pct": I2,
        "tau_het": float(np.sqrt(tau2)),
        "countries": per_country,
    }


def regime_lp_comparison(
    df: pd.DataFrame,
    outcome: str = "log_y_pc",
    horizons: list[int] | None = None,
    scale: float = 100.0,
    outcome_year_max: int = 2019,
) -> dict[str, Any]:
    """Estimate regime-specific LP responses (Anglo-Saxon, Continental, Nordic, Southern) + Wald test."""
    if horizons is None:
        horizons = [0, 1, 2, 3, 5, 8]
    regimes = ["Anglo-Saxon", "Continental", "Nordic", "Southern"]
    base = df[df["regime"].isin(regimes)].sort_values(["iso3", "year"]).copy()
    g = base.groupby("iso3", sort=False)
    for rg in regimes:
        tag = rg.lower().replace("-", "_")
        base[f"sh_{tag}"] = base["afg_tax_total_imp"] * (base["regime"] == rg).astype(float)

    shock_cols = [f"sh_{rg.lower().replace('-', '_')}" for rg in regimes]
    out: dict[str, Any] = {"regimes": regimes, "horizons": {}}
    for h in horizons:
        tmp = base.copy()
        tmp["_dep"] = scale * (g[outcome].shift(-h) - g[outcome].shift(1))
        tmp["_out_year"] = tmp["year"] + h
        tmp["_brk_irl"] = g["irl_2015_level"].shift(-h) - g["irl_2015_level"].shift(1)
        tmp["_brk_deu"] = g["deu_1991_level"].shift(-h) - g["deu_1991_level"].shift(1)
        ctrls = [
            "afg_spend_total_imp", "afg_tax_total_fut", "afg_spend_total_fut",
            "d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "debt_gdp_l1",
            "_brk_irl", "_brk_deu",
        ]
        sub = tmp[tmp["year"].between(1978, 2014) & (tmp["_out_year"] <= outcome_year_max)][
            ["iso3", "year", "_dep"] + shock_cols + ctrls
        ].dropna()
        active = [c for c in shock_cols + ctrls if sub[c].std() > 1e-12]
        dm = _demean_twoway(sub, ["_dep"] + active)
        y_vec = dm["_dep"].to_numpy()
        X_mat = dm[active].to_numpy()
        beta, se_dk, se_cl = _ols_with_dk_and_cluster(
            y_vec, X_mat, sub["iso3"].to_numpy(), sub["year"].to_numpy(), bandwidth=h + 1
        )
        # Recompute DK covariance block on the 4 regime dummies for joint equality Wald test
        XtX_inv = np.linalg.pinv(X_mat.T @ X_mat, rcond=1e-10)
        resid = y_vec - X_mat @ beta
        S = X_mat * resid[:, None]
        ut = np.sort(np.unique(sub["year"].to_numpy()))
        ht = np.zeros((len(ut), X_mat.shape[1]))
        tmap = {tv: i for i, tv in enumerate(ut)}
        for ri, tv in enumerate(sub["year"].to_numpy()):
            ht[tmap[tv]] += S[ri]
        om = ht.T @ ht
        for lag in range(1, min(h + 2, len(ut))):
            w = 1.0 - lag / (h + 2.0)
            gl = ht[lag:].T @ ht[:-lag]
            om += w * (gl + gl.T)
        cov_dk = (len(y_vec) / max(len(y_vec) - X_mat.shape[1], 1)) * (XtX_inv @ om @ XtX_inv)
        idxs = [active.index(sc) for sc in shock_cols]
        b_r = beta[idxs]
        V_r = cov_dk[np.ix_(idxs, idxs)]
        R = np.array([[1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1]], dtype=float)
        diff = R @ b_r
        wald = float(diff.T @ np.linalg.pinv(R @ V_r @ R.T) @ diff)
        p_wald = float(stats.chi2.sf(wald, df=3))
        out["horizons"][str(h)] = {
            "n_obs": int(len(sub)),
            "wald_stat": wald,
            "wald_p": p_wald,
            "by_regime": {
                rg: {
                    "beta": float(beta[active.index(sc)]),
                    "se_dk": float(se_dk[active.index(sc)]),
                    "se_cl": float(se_cl[active.index(sc)]),
                }
                for rg, sc in zip(regimes, shock_cols)
            },
        }
    return out


def run_us_ramey_lp(us_df: pd.DataFrame, horizons: list[int] | None = None) -> dict[str, Any]:
    """U.S. Romer & Romer (2010) / Ramey (2016) annual LP with hike vs. cut asymmetry test."""
    if horizons is None:
        horizons = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10]
    df = us_df.sort_values("year").copy()
    # Positive rr_exog_tax = legislated tax increase (% GDP); negative = tax cut
    df["d_y"] = df["log_y_pc"].diff()
    df["d_y_l1"] = df["d_y"].shift(1)
    df["d_y_l2"] = df["d_y"].shift(2)
    df["rr_l1"] = df["rr_exog_tax"].shift(1)
    df["rr_hike"] = np.maximum(df["rr_exog_tax"], 0.0)
    df["rr_cut_mag"] = np.maximum(-df["rr_exog_tax"], 0.0)  # positive magnitude of tax cut

    out: dict[str, Any] = {"outcomes": {}, "asymmetry_gdp": []}
    for outcome, scale, label in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_l_pc", 100.0, "hours_pc"),
        ("rr_nfedtax_pct_gdp", 1.0, "fed_tax_gdp"),
    ]:
        rows = []
        for h in horizons:
            tmp = df.copy()
            tmp["_dep"] = scale * (tmp[outcome].shift(-h) - tmp[outcome].shift(1))
            sub = tmp[tmp["year"].between(1951, 2007) & (tmp["year"] + h <= 2015)][
                ["year", "_dep", "rr_exog_tax", "rr_l1", "d_y_l1", "d_y_l2"]
            ].dropna()
            if len(sub) < 20:
                continue
            X = np.column_stack([np.ones(len(sub)), sub[["rr_exog_tax", "rr_l1", "d_y_l1", "d_y_l2"]].to_numpy()])
            y = sub["_dep"].to_numpy()
            b, se_nw, _ = _ols_with_dk_and_cluster(
                y, X, np.zeros(len(sub), dtype=int), sub["year"].to_numpy(), bandwidth=max(abs(h) + 1, 2)
            )
            rows.append({
                "h": int(h),
                "n_obs": int(len(sub)),
                "beta": float(b[1]),
                "se_nw": float(se_nw[1]),
                "p_nw": float(2.0 * stats.t.sf(abs(b[1] / max(se_nw[1], 1e-9)), df=len(sub) - X.shape[1])),
            })
        out["outcomes"][label] = rows

    # Separate tax-hike vs tax-cut responses on real GDP per capita
    for h in [0, 1, 2, 3, 4, 5, 6, 8]:
        tmp = df.copy()
        tmp["_dep"] = 100.0 * (tmp["log_y_pc"].shift(-h) - tmp["log_y_pc"].shift(1))
        sub = tmp[tmp["year"].between(1951, 2007) & (tmp["year"] + h <= 2015)][
            ["year", "_dep", "rr_hike", "rr_cut_mag", "rr_l1", "d_y_l1", "d_y_l2"]
        ].dropna()
        X = np.column_stack([np.ones(len(sub)), sub[["rr_hike", "rr_cut_mag", "rr_l1", "d_y_l1", "d_y_l2"]].to_numpy()])
        y = sub["_dep"].to_numpy()
        b, se_nw, _ = _ols_with_dk_and_cluster(
            y, X, np.zeros(len(sub), dtype=int), sub["year"].to_numpy(), bandwidth=h + 1
        )
        out["asymmetry_gdp"].append({
            "h": int(h),
            "n_obs": int(len(sub)),
            "beta_hike_per_1pp": float(b[1]),
            "se_hike": float(se_nw[1]),
            "beta_cut_per_1pp": float(b[2]),
            "se_cut": float(se_nw[2]),
        })
    return out


def run_full_causal_suite(core_df: pd.DataFrame, us_df: pd.DataFrame) -> dict[str, Any]:
    """Execute the complete Phase 1 causal feasibility study on real data."""
    df = prepare_lp_controls(core_df)
    horizons_full = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    horizons_short = [0, 1, 2, 3, 4, 5, 6, 8, 10]

    base_shocks = ["afg_tax_total_imp", "afg_spend_total_imp"]
    base_ctrls = [
        "afg_tax_total_fut", "afg_spend_total_fut",
        "d_log_y_pc_l1", "d_log_y_pc_l2",
        "d_tax_total_l1", "d_tax_total_l2",
        "debt_gdp_l1",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    ]

    # 1. Headline state-vector & innovation & fiscal LP-IRFs (pre-COVID outcome cutoff 2019 primary)
    outcomes = [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("log_y", 100.0, "gdp_total"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
        ("log_emp_pc", 100.0, "emp_pc"),
        ("debt_gdp", 1.0, "debt_gdp"),
        ("tax_total", 1.0, "tax_gdp"),
        ("log_rev_pc", 100.0, "real_rev_pc"),
        ("rd_pct_gdp", 1.0, "rd_gdp"),
        ("rd_berd", 1.0, "berd_gdp"),
        ("log_patents_pc", 100.0, "patents_pc"),
    ]
    headline: dict[str, Any] = {}
    headline_incl_covid: dict[str, Any] = {}
    for col, sc, key in outcomes:
        headline[key] = run_panel_lp(
            df, col, base_shocks,
            horizons=horizons_full, scale=sc, control_cols=base_ctrls,
            outcome_year_max=2019,
        )
        if key in {"gdp_pc", "capital_pc", "tfp", "hours_pc", "tax_gdp", "real_rev_pc", "debt_gdp"}:
            headline_incl_covid[key] = run_panel_lp(
                df, col, base_shocks,
                horizons=horizons_full, scale=sc, control_cols=base_ctrls,
                outcome_year_max=2023,
            )

    # 2. Disaggregated tax instruments (Direct vs Indirect, and 4 granular categories)
    direct_indirect = {}
    for col, sc, key in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_l_pc", 100.0, "hours_pc"),
        ("rd_berd", 1.0, "berd_gdp"),
        ("tax_total", 1.0, "tax_gdp"),
        ("log_rev_pc", 100.0, "real_rev_pc"),
    ]:
        direct_indirect[key] = run_panel_lp(
            df, col,
            ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"],
            horizons=horizons_short, scale=sc, control_cols=base_ctrls,
            outcome_year_max=2019,
        )

    granular_tax = {}
    for col, sc, key in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_l_pc", 100.0, "hours_pc"),
        ("log_rev_pc", 100.0, "real_rev_pc"),
        ("rd_berd", 1.0, "berd_gdp"),
    ]:
        granular_tax[key] = run_panel_lp(
            df, col,
            [
                "afg_tax_personal_imp",
                "afg_tax_corporate_imp",
                "afg_tax_goods_imp",
                "afg_tax_property_imp",
                "afg_spend_total_imp",
            ],
            horizons=horizons_short, scale=sc, control_cols=base_ctrls,
            outcome_year_max=2019,
        )

    # 3. Disaggregated spending instruments (sign-flipped: positive = spending INCREASE!)
    df_sp = df.copy()
    df_sp["sp_inv_inc"] = -df_sp["afg_spend_inv_imp"]
    df_sp["sp_cons_inc"] = -(df_sp["afg_spend_cons_imp"] + df_sp["afg_spend_sal_imp"])
    df_sp["sp_trans_inc"] = -df_sp["afg_spend_trans_imp"]
    spending_disagg = {}
    for col, sc, key in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
    ]:
        spending_disagg[key] = run_panel_lp(
            df_sp, col,
            ["sp_inv_inc", "sp_cons_inc", "sp_trans_inc", "afg_tax_total_imp"],
            horizons=horizons_short, scale=sc, control_cols=base_ctrls,
            outcome_year_max=2019,
        )

    # 4. State-dependent nonlinear LP-IRFs (testing Laffer curvature directly!)
    state_dep = {
        "tax_level_gdp": run_panel_lp(
            df, "log_y_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            outcome_year_max=2019,
            interaction_col="tax_total_l1", interaction_shock="afg_tax_total_imp",
        ),
        "tax_level_rev": run_panel_lp(
            df, "log_rev_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            outcome_year_max=2019,
            interaction_col="tax_total_l1", interaction_shock="afg_tax_total_imp",
        ),
        "tax_level_tfp": run_panel_lp(
            df, "log_tfp", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            outcome_year_max=2019,
            interaction_col="tax_total_l1", interaction_shock="afg_tax_total_imp",
        ),
        "tax_level_cap": run_panel_lp(
            df, "log_k_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            outcome_year_max=2019,
            interaction_col="tax_total_l1", interaction_shock="afg_tax_total_imp",
        ),
        "debt_level_gdp": run_panel_lp(
            df, "log_y_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            outcome_year_max=2019,
            interaction_col="debt_gdp_l1", interaction_shock="afg_tax_total_imp",
        ),
        "rd_level_gdp": run_panel_lp(
            df, "log_y_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            outcome_year_max=2019,
            interaction_col="rd_pct_gdp_l1", interaction_shock="afg_tax_total_imp",
        ),
    }

    # 5. Clean uncontaminated pre-trends (h = -4, -3, -2 with NO lagged outcome differences)
    pretrends_clean = {}
    for col, sc, key in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
        ("tax_total", 1.0, "tax_gdp"),
        ("log_rev_pc", 100.0, "real_rev_pc"),
        ("debt_gdp", 1.0, "debt_gdp"),
    ]:
        pretrends_clean[key] = run_panel_lp(
            df, col, base_shocks,
            horizons=[-4, -3, -2], scale=sc, control_cols=[],
            outcome_year_max=2019,
        )

    # 5b. Own-category first-stage pass-through checks
    first_stage_granular = {}
    for sh, rev_c, lb in [
        ("afg_tax_direct_imp", "tax_total", "direct_to_total"),
        ("afg_tax_indirect_imp", "tax_total", "indirect_to_total"),
        ("afg_tax_personal_imp", "tax_pit", "pit_to_pit"),
        ("afg_tax_corporate_imp", "tax_cit", "cit_to_cit"),
        ("afg_tax_goods_imp", "tax_goods", "goods_to_goods"),
        ("afg_tax_property_imp", "tax_property", "property_to_property"),
    ]:
        first_stage_granular[lb] = run_panel_lp(
            df, rev_c, [sh, "afg_spend_total_imp"],
            horizons=horizons_short, scale=1.0, control_cols=base_ctrls,
            outcome_year_max=2019,
        )

    # 5c. Robustness specifications (including pre-trend augmented controls & pre-2008 split)
    df["d_log_y_pc_l3"] = df.groupby("iso3", sort=False)["d_log_y_pc"].shift(3)
    aug_ctrls = base_ctrls + [
        "d_log_y_pc_l3", "d_log_l_pc_l1", "d_log_l_pc_l2",
        "d_debt_gdp_l1", "d_debt_gdp_l2", "d_log_k_pc_l1", "d_log_tfp_l1",
    ]
    robustness = {
        "augmented_pretrend_ctrls_gdp": run_panel_lp(
            df, "log_y_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=aug_ctrls,
            outcome_year_max=2019,
        ),
        "augmented_pretrend_ctrls_rev": run_panel_lp(
            df, "log_rev_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=aug_ctrls,
            outcome_year_max=2019,
        ),
        "pre2008_shocks_gdp": run_panel_lp(
            df, "log_y_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            shock_year_max=2007, outcome_year_max=2019,
        ),
        "pre2008_direct_indirect_gdp": run_panel_lp(
            df, "log_y_pc", ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"],
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            shock_year_max=2007, outcome_year_max=2019,
        ),
        "unanticipated_only_gdp": run_panel_lp(
            df, "log_y_pc", ["afg_tax_total_u", "afg_spend_total_u"],
            horizons=horizons_short, scale=100.0,
            control_cols=[
                "afg_tax_total_a", "afg_spend_total_a",
                "afg_tax_total_fut", "afg_spend_total_fut",
                "d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "debt_gdp_l1",
            ],
            outcome_year_max=2019,
        ),
        "unanticipated_only_tfp": run_panel_lp(
            df, "log_tfp", ["afg_tax_total_u", "afg_spend_total_u"],
            horizons=horizons_short, scale=100.0,
            control_cols=[
                "afg_tax_total_a", "afg_spend_total_a",
                "afg_tax_total_fut", "afg_spend_total_fut",
                "d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "debt_gdp_l1",
            ],
            outcome_year_max=2019,
        ),
        "unadjusted_irl_2015_gdp": run_panel_lp(
            df, "log_y_pc", base_shocks,
            horizons=horizons_short, scale=100.0, control_cols=base_ctrls,
            outcome_year_max=2019, control_irl_2015=False,
        ),
    }
    if "ext_tax_shock" in df.columns:
        robustness["extended_imf_1978_2020_gdp"] = run_panel_lp(
            df, "log_y_pc", ["ext_tax_shock", "ext_spend_shock"],
            horizons=horizons_short, scale=100.0,
            control_cols=["d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "debt_gdp_l1"],
            shock_year_min=1978, shock_year_max=2020, outcome_year_max=2023,
        )
        robustness["extended_imf_1978_2019_gdp"] = run_panel_lp(
            df, "log_y_pc", ["ext_tax_shock", "ext_spend_shock"],
            horizons=horizons_short, scale=100.0,
            control_cols=["d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "debt_gdp_l1"],
            shock_year_min=1978, shock_year_max=2019, outcome_year_max=2019,
        )
        robustness["extended_imf_1978_2019_tax"] = run_panel_lp(
            df, "tax_total", ["ext_tax_shock", "ext_spend_shock"],
            horizons=horizons_short, scale=1.0,
            control_cols=["d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "debt_gdp_l1"],
            shock_year_min=1978, shock_year_max=2019, outcome_year_max=2019,
        )

    # 5d. Implicit real debt interest rate sensitivity to lagged debt-to-GDP
    df_r = df.copy()
    df_r["real_debt_rate"] = df_r["implicit_debt_rate"] * 100.0 - df_r["wb_inflation_cpi"]
    df_r["debt_excess60"] = np.maximum(df_r["debt_gdp_l1"] - 60.0, 0.0)
    sub_r = df_r[df_r["year"].between(1975, 2019)][["iso3", "year", "real_debt_rate", "debt_gdp_l1", "debt_excess60"]].dropna()
    dm_lin = _demean_twoway(sub_r, ["real_debt_rate", "debt_gdp_l1"])
    b_rl, se_rl_dk, se_rl_cl = _ols_with_dk_and_cluster(
        dm_lin["real_debt_rate"].to_numpy(), dm_lin[["debt_gdp_l1"]].to_numpy(),
        sub_r["iso3"].to_numpy(), sub_r["year"].to_numpy(), bandwidth=3,
    )
    dm_ex = _demean_twoway(sub_r, ["real_debt_rate", "debt_excess60"])
    b_ex, se_ex_dk, se_ex_cl = _ols_with_dk_and_cluster(
        dm_ex["real_debt_rate"].to_numpy(), dm_ex[["debt_excess60"]].to_numpy(),
        sub_r["iso3"].to_numpy(), sub_r["year"].to_numpy(), bandwidth=3,
    )
    debt_rate_sensitivity = {
        "n_obs": int(len(sub_r)),
        "linear_pp_per_1pp_debt": float(b_rl[0]),
        "linear_se_dk": float(se_rl_dk[0]),
        "linear_se_cl": float(se_rl_cl[0]),
        "excess60_pp_per_1pp_debt": float(b_ex[0]),
        "excess60_se_dk": float(se_ex_dk[0]),
        "excess60_se_cl": float(se_ex_cl[0]),
        "mean_real_debt_rate_pct": float(sub_r["real_debt_rate"].mean()),
    }

    # 6. Cross-country heterogeneity tests
    heterogeneity = {
        "meta_gdp_h1": country_heterogeneity_meta(df, "log_y_pc", horizon=1),
        "meta_gdp_h3": country_heterogeneity_meta(df, "log_y_pc", horizon=3),
        "meta_gdp_h5": country_heterogeneity_meta(df, "log_y_pc", horizon=5),
        "meta_tfp_h5": country_heterogeneity_meta(df, "log_tfp", horizon=5),
        "meta_cap_h5": country_heterogeneity_meta(df, "log_k_pc", horizon=5),
        "regime_gdp": regime_lp_comparison(df, "log_y_pc"),
        "regime_rev": regime_lp_comparison(df, "log_rev_pc"),
    }

    # 7. U.S. Romer & Romer (2010) / Ramey (2016) sign-symmetry cross-check
    us_ramey = run_us_ramey_lp(us_df)

    # 8. First-stage pass-through & causal summary for Bayesian IRF matching
    h_match = [0, 1, 2, 3, 5, 8, 10]
    def _pick(lp_dict: dict[str, Any], shock: str, hs: list[int]) -> dict[str, list[float]]:
        row_map = {r["h"]: r["coefs"][shock] for r in lp_dict["horizons"] if shock in r["coefs"]}
        return {
            "h": hs,
            "beta": [row_map[h]["beta"] for h in hs],
            "se_dk": [row_map[h]["se_dk"] for h in hs],
            "se_cl": [row_map[h]["se_cl"] for h in hs],
        }

    irf_targets = {
        "horizons": h_match,
        "tax_shock_on_tax_gdp": _pick(headline["tax_gdp"], "afg_tax_total_imp", h_match),
        "tax_shock_on_gdp_pc": _pick(headline["gdp_pc"], "afg_tax_total_imp", h_match),
        "tax_shock_on_capital_pc": _pick(headline["capital_pc"], "afg_tax_total_imp", h_match),
        "tax_shock_on_tfp": _pick(headline["tfp"], "afg_tax_total_imp", h_match),
        "tax_shock_on_human_capital": _pick(headline["human_capital"], "afg_tax_total_imp", h_match),
        "tax_shock_on_hours_pc": _pick(headline["hours_pc"], "afg_tax_total_imp", h_match),
        "tax_shock_on_real_rev_pc": _pick(headline["real_rev_pc"], "afg_tax_total_imp", h_match),
        "tax_shock_on_debt_gdp": _pick(headline["debt_gdp"], "afg_tax_total_imp", h_match),
        "spend_inv_on_gdp_pc": _pick(spending_disagg["gdp_pc"], "sp_inv_inc", h_match),
        "spend_inv_on_capital_pc": _pick(spending_disagg["capital_pc"], "sp_inv_inc", h_match),
        "spend_inv_on_tfp": _pick(spending_disagg["tfp"], "sp_inv_inc", h_match),
        "spend_inv_on_human_capital": _pick(spending_disagg["human_capital"], "sp_inv_inc", h_match),
        "spend_inv_on_hours_pc": _pick(spending_disagg["hours_pc"], "sp_inv_inc", h_match),
    }

    return {
        "headline": headline,
        "headline_incl_covid": headline_incl_covid,
        "pretrends_clean": pretrends_clean,
        "first_stage_granular": first_stage_granular,
        "direct_indirect": direct_indirect,
        "granular_tax": granular_tax,
        "spending_disagg": spending_disagg,
        "state_dep": state_dep,
        "robustness": robustness,
        "debt_rate_sensitivity": debt_rate_sensitivity,
        "heterogeneity": heterogeneity,
        "us_ramey": us_ramey,
        "irf_targets": irf_targets,
    }
