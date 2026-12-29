"""Foundational econometric audits, direct empirical fiscal-capacity certification,
weak-identification-robust Fieller sets, Jordà-Taylor IPWRA, Webb wild-cluster
bootstrap, synchronized cross-instrument block covariance, and complementary
narrative tax-instrument archives (Mertens-Ravn 2013; Mertens-Montiel Olea 2018;
expanded 1981-2014 OECD historical statutory CIT rate-vs-base).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from laffer_curve.local_projections import (
    _demean_twoway,
    _ledoit_wolf_corr_shrinkage,
    _ols_with_dk_and_cluster,
    compute_joint_irf_covariance,
    run_panel_lp,
)

# Webb (2023, Canadian J. Econ.) 6-point wild-cluster bootstrap weights
# Designed specifically for small cluster counts (G = 10..20)
WEBB_WEIGHTS = np.array([
    -np.sqrt(1.5),
    -1.0,
    -np.sqrt(0.5),
    np.sqrt(0.5),
    1.0,
    np.sqrt(1.5),
], dtype=float)


def _fit_panel_lp_single(
    df: pd.DataFrame,
    outcome: str,
    shock_cols: list[str],
    target_shock: str,
    h: int,
    scale: float,
    control_cols: list[str],
    *,
    shock_year_min: int = 1978,
    shock_year_max: int = 2014,
    outcome_year_max: int = 2019,
    weights_col: str | None = None,
) -> dict[str, Any] | None:
    """Fit one TWFE LP regression and return influence vectors + cluster scores."""
    base = df.sort_values(["iso3", "year"]).copy()
    g = base.groupby("iso3", sort=False)
    base["_dep"] = scale * (g[outcome].shift(-h) - g[outcome].shift(1))
    base["_out_year"] = base["year"] + h
    base["_brk_irl"] = g["irl_2015_level"].shift(-h) - g["irl_2015_level"].shift(1)
    base["_brk_deu"] = g["deu_1991_level"].shift(-h) - g["deu_1991_level"].shift(1)

    reg_cols = list(shock_cols) + [c for c in control_cols if c in base.columns and c not in shock_cols] + ["_brk_irl", "_brk_deu"]
    keep = ["iso3", "year", "_dep"] + reg_cols + ([weights_col] if weights_col else [])
    sub = base[base["year"].between(shock_year_min, shock_year_max) & (base["_out_year"] <= outcome_year_max)][keep].dropna()
    active = [c for c in reg_cols if sub[c].std() > 1e-12]
    if len(sub) < len(active) + 20 or target_shock not in active:
        return None

    dm = _demean_twoway(sub, ["_dep"] + active)
    y = dm["_dep"].to_numpy(dtype=float)
    X = dm[active].to_numpy(dtype=float)
    if weights_col is not None:
        sw = np.sqrt(np.clip(sub[weights_col].to_numpy(dtype=float), 0.1, 20.0))
        y = y * sw
        X = X * sw[:, None]

    ent = sub["iso3"].to_numpy()
    yrs = sub["year"].to_numpy(dtype=int)
    bw = max(abs(h) + 1, 2)
    beta, se_dk, se_cl = _ols_with_dk_and_cluster(y, X, ent, yrs, bandwidth=bw)
    j = active.index(target_shock)
    XtX_inv = np.linalg.pinv(X.T @ X, rcond=1e-10)
    resid = y - X @ beta
    w_row = X @ XtX_inv[:, j]
    dof = np.sqrt(len(y) / max(len(y) - X.shape[1], 1))
    infl = w_row * resid * dof

    # Also compute exact null-imposed residual for WCR wild-cluster bootstrap
    other_idx = [k for k in range(X.shape[1]) if k != j]
    X_r = X[:, other_idx]
    b_r = np.linalg.lstsq(X_r, y, rcond=None)[0] if len(other_idx) > 0 else np.zeros(0)
    resid_r = y - (X_r @ b_r if len(other_idx) > 0 else 0.0)
    infl_r = w_row * resid_r * dof

    return {
        "h": int(h),
        "n_obs": int(len(y)),
        "beta": float(beta[j]),
        "se_dk": float(se_dk[j]),
        "se_cl": float(se_cl[j]),
        "ent": ent,
        "yrs": yrs,
        "infl": infl,
        "infl_r": infl_r,
    }


def webb_wild_cluster_pvalue(
    beta_hat: float,
    se_cl: float,
    ent: np.ndarray,
    infl: np.ndarray,
    infl_r: np.ndarray | None = None,
    *,
    n_boot: int = 1999,
    seed: int = 2026,
) -> dict[str, float]:
    """Webb (2023) 6-point wild-cluster bootstrap inference (G=16 clusters).

    Computes both:
      - unrestricted (WCU) bootstrap confidence interval & P(beta > 0)
      - restricted/score (WCR) studentized two-sided p-value for H0: beta = 0
    """
    clusters = np.sort(np.unique(ent))
    G = len(clusters)
    c_scores = np.array([infl[ent == c].sum() for c in clusters], dtype=float)
    cr_scores = np.array([infl_r[ent == c].sum() for c in clusters], dtype=float) if infl_r is not None else c_scores
    scale_g = np.sqrt(G / max(G - 1.0, 1.0))

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB_WEIGHTS, size=(n_boot, G))

    # Unrestricted score bootstrap draws around beta_hat
    db_u = (W @ c_scores) * scale_g
    draws_u = beta_hat + db_u
    se_boot = float(np.std(db_u, ddof=1))

    # Studentized WCR test statistic
    c_mat = W * cr_scores[None, :]
    num_r = c_mat.sum(axis=1)
    # Cluster SE under each bootstrap draw (centered)
    cm_c = c_mat - c_mat.mean(axis=1, keepdims=True)
    den_r = np.sqrt(np.maximum((G / max(G - 1.0, 1.0)) * np.sum(cm_c ** 2, axis=1), 1e-14))
    t_boot = np.abs(num_r / den_r)
    t_obs = abs(beta_hat) / max(se_cl, 1e-12)
    p_webb = float((1.0 + np.sum(t_boot >= t_obs)) / (n_boot + 1.0))

    return {
        "p_webb_wcr": p_webb,
        "se_webb": se_boot,
        "ci90_lo": float(np.quantile(draws_u, 0.05)),
        "ci90_hi": float(np.quantile(draws_u, 0.95)),
        "prob_pos_webb": float(np.mean(draws_u > 0.0)),
    }


def fieller_ratio_set(
    n_hat: float,
    d_hat: float,
    v_nn: float,
    v_dd: float,
    v_nd: float,
    *,
    alpha: float = 0.10,
    df: int | None = None,
) -> dict[str, Any]:
    """Exact Fieller (1954) / Anderson-Rubin weak-ID-robust confidence set for r = n / d.

    Solves (n_hat - r * d_hat)^2 <= z^2 * (v_nn - 2*r*v_nd + r^2*v_dd), i.e.,
      A * r^2 + B * r + C <= 0
    where:
      A = d_hat^2 - z^2 * v_dd
      B = -2 * (n_hat * d_hat - z^2 * v_nd)
      C = n_hat^2 - z^2 * v_nn.

    Returns exact topology:
      - 'bounded_interval': A > 0 and disc >= 0 -> [r_lo, r_hi]
      - 'disjoint_unbounded': A < 0 and disc > 0 -> (-inf, r_1] U [r_2, +inf)
      - 'entire_real_line': A <= 0 and disc <= 0 -> (-inf, +inf)
    """
    z = float(stats.t.ppf(1.0 - alpha / 2.0, df=df)) if (df is not None and df > 2) else float(stats.norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    A = d_hat * d_hat - z2 * v_dd
    B = -2.0 * (n_hat * d_hat - z2 * v_nd)
    C = n_hat * n_hat - z2 * v_nn
    disc = B * B - 4.0 * A * C
    f_num = float((n_hat * n_hat) / max(v_nn, 1e-14))
    f_den = float((d_hat * d_hat) / max(v_dd, 1e-14))
    point = float(n_hat / d_hat) if abs(d_hat) > 1e-12 else None

    out: dict[str, Any] = {
        "n_hat": float(n_hat),
        "d_hat": float(d_hat),
        "se_n": float(np.sqrt(max(v_nn, 0.0))),
        "se_d": float(np.sqrt(max(v_dd, 0.0))),
        "corr_nd": float(v_nd / max(np.sqrt(max(v_nn * v_dd, 0.0)), 1e-14)),
        "f_stat_num": f_num,
        "f_stat_den": f_den,
        "point_ratio_pct": float(100.0 * point) if point is not None else None,
        "z_crit": z,
        "alpha": alpha,
    }
    if A > 0.0 and disc >= 0.0:
        r1 = (-B - np.sqrt(disc)) / (2.0 * A)
        r2 = (-B + np.sqrt(disc)) / (2.0 * A)
        lo, hi = min(r1, r2), max(r1, r2)
        out.update({
            "topology": "bounded_interval",
            "ci_lo_pct": float(100.0 * lo),
            "ci_hi_pct": float(100.0 * hi),
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        })
    elif A < 0.0 and disc > 0.0:
        r1 = (-B - np.sqrt(disc)) / (2.0 * A)
        r2 = (-B + np.sqrt(disc)) / (2.0 * A)
        lo, hi = min(r1, r2), max(r1, r2)
        out.update({
            "topology": "disjoint_unbounded",
            "complement_lo_pct": float(100.0 * lo),
            "complement_hi_pct": float(100.0 * hi),
            "ci_lo_pct": None,
            "ci_hi_pct": None,
        })
    else:
        out.update({
            "topology": "entire_real_line",
            "ci_lo_pct": None,
            "ci_hi_pct": None,
        })
    return out


def compute_fieller_laffer_audit(
    df: pd.DataFrame,
    us_df: pd.DataFrame,
    aug_ctrls: list[str],
    base_ctrls: list[str],
    unantic_ctrls: list[str],
    imf_ctrls: list[str],
    *,
    beta: float = 0.96,
    g0: float = 0.015,
) -> dict[str, Any]:
    """Compute weak-ID-robust Fieller (1954) 90% sets for tau*_T = (d tau / ds) / (-d log Y / ds)."""
    hs = list(range(0, 11))
    disc = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    specs = [
        ("afg_aug", ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", aug_ctrls, 1978, 2014),
        ("afg_base", ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", base_ctrls, 1978, 2014),
        ("afg_unantic", ["afg_tax_total_u", "afg_spend_total_u"], "afg_tax_total_u", unantic_ctrls, 1978, 2014),
    ]
    if "ext_tax_shock" in df.columns:
        specs.append(("imf_ext", ["ext_tax_shock", "ext_spend_shock"], "ext_tax_shock", imf_ctrls, 1978, 2019))

    out: dict[str, Any] = {}
    for nm, scols, tsh, ctrls, y0, y1 in specs:
        jc = compute_joint_irf_covariance(
            df,
            [("tax_total", 1.0, "tax_gdp"), ("log_y_pc", 100.0, "gdp_pc")],
            scols, tsh,
            horizons=hs, control_cols=ctrls,
            shock_year_min=y0, shock_year_max=y1, outcome_year_max=2019,
        )
        b = np.asarray(jc["beta"], dtype=float)
        C = np.asarray(jc["cov_matrix"], dtype=float)
        H = len(hs)
        # Note units: tax_total is in pp (0.01 share units), log_y_pc is in % (0.01 log units)
        # So ratio (tax_pp) / (-gdp_pct) is directly a dimensionless share tau* in [0, 1]!
        by_T: dict[str, Any] = {}
        for T in [1, 3, 5, 8, 10]:
            w = disc[: T + 1] / np.sum(disc[: T + 1])
            wn = np.zeros(2 * H)
            wd = np.zeros(2 * H)
            wn[: T + 1] = w
            wd[H: H + T + 1] = -w  # -d log Y / ds
            n_hat = float(wn @ b)
            d_hat = float(wd @ b)
            v_nn = float(wn @ C @ wn)
            v_dd = float(wd @ C @ wd)
            v_nd = float(wn @ C @ wd)
            by_T[str(T)] = fieller_ratio_set(n_hat, d_hat, v_nn, v_dd, v_nd, alpha=0.10, df=15)

        by_h: dict[str, Any] = {}
        for h in [0, 1, 2, 3, 5, 8, 10]:
            i = hs.index(h)
            n_hat = float(b[i])
            d_hat = float(-b[H + i])
            v_nn = float(C[i, i])
            v_dd = float(C[H + i, H + i])
            v_nd = float(-C[i, H + i])
            by_h[str(h)] = fieller_ratio_set(n_hat, d_hat, v_nn, v_dd, v_nd, alpha=0.10, df=15)
        out[nm] = {"pv_by_T": by_T, "point_by_h": by_h}
    return out


def run_jorda_taylor_ipwra_lp(
    df: pd.DataFrame,
    aug_ctrls: list[str],
    *,
    horizons: list[int] | None = None,
    trim: tuple[float, float] = (0.05, 0.95),
    seed: int = 2026,
) -> dict[str, Any]:
    """Jordà & Taylor (2016, Economic Journal) doubly robust propensity-score IPWRA LP.

    Step 1: Estimate pooled logistic propensity score with country fixed effects for
      D_{i,t} = 1(afg_tax_total_imp > 0) using lagged macro/fiscal predictors:
      d_log_y_pc_l1, d_log_y_pc_l2, d_log_l_pc_l1, debt_gdp_l1, d_debt_gdp_l1,
      tax_total_l1, d_tax_total_l1, afg_tax_total_imp_l1, afg_spend_total_imp_l1.
    Step 2: Trim inverse-probability weights at ``trim`` and run:
      (a) Binary doubly robust AIPW / IPWRA ATE rescaled by mean positive tax shock (% GDP);
      (b) Propensity-reweighted continuous TWFE LP (stabilized IPTW weights on shock intensity).
    """
    if horizons is None:
        horizons = list(range(0, 11))
    base = df.sort_values(["iso3", "year"]).copy()
    sub_ps = base[base["year"].between(1978, 2014)].copy()
    ps_cols = [
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_l_pc_l1",
        "debt_gdp_l1", "d_debt_gdp_l1", "tax_total_l1", "d_tax_total_l1",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    ]
    sub_ps["_treat"] = (sub_ps["afg_tax_total_imp"] > 1e-6).astype(float)
    valid = sub_ps[["iso3", "year", "_treat", "afg_tax_total_imp"] + ps_cols].dropna().copy()
    # Country dummies + standardized predictors with mild L2 ridge for stability
    Xp = valid[ps_cols].to_numpy(dtype=float)
    mu = Xp.mean(axis=0)
    sd = np.maximum(Xp.std(axis=0), 1e-6)
    Xp_z = (Xp - mu) / sd
    c_dum = pd.get_dummies(valid["iso3"], drop_first=True, dtype=float).to_numpy()
    Z = np.column_stack([np.ones(len(valid)), Xp_z, c_dum])
    y_t = valid["_treat"].to_numpy(dtype=float)

    def _nll(w: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(Z @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        reg = 0.5 * 0.5 * np.sum(w[1:] ** 2)
        loss = -np.sum(y_t * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_t) * np.log(np.clip(1.0 - p, 1e-12, 1.0))) + reg
        grad = Z.T @ (p - y_t)
        grad[1:] += 0.5 * w[1:]
        return float(loss), grad

    res = minimize(_nll, np.zeros(Z.shape[1]), jac=True, method="BFGS")
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(Z @ res.x, -20.0, 20.0)))
    # ROC AUC via rank statistic (Mann-Whitney U)
    pos = p_hat[y_t == 1]
    neg = p_hat[y_t == 0]
    auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    n_trimmed = int(np.sum((p_hat < trim[0]) | (p_hat > trim[1])))
    p_trim = np.clip(p_hat, trim[0], trim[1])
    p_marg = float(y_t.mean())
    # Stabilized inverse-probability weights
    w_stab = np.where(y_t == 1, p_marg / p_trim, (1.0 - p_marg) / (1.0 - p_trim))
    mean_pos_shock = float(valid.loc[valid["_treat"] == 1, "afg_tax_total_imp"].mean())

    valid["_ps_hat"] = p_trim
    valid["_ipw_stab"] = w_stab
    merged = base.merge(valid[["iso3", "year", "_ps_hat", "_ipw_stab", "_treat"]], on=["iso3", "year"], how="left")

    # (b) Propensity-reweighted continuous LP (directly comparable per +1% GDP shock!)
    cont_outcomes: dict[str, list[dict[str, Any]]] = {}
    aipw_binary: dict[str, list[dict[str, Any]]] = {}
    for col, sc, nm in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("tax_total", 1.0, "tax_gdp"),
        ("log_rev_pc", 100.0, "real_rev_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_l_pc", 100.0, "hours_pc"),
    ]:
        rows_c = []
        rows_a = []
        for h in horizons:
            fit_c = _fit_panel_lp_single(
                merged, col, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp",
                h, sc, aug_ctrls, weights_col="_ipw_stab",
            )
            if fit_c is not None:
                wb = webb_wild_cluster_pvalue(
                    fit_c["beta"], fit_c["se_cl"], fit_c["ent"], fit_c["infl"], fit_c["infl_r"],
                    n_boot=999, seed=seed + h,
                )
                rows_c.append({
                    "h": int(h), "n_obs": fit_c["n_obs"],
                    "beta": fit_c["beta"], "se_dk": fit_c["se_dk"], "se_cl": fit_c["se_cl"],
                    "p_webb": wb["p_webb_wcr"], "ci90_webb": [wb["ci90_lo"], wb["ci90_hi"]],
                })

            # Exact doubly robust AIPW binary ATE (rescaled per +1% GDP mean positive hike)
            tmp = merged.sort_values(["iso3", "year"]).copy()
            g = tmp.groupby("iso3", sort=False)
            tmp["_dep"] = sc * (g[col].shift(-h) - g[col].shift(1))
            tmp["_out_year"] = tmp["year"] + h
            tmp["_brk_irl"] = g["irl_2015_level"].shift(-h) - g["irl_2015_level"].shift(1)
            tmp["_brk_deu"] = g["deu_1991_level"].shift(-h) - g["deu_1991_level"].shift(1)
            ra_cols = [
                "afg_spend_total_imp", "d_log_y_pc_l1", "d_log_y_pc_l2",
                "d_log_l_pc_l1", "debt_gdp_l1", "d_debt_gdp_l1", "d_tax_total_l1",
                "_brk_irl", "_brk_deu",
            ]
            ss = tmp[tmp["year"].between(1978, 2014) & (tmp["_out_year"] <= 2019)][
                ["iso3", "year", "_dep", "_treat", "_ps_hat"] + ra_cols
            ].dropna()
            if len(ss) < 60:
                continue
            # Remove year and country means in outcome models via indicator dummies for RA
            cd = pd.get_dummies(ss["iso3"], drop_first=True, dtype=float).to_numpy()
            Xr_all = np.column_stack([np.ones(len(ss)), ss[ra_cols].to_numpy(dtype=float), cd])
            y_all = ss["_dep"].to_numpy(dtype=float)
            d_all = ss["_treat"].to_numpy(dtype=float)
            p_all = ss["_ps_hat"].to_numpy(dtype=float)
            m1_mask = d_all == 1
            m0_mask = d_all == 0
            # Ridge-stabilized weighted outcome regressions (IPWRA)
            lam_r = 1e-2 * np.eye(Xr_all.shape[1])
            lam_r[0, 0] = 0.0
            w1 = 1.0 / p_all[m1_mask]
            w0 = 1.0 / (1.0 - p_all[m0_mask])
            b1 = np.linalg.solve((Xr_all[m1_mask].T * w1) @ Xr_all[m1_mask] + lam_r, (Xr_all[m1_mask].T * w1) @ y_all[m1_mask])
            b0 = np.linalg.solve((Xr_all[m0_mask].T * w0) @ Xr_all[m0_mask] + lam_r, (Xr_all[m0_mask].T * w0) @ y_all[m0_mask])
            mu1 = Xr_all @ b1
            mu0 = Xr_all @ b0
            # AIPW doubly robust influence scores
            phi_i = (mu1 - mu0) + d_all * (y_all - mu1) / p_all - (1.0 - d_all) * (y_all - mu0) / (1.0 - p_all)
            ate = float(np.mean(phi_i))
            # Country-cluster SE
            ents = ss["iso3"].to_numpy()
            u_c = np.unique(ents)
            G_c = len(u_c)
            psi_c = np.array([(phi_i[ents == c] - ate).sum() / len(phi_i) for c in u_c])
            se_ate = float(np.sqrt((G_c / max(G_c - 1.0, 1.0)) * np.sum(psi_c ** 2)))
            rows_a.append({
                "h": int(h),
                "n_obs": int(len(ss)),
                "ate_binary": ate,
                "se_cl_binary": se_ate,
                "beta_per_1pp_scaled": ate / mean_pos_shock,
                "se_cl_per_1pp_scaled": se_ate / mean_pos_shock,
            })
        cont_outcomes[nm] = rows_c
        aipw_binary[nm] = rows_a

    # Also compute exact IPWRA discounted cumulative real revenue D_T with Webb wild-cluster bootstrap
    dt_ipwra = _compute_panel_D_T(
        merged, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", aug_ctrls,
        weights_col="_ipw_stab", seed=seed + 500,
    )

    return {
        "propensity_diagnostics": {
            "n_obs": int(len(valid)),
            "n_treated_tax_hikes": int(y_t.sum()),
            "mean_positive_tax_shock_pct_gdp": mean_pos_shock,
            "roc_auc": auc,
            "trim_bounds": list(trim),
            "n_trimmed": n_trimmed,
            "p_hat_q05": float(np.quantile(p_hat, 0.05)),
            "p_hat_q50": float(np.quantile(p_hat, 0.50)),
            "p_hat_q95": float(np.quantile(p_hat, 0.95)),
            "w_stab_max": float(np.max(w_stab)),
        },
        "continuous_iptw_lp": cont_outcomes,
        "binary_aipw_ate": aipw_binary,
        "direct_D_T": dt_ipwra,
    }


def _compute_panel_D_T(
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
    weights_col: str | None = None,
    n_boot: int = 1999,
    seed: int = 2026,
    tau_ref: float = 0.36,
) -> dict[str, Any]:
    """Compute direct empirical discounted cumulative revenue D_T = sum_{h=0}^T beta^h dR_{t+h}/ds.

    Uses synchronized Webb (2023) 6-point wild-cluster bootstrap across ALL horizons h=0..10
    so overlapping multi-year correlations are preserved identically without relying on
    large-cluster asymptotics, PLUS Driscoll-Kraay HAC joint covariance SEs.
    """
    hs = list(range(0, 11))
    fits = []
    for h in hs:
        f = _fit_panel_lp_single(
            df, "log_rev_pc", shock_cols, target_shock, h, 100.0, control_cols,
            shock_year_min=shock_year_min, shock_year_max=shock_year_max,
            outcome_year_max=outcome_year_max, weights_col=weights_col,
        )
        fits.append(f)

    # Align entity & year score matrices across h = 0..10
    all_ents = sorted(df["iso3"].unique().tolist())
    G = len(all_ents)
    emap = {e: i for i, e in enumerate(all_ents)}
    all_yrs = sorted(df[df["year"].between(shock_year_min, shock_year_max)]["year"].unique().tolist())
    T_y = len(all_yrs)
    ymap = {int(y): i for i, y in enumerate(all_yrs)}

    b_vec = np.zeros(len(hs))
    Psi_e = np.zeros((G, len(hs)))
    Psi_er = np.zeros((G, len(hs)))
    Psi_t = np.zeros((T_y, len(hs)))
    for i, f in enumerate(fits):
        if f is None:
            continue
        b_vec[i] = f["beta"]
        for ev, iv, ivr in zip(f["ent"], f["infl"], f["infl_r"]):
            Psi_e[emap[str(ev)], i] += iv
            Psi_er[emap[str(ev)], i] += ivr
        for yv, iv in zip(f["yrs"], f["infl"]):
            Psi_t[ymap[int(yv)], i] += iv

    # Bartlett HAC joint covariance across horizons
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
    # Synchronized across all horizons!
    db_boot = (W @ Psi_e) * scale_g  # (n_boot, 11)

    disc_raw = beta ** np.arange(11, dtype=float)
    disc_gr = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    out: dict[str, Any] = {}
    for T in [1, 3, 5, 8, 10]:
        w = disc_gr[: T + 1]
        w_sum = float(np.sum(w))
        # Cumulative discounted revenue (% of annual baseline revenue R_0)
        D_cum = float(w @ b_vec[: T + 1])
        # Normalized average discounted revenue change (%) over 0..T
        D_avg = D_cum / w_sum
        # Also in % of baseline annual GDP (R_0 = tau_ref * Y_0): dR/Y_0 = tau_ref * (dR/R_0)
        D_cum_gdp = tau_ref * D_cum
        # Compare vs purely mechanical +1% GDP cumulative discounted tax yield
        mech_cum_gdp = float(np.sum(disc_gr[: T + 1]))
        sfr_emp_mech = D_cum_gdp / mech_cum_gdp

        se_hac = float(np.sqrt(max(w @ C_hac[: T + 1, : T + 1] @ w, 1e-14)))
        se_cl = float(np.sqrt(max(w @ C_cl[: T + 1, : T + 1] @ w, 1e-14)))
        se_cons = max(se_hac, se_cl)
        p_pos_norm = float(stats.norm.cdf(D_cum / max(se_cons, 1e-12)))

        # Webb wild-cluster synchronized draws
        d_draws = D_cum + db_boot[:, : T + 1] @ w
        c_scores_r = Psi_er[:, : T + 1] @ w
        cm = W * c_scores_r[None, :]
        cm_c = cm - cm.mean(axis=1, keepdims=True)
        den = np.sqrt(np.maximum((G / max(G - 1.0, 1.0)) * np.sum(cm_c ** 2, axis=1), 1e-14))
        t_boot = np.abs(cm.sum(axis=1) / den)
        t_obs = abs(D_cum) / max(se_cl, 1e-12)
        p_webb = float((1.0 + np.sum(t_boot >= t_obs)) / (n_boot + 1.0))
        p_pos_webb = float(np.mean(d_draws > 0.0))

        # Raw beta^h sum (without g0) reported as reference
        D_cum_beta_only = float(disc_raw[: T + 1] @ b_vec[: T + 1])

        def _zone(pp: float, alpha: float) -> str:
            if pp >= alpha:
                return "certified_positive"
            if (1.0 - pp) >= alpha:
                return "certified_negative"
            return "insufficient_evidence"

        out[str(T)] = {
            "T": int(T),
            "D_cum_pct_rev0": D_cum,
            "D_cum_beta_only_pct_rev0": D_cum_beta_only,
            "D_cum_pct_gdp0": D_cum_gdp,
            "D_avg_pct": D_avg,
            "emp_sfr_vs_1pp_mech": sfr_emp_mech,
            "se_hac_cum": se_hac,
            "se_cl_cum": se_cl,
            "se_cons_cum": se_cons,
            "se_cons_avg": se_cons / w_sum,
            "ci90_cons_cum": [D_cum - 1.64485 * se_cons, D_cum + 1.64485 * se_cons],
            "ci90_webb_cum": [float(np.quantile(d_draws, 0.05)), float(np.quantile(d_draws, 0.95))],
            "ci90_webb_avg": [float(np.quantile(d_draws, 0.05) / w_sum), float(np.quantile(d_draws, 0.95) / w_sum)],
            "p_val_webb_wcr": p_webb,
            "prob_pos_norm": p_pos_norm,
            "prob_pos_webb": p_pos_webb,
            "zone_80_norm": _zone(p_pos_norm, 0.80),
            "zone_90_norm": _zone(p_pos_norm, 0.90),
            "zone_80_webb": _zone(p_pos_webb, 0.80),
            "zone_90_webb": _zone(p_pos_webb, 0.90),
        }
    return out


def compute_country_direct_D_T(
    df: pd.DataFrame,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
    outcome_year_max: int = 2019,
) -> dict[str, Any]:
    """Direct single-country empirical D_{i,T} = sum_{h=0}^T (beta*e^{g0})^h d log R_{i,t+h}/ds
    (with global year effects stripped and DerSimonian-Laird empirical-Bayes shrinkage)
    for direct comparison with structural cut-Bayes predictions at T = 1, 5, 10!
    """
    base = df.sort_values(["iso3", "year"]).copy()
    g = base.groupby("iso3", sort=False)
    disc = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    out: dict[str, Any] = {}
    ctrl_list = [
        "afg_tax_total_imp", "afg_spend_total_imp",
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_l_pc_l1", "d_debt_gdp_l1", "d_tax_total_l1",
    ]
    for T in [1, 5, 10]:
        # Direct cumulative discounted dependent variable: sum_{h=0}^T w_h * 100 * (log R_{t+h} - log R_{t-1})
        w = disc[: T + 1]
        dep = np.zeros(len(base), dtype=float)
        valid_mask = np.ones(len(base), dtype=bool)
        for h in range(T + 1):
            sh = 100.0 * (g["log_rev_pc"].shift(-h) - g["log_rev_pc"].shift(1))
            valid_mask &= sh.notna().to_numpy()
            dep += w[h] * sh.fillna(0.0).to_numpy()
        tmp = base.copy()
        tmp["_dep_cum"] = np.where(valid_mask, dep, np.nan)
        tmp["_out_year"] = tmp["year"] + T
        irl_jump = (tmp["iso3"] == "IRL") & (tmp["year"] <= 2015) & (tmp["_out_year"] >= 2015)
        tmp.loc[irl_jump, "_dep_cum"] = np.nan

        sub_all = tmp[tmp["year"].between(1978, 2014) & (tmp["_out_year"] <= outcome_year_max)].copy()
        sub_all["_dep_adj"] = sub_all["_dep_cum"] - sub_all.groupby("year")["_dep_cum"].transform("mean")

        rows = []
        for iso, grp in sub_all.groupby("iso3"):
            cs = grp[["_dep_adj", "year"] + ctrl_list].dropna()
            nz = int((cs["afg_tax_total_imp"].abs() > 1e-6).sum())
            if len(cs) < 16 or nz < 4 or cs["afg_tax_total_imp"].std() < 1e-6:
                continue
            X = np.column_stack([np.ones(len(cs)), cs[ctrl_list].to_numpy(dtype=float)])
            y = cs["_dep_adj"].to_numpy(dtype=float)
            b, se_nw, _ = _ols_with_dk_and_cluster(
                y, X, np.zeros(len(cs), dtype=int), cs["year"].to_numpy(dtype=int), bandwidth=T + 1
            )
            b1 = float(b[1])
            s1 = float(max(se_nw[1], 1e-3))
            rows.append({
                "iso3": str(iso),
                "n_obs": int(len(cs)),
                "n_shocks": nz,
                "D_raw": b1,
                "se_raw": s1,
                "prob_pos_raw": float(stats.norm.cdf(b1 / s1)),
            })

        # DerSimonian-Laird EB shrinkage
        b_arr = np.array([r["D_raw"] for r in rows])
        v_arr = np.array([r["se_raw"] ** 2 for r in rows])
        w_fe = 1.0 / v_arr
        mu_fe = float(np.sum(w_fe * b_arr) / np.sum(w_fe))
        Q = float(np.sum(w_fe * (b_arr - mu_fe) ** 2))
        df_q = max(len(rows) - 1, 1)
        C_dl = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
        tau2 = max((Q - df_q) / C_dl, 0.0) if C_dl > 0 else 0.0
        I2 = max(100.0 * (Q - df_q) / Q, 0.0) if Q > 0 else 0.0
        w_re = 1.0 / (v_arr + tau2)
        mu_re = float(np.sum(w_re * b_arr) / np.sum(w_re))
        se_re = float(np.sqrt(1.0 / np.sum(w_re)))
        w_sum = float(np.sum(w))
        by_iso = {}
        for r, bi, vi in zip(rows, b_arr, v_arr):
            if tau2 > 0:
                lam = tau2 / (tau2 + vi)
                eb_m = float(lam * bi + (1.0 - lam) * mu_re)
                eb_s = float(np.sqrt(lam * vi))
            else:
                eb_m, eb_s = mu_re, se_re
            pp_eb = float(stats.norm.cdf(eb_m / max(eb_s, 1e-6)))
            r["D_eb"] = eb_m
            r["se_eb"] = eb_s
            r["D_eb_avg_pct"] = eb_m / w_sum
            r["prob_pos_eb"] = pp_eb
            r["zone_80_raw"] = "certified_positive" if r["prob_pos_raw"] >= 0.80 else ("certified_negative" if r["prob_pos_raw"] <= 0.20 else "insufficient_evidence")
            r["zone_80_eb"] = "certified_positive" if pp_eb >= 0.80 else ("certified_negative" if pp_eb <= 0.20 else "insufficient_evidence")
            r["zone_90_eb"] = "certified_positive" if pp_eb >= 0.90 else ("certified_negative" if pp_eb <= 0.10 else "insufficient_evidence")
            by_iso[r["iso3"]] = r
        out[str(T)] = {
            "T": int(T),
            "mu_re": mu_re,
            "se_re": se_re,
            "I2_pct": I2,
            "cochran_Q": Q,
            "p_value_Q": float(stats.chi2.sf(Q, df=df_q)),
            "by_country": by_iso,
            "counts_raw_80": {
                z: sum(1 for r in rows if r["zone_80_raw"] == z)
                for z in ["certified_positive", "insufficient_evidence", "certified_negative"]
            },
            "counts_eb_80": {
                z: sum(1 for r in rows if r["zone_80_eb"] == z)
                for z in ["certified_positive", "insufficient_evidence", "certified_negative"]
            },
            "counts_eb_90": {
                z: sum(1 for r in rows if r["zone_90_eb"] == z)
                for z in ["certified_positive", "insufficient_evidence", "certified_negative"]
            },
        }
    return out


def compute_us_rr_direct_D_T(
    us_df: pd.DataFrame,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
) -> dict[str, Any]:
    """Direct empirical cumulative discounted federal tax revenue D_T for U.S. Romer-Romer (1951-2007)."""
    d = us_df.sort_values("year").copy()
    d["log_fed_rev_pc"] = np.log(np.clip(d["rr_nfedtax_pct_gdp"] / 100.0, 1e-4, None)) + d["log_y_pc"]
    d["d_y"] = d["log_y_pc"].diff()
    d["d_y_l1"] = d["d_y"].shift(1)
    d["d_y_l2"] = d["d_y"].shift(2)
    d["rr_l1"] = d["rr_exog_tax"].shift(1)
    disc = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    out = {}
    for T in [1, 3, 5, 8, 10]:
        w = disc[: T + 1]
        dep = np.zeros(len(d))
        ok = np.ones(len(d), dtype=bool)
        for h in range(T + 1):
            sh = 100.0 * (d["log_fed_rev_pc"].shift(-h) - d["log_fed_rev_pc"].shift(1))
            ok &= sh.notna().to_numpy()
            dep += w[h] * sh.fillna(0.0).to_numpy()
        tmp = d.copy()
        tmp["_dep"] = np.where(ok, dep, np.nan)
        sub = tmp[tmp["year"].between(1951, 2007) & (tmp["year"] + T <= 2015)][
            ["year", "_dep", "rr_exog_tax", "rr_l1", "d_y_l1", "d_y_l2"]
        ].dropna()
        X = np.column_stack([np.ones(len(sub)), sub[["rr_exog_tax", "rr_l1", "d_y_l1", "d_y_l2"]].to_numpy()])
        y = sub["_dep"].to_numpy()
        b, se_nw, _ = _ols_with_dk_and_cluster(
            y, X, np.zeros(len(sub), dtype=int), sub["year"].to_numpy(dtype=int), bandwidth=T + 1
        )
        dc = float(b[1])
        sc = float(max(se_nw[1], 1e-4))
        w_sum = float(np.sum(w))
        pp = float(stats.norm.cdf(dc / sc))
        out[str(T)] = {
            "T": int(T),
            "n_obs": int(len(sub)),
            "D_cum_pct_rev0": dc,
            "D_avg_pct": dc / w_sum,
            "se_nw_cum": sc,
            "ci90_cum": [dc - 1.64485 * sc, dc + 1.64485 * sc],
            "prob_pos": pp,
            "zone_80": "certified_positive" if pp >= 0.80 else ("certified_negative" if pp <= 0.20 else "insufficient_evidence"),
            "zone_90": "certified_positive" if pp >= 0.90 else ("certified_negative" if pp <= 0.10 else "insufficient_evidence"),
        }
    return out


def compute_nonmechanical_pretrends(df: pd.DataFrame) -> dict[str, Any]:
    """Non-mechanical pre-trend audit: test pre-shock growth rates STRICTLY OUTSIDE the lag control window.

    When augmented controls use lags up to t-3 (covering levels t-4..t-1), testing y_{t-h} - y_{t-1}
    for h <= 4 algebraically overlaps with lagged differences. Here we test:
      - annual growth rates Delta y_{t-k} for k = 4, 5, 6 (covering t-7..t-4)
      - 3-year pre-window cumulative drift y_{t-4} - y_{t-7}
    conditioning on full augmented controls over [t-4, t-1] -> ZERO algebraic overlap!
    """
    base = df.sort_values(["iso3", "year"]).copy()
    g = base.groupby("iso3", sort=False)
    base_ctrls = [
        "afg_tax_total_fut", "afg_spend_total_fut",
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
        "d_log_l_pc_l1", "d_log_l_pc_l2",
        "d_tax_total_l1", "d_tax_total_l2",
        "debt_gdp_l1", "d_debt_gdp_l1", "d_debt_gdp_l2",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    ]
    out: dict[str, Any] = {}
    for col, sc, nm in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("log_l_pc", 100.0, "hours_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("tax_total", 1.0, "tax_gdp"),
        ("log_rev_pc", 100.0, "real_rev_pc"),
    ]:
        rows = {}
        for label, s_hi, s_lo in [
            ("dy_t_minus_4", 4, 5),
            ("dy_t_minus_5", 5, 6),
            ("dy_t_minus_6", 6, 7),
            ("cum_t7_to_t4", 4, 7),
        ]:
            tmp = base.copy()
            tmp["_dep"] = sc * (g[col].shift(s_hi) - g[col].shift(s_lo))
            regs = ["afg_tax_total_imp", "afg_spend_total_imp"] + base_ctrls
            sub = tmp[tmp["year"].between(1978, 2014)][["iso3", "year", "_dep"] + regs].dropna()
            active = [c for c in regs if sub[c].std() > 1e-12]
            dm = _demean_twoway(sub, ["_dep"] + active)
            y = dm["_dep"].to_numpy()
            X = dm[active].to_numpy()
            b, se_dk, se_cl = _ols_with_dk_and_cluster(
                y, X, sub["iso3"].to_numpy(), sub["year"].to_numpy(dtype=int), bandwidth=3
            )
            j = active.index("afg_tax_total_imp")
            t_dk = b[j] / max(se_dk[j], 1e-9)
            rows[label] = {
                "n_obs": int(len(sub)),
                "beta": float(b[j]),
                "se_dk": float(se_dk[j]),
                "se_cl": float(se_cl[j]),
                "p_dk": float(2.0 * stats.norm.sf(abs(t_dk))),
            }
        # Also test uncontrolled cum_t7_to_t4
        tmp = base.copy()
        tmp["_dep"] = sc * (g[col].shift(4) - g[col].shift(7))
        sub = tmp[tmp["year"].between(1978, 2014)][["iso3", "year", "_dep", "afg_tax_total_imp", "afg_spend_total_imp"]].dropna()
        dm = _demean_twoway(sub, ["_dep", "afg_tax_total_imp", "afg_spend_total_imp"])
        b0, se0_dk, se0_cl = _ols_with_dk_and_cluster(
            dm["_dep"].to_numpy(), dm[["afg_tax_total_imp", "afg_spend_total_imp"]].to_numpy(),
            sub["iso3"].to_numpy(), sub["year"].to_numpy(dtype=int), bandwidth=3,
        )
        rows["uncontrolled_cum_t7_to_t4"] = {
            "n_obs": int(len(sub)),
            "beta": float(b0[0]),
            "se_dk": float(se0_dk[0]),
            "se_cl": float(se0_cl[0]),
            "p_dk": float(2.0 * stats.norm.sf(abs(b0[0] / max(se0_dk[0], 1e-9)))),
        }
        out[nm] = rows
    return out


def run_extended_instrument_narratives(
    df: pd.DataFrame,
    raw_dir: Path,
    base_ctrls: list[str],
    *,
    us_df: pd.DataFrame | None = None,
    beta: float = 0.96,
    g0: float = 0.015,
    seed: int = 2026,
) -> dict[str, Any]:
    """Direct legislative narrative tax-instrument analyses & expanded 1981-2014 OECD CIT rate-vs-base:

    1. OECD AFG CIT rate-vs-base expanded from 2001-2014 (n=52, 13 rate) to 1981-2014 (n=130, 41 rate)
       via Tax Foundation + OECD harmonized historical statutory CIT rates (r=0.9967 overlap),
       plus strict same-sign classification (n=24) and threshold sensitivity (0.25, 0.50, 1.00 pp).
    2. Mertens & Ravn (2013, AER) U.S. quarterly (1950Q1-2006Q4) narrative personal (m_PI) vs.
       corporate (m_CI) tax shocks on average rates (APITR, ACITR), explicit tax bases (PITB, CITB),
       real GDP, and implied own real revenue + direct D_T.
    3. Mertens & Montiel Olea (2018, QJE) U.S. annual (1946-2012) direct legislative narrative
       marginal-rate (shock_ii_liab_marg) vs. non-marginal/base (shock_ii_liab_other) liability shocks.
    """
    out: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Expanded 1981-2014 OECD CIT statutory rate vs. base broadening
    # ------------------------------------------------------------------
    if "stat_cit_rate_hist" in df.columns:
        d = df.sort_values(["iso3", "year"]).copy()
        d["d_cit_hist"] = d.groupby("iso3", sort=False)["stat_cit_rate_hist"].diff()
        cit_exp: dict[str, Any] = {}
        for mode, thr, same_sign in [
            ("thr_025_all", 0.25, False),
            ("thr_050_all", 0.50, False),
            ("thr_100_all", 1.00, False),
            ("thr_025_same_sign", 0.25, True),
        ]:
            sh = d["afg_tax_corporate_imp"]
            dc = d["d_cit_hist"]
            is_nz = sh.abs() > 1e-6
            has_dc = dc.notna()
            if same_sign:
                is_rate = is_nz & has_dc & (dc.abs() >= thr) & (np.sign(dc) == np.sign(sh))
            else:
                is_rate = is_nz & has_dc & (dc.abs() >= thr)
            is_base = is_nz & has_dc & (~is_rate)
            tmp = d.copy()
            tmp["_cit_rate"] = np.where(is_rate, sh, 0.0)
            tmp["_cit_base"] = np.where(is_base, sh, 0.0)
            tmp.loc[is_nz & (~has_dc), ["_cit_rate", "_cit_base"]] = np.nan
            in_w = tmp["year"].between(1981, 2014)
            n_rate = int((in_w & is_rate).sum())
            n_base = int((in_w & is_base).sum())
            other_shocks = [
                "afg_tax_personal_imp", "afg_tax_goods_imp",
                "afg_tax_property_imp", "afg_spend_total_imp",
            ]
            block: dict[str, Any] = {"n_rate": n_rate, "n_base": n_base, "outcomes": {}}
            for ocol, osc, onm in [("tax_cit", 1.0, "own_cit_gdp"), ("log_y_pc", 100.0, "gdp_pc"), ("log_rev_pc", 100.0, "real_rev_pc")]:
                h_rows = []
                for h in [0, 1, 2, 3, 4, 5]:
                    g = tmp.groupby("iso3", sort=False)
                    t2 = tmp.copy()
                    t2["_dep"] = osc * (g[ocol].shift(-h) - g[ocol].shift(1))
                    t2["_out_year"] = t2["year"] + h
                    t2["_brk_irl"] = g["irl_2015_level"].shift(-h) - g["irl_2015_level"].shift(1)
                    t2["_brk_deu"] = g["deu_1991_level"].shift(-h) - g["deu_1991_level"].shift(1)
                    regs = ["_cit_rate", "_cit_base"] + other_shocks + base_ctrls + ["_brk_irl", "_brk_deu"]
                    sub = t2[t2["year"].between(1981, 2014) & (t2["_out_year"] <= 2019)][["iso3", "year", "_dep"] + regs].dropna()
                    active = [c for c in regs if sub[c].std() > 1e-12]
                    if "_cit_rate" not in active or "_cit_base" not in active:
                        continue
                    dm = _demean_twoway(sub, ["_dep"] + active)
                    yv = dm["_dep"].to_numpy()
                    Xm = dm[active].to_numpy()
                    b, se_dk, se_cl = _ols_with_dk_and_cluster(
                        yv, Xm, sub["iso3"].to_numpy(), sub["year"].to_numpy(dtype=int), bandwidth=h + 1
                    )
                    ir, ib = active.index("_cit_rate"), active.index("_cit_base")
                    # Exact DK variance for difference (base - rate)
                    XtX_inv = np.linalg.pinv(Xm.T @ Xm, rcond=1e-10)
                    res_v = yv - Xm @ b
                    S = Xm * res_v[:, None]
                    ut = np.sort(np.unique(sub["year"].to_numpy(dtype=int)))
                    tm = {int(tv): k for k, tv in enumerate(ut)}
                    ht = np.zeros((len(ut), Xm.shape[1]))
                    for ri, tv in enumerate(sub["year"].to_numpy(dtype=int)):
                        ht[tm[int(tv)]] += S[ri]
                    om = ht.T @ ht
                    for lag in range(1, min(h + 2, len(ut))):
                        wl = 1.0 - lag / (h + 2.0)
                        gl = ht[lag:].T @ ht[:-lag]
                        om += wl * (gl + gl.T)
                    V_dk = (len(yv) / max(len(yv) - Xm.shape[1], 1)) * (XtX_inv @ om @ XtX_inv)
                    diff = float(b[ib] - b[ir])
                    v_diff = float(V_dk[ib, ib] + V_dk[ir, ir] - 2.0 * V_dk[ib, ir])
                    se_diff = float(np.sqrt(max(v_diff, 1e-12)))
                    p_diff = float(2.0 * stats.norm.sf(abs(diff / se_diff)))
                    # Also Webb wild-cluster p-value for difference in main spec
                    p_diff_webb = None
                    if mode == "thr_025_all" and h in (1, 3, 5):
                        w_d = Xm @ (XtX_inv[:, ib] - XtX_inv[:, ir])
                        infl_d = w_d * res_v * np.sqrt(len(yv) / max(len(yv) - Xm.shape[1], 1))
                        ents = sub["iso3"].to_numpy()
                        uc = np.unique(ents)
                        G_c = len(uc)
                        cs_d = np.array([infl_d[ents == c].sum() for c in uc])
                        se_d_cl = float(np.sqrt((G_c / max(G_c - 1.0, 1.0)) * np.sum(cs_d ** 2)))
                        wb = webb_wild_cluster_pvalue(diff, se_d_cl, ents, infl_d, n_boot=1999, seed=seed + 700 + h)
                        p_diff_webb = wb["p_webb_wcr"]
                    h_rows.append({
                        "h": int(h), "n_obs": int(len(sub)),
                        "rate_beta": float(b[ir]), "rate_se_dk": float(se_dk[ir]), "rate_se_cl": float(se_cl[ir]),
                        "base_beta": float(b[ib]), "base_se_dk": float(se_dk[ib]), "base_se_cl": float(se_cl[ib]),
                        "diff_base_minus_rate": diff, "se_diff_dk": se_diff, "p_diff_dk": p_diff,
                        "p_diff_webb": p_diff_webb,
                    })
                block["outcomes"][onm] = h_rows
            cit_exp[mode] = block
        # Verify overlap correlation between OECD & Tax Foundation
        ov = d[d["year"].between(2000, 2022)][["stat_cit_rate", "stat_cit_rate_tf"]].dropna()
        ad = (ov["stat_cit_rate"] - ov["stat_cit_rate_tf"]).abs()
        out["oecd_cit_hist_1981_2014"] = {
            "window": [1981, 2014],
            "oecd_tf_overlap": {
                "n_obs": int(len(ov)),
                "corr": float(ov["stat_cit_rate"].corr(ov["stat_cit_rate_tf"])),
                "median_abs_diff_pp": float(ad.median()),
                "p95_abs_diff_pp": float(ad.quantile(0.95)),
            },
            "specs": cit_exp,
        }

    # ------------------------------------------------------------------
    # 2. Mertens & Ravn (2013, AER) U.S. quarterly PIT vs CIT (1950-2006)
    # ------------------------------------------------------------------
    mr_path = raw_dir / "mr2013_us_pcit.csv"
    if mr_path.exists():
        mr = pd.read_csv(mr_path)
        mr["date"] = pd.to_datetime(mr["date"])
        mr["t_idx"] = np.arange(len(mr))
        # APITR, ACITR are average tax rates (shares); PITB, CITB, RGDP are log real per-capita levels!
        mr["log_pit_rev"] = np.log(np.clip(mr["APITR"], 1e-4, None)) + mr["PITB"]
        mr["log_cit_rev"] = np.log(np.clip(mr["ACITR"], 1e-4, None)) + mr["CITB"]
        mr["apitr_pct"] = 100.0 * mr["APITR"]
        mr["acitr_pct"] = 100.0 * mr["ACITR"]
        mr["d_rgdp"] = mr["RGDP"].diff()
        for lag in [1, 2, 3, 4]:
            mr[f"d_rgdp_l{lag}"] = mr["d_rgdp"].shift(lag)
            mr[f"m_PI_l{lag}"] = mr["m_PI"].shift(lag)
            mr[f"m_CI_l{lag}"] = mr["m_CI"].shift(lag)
        mr_ctrls = [f"d_rgdp_l{k}" for k in [1, 2, 3, 4]] + [f"m_PI_l{k}" for k in [1, 2]] + [f"m_CI_l{k}" for k in [1, 2]]
        # Quarterly horizons mapped to years 0, 1, 2, 3, 4, 5 (q = 0, 4, 8, 12, 16, 20)
        q_hs = [0, 4, 8, 12, 16, 20]
        mr_out: dict[str, Any] = {
            "n_quarters": int(len(mr)),
            "n_nz_m_PI": int((mr["m_PI"].abs() > 1e-9).sum()),
            "n_nz_m_CI": int((mr["m_CI"].abs() > 1e-9).sum()),
            "irfs": {},
            "direct_D_T": {},
        }
        # Normalize response per +1 pp narrative average-rate shock (m_PI, m_CI are in percentage points!)
        for shock_nm, label_s, own_rate, own_base, own_rev in [
            ("m_PI", "pit", "apitr_pct", "PITB", "log_pit_rev"),
            ("m_CI", "cit", "acitr_pct", "CITB", "log_cit_rev"),
        ]:
            other_s = "m_CI" if shock_nm == "m_PI" else "m_PI"
            res_s: dict[str, list[dict[str, Any]]] = {}
            for ocol, osc, onm in [
                ("RGDP", 100.0, "rgdp_pct"),
                (own_rate, 1.0, "own_avg_rate_pp"),
                (own_base, 100.0, "own_base_pct"),
                (own_rev, 100.0, "own_rev_pct"),
            ]:
                rows = []
                for qh in q_hs:
                    tmp = mr.copy()
                    tmp["_dep"] = osc * (tmp[ocol].shift(-qh) - tmp[ocol].shift(1))
                    cols = ["t_idx", "_dep", shock_nm, other_s] + mr_ctrls
                    sub = tmp[cols].dropna()
                    X = np.column_stack([np.ones(len(sub)), sub[[shock_nm, other_s] + mr_ctrls].to_numpy()])
                    y = sub["_dep"].to_numpy()
                    b, se_nw, _ = _ols_with_dk_and_cluster(
                        y, X, np.zeros(len(sub), dtype=int), sub["t_idx"].to_numpy(dtype=int), bandwidth=max(qh + 1, 4)
                    )
                    rows.append({
                        "quarter_h": int(qh), "year_h": float(qh / 4.0), "n_obs": int(len(sub)),
                        "beta": float(b[1]), "se_nw": float(se_nw[1]),
                        "p_nw": float(2.0 * stats.t.sf(abs(b[1] / max(se_nw[1], 1e-9)), df=len(sub) - X.shape[1])),
                    })
                res_s[onm] = rows
            mr_out["irfs"][label_s] = res_s

            # Direct empirical discounted own-revenue D_T (annualized quarter weights beta_q = (beta*e^{g0})^{1/4})
            bq = (beta * np.exp(g0)) ** 0.25
            dt_s = {}
            for Ty in [1, 3, 5]:
                Q_end = 4 * Ty
                wq = bq ** np.arange(Q_end + 1, dtype=float)
                dep = np.zeros(len(mr))
                ok = np.ones(len(mr), dtype=bool)
                for qh in range(Q_end + 1):
                    sh = 100.0 * (mr[own_rev].shift(-qh) - mr[own_rev].shift(1))
                    ok &= sh.notna().to_numpy()
                    dep += wq[qh] * sh.fillna(0.0).to_numpy()
                tmp = mr.copy()
                tmp["_dep"] = np.where(ok, dep / np.sum(wq), np.nan)  # average discounted % rev change
                sub = tmp[["t_idx", "_dep", shock_nm, other_s] + mr_ctrls].dropna()
                X = np.column_stack([np.ones(len(sub)), sub[[shock_nm, other_s] + mr_ctrls].to_numpy()])
                y = sub["_dep"].to_numpy()
                b, se_nw, _ = _ols_with_dk_and_cluster(
                    y, X, np.zeros(len(sub), dtype=int), sub["t_idx"].to_numpy(dtype=int), bandwidth=Q_end + 2
                )
                da = float(b[1])
                sa = float(max(se_nw[1], 1e-4))
                pp = float(stats.norm.cdf(da / sa))
                dt_s[str(Ty)] = {
                    "T_years": int(Ty), "n_obs": int(len(sub)),
                    "D_avg_own_rev_pct_per_1pp_rate": da, "se_nw": sa,
                    "prob_pos": pp,
                    "zone_80": "certified_positive" if pp >= 0.80 else ("certified_negative" if pp <= 0.20 else "insufficient_evidence"),
                }
            mr_out["direct_D_T"][label_s] = dt_s
        out["mertens_ravn_2013_us"] = mr_out

    # ------------------------------------------------------------------
    # 3. Mertens & Montiel Olea (2018, QJE) direct legislative marginal-rate vs. base (1946-2012)
    # ------------------------------------------------------------------
    mmo_path = raw_dir / "mmo2018_us_mtr.csv"
    if mmo_path.exists():
        mmo = pd.read_csv(mmo_path).sort_values("year").copy()
        # Standardize narrative liability shocks (in % of lagged personal tax liability / GDP units -> report per +1 SD & per +1 unit)
        mmo["s_marg"] = mmo["shock_ii_liab_marg"].fillna(0.0)
        mmo["s_other"] = mmo["shock_ii_liab_other"].fillna(0.0)
        # Scale nominal-$B liability shocks by lagged U.S. nominal GDP (exact % of GDP!) so late-sample inflation does not dominate!
        if us_df is not None and "us_ngdp" in us_df.columns:
            ng = us_df[["year", "us_ngdp"]].dropna().sort_values("year").copy()
            ng["us_ngdp_l1"] = ng["us_ngdp"].shift(1).fillna(ng["us_ngdp"])
            mmo = mmo.merge(ng[["year", "us_ngdp_l1"]], on="year", how="left")
            mmo["s_marg_gdp"] = 100.0 * mmo["s_marg"] / mmo["us_ngdp_l1"].where(mmo["us_ngdp_l1"] > 0)
            mmo["s_other_gdp"] = 100.0 * mmo["s_other"] / mmo["us_ngdp_l1"].where(mmo["us_ngdp_l1"] > 0)
            mmo["s_marg_gdp"] = mmo["s_marg_gdp"].fillna(0.0)
            mmo["s_other_gdp"] = mmo["s_other_gdp"].fillna(0.0)
            mmo["s_marg_gdp_l1"] = mmo["s_marg_gdp"].shift(1)
            mmo["s_other_gdp_l1"] = mmo["s_other_gdp"].shift(1)
            use_gdp_scale = True
        else:
            use_gdp_scale = False

        mmo["log_rev_approx"] = mmo["ctrl_log_avtax"] + mmo["ctrl_log_rgdp"]
        mmo["amtr_pct"] = 100.0 * mmo["amtr_all_br2011"]
        mmo["d_y_l1"] = mmo["ctrl_log_rgdp"].diff().shift(1)
        mmo["d_y_l2"] = mmo["ctrl_log_rgdp"].diff().shift(2)
        sc_m_col = "s_marg_gdp" if use_gdp_scale else "s_marg"
        sc_o_col = "s_other_gdp" if use_gdp_scale else "s_other"
        mmo["s_marg_l1"] = mmo[sc_m_col].shift(1)
        mmo["s_other_l1"] = mmo[sc_o_col].shift(1)
        ctrls_m = ["d_y_l1", "d_y_l2", "s_marg_l1", "s_other_l1"]

        mmo_out: dict[str, Any] = {
            "years": [int(mmo["year"].min()), int(mmo["year"].max())],
            "units": "pct_of_lagged_nominal_gdp" if use_gdp_scale else "nominal_usd_bn",
            "n_nz_marg": int((mmo["s_marg"].abs() > 1e-9).sum()),
            "n_nz_other_base": int((mmo["s_other"].abs() > 1e-9).sum()),
            "mean_abs_nz_marg_pct_gdp": float(mmo.loc[mmo["s_marg"].abs() > 1e-9, sc_m_col].abs().mean()),
            "mean_abs_nz_other_pct_gdp": float(mmo.loc[mmo["s_other"].abs() > 1e-9, sc_o_col].abs().mean()),
            "irfs_per_1pp_gdp": {},
        }
        for ocol, osc, onm in [
            ("amtr_pct", 1.0, "amtr_pp"),
            ("linc_all", 100.0, "taxable_income_all_pct"),
            ("linc_top_1", 100.0, "taxable_income_top1_pct"),
            ("ctrl_log_rgdp", 100.0, "rgdp_pct"),
            ("log_rev_approx", 100.0, "approx_real_rev_pct"),
        ]:
            rows = []
            for h in [0, 1, 2, 3, 4, 5]:
                tmp = mmo.copy()
                tmp["_dep"] = osc * (tmp[ocol].shift(-h) - tmp[ocol].shift(1))
                sub = tmp[["year", "_dep", sc_m_col, sc_o_col] + ctrls_m].dropna()
                if len(sub) < 25:
                    continue
                X = np.column_stack([np.ones(len(sub)), sub[[sc_m_col, sc_o_col] + ctrls_m].to_numpy()])
                y = sub["_dep"].to_numpy()
                b, se_nw, _ = _ols_with_dk_and_cluster(
                    y, X, np.zeros(len(sub), dtype=int), sub["year"].to_numpy(dtype=int), bandwidth=h + 1
                )
                rows.append({
                    "h": int(h), "n_obs": int(len(sub)),
                    "marg_beta": float(b[1]), "marg_se": float(se_nw[1]),
                    "other_base_beta": float(b[2]), "other_base_se": float(se_nw[2]),
                })
            mmo_out["irfs_per_1pp_gdp"][onm] = rows
        # Direct empirical discounted approx real revenue D_T per +1% GDP shock
        disc_m = (beta * np.exp(g0)) ** np.arange(6, dtype=float)
        dt_m = {}
        for Ty in [1, 3, 5]:
            wm = disc_m[: Ty + 1]
            dep = np.zeros(len(mmo))
            ok = np.ones(len(mmo), dtype=bool)
            for h in range(Ty + 1):
                sh = 100.0 * (mmo["log_rev_approx"].shift(-h) - mmo["log_rev_approx"].shift(1))
                ok &= sh.notna().to_numpy()
                dep += wm[h] * sh.fillna(0.0).to_numpy()
            tmp = mmo.copy()
            tmp["_dep"] = np.where(ok, dep / np.sum(wm), np.nan)
            sub = tmp[["year", "_dep", sc_m_col, sc_o_col] + ctrls_m].dropna()
            X = np.column_stack([np.ones(len(sub)), sub[[sc_m_col, sc_o_col] + ctrls_m].to_numpy()])
            y = sub["_dep"].to_numpy()
            b, se_nw, _ = _ols_with_dk_and_cluster(
                y, X, np.zeros(len(sub), dtype=int), sub["year"].to_numpy(dtype=int), bandwidth=Ty + 1
            )
            dt_m[str(Ty)] = {
                "marg_avg_rev_pct": float(b[1]), "marg_se": float(se_nw[1]),
                "marg_prob_pos": float(stats.norm.cdf(b[1] / max(se_nw[1], 1e-4))),
                "other_base_avg_rev_pct": float(b[2]), "other_base_se": float(se_nw[2]),
                "other_base_prob_pos": float(stats.norm.cdf(b[2] / max(se_nw[2], 1e-4))),
            }
        mmo_out["direct_D_T_avg_pct"] = dt_m
        out["mertens_montiel_olea_2018_us"] = mmo_out

    return out


def compute_joint_cross_instrument_covariance(
    df: pd.DataFrame,
    aug_ctrls: list[str],
    *,
    horizons: list[int] | None = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Full 108x108 joint cross-instrument, cross-outcome, cross-horizon covariance matrix!

    Stacks exact OLS influence vectors for ALL FOUR legislated instruments
      [PIT, CIT, Goods/VAT, Property] x [gdp_pc, tax_gdp, real_rev_pc] x 9 horizons
    estimated jointly in the same fiscal-package regression, then applies:
      (a) Year-level Bartlett HAC + Ledoit-Wolf shrinkage correlation matrix (108x108),
      (b) Synchronized country-cluster Webb 6-point bootstrap (1,000 draws) for portfolio checks.
    """
    if horizons is None:
        horizons = [0, 1, 2, 3, 4, 5, 6, 8, 10]
    inst_cols = [
        ("afg_tax_personal_imp", "pit"),
        ("afg_tax_corporate_imp", "cit"),
        ("afg_tax_goods_imp", "goods"),
        ("afg_tax_property_imp", "property"),
    ]
    all_shocks = [c for c, _ in inst_cols] + ["afg_spend_total_imp"]
    outcomes = [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("tax_total", 1.0, "tax_gdp"),
        ("log_rev_pc", 100.0, "real_rev_pc"),
    ]
    all_yrs = sorted(df[df["year"].between(1978, 2014)]["year"].unique().tolist())
    T_y = len(all_yrs)
    ymap = {int(y): i for i, y in enumerate(all_yrs)}
    all_ents = sorted(df["iso3"].unique().tolist())
    G = len(all_ents)
    emap = {str(e): i for i, e in enumerate(all_ents)}

    # Ordering: instrument -> outcome -> horizon (4 * 3 * H = 108)
    base = df.sort_values(["iso3", "year"]).copy()
    g = base.groupby("iso3", sort=False)

    # Cache regression per (outcome, h) once!
    reg_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for ocol, osc, onm in outcomes:
        for h in horizons:
            tmp = base.copy()
            tmp["_dep"] = osc * (g[ocol].shift(-h) - g[ocol].shift(1))
            tmp["_out_year"] = tmp["year"] + h
            tmp["_brk_irl"] = g["irl_2015_level"].shift(-h) - g["irl_2015_level"].shift(1)
            tmp["_brk_deu"] = g["deu_1991_level"].shift(-h) - g["deu_1991_level"].shift(1)
            regs = all_shocks + [c for c in aug_ctrls if c in tmp.columns and c not in all_shocks] + ["_brk_irl", "_brk_deu"]
            sub = tmp[tmp["year"].between(1978, 2014) & (tmp["_out_year"] <= 2019)][["iso3", "year", "_dep"] + regs].dropna()
            active = [c for c in regs if sub[c].std() > 1e-12]
            dm = _demean_twoway(sub, ["_dep"] + active)
            yv = dm["_dep"].to_numpy()
            Xm = dm[active].to_numpy()
            b, se_dk, se_cl = _ols_with_dk_and_cluster(
                yv, Xm, sub["iso3"].to_numpy(), sub["year"].to_numpy(dtype=int), bandwidth=max(h + 1, 2)
            )
            XtX_inv = np.linalg.pinv(Xm.T @ Xm, rcond=1e-10)
            resid = yv - Xm @ b
            dof = np.sqrt(len(yv) / max(len(yv) - Xm.shape[1], 1))
            reg_cache[(onm, h)] = {
                "active": active, "b": b, "se_dk": se_dk, "se_cl": se_cl,
                "Xm": Xm, "XtX_inv": XtX_inv, "resid": resid, "dof": dof,
                "ent": sub["iso3"].to_numpy(), "yrs": sub["year"].to_numpy(dtype=int),
            }

    labels, betas, se_cons_list = [], [], []
    psi_t_cols, psi_e_cols = [], []
    for scol, snm in inst_cols:
        for _, _, onm in outcomes:
            for h in horizons:
                rc = reg_cache[(onm, h)]
                j = rc["active"].index(scol)
                infl = (rc["Xm"] @ rc["XtX_inv"][:, j]) * rc["resid"] * rc["dof"]
                vt = np.zeros(T_y)
                for yv, iv in zip(rc["yrs"], infl):
                    vt[ymap[int(yv)]] += iv
                ve = np.zeros(G)
                for ev, iv in zip(rc["ent"], infl):
                    ve[emap[str(ev)]] += iv
                labels.append(f"{snm}_{onm}_h{h}")
                betas.append(float(rc["b"][j]))
                se_cons_list.append(float(max(rc["se_dk"][j], rc["se_cl"][j], 1e-3)))
                psi_t_cols.append(vt)
                psi_e_cols.append(ve)

    Psi_t = np.column_stack(psi_t_cols)  # (T_y, 108)
    Psi_e = np.column_stack(psi_e_cols)  # (G, 108)
    p = Psi_t.shape[1]

    # Bartlett HAC joint correlation + Ledoit-Wolf shrinkage
    L_hac = min(4, T_y - 1)
    C_hac = Psi_t.T @ Psi_t
    for lag in range(1, L_hac + 1):
        wl = 1.0 - lag / (L_hac + 1.0)
        gl = Psi_t[lag:].T @ Psi_t[:-lag]
        C_hac += wl * (gl + gl.T)
    _, delta_lw = _ledoit_wolf_corr_shrinkage(Psi_t, min_shrink=0.15, max_shrink=0.75)
    sd_h = np.sqrt(np.maximum(np.diag(C_hac), 1e-12))
    R_hac = 0.5 * (C_hac / np.outer(sd_h, sd_h) + (C_hac / np.outer(sd_h, sd_h)).T)
    R_emp = (1.0 - delta_lw) * R_hac + delta_lw * np.eye(p)
    eigv, eigu = np.linalg.eigh(R_emp)
    eigv = np.maximum(eigv, 0.05)
    R_pd = (eigu * eigv) @ eigu.T
    d_pd = np.sqrt(np.diag(R_pd))
    R_pd = 0.5 * (R_pd / np.outer(d_pd, d_pd) + (R_pd / np.outer(d_pd, d_pd)).T)
    se_arr = np.asarray(se_cons_list, dtype=float)
    cov_108 = (se_arr[:, None] * se_arr[None, :]) * R_pd

    # Diagnostics on cross-instrument correlation blocks (GDP & revenue same-horizon pairs)
    H = len(horizons)
    blk = 3 * H
    pair_corrs: dict[str, float] = {}
    for i1, (_, n1) in enumerate(inst_cols):
        for i2, (_, n2) in enumerate(inst_cols):
            if i2 <= i1:
                continue
            sub_r = R_pd[i1 * blk: (i1 + 1) * blk, i2 * blk: (i2 + 1) * blk]
            pair_corrs[f"{n1}__{n2}_mean_abs_r"] = float(np.mean(np.abs(sub_r)))
            # Raw unshrunk same-horizon GDP correlation
            g_r = np.diag(R_hac[i1 * blk: i1 * blk + H, i2 * blk: i2 * blk + H])
            pair_corrs[f"{n1}__{n2}_gdp_mean_r_raw"] = float(np.mean(g_r))

    # Also compute direct-vs-indirect synchronized covariance (same regression!)
    # Synchronized Webb wild-cluster bootstrap cross-instrument empirical covariance (108x108)
    rng = np.random.default_rng(seed)
    W_b = rng.choice(WEBB_WEIGHTS, size=(n_boot, G))
    scale_g = np.sqrt(G / max(G - 1.0, 1.0))
    boot_e = (W_b @ Psi_e) * scale_g  # (n_boot, 108)
    cov_webb_raw = np.cov(boot_e, rowvar=False)

    return {
        "dim": int(p),
        "instruments": [nm for _, nm in inst_cols],
        "outcomes": [onm for _, _, onm in outcomes],
        "horizons": [int(h) for h in horizons],
        "labels": labels,
        "beta": betas,
        "se_cons": se_cons_list,
        "lw_shrinkage_delta": float(delta_lw),
        "corr_cond_number": float(np.linalg.cond(R_pd)),
        "pair_corrs": pair_corrs,
        "cov_matrix": cov_108.tolist(),
        "psi_e": Psi_e.tolist(),
        "webb_mean_se_ratio": float(np.mean(np.sqrt(np.maximum(np.diag(cov_webb_raw), 1e-12)) / se_arr)),
    }


def run_webb_headline_audit(
    df: pd.DataFrame,
    aug_ctrls: list[str],
    *,
    n_boot: int = 1999,
    seed: int = 2026,
) -> dict[str, Any]:
    """Webb (2023) 6-point wild-cluster bootstrap p-values and 90% CIs for headline & VAT LPs."""
    out: dict[str, Any] = {}
    targets = [
        ("gdp_pc", "log_y_pc", 100.0, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp"),
        ("tax_gdp", "tax_total", 1.0, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp"),
        ("real_rev_pc", "log_rev_pc", 100.0, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp"),
        ("rd_gdp", "rd_pct_gdp", 1.0, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp"),
        ("berd_gdp", "rd_berd", 1.0, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp"),
        ("indirect_gdp", "log_y_pc", 100.0, ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"], "afg_tax_indirect_imp"),
        ("indirect_rev", "log_rev_pc", 100.0, ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"], "afg_tax_indirect_imp"),
        ("direct_gdp", "log_y_pc", 100.0, ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"], "afg_tax_direct_imp"),
        ("direct_rev", "log_rev_pc", 100.0, ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"], "afg_tax_direct_imp"),
    ]
    for idx, (tag, col, sc, scols, tsh) in enumerate(targets):
        rows = {}
        for h in [0, 1, 3, 5, 8, 10]:
            f = _fit_panel_lp_single(df, col, scols, tsh, h, sc, aug_ctrls)
            if f is None:
                continue
            wb = webb_wild_cluster_pvalue(
                f["beta"], f["se_cl"], f["ent"], f["infl"], f["infl_r"],
                n_boot=n_boot, seed=seed + idx * 100 + h,
            )
            rows[str(h)] = {
                "beta": f["beta"], "se_dk": f["se_dk"], "se_cl": f["se_cl"],
                **wb,
            }
        out[tag] = rows
    return out


def run_all_econometric_audits(
    df: pd.DataFrame,
    us_df: pd.DataFrame,
    raw_dir: Path,
    aug_ctrls: list[str],
    base_ctrls: list[str],
    unantic_ctrls: list[str],
    imf_ctrls: list[str],
) -> dict[str, Any]:
    """Master entry point for all v3 foundational econometric audits & Tier-1 certification."""
    # 1. Causal LP on real effective debt interest rate & real long-term bond yield
    df_r = df.copy()
    df_r["real_debt_rate"] = df_r["implicit_debt_rate"] * 100.0 - df_r["wb_inflation_cpi"]
    df_r["real_long_rate"] = df_r["afg_long_rate"] - df_r["wb_inflation_cpi"]
    causal_rates = {
        "real_debt_rate_lp": run_panel_lp(
            df_r, "real_debt_rate", ["afg_tax_total_imp", "afg_spend_total_imp"],
            horizons=[0, 1, 2, 3, 5, 8, 10], scale=1.0, control_cols=aug_ctrls, outcome_year_max=2019,
        ),
        "real_long_rate_lp": run_panel_lp(
            df_r, "real_long_rate", ["afg_tax_total_imp", "afg_spend_total_imp"],
            horizons=[0, 1, 2, 3, 5, 8, 10], scale=1.0, control_cols=aug_ctrls, outcome_year_max=2019,
        ),
    }

    # 2. Jordà & Taylor (2016) IPWRA propensity-score LP
    ipwra = run_jorda_taylor_ipwra_lp(df, aug_ctrls)

    # 3. Direct empirical fiscal-capacity certification D_T (Tier 1) across specifications & instruments
    gran_shocks = [
        "afg_tax_personal_imp", "afg_tax_corporate_imp",
        "afg_tax_goods_imp", "afg_tax_property_imp", "afg_spend_total_imp",
    ]
    direct_D_T: dict[str, Any] = {
        "afg_aug": _compute_panel_D_T(df, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", aug_ctrls, seed=101),
        "afg_base": _compute_panel_D_T(df, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", base_ctrls, seed=102),
        "afg_unantic": _compute_panel_D_T(df, ["afg_tax_total_u", "afg_spend_total_u"], "afg_tax_total_u", unantic_ctrls, seed=103),
        "afg_ipwra": ipwra["direct_D_T"],
        "us_rr": compute_us_rr_direct_D_T(us_df),
        "inst_direct": _compute_panel_D_T(df, ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"], "afg_tax_direct_imp", aug_ctrls, seed=201),
        "inst_indirect": _compute_panel_D_T(df, ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"], "afg_tax_indirect_imp", aug_ctrls, seed=202),
        "inst_pit": _compute_panel_D_T(df, gran_shocks, "afg_tax_personal_imp", aug_ctrls, seed=203),
        "inst_cit": _compute_panel_D_T(df, gran_shocks, "afg_tax_corporate_imp", aug_ctrls, seed=204),
        "inst_goods": _compute_panel_D_T(df, gran_shocks, "afg_tax_goods_imp", aug_ctrls, seed=205),
        "inst_property": _compute_panel_D_T(df, gran_shocks, "afg_tax_property_imp", aug_ctrls, seed=206),
    }
    if "ext_tax_shock" in df.columns:
        direct_D_T["imf_ext"] = _compute_panel_D_T(
            df, ["ext_tax_shock", "ext_spend_shock"], "ext_tax_shock", imf_ctrls,
            shock_year_min=1978, shock_year_max=2019, outcome_year_max=2019, seed=104,
        )

    # Multi-spec Tier-1 empirical certification bounds (pooled across 5 OECD specs: afg_aug, afg_base, afg_unantic, imf_ext, afg_ipwra)
    oecd_t1_keys = [k for k in ["afg_aug", "afg_base", "afg_unantic", "imf_ext", "afg_ipwra"] if k in direct_D_T]
    wide_t1_keys = oecd_t1_keys + ["us_rr"]
    tier1_bounds: dict[str, Any] = {}
    for T in ["1", "3", "5", "8", "10"]:
        p_oecd_norm = [direct_D_T[k][T]["prob_pos_norm"] for k in oecd_t1_keys]
        p_oecd_webb = [direct_D_T[k][T]["prob_pos_webb"] for k in oecd_t1_keys]
        p_wide = p_oecd_norm + [direct_D_T["us_rr"][T]["prob_pos"]]
        d_oecd = [direct_D_T[k][T]["D_cum_pct_rev0"] for k in oecd_t1_keys]

        def _cls(lo: float, hi: float, a: float) -> str:
            if lo >= a:
                return "certified_positive"
            if (1.0 - hi) >= a:
                return "certified_negative"
            return "insufficient_evidence"

        tier1_bounds[T] = {
            "oecd_specs": oecd_t1_keys,
            "D_cum_range_oecd": [float(min(d_oecd)), float(max(d_oecd))],
            "prob_pos_oecd_norm_bounds": [float(min(p_oecd_norm)), float(max(p_oecd_norm))],
            "prob_pos_oecd_webb_bounds": [float(min(p_oecd_webb)), float(max(p_oecd_webb))],
            "prob_pos_wide_bounds": [float(min(p_wide)), float(max(p_wide))],
            "zone_oecd_80_norm": _cls(min(p_oecd_norm), max(p_oecd_norm), 0.80),
            "zone_oecd_90_norm": _cls(min(p_oecd_norm), max(p_oecd_norm), 0.90),
            "zone_oecd_80_webb": _cls(min(p_oecd_webb), max(p_oecd_webb), 0.80),
            "zone_oecd_90_webb": _cls(min(p_oecd_webb), max(p_oecd_webb), 0.90),
            "zone_wide_80": _cls(min(p_wide), max(p_wide), 0.80),
        }

    # 4. Country-level direct empirical D_{i,T}
    country_D_T = compute_country_direct_D_T(df)

    # 5. Weak-ID-robust Fieller (1954) 90% sets
    fieller = compute_fieller_laffer_audit(df, us_df, aug_ctrls, base_ctrls, unantic_ctrls, imf_ctrls)

    # 6. Non-mechanical pre-trend audit (zero overlap with lagged controls)
    nonmech_pretrends = compute_nonmechanical_pretrends(df)

    # 7. Webb (2023) 6-point wild-cluster bootstrap on headline + VAT LPs
    webb_headline = run_webb_headline_audit(df, aug_ctrls)

    # 8. Extended narrative instruments (1981-2014 CIT, Mertens-Ravn 2013, Mertens-Montiel Olea 2018)
    ext_narr = run_extended_instrument_narratives(df, raw_dir, base_ctrls, us_df=us_df)

    # 9. Full 108x108 joint cross-instrument covariance (simultaneous package regression)
    joint_inst_108 = compute_joint_cross_instrument_covariance(df, aug_ctrls)

    return {
        "causal_interest_rates": causal_rates,
        "ipwra_jorda_taylor": ipwra,
        "direct_empirical_D_T": direct_D_T,
        "tier1_empirical_bounds": tier1_bounds,
        "country_direct_D_T": country_D_T,
        "fieller_laffer_sets": fieller,
        "nonmechanical_pretrends": nonmech_pretrends,
        "webb_wild_cluster_headline": webb_headline,
        "extended_instrument_narratives": ext_narr,
        "joint_cross_instrument_108": joint_inst_108,
    }
