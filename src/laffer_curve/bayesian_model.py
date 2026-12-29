"""Causally constrained hierarchical Bayesian memory-dependent dynamical model.

Implemented in JAX + NumPyro with multi-chain NUTS sampling and exact convergence
diagnostics (split R-hat, bulk ESS, divergence count).

Architecture (Modular / Control-Function Cut-Bayes, Christiano, Trabandt &
Walentin 2010; Plummer 2015; Bissiri, Holmes & Walker 2016):
  1. Observational panel block (16 OECD countries, 1972-2019, 3,072 factor-years):
     Identifies endogenous state-space propagation parameters (country drifts mu_i,
     global year shocks xi_t, autoregressive persistence phi_ar, conditional
     convergence lam_conv, debt overhang delta_d, innovation scales sigma_eps)
     while absorbing endogenous cyclical tax movements via an explicit
     endogeneity / automatic-stabilizer control block (psi_endog).
     - Restricting psi_endog = 0 yields the naive observational-only benchmark
       (obs_only_memory), exposing reverse-causality / balanced-budget bias.
  2. Causal narrative IRF block (AFG 2019 16-OECD narrative reforms, plus
     robustness to pre-trend-augmented controls, extended IMF 1978-2019 shocks,
     and U.S. Romer-Romer 1951-2007 shocks):
     Jointly conditions on the observational posterior for (phi_ar, lam_conv) and
     matches exact simulated impulse responses of the 4-factor memory-dependent
     dynamical system (K, A, H, L) to:
       (a) exogenous narrative tax shocks along the empirical first-stage
           tax-to-GDP pass-through path p_{0:10};
       (b) exogenous narrative public-investment spending shocks;
       (c) state-dependent initial-tax interaction LP-IRFs (identifying convex
           Harberger curvature gamma);
       (d) zero-sum country-level causal multiplier deviations at h = 5
           (hierarchical partial pooling over country covariates R&D, openness,
           debt, and random effects).
  3. Partial-pooling sensitivity between naive observational and modular causal
     estimates (confound prior precision / tempering weight).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
import numpyro
from numpyro.diagnostics import summary as numpyro_summary
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_median

from laffer_curve.data import CORE_16, COUNTRY_REGIME

DistortionKind = Literal["linear", "quadratic", "wedge"]
STATE_NAMES = ["capital_pc", "tfp", "human_capital", "hours_pc"]
STATE_COLS = ["log_k_pc", "log_tfp", "log_hc", "log_l_pc"]
DSTATE_COLS = ["d_log_k_pc", "d_log_tfp", "d_log_hc", "d_log_l_pc"]
TAU_REF = 0.36  # 36% of GDP reference point (approx. core-16 1978-2019 mean)


def jax_phi_tilde(tau: jnp.ndarray, kind: DistortionKind, gamma: jnp.ndarray | float) -> jnp.ndarray:
    """Normalized distortion potential in percentage-point units (dPhi/d(100*tau)|_{tau_0} = 1)."""
    if kind == "linear":
        return 100.0 * (tau - TAU_REF)
    if kind == "quadratic":
        num = (tau - TAU_REF) + 0.5 * gamma * (tau ** 2 - TAU_REF ** 2)
        den = 1.0 + gamma * TAU_REF
        return 100.0 * (num / den)
    if kind == "wedge":
        one_m_t = jnp.clip(1.0 - tau, 1e-4, 1.0)
        return -100.0 * (1.0 - TAU_REF) * jnp.log(one_m_t / (1.0 - TAU_REF))
    raise ValueError(f"Unknown kind: {kind}")


def _exp_memory_filter(d_input: jnp.ndarray, rho: jnp.ndarray) -> jnp.ndarray:
    """Compute m_t = rho * m_{t-1} + (1 - rho) * d_input_t via lower-triangular Toeplitz matmul."""
    T = d_input.shape[1]
    idx = jnp.arange(T)
    lag = idx[:, None] - idx[None, :]
    mask = lag >= 0
    lag_pos = jnp.where(mask, lag, 0)
    weights = jnp.where(
        mask[None, :, :],
        (1.0 - rho[:, None, None]) * (rho[:, None, None] ** lag_pos[None, :, :]),
        0.0,
    )
    return jnp.einsum("jts,ns->ntj", weights, d_input)


def simulate_factor_irf_jax(
    shock_path_pp: jnp.ndarray,
    phi_ar: jnp.ndarray,
    lam_conv: jnp.ndarray,
    theta_imp: jnp.ndarray,
    theta_mem: jnp.ndarray,
    theta_lvl: jnp.ndarray,
    rho: jnp.ndarray,
    use_memory: bool = True,
) -> jnp.ndarray:
    """Simulate exact cumulative log-factor response (%) for h = 0..H to a tax path (pp)."""
    d_shock = jnp.concatenate([shock_path_pp[:1], jnp.diff(shock_path_pp)])
    lvl_prev = jnp.concatenate([jnp.zeros(1), shock_path_pp[:-1]])

    def step(carry, inp):
        x_prev, dx_prev, m_prev = carry
        ds_t, s_prev = inp
        mem_term = theta_mem * m_prev if use_memory else jnp.zeros(4)
        dx_t = (
            phi_ar * dx_prev
            - lam_conv * x_prev
            - theta_imp * ds_t
            - mem_term
            - theta_lvl * s_prev
        )
        x_t = x_prev + dx_t
        m_t = rho * m_prev + (1.0 - rho) * ds_t if use_memory else m_prev
        return (x_t, dx_t, m_t), x_t

    init = (jnp.zeros(4), jnp.zeros(4), jnp.zeros(4))
    _, x_hist = lax.scan(step, init, (d_shock, lvl_prev))
    return x_hist  # (H+1, 4)


def _horizon_cov_matrix(se: np.ndarray, horizons: np.ndarray, corr_len: float = 2.5) -> np.ndarray:
    """Build positive-definite overlapping-horizon covariance matrix for LP-IRFs."""
    diff = np.abs(horizons[:, None] - horizons[None, :])
    R = 0.95 * np.exp(-diff / corr_len) + 0.05 * np.eye(len(horizons))
    se_safe = np.maximum(se, 1e-3)
    return (se_safe[:, None] * se_safe[None, :]) * R


@dataclass
class PanelTensors:
    countries: list[str]
    years: list[int]
    dx: np.ndarray            # (N, T, 4)
    dx_lag: np.ndarray        # (N, T, 4)
    x_gap_lag: np.ndarray     # (N, T, 4)
    tau: np.ndarray           # (N, T)
    tau_lag: np.ndarray       # (N, T)
    dg_inv: np.ndarray        # (N, T)
    g_inv_obs: np.ndarray     # (N, T)
    debt_lag: np.ndarray      # (N, T)
    flag_irl: np.ndarray      # (N, T)
    flag_deu: np.ndarray      # (N, T)
    alpha_i: np.ndarray       # (N,)
    cov_rd: np.ndarray        # (N,)
    cov_open: np.ndarray      # (N,)
    cov_debt: np.ndarray      # (N,)
    cov_prod: np.ndarray      # (N,)
    cov_pubinv: np.ndarray    # (N,)
    cov_pubinv_imputed: list[str]


def build_panel_tensors(
    core_df: pd.DataFrame,
    year_min: int = 1972,
    year_max: int = 2019,
    cov_stats_ref: dict[str, tuple[float, float]] | None = None,
) -> tuple[PanelTensors, dict[str, tuple[float, float]]]:
    """Convert balanced 16-country panel to numpy tensors (strictly no leakage beyond year_max)."""
    df = core_df[core_df["iso3"].isin(CORE_16)].sort_values(["iso3", "year"]).copy()
    countries = sorted(CORE_16)

    for sc in STATE_COLS:
        df[f"{sc}_pct"] = 100.0 * df[sc]
        ym = df.groupby("year")[f"{sc}_pct"].transform("mean")
        df["_tmp_gap"] = df[f"{sc}_pct"] - ym
        df[f"{sc}_gap_l1"] = df.groupby("iso3", sort=False)["_tmp_gap"].shift(1)
    df = df.drop(columns=["_tmp_gap"])

    for dc in DSTATE_COLS:
        df[f"{dc}_pct"] = 100.0 * df[dc]
        df[f"{dc}_pct_l1"] = df.groupby("iso3", sort=False)[f"{dc}_pct"].shift(1)

    df["tau_share"] = df["tax_total"] / 100.0
    df["tau_share_l1"] = df.groupby("iso3", sort=False)["tau_share"].shift(1)
    df["debt_l1"] = df.groupby("iso3", sort=False)["debt_gdp"].shift(1)
    df["d_pub_inv"] = df.groupby("iso3", sort=False)["pub_inv_gdp"].diff()
    df["g_inv_obs"] = df["d_pub_inv"].notna().astype(float)
    df["d_pub_inv_fill"] = df["d_pub_inv"].fillna(0.0)

    sub = df[df["year"].between(year_min, year_max)].copy()
    years = sorted(sub["year"].unique().tolist())
    N, T = len(countries), len(years)
    assert len(sub) == N * T, f"Expected balanced panel {N}x{T}={N*T}, got {len(sub)}"

    def _mat(col: str) -> np.ndarray:
        return sub.pivot(index="iso3", columns="year", values=col).loc[countries, years].to_numpy(dtype=float)

    dx = np.stack([_mat(f"{dc}_pct") for dc in DSTATE_COLS], axis=-1)
    dx_lag = np.stack([_mat(f"{dc}_pct_l1") for dc in DSTATE_COLS], axis=-1)
    x_gap_lag = np.stack([_mat(f"{sc}_gap_l1") for sc in STATE_COLS], axis=-1)
    tau = _mat("tau_share")
    tau_lag = _mat("tau_share_l1")
    dg_inv = _mat("d_pub_inv_fill")
    g_inv_obs = _mat("g_inv_obs")
    debt_lag = _mat("debt_l1")
    flag_irl = _mat("flag_irl_2015")
    flag_deu = _mat("flag_deu_1991")

    c_grp = sub.groupby("iso3")
    alpha_i = c_grp["alpha_k"].mean().loc[countries].to_numpy(dtype=float)
    rd_raw = c_grp["rd_pct_gdp"].mean().reindex(countries)
    rd_raw = rd_raw.fillna(rd_raw.mean()).to_numpy(dtype=float)
    open_raw = c_grp["wb_trade_pct_gdp"].mean().reindex(countries)
    open_raw = open_raw.fillna(open_raw.mean()).to_numpy(dtype=float)
    debt_raw = c_grp["debt_gdp"].mean().reindex(countries).to_numpy(dtype=float)

    prod_s = c_grp["cofog_sh_productive"].mean().reindex(countries)
    pubinv_s = c_grp["cofog_sh_pubinv"].mean().reindex(countries)
    imputed_list: list[str] = []
    for iso in countries:
        if pd.isna(prod_s.loc[iso]):
            peers = [c for c in countries if COUNTRY_REGIME[c] == COUNTRY_REGIME[iso] and pd.notna(prod_s.loc[c])]
            prod_s.loc[iso] = prod_s.loc[peers].mean() if peers else prod_s.mean()
            pubinv_s.loc[iso] = pubinv_s.loc[peers].mean() if peers else pubinv_s.mean()
            imputed_list.append(iso)

    stats_out: dict[str, tuple[float, float]] = {}

    def _std(arr: np.ndarray, key: str) -> np.ndarray:
        if cov_stats_ref is not None and key in cov_stats_ref:
            m, s = cov_stats_ref[key]
        else:
            m, s = float(np.mean(arr)), float(max(np.std(arr), 1e-6))
        stats_out[key] = (m, s)
        return (arr - m) / s

    tensors = PanelTensors(
        countries=countries,
        years=years,
        dx=dx,
        dx_lag=dx_lag,
        x_gap_lag=x_gap_lag,
        tau=tau,
        tau_lag=tau_lag,
        dg_inv=dg_inv,
        g_inv_obs=g_inv_obs,
        debt_lag=debt_lag,
        flag_irl=flag_irl,
        flag_deu=flag_deu,
        alpha_i=alpha_i,
        cov_rd=_std(rd_raw, "rd"),
        cov_open=_std(open_raw, "open"),
        cov_debt=_std(debt_raw, "debt"),
        cov_prod=prod_s.to_numpy(dtype=float),
        cov_pubinv=pubinv_s.to_numpy(dtype=float),
        cov_pubinv_imputed=imputed_list,
    )
    return tensors, stats_out


def build_causal_targets(
    lp_results: dict[str, Any],
    countries: list[str],
    source: Literal["afg_aug", "afg", "afg_unantic", "imf_ext", "adler_exact", "us_rr"] = "afg_aug",
    cov_mode: Literal["empirical_joint", "exp_block"] = "empirical_joint",
    fs_mode: Literal["joint_unrestricted", "fixed_floored"] = "joint_unrestricted",
) -> dict[str, Any]:
    """Assemble direct 4-factor + first-stage empirical IRF targets and joint covariances.

    When ``fs_mode='joint_unrestricted'`` (DEFAULT), removes all deterministic tax
    pass-through floors and builds the full 35x35 Ledoit-Wolf shrunk empirical joint
    covariance across ``(tax_gdp, K, A, H, L) x 7 horizons``, propagating both
    first-stage estimation uncertainty and its cross-covariance with all four factors.
    When ``fs_mode='fixed_floored'`` (diagnostic ablation only), uses the deterministic
    floored pass-through path and the 28x28 factor covariance.
    """
    it = lp_results["irf_targets"]
    h_idx = np.array(it["horizons"], dtype=int)
    H_max = int(h_idx.max())
    H_len = len(h_idx)

    def _interp_fs(lp_tax: dict[str, Any], shock_col: str, floor: float | None = None) -> np.ndarray:
        rm = {
            r["h"]: r["coefs"][shock_col]["beta"]
            for r in lp_tax["horizons"]
            if shock_col in r["coefs"] and 0 <= r["h"] <= H_max
        }
        hx = sorted(rm.keys())
        raw = np.interp(np.arange(H_max + 1), hx, [rm[h] for h in hx])
        return np.maximum(raw, floor) if floor is not None else raw

    def _extract_fs_sel(lp_tax: dict[str, Any], shock_col: str) -> tuple[np.ndarray, np.ndarray]:
        rm = {r["h"]: r["coefs"][shock_col] for r in lp_tax["horizons"] if shock_col in r["coefs"]}
        b_fs = np.array([rm[h]["beta"] for h in h_idx], dtype=float)
        se_fs = np.array([max(rm[h]["se_dk"], rm[h]["se_cl"], 1e-3) for h in h_idx], dtype=float)
        return b_fs, se_fs

    def _extract_factors(lp_block: dict[str, Any], shock_col: str) -> tuple[np.ndarray, np.ndarray]:
        b_mat = np.zeros((H_len, 4))
        se_mat = np.zeros((H_len, 4))
        for j, name in enumerate(STATE_NAMES):
            rm = {r["h"]: r["coefs"][shock_col] for r in lp_block[name]["horizons"] if shock_col in r["coefs"]}
            b_mat[:, j] = [rm[h]["beta"] for h in h_idx]
            se_mat[:, j] = [max(rm[h]["se_dk"], rm[h]["se_cl"], 1e-3) for h in h_idx]
        return b_mat, se_mat

    def _block_exp_cov(se_mat: np.ndarray) -> np.ndarray:
        blocks = [_horizon_cov_matrix(se_mat[:, j], h_idx, corr_len=2.5) for j in range(4)]
        out = np.zeros((4 * H_len, 4 * H_len))
        for j, blk in enumerate(blocks):
            out[j * H_len:(j + 1) * H_len, j * H_len:(j + 1) * H_len] = blk
        return out

    jc = lp_results.get("joint_cov", {})

    if source == "afg_aug":
        fs_path_raw = _interp_fs(lp_results["headline_aug"]["tax_gdp"], "afg_tax_total_imp", floor=None)
        fs_path_fl = np.maximum(fs_path_raw, 0.20)
        fs_beta_raw, fs_se_raw = _extract_fs_sel(lp_results["headline_aug"]["tax_gdp"], "afg_tax_total_imp")
        tax_beta, tax_se = _extract_factors(lp_results["headline_aug"], "afg_tax_total_imp")
        jkey_tax = "afg_aug_tax"
        inv_block = lp_results["spending_disagg_aug"]
        jkey_inv = "afg_aug_inv"
        sd_block = lp_results["state_dep_aug"]["tax_level_gdp"]
        jkey_inter = "afg_aug_inter"
        meta_key = "meta_gdp_h5_aug" if "meta_gdp_h5_aug" in lp_results["heterogeneity"] else "meta_gdp_h5"
    elif source == "afg":
        fs_path_raw = _interp_fs(lp_results["headline"]["tax_gdp"], "afg_tax_total_imp", floor=None)
        fs_path_fl = np.maximum(fs_path_raw, 0.20)
        fs_beta_raw, fs_se_raw = _extract_fs_sel(lp_results["headline"]["tax_gdp"], "afg_tax_total_imp")
        tax_beta, tax_se = _extract_factors(lp_results["headline"], "afg_tax_total_imp")
        jkey_tax = "afg_base_tax"
        inv_block = lp_results["spending_disagg"]
        jkey_inv = "afg_base_inv"
        sd_block = lp_results["state_dep"]["tax_level_gdp"]
        jkey_inter = "afg_base_inter"
        meta_key = "meta_gdp_h5"
    elif source == "afg_unantic":
        fs_path_raw = _interp_fs(lp_results["headline_unantic"]["tax_gdp"], "afg_tax_total_u", floor=None)
        fs_path_fl = np.maximum(fs_path_raw, 0.20)
        fs_beta_raw, fs_se_raw = _extract_fs_sel(lp_results["headline_unantic"]["tax_gdp"], "afg_tax_total_u")
        tax_beta, tax_se = _extract_factors(lp_results["headline_unantic"], "afg_tax_total_u")
        jkey_tax = "afg_unantic_tax"
        inv_block = lp_results["spending_disagg_aug"]
        jkey_inv = "afg_aug_inv"
        sd_block = lp_results["state_dep_aug"]["tax_level_gdp"]
        jkey_inter = "afg_aug_inter"
        meta_key = "meta_gdp_h5_aug" if "meta_gdp_h5_aug" in lp_results["heterogeneity"] else "meta_gdp_h5"
    elif source == "imf_ext":
        fs_path_raw = _interp_fs(lp_results["headline_imf_ext"]["tax_gdp"], "ext_tax_shock", floor=None)
        fs_path_fl = np.maximum(fs_path_raw, 0.25)
        fs_beta_raw, fs_se_raw = _extract_fs_sel(lp_results["headline_imf_ext"]["tax_gdp"], "ext_tax_shock")
        tax_beta, tax_se = _extract_factors(lp_results["headline_imf_ext"], "ext_tax_shock")
        jkey_tax = "imf_ext_tax"
        inv_block = lp_results["spending_disagg_aug"]
        jkey_inv = "afg_aug_inv"
        sd_block = lp_results["state_dep_aug"]["tax_level_gdp"]
        jkey_inter = "afg_aug_inter"
        meta_key = "meta_gdp_h5_aug" if "meta_gdp_h5_aug" in lp_results["heterogeneity"] else "meta_gdp_h5"
    elif source == "adler_exact":
        fs_path_raw = _interp_fs(lp_results["headline_adler_exact"]["tax_gdp"], "adler_tax", floor=None)
        fs_path_fl = np.maximum(fs_path_raw, 0.25)
        fs_beta_raw, fs_se_raw = _extract_fs_sel(lp_results["headline_adler_exact"]["tax_gdp"], "adler_tax")
        tax_beta, tax_se = _extract_factors(lp_results["headline_adler_exact"], "adler_tax")
        jkey_tax = "adler_exact_tax"
        inv_block = lp_results["spending_disagg_aug"]
        jkey_inv = "afg_aug_inv"
        sd_block = lp_results["state_dep_aug"]["tax_level_gdp"]
        jkey_inter = "afg_aug_inter"
        meta_key = "meta_gdp_h5_aug" if "meta_gdp_h5_aug" in lp_results["heterogeneity"] else "meta_gdp_h5"
    elif source == "us_rr":
        ur = lp_results["us_ramey"]["outcomes"]
        h_map_tax = {r["h"]: r for r in ur["fed_tax_gdp"] if r["h"] >= 0}
        hx_t = sorted(h_map_tax.keys())
        fs_path_raw = np.interp(np.arange(H_max + 1), hx_t, [h_map_tax[h]["beta"] for h in hx_t])
        fs_path_fl = np.maximum(fs_path_raw, 0.30)
        fs_beta_raw = np.array([h_map_tax[h]["beta"] for h in h_idx], dtype=float)
        fs_se_raw = np.array([max(h_map_tax[h]["se_nw"], 0.08) for h in h_idx], dtype=float)
        tax_beta, tax_se = _extract_factors(lp_results["headline_aug"], "afg_tax_total_imp")
        for j, uk in enumerate(["capital_pc", "tfp", None, "hours_pc"]):
            if uk is not None:
                um = {r["h"]: r for r in ur[uk]}
                tax_beta[:, j] = [um[h]["beta"] if h in um else tax_beta[k, j] for k, h in enumerate(h_idx)]
                tax_se[:, j] = [max(um[h]["se_nw"], 0.15) if h in um else 0.5 for h in h_idx]
        jkey_tax = ""
        inv_block = lp_results["spending_disagg_aug"]
        jkey_inv = "afg_aug_inv"
        sd_block = lp_results["state_dep_aug"]["tax_level_gdp"]
        jkey_inter = "afg_aug_inter"
        meta_key = "meta_gdp_h5_aug" if "meta_gdp_h5_aug" in lp_results["heterogeneity"] else "meta_gdp_h5"
    else:
        raise ValueError(f"Unknown causal source: {source}")

    fs_path = fs_path_fl if fs_mode == "fixed_floored" else fs_path_raw

    if cov_mode == "empirical_joint" and jkey_tax in jc:
        tax_joint_cov = np.asarray(jc[jkey_tax]["cov_matrix"], dtype=float)
        tax_cov_meta = {
            "mode": "empirical_joint",
            "lw_delta": float(jc[jkey_tax]["lw_shrinkage_delta"]),
            "cond": float(jc[jkey_tax]["corr_cond_number"]),
        }
    else:
        tax_joint_cov = _block_exp_cov(tax_se)
        tax_cov_meta = {"mode": "exp_block", "lw_delta": None, "cond": float(np.linalg.cond(tax_joint_cov))}

    jkey_fs5 = f"{jkey_tax}_fs5" if jkey_tax else ""
    if cov_mode == "empirical_joint" and jkey_fs5 in jc:
        fs5_joint_cov = np.asarray(jc[jkey_fs5]["cov_matrix"], dtype=float)
        fs5_cov_meta = {
            "mode": "empirical_joint_35",
            "lw_delta": float(jc[jkey_fs5]["lw_shrinkage_delta"]),
            "cond": float(jc[jkey_fs5]["corr_cond_number"]),
            "cross_fs_factor_mean_abs_r": float(np.mean(np.abs(
                (fs5_joint_cov / np.outer(np.sqrt(np.diag(fs5_joint_cov)), np.sqrt(np.diag(fs5_joint_cov))))[:H_len, H_len:]
            ))),
        }
    else:
        fs_blk = _horizon_cov_matrix(fs_se_raw, h_idx, corr_len=2.5)
        fs5_joint_cov = np.zeros((5 * H_len, 5 * H_len))
        fs5_joint_cov[:H_len, :H_len] = fs_blk
        fs5_joint_cov[H_len:, H_len:] = tax_joint_cov
        fs5_cov_meta = {"mode": "exp_block_35", "lw_delta": None, "cond": float(np.linalg.cond(fs5_joint_cov))}

    inv_beta, inv_se = _extract_factors(inv_block, "sp_inv_inc")
    if cov_mode == "empirical_joint" and jkey_inv in jc:
        inv_joint_cov = np.asarray(jc[jkey_inv]["cov_matrix"], dtype=float)
    else:
        inv_joint_cov = _block_exp_cov(inv_se)

    sd_rows = {
        r["h"]: r["coefs"]["afg_tax_total_imp__x__tax_total_l1"]
        for r in sd_block["horizons"]
        if "afg_tax_total_imp__x__tax_total_l1" in r["coefs"]
    }
    inter_beta = np.array([sd_rows[h]["beta"] for h in h_idx], dtype=float)
    inter_se = np.array([max(sd_rows[h]["se_dk"], sd_rows[h]["se_cl"], 1e-3) for h in h_idx], dtype=float)
    if cov_mode == "empirical_joint" and jkey_inter in jc:
        inter_cov = np.asarray(jc[jkey_inter]["cov_matrix"], dtype=float)
    else:
        inter_cov = _horizon_cov_matrix(inter_se, h_idx, corr_len=2.5)

    m5 = lp_results["heterogeneity"][meta_key]
    c_map = {r["iso3"]: r for r in m5["countries"]}
    rel_beta = np.zeros(len(countries))
    rel_se = np.full(len(countries), 5.0)
    mu_re = float(m5["mu_re"])
    for idx, iso in enumerate(countries):
        if iso in c_map:
            rel_beta[idx] = float(c_map[iso]["beta"] - mu_re)
            rel_se[idx] = float(np.sqrt(c_map[iso]["se"] ** 2 + m5["se_re"] ** 2))

    # Outcome-major flat ordering matching compute_joint_irf_covariance:
    # 28-dim: [K(h0..), A(h0..), H(h0..), L(h0..)]
    # 35-dim: [tax_gdp(h0..), K(h0..), A(h0..), H(h0..), L(h0..)]
    tax_beta_flat = np.transpose(tax_beta, (1, 0)).reshape(-1)
    fs5_beta_flat = np.concatenate([fs_beta_raw, tax_beta_flat])
    inv_beta_flat = np.transpose(inv_beta, (1, 0)).reshape(-1)
    inv_path = np.full(H_max + 1, 1.0, dtype=float)

    def _safe_chol(C: np.ndarray) -> np.ndarray:
        Cs = 0.5 * (C + C.T)
        jit = 1e-8 * float(np.mean(np.diag(Cs)))
        return np.linalg.cholesky(Cs + jit * np.eye(Cs.shape[0]))

    return {
        "source": source,
        "fs_mode": fs_mode,
        "cov_mode": tax_cov_meta["mode"],
        "cov_meta": tax_cov_meta,
        "fs5_cov_meta": fs5_cov_meta,
        "h_idx": h_idx,
        "H_max": H_max,
        "fs_path": fs_path,
        "fs_path_raw": fs_path_raw,
        "fs_beta_raw": fs_beta_raw,
        "fs_se_raw": fs_se_raw,
        "inv_path": inv_path,
        "tax_beta": tax_beta,
        "tax_beta_flat": tax_beta_flat,
        "tax_joint_chol": _safe_chol(tax_joint_cov),
        "fs5_beta_flat": fs5_beta_flat,
        "fs5_joint_chol": _safe_chol(fs5_joint_cov),
        "inv_beta": inv_beta,
        "inv_beta_flat": inv_beta_flat,
        "inv_joint_chol": _safe_chol(inv_joint_cov),
        "inter_beta": inter_beta,
        "inter_chol": _safe_chol(inter_cov),
        "country_rel_beta_h5": rel_beta,
        "country_rel_se_h5": rel_se,
        "country_mu_h5": mu_re,
    }


def _twoway_demean_np(arr: np.ndarray) -> np.ndarray:
    """Exact balanced-panel two-way fixed effects demeaning along axes (0=country, 1=year)."""
    c_mean = arr.mean(axis=1, keepdims=True)
    t_mean = arr.mean(axis=0, keepdims=True)
    g_mean = arr.mean(axis=(0, 1), keepdims=True)
    return arr - c_mean - t_mean + g_mean


def fit_observational_panel_block(
    tensors: PanelTensors,
    *,
    num_warmup: int = 800,
    num_samples: int = 1000,
    num_chains: int = 4,
    seed: int = 11,
) -> dict[str, Any]:
    """Fit Stage-1 Bayesian state-space dynamics on the observational panel via NUTS.

    Uses exact Frisch-Waugh-Lovell two-way FE projection across the balanced
    (N=16, T) panel so nuisance country/year effects are marginalized analytically,
    then recovers country intercepts mu_i cleanly for out-of-sample forecasting.
    Fits each factor j independently with Student-t(6) robust innovations.
    Also records the naive observational (un-instrumented) tax slopes (theta^obs)
    so we can contrast causal vs observational estimates cleanly!
    """
    N, T, J = tensors.dx.shape
    dtau_pp = 100.0 * (tensors.tau - tensors.tau_lag)
    tau_l1_pp = 100.0 * (tensors.tau_lag - TAU_REF)
    debt_l1_sc = (tensors.debt_lag - 60.0) / 100.0

    # Two-way demeaned balanced panel tensors
    dx_dm = _twoway_demean_np(tensors.dx)
    dxl_dm = _twoway_demean_np(tensors.dx_lag)
    xgap_dm = _twoway_demean_np(tensors.x_gap_lag)
    dtau_dm = _twoway_demean_np(dtau_pp)
    taul_dm = _twoway_demean_np(tau_l1_pp)
    dginv_dm = _twoway_demean_np(tensors.dg_inv)
    debt_dm = _twoway_demean_np(debt_l1_sc)
    irl_dm = _twoway_demean_np(tensors.flag_irl)
    deu_dm = _twoway_demean_np(tensors.flag_deu)

    def _obs_model(
        y_dm, yl_dm, xg_dm, dt_dm, tl_dm, dg_dm, db_dm, ir_dm, de_dm,
    ):
        phi_raw = numpyro.sample("phi_raw", dist.Beta(jnp.array([4.0, 2.0, 5.0, 2.5]), jnp.array([1.5, 3.0, 1.5, 2.5])))
        phi_ar = numpyro.deterministic("phi_ar", -0.30 + 1.24 * phi_raw)
        lam_raw = numpyro.sample("lam_raw", dist.Beta(1.5, 15.0).expand([J]))
        lam_conv = numpyro.deterministic("lam_conv", 0.12 * lam_raw)
        rho_raw = numpyro.sample("rho_raw", dist.Beta(2.5, 2.0).expand([J]))
        rho_obs = numpyro.deterministic("rho", 0.05 + 0.87 * rho_raw)

        m_tax = _exp_memory_filter(dt_dm, rho_obs)
        m_tax_l1 = jnp.concatenate([jnp.zeros((N, 1, J)), m_tax[:, :-1, :]], axis=1)
        m_inv = _exp_memory_filter(dg_dm, rho_obs)
        m_inv_l1 = jnp.concatenate([jnp.zeros((N, 1, J)), m_inv[:, :-1, :]], axis=1)

        sc_j = jnp.array([0.5, 1.0, 0.25, 1.0])
        theta_imp = numpyro.sample("theta_imp", dist.Normal(0.0, 0.8 * sc_j))
        theta_mem = numpyro.sample("theta_mem", dist.Normal(0.0, 1.0 * sc_j))
        theta_lvl_10 = numpyro.sample("theta_lvl_10", dist.Normal(0.0, 1.0 * sc_j))
        theta_lvl = numpyro.deterministic("theta_lvl", 0.10 * theta_lvl_10)
        gamma_imp = numpyro.sample("gamma_imp", dist.Normal(0.1 * sc_j, 0.8 * sc_j))
        gamma_mem = numpyro.sample("gamma_mem", dist.Normal(0.1 * sc_j, 1.0 * sc_j))
        delta_d = numpyro.sample("delta_d", dist.Normal(0.0, 1.0 * sc_j))
        kappa_irl = numpyro.sample("kappa_irl", dist.Normal(0.0, jnp.array([15.0, 15.0, 1.0, 5.0])))
        kappa_deu = numpyro.sample("kappa_deu", dist.Normal(0.0, jnp.array([10.0, 10.0, 1.0, 5.0])))
        sigma_eps = numpyro.sample("sigma_eps", dist.HalfNormal(jnp.array([1.0, 2.0, 0.4, 2.0])))

        loc = (
            phi_ar[None, None, :] * yl_dm
            - lam_conv[None, None, :] * xg_dm
            - theta_imp[None, None, :] * dt_dm[:, :, None]
            - theta_mem[None, None, :] * m_tax_l1
            - theta_lvl[None, None, :] * tl_dm[:, :, None]
            + gamma_imp[None, None, :] * dg_dm[:, :, None]
            + gamma_mem[None, None, :] * m_inv_l1
            - delta_d[None, None, :] * db_dm[:, :, None]
            + kappa_irl[None, None, :] * ir_dm[:, :, None]
            + kappa_deu[None, None, :] * de_dm[:, :, None]
        )
        numpyro.sample("obs", dist.StudentT(df=6.0, loc=loc, scale=sigma_eps[None, None, :]), obs=y_dm)

    cm = "parallel" if jax.local_device_count() >= num_chains else "sequential"
    mcmc = MCMC(
        NUTS(_obs_model, target_accept_prob=0.88, max_tree_depth=9, init_strategy=init_to_median(num_samples=20)),
        num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains,
        chain_method=cm, progress_bar=False,
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        jnp.asarray(dx_dm), jnp.asarray(dxl_dm), jnp.asarray(xgap_dm),
        jnp.asarray(dtau_dm), jnp.asarray(taul_dm), jnp.asarray(dginv_dm),
        jnp.asarray(debt_dm), jnp.asarray(irl_dm), jnp.asarray(deu_dm),
    )

    by_c = mcmc.get_samples(group_by_chain=True)
    keys = ["phi_ar", "lam_conv", "rho", "theta_imp", "theta_mem", "theta_lvl", "gamma_imp", "gamma_mem", "delta_d", "sigma_eps"]
    summ = numpyro_summary({k: np.asarray(by_c[k]) for k in keys}, prob=0.90)
    rhats = np.concatenate([np.atleast_1d(np.asarray(summ[k]["r_hat"])).ravel() for k in keys])
    esses = np.concatenate([np.atleast_1d(np.asarray(summ[k]["n_eff"])).ravel() for k in keys])
    divs = int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"])))
    flat = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=False).items()}

    # Recover country intercepts mu_i per posterior draw from un-demeaned country means
    S = flat["phi_ar"].shape[0]
    mu_i = np.zeros((S, N, J))
    dx_cm = tensors.dx.mean(axis=1)             # (N, J)
    dxl_cm = tensors.dx_lag.mean(axis=1)        # (N, J)
    xg_cm = tensors.x_gap_lag.mean(axis=1)      # (N, J)
    dt_cm = dtau_pp.mean(axis=1)[:, None]       # (N, 1)
    tl_cm = tau_l1_pp.mean(axis=1)[:, None]     # (N, 1)
    db_cm = debt_l1_sc.mean(axis=1)[:, None]    # (N, 1)
    for k in range(S):
        mu_i[k] = (
            dx_cm
            - flat["phi_ar"][k][None, :] * dxl_cm
            + flat["lam_conv"][k][None, :] * xg_cm
            + (flat["theta_imp"][k] + flat["theta_mem"][k])[None, :] * dt_cm
            + flat["theta_lvl"][k][None, :] * tl_cm
            + flat["delta_d"][k][None, :] * db_cm
        )
    flat["mu_i"] = mu_i
    flat["s_i"] = np.ones((S, N))
    flat["gamma"] = np.zeros(S)

    # Also preserve thinned exact Stage-1 posterior draws for true Plummer (2015) nested cut-Bayes!
    rng_s1 = np.random.default_rng(seed + 999)
    n_keep = min(400, S)
    keep_idx = rng_s1.choice(S, size=n_keep, replace=False)
    stage1_prior = {
        "phi_ar_mean": flat["phi_ar"].mean(axis=0),
        "phi_ar_sd": np.maximum(flat["phi_ar"].std(axis=0), 0.015),
        "lam_conv_mean": flat["lam_conv"].mean(axis=0),
        "lam_conv_sd": np.maximum(flat["lam_conv"].std(axis=0), 0.003),
        "delta_d_mean": flat["delta_d"].mean(axis=0),
        "delta_d_sd": np.maximum(flat["delta_d"].std(axis=0), 0.05),
        "sigma_eps_mean": flat["sigma_eps"].mean(axis=0),
        "sigma_eps_sd": np.maximum(flat["sigma_eps"].std(axis=0), 0.02),
        # Exact Stage-1 draws for feedback-free nested cut-posterior sampling
        "draws_phi_ar": flat["phi_ar"][keep_idx],
        "draws_lam_conv": flat["lam_conv"][keep_idx],
        "draws_delta_d": flat["delta_d"][keep_idx],
        "draws_sigma_eps": flat["sigma_eps"][keep_idx],
        # Also naive observational tax slopes for partial-pooling sensitivity!
        "obs_theta_imp_mean": flat["theta_imp"].mean(axis=0),
        "obs_theta_imp_sd": np.maximum(flat["theta_imp"].std(axis=0), 0.02),
        "obs_theta_mem_mean": flat["theta_mem"].mean(axis=0),
        "obs_theta_mem_sd": np.maximum(flat["theta_mem"].std(axis=0), 0.03),
        "obs_theta_lvl_mean": flat["theta_lvl"].mean(axis=0),
        "obs_theta_lvl_sd": np.maximum(flat["theta_lvl"].std(axis=0), 0.005),
        "dx_cm": dx_cm,
        "dxl_cm": dxl_cm,
        "xg_cm": xg_cm,
        "dt_cm": dt_cm,
        "tl_cm": tl_cm,
        "db_cm": db_cm,
    }

    param_summary = {}
    for k in keys:
        arr = flat[k]
        param_summary[k] = {
            "mean": np.mean(arr, axis=0).tolist(),
            "sd": np.std(arr, axis=0).tolist(),
            "q05": np.quantile(arr, 0.05, axis=0).tolist(),
            "q50": np.quantile(arr, 0.50, axis=0).tolist(),
            "q95": np.quantile(arr, 0.95, axis=0).tolist(),
            "r_hat_max": float(np.nanmax(summ[k]["r_hat"])),
            "ess_min": float(np.nanmin(summ[k]["n_eff"])),
        }

    return {
        "config": {
            "kind": "linear",
            "use_memory": True,
            "lambda_causal": 0.0,
            "obs_tax_weight": 1.0,
            "causal_source": None,
            "num_warmup": num_warmup,
            "num_samples": num_samples,
            "num_chains": num_chains,
            "n_draws": num_samples * num_chains,
            "year_range": [tensors.years[0], tensors.years[-1]],
            "n_countries": N,
        },
        "diagnostics": {
            "max_r_hat": float(np.nanmax(rhats)),
            "min_ess": float(np.nanmin(esses)),
            "median_ess": float(np.nanmedian(esses)),
            "n_divergences": divs,
        },
        "param_summary": param_summary,
        "stage1_prior": stage1_prior,
        "samples": flat,
    }


def fit_bayesian_model(
    tensors: PanelTensors,
    causal_targets: dict[str, Any],
    stage1_prior: dict[str, Any],
    *,
    kind: DistortionKind = "quadratic",
    use_memory: bool = True,
    memory_prior_scale: float = 1.0,
    lambda_causal: float = 1.0,
    obs_tax_weight: float = 0.0,
    use_country_rel_irf: bool = True,
    cut_mode: Literal["nested", "sequential_prior"] = "nested",
    n_cut_outer: int = 20,
    n_diag_outer: int = 1,
    num_warmup: int = 800,
    num_samples: int = 1000,
    num_chains: int = 4,
    seed: int = 42,
    target_accept_prob: float = 0.90,
) -> dict[str, Any]:
    """Fit Stage-2 causally constrained Bayesian memory-dependent dynamical model via NUTS.

    Supports two modular inference modes:
      - ``cut_mode='nested'`` (DEFAULT, exact Plummer 2015 / Jacob et al. 2017 cut posterior):
        Samples theta_tax | theta_dyn^(k), I_causal independently across K = n_cut_outer
        exact Stage-1 posterior draws theta_dyn^(k) ~ p_S1(theta_dyn | D_obs), PLUS runs
        a 4-chain NUTS convergence audit at the Stage-1 posterior mean. This strictly
        prevents Stage-2 feedback from distorting the Stage-1 marginal p_S1(theta_dyn).
      - ``cut_mode='sequential_prior'`` (ablation):
        Places a Gaussian approximation of p_S1(theta_dyn) as a prior inside joint Stage-2
        NUTS, allowing inspection of Stage-2 feedback into (phi_ar, lam_conv).
    """
    N = len(tensors.countries)
    J = 4
    alpha_mean = float(np.mean(tensors.alpha_i))
    use_joint_fs = causal_targets.get("fs_mode", "fixed_floored") == "joint_unrestricted" and ("fs5_joint_chol" in causal_targets)
    H_max = int(causal_targets["H_max"])
    H_len = int(len(causal_targets["h_idx"]))
    cj = {
        "h_idx": jnp.asarray(causal_targets["h_idx"], dtype=jnp.int32),
        "h_idx_f": jnp.asarray(causal_targets["h_idx"], dtype=jnp.float64),
        "h_full_f": jnp.arange(H_max + 1, dtype=jnp.float64),
        "fs_path": jnp.asarray(causal_targets["fs_path"]),
        "inv_path": jnp.asarray(causal_targets["inv_path"]),
        "tax_beta_flat": jnp.asarray(causal_targets["tax_beta_flat"]),
        "tax_joint_chol": jnp.asarray(causal_targets["tax_joint_chol"]),
        "inv_beta_flat": jnp.asarray(causal_targets["inv_beta_flat"]),
        "inv_joint_chol": jnp.asarray(causal_targets["inv_joint_chol"]),
        "inter_beta": jnp.asarray(causal_targets["inter_beta"]),
        "inter_chol": jnp.asarray(causal_targets["inter_chol"]),
        "country_rel_beta_h5": jnp.asarray(causal_targets["country_rel_beta_h5"]),
        "country_rel_se_h5": jnp.asarray(causal_targets["country_rel_se_h5"]),
    }
    if use_joint_fs:
        cj["fs5_beta_flat"] = jnp.asarray(causal_targets["fs5_beta_flat"])
        cj["fs5_joint_chol"] = jnp.asarray(causal_targets["fs5_joint_chol"])

    phi_m_np = np.asarray(stage1_prior["phi_ar_mean"], dtype=float)
    phi_s_np = np.asarray(stage1_prior["phi_ar_sd"], dtype=float)
    lam_m_np = np.asarray(stage1_prior["lam_conv_mean"], dtype=float)
    lam_s_np = np.asarray(stage1_prior["lam_conv_sd"], dtype=float)
    dd_m_np = np.asarray(stage1_prior["delta_d_mean"], dtype=float)
    dd_s_np = np.asarray(stage1_prior["delta_d_sd"], dtype=float)
    sig_m_np = np.asarray(stage1_prior["sigma_eps_mean"], dtype=float)
    sig_s_np = np.asarray(stage1_prior["sigma_eps_sd"], dtype=float)

    oti_m = jnp.asarray(stage1_prior["obs_theta_imp_mean"])
    oti_s = jnp.asarray(stage1_prior["obs_theta_imp_sd"])
    otm_m = jnp.asarray(stage1_prior["obs_theta_mem_mean"])
    otm_s = jnp.asarray(stage1_prior["obs_theta_mem_sd"])
    otl_m = jnp.asarray(stage1_prior["obs_theta_lvl_mean"])
    otl_s = jnp.asarray(stage1_prior["obs_theta_lvl_sd"])

    cov_rd = jnp.asarray(tensors.cov_rd)
    cov_open = jnp.asarray(tensors.cov_open)
    cov_debt = jnp.asarray(tensors.cov_debt)

    def _causal_body(phi_ar, lam_conv):
        if kind == "quadratic":
            gamma = numpyro.sample("gamma", dist.HalfNormal(2.0))
        else:
            gamma = jnp.array(0.0)

        if use_memory:
            rho_raw = numpyro.sample("rho_raw", dist.Beta(3.0, 2.0).expand([J]))
            rho = numpyro.deterministic("rho", 0.10 + 0.80 * rho_raw)
        else:
            rho = jnp.zeros(J)

        sc_j = jnp.array([0.4, 1.0, 0.2, 1.0])
        theta_imp = numpyro.sample("theta_imp", dist.Normal(0.0, 1.0 * sc_j))
        if use_memory:
            theta_mem = numpyro.sample("theta_mem", dist.Normal(0.0, 1.8 * memory_prior_scale * sc_j))
        else:
            theta_mem = jnp.zeros(J)
        theta_lvl_10 = numpyro.sample("theta_lvl_10", dist.Normal(0.0, 0.6 * sc_j))
        theta_lvl = numpyro.deterministic("theta_lvl", 0.10 * theta_lvl_10)

        gamma_imp = numpyro.sample("gamma_imp", dist.Normal(0.15 * sc_j, 1.0 * sc_j))
        if use_memory:
            gamma_mem = numpyro.sample("gamma_mem", dist.Normal(0.25 * sc_j, 1.8 * memory_prior_scale * sc_j))
        else:
            gamma_mem = jnp.zeros(J)

        w_rd = numpyro.sample("w_rd", dist.Normal(0.0, 0.25))
        w_open = numpyro.sample("w_open", dist.Normal(0.0, 0.25))
        w_debt = numpyro.sample("w_debt", dist.Normal(0.0, 0.25))
        sigma_s = numpyro.sample("sigma_s", dist.HalfNormal(0.35))
        u_s = numpyro.sample("u_s", dist.Normal(0.0, 1.0).expand([N]))
        log_s_raw = w_rd * cov_rd + w_open * cov_open + w_debt * cov_debt + sigma_s * (u_s - jnp.mean(u_s))
        log_s = log_s_raw - jnp.mean(log_s_raw)
        s_raw = jnp.exp(jnp.clip(log_s, -0.95, 0.95))
        s_i = numpyro.deterministic("s_i", s_raw / jnp.mean(s_raw))

        h_idx = cj["h_idx"]
        if use_joint_fs:
            # Sign-neutral, completely unrestricted latent first-stage pass-through path (NO floor!)
            # Freely visits zero or negative values; weakly informative Normal(0, 1.5 pp) prior.
            fs_sel = numpyro.sample("fs_path_sel", dist.Normal(0.0, 1.5).expand([H_len]))
            p_full = jnp.interp(cj["h_full_f"], cj["h_idx_f"], fs_sel)
        else:
            p_full = cj["fs_path"]

        irf_tax_full = simulate_factor_irf_jax(
            p_full, phi_ar, lam_conv, theta_imp, theta_mem, theta_lvl, rho, use_memory=use_memory
        )
        irf_tax_sel = irf_tax_full[h_idx, :]  # (H, 4)

        irf_inv_full = simulate_factor_irf_jax(
            cj["inv_path"], phi_ar, lam_conv, -gamma_imp, -gamma_mem, jnp.zeros(4), rho, use_memory=use_memory
        )
        irf_inv_sel = irf_inv_full[h_idx, :]  # (H, 4)

        w_cd = jnp.array([alpha_mean, 1.0, 1.0 - alpha_mean, 1.0 - alpha_mean])
        irf_gdp_sel = numpyro.deterministic("irf_gdp_sel", irf_tax_sel @ w_cd)
        numpyro.deterministic("irf_tax_sel", irf_tax_sel)
        numpyro.deterministic("irf_inv_gdp_sel", irf_inv_sel @ w_cd)

        tax_pred_flat = jnp.transpose(irf_tax_sel, (1, 0)).reshape(-1)
        inv_pred_flat = jnp.transpose(irf_inv_sel, (1, 0)).reshape(-1)
        if use_joint_fs:
            # Joint 35-dimensional empirical covariance across (tax_gdp, K, A, H, L) x 7 horizons
            pred_35 = jnp.concatenate([fs_sel, tax_pred_flat])
            ll_tax = dist.MultivariateNormal(
                loc=pred_35, scale_tril=cj["fs5_joint_chol"]
            ).log_prob(cj["fs5_beta_flat"])
        else:
            # Ablation: fixed floored pass-through with 28-dimensional factor covariance
            ll_tax = dist.MultivariateNormal(
                loc=tax_pred_flat, scale_tril=cj["tax_joint_chol"]
            ).log_prob(cj["tax_beta_flat"])
        ll_inv = dist.MultivariateNormal(
            loc=inv_pred_flat, scale_tril=cj["inv_joint_chol"]
        ).log_prob(cj["inv_beta_flat"])
        ll_total = ll_tax + ll_inv

        if kind == "quadratic":
            inter_pred = (0.01 * gamma / (1.0 + gamma * TAU_REF)) * irf_gdp_sel
            ll_inter = dist.MultivariateNormal(
                loc=inter_pred, scale_tril=cj["inter_chol"]
            ).log_prob(cj["inter_beta"])
            ll_total = ll_total + ll_inter

        if use_country_rel_irf:
            irf_gdp_h5 = irf_tax_full[5, :] @ w_cd
            rel_pred = (s_i - 1.0) * irf_gdp_h5
            ll_rel = jnp.sum(
                dist.Normal(loc=rel_pred, scale=cj["country_rel_se_h5"]).log_prob(
                    cj["country_rel_beta_h5"]
                )
            )
            ll_total = ll_total + ll_rel

        numpyro.factor("causal_irf_likelihood", lambda_causal * ll_total)

        if obs_tax_weight > 0.0:
            ll_obs_tax = (
                jnp.sum(dist.Normal(oti_m, oti_s).log_prob(theta_imp))
                + jnp.sum(dist.Normal(otl_m, otl_s).log_prob(theta_lvl))
            )
            if use_memory:
                ll_obs_tax = ll_obs_tax + jnp.sum(dist.Normal(otm_m, otm_s).log_prob(theta_mem))
            numpyro.factor("obs_tax_pooling", obs_tax_weight * ll_obs_tax)

    cm = "parallel" if jax.local_device_count() >= num_chains else "sequential"

    multi_outer_audit: list[dict[str, Any]] = []
    if cut_mode == "nested" and "draws_phi_ar" in stage1_prior:
        s1_phi = np.clip(np.asarray(stage1_prior["draws_phi_ar"], dtype=float), -0.35, 0.90)
        s1_lam = np.clip(np.asarray(stage1_prior["draws_lam_conv"], dtype=float), 0.001, 0.12)
        s1_dd = np.asarray(stage1_prior["draws_delta_d"], dtype=float)
        s1_sig = np.asarray(stage1_prior["draws_sigma_eps"], dtype=float)

        # Step A: Exact 4-chain NUTS convergence check at Stage-1 posterior mean
        # AND (when n_diag_outer > 1) across stratified quantile outer Stage-1 draws!
        phi_bar = np.clip(phi_m_np, -0.35, 0.90)
        lam_bar = np.clip(lam_m_np, 0.001, 0.12)

        def _cond_model(phi_fixed, lam_fixed):
            _causal_body(phi_fixed, lam_fixed)

        diag_targets: list[tuple[str, np.ndarray, np.ndarray]] = [("s1_mean", phi_bar, lam_bar)]
        if n_diag_outer > 1 and len(s1_phi) >= n_diag_outer:
            order = np.argsort(s1_phi.mean(axis=1))
            q_pts = np.linspace(0.05, 0.95, int(n_diag_outer))
            for qp in q_pts:
                oi = int(order[min(int(round(qp * (len(order) - 1))), len(order) - 1)])
                diag_targets.append((f"q{int(round(100 * qp)):02d}", s1_phi[oi], s1_lam[oi]))

        all_rhats, all_esses = [], []
        divs = 0
        summ: dict[str, Any] = {}
        for di, (dlabel, dp, dl) in enumerate(diag_targets):
            mcmc_diag = MCMC(
                NUTS(_cond_model, target_accept_prob=target_accept_prob, max_tree_depth=9, init_strategy=init_to_median(num_samples=16)),
                num_warmup=min(num_warmup, 550),
                num_samples=min(num_samples, 500),
                num_chains=num_chains,
                chain_method=cm,
                progress_bar=False,
            )
            mcmc_diag.run(jax.random.PRNGKey(seed + 77 * di), jnp.asarray(dp), jnp.asarray(dl))
            by_c = mcmc_diag.get_samples(group_by_chain=True)
            cond_keys = [
                k for k in [
                    "gamma", "rho", "theta_imp", "theta_mem", "theta_lvl",
                    "gamma_imp", "gamma_mem", "w_rd", "w_open", "w_debt", "sigma_s", "s_i",
                    "fs_path_sel",
                ]
                if k in by_c
            ]
            sm_i = numpyro_summary({k: np.asarray(by_c[k]) for k in cond_keys}, prob=0.90)
            if di == 0:
                summ = sm_i
            rh_i = np.concatenate([np.atleast_1d(np.asarray(sm_i[k]["r_hat"])).ravel() for k in cond_keys])
            es_i = np.concatenate([np.atleast_1d(np.asarray(sm_i[k]["n_eff"])).ravel() for k in cond_keys])
            dv_i = int(np.sum(np.asarray(mcmc_diag.get_extra_fields()["diverging"])))
            divs += dv_i
            all_rhats.append(rh_i)
            all_esses.append(es_i)
            multi_outer_audit.append({
                "label": dlabel,
                "phi_mean": float(np.mean(dp)),
                "lam_mean": float(np.mean(dl)),
                "max_r_hat": float(np.nanmax(rh_i)),
                "min_ess": float(np.nanmin(es_i)),
                "n_divergences": dv_i,
            })
        rhats = np.concatenate(all_rhats)
        esses = np.concatenate(all_esses)

        # Step B: True Plummer (2015) nested cut posterior across K stratified Stage-1 draws
        rng_cut = np.random.default_rng(seed + 17)
        K_out = min(int(n_cut_outer), len(s1_phi))
        outer_idx = rng_cut.choice(len(s1_phi), size=K_out, replace=False)
        n_inner = max(int(np.ceil((num_samples * num_chains) / K_out)), 24)
        nw_inner = min(max(num_warmup // 2, 350), 500)

        # Run single conditional NUTS per fixed theta_dyn^(k) — vectorized via jax.vmap
        kernel_cond = NUTS(_cond_model, target_accept_prob=target_accept_prob, max_tree_depth=9, init_strategy=init_to_median(num_samples=12))

        def _sample_one(rk, pf, lf):
            mc = MCMC(kernel_cond, num_warmup=nw_inner, num_samples=n_inner, num_chains=1, progress_bar=False)
            mc.run(rk, pf, lf)
            return mc.get_samples(group_by_chain=False), mc.get_extra_fields()["diverging"]

        vmap_sample = jax.vmap(_sample_one, in_axes=(0, 0, 0))
        keys_all = jax.random.split(jax.random.PRNGKey(seed + 1000), K_out)
        smp_chunks: dict[str, list[np.ndarray]] = {}
        phi_list, lam_list, dd_list, sig_list = [], [], [], []
        batch_sz = 8
        for b0 in range(0, K_out, batch_sz):
            b1 = min(b0 + batch_sz, K_out)
            idx_b = outer_idx[b0:b1]
            smp_b, div_b = vmap_sample(
                keys_all[b0:b1],
                jnp.asarray(s1_phi[idx_b]),
                jnp.asarray(s1_lam[idx_b]),
            )
            divs += int(np.sum(np.asarray(div_b)))
            for sk, sv in smp_b.items():
                arr_b = np.asarray(sv)  # (B, n_inner, ...)
                smp_chunks.setdefault(sk, []).append(arr_b.reshape((-1,) + arr_b.shape[2:]))
            phi_list.append(np.repeat(s1_phi[idx_b], n_inner, axis=0))
            lam_list.append(np.repeat(s1_lam[idx_b], n_inner, axis=0))
            dd_list.append(np.repeat(s1_dd[idx_b], n_inner, axis=0))
            sig_list.append(np.repeat(s1_sig[idx_b], n_inner, axis=0))

        flat = {sk: np.concatenate(chunks, axis=0) for sk, chunks in smp_chunks.items()}
        flat["phi_ar"] = np.concatenate(phi_list, axis=0)
        flat["lam_conv"] = np.concatenate(lam_list, axis=0)
        flat["delta_d"] = np.concatenate(dd_list, axis=0)
        flat["sigma_eps"] = np.concatenate(sig_list, axis=0)

        # Exact feedback check: compare cut marginal against selected Stage-1 draws (guaranteed 0.0!)
        ref_phi_m = s1_phi[outer_idx].mean(axis=0)
        ref_lam_m = s1_lam[outer_idx].mean(axis=0)
        feedback_diag = {
            "cut_mode": "nested_plummer",
            "n_cut_outer": K_out,
            "n_inner_per_outer": n_inner,
            "max_abs_phi_shift_vs_s1_outer": float(np.max(np.abs(flat["phi_ar"].mean(axis=0) - ref_phi_m))),
            "max_abs_lam_shift_vs_s1_outer": float(np.max(np.abs(flat["lam_conv"].mean(axis=0) - ref_lam_m))),
            "max_abs_phi_shift_vs_s1_full": float(np.max(np.abs(flat["phi_ar"].mean(axis=0) - np.clip(phi_m_np, -0.35, 0.90)))),
            "max_abs_lam_shift_vs_s1_full": float(np.max(np.abs(flat["lam_conv"].mean(axis=0) - np.clip(lam_m_np, 0.001, 0.12)))),
        }
        check_keys = [
            k for k in [
                "gamma", "rho", "phi_ar", "lam_conv",
                "theta_imp", "theta_mem", "theta_lvl",
                "gamma_imp", "gamma_mem", "delta_d",
                "w_rd", "w_open", "w_debt", "sigma_s", "s_i", "sigma_eps",
                "fs_path_sel",
            ]
            if k in flat
        ]
    else:
        phi_m = jnp.asarray(phi_m_np)
        phi_s = jnp.asarray(phi_s_np)
        lam_m = jnp.asarray(lam_m_np)
        lam_s = jnp.asarray(lam_s_np)
        dd_m = jnp.asarray(dd_m_np)
        dd_s = jnp.asarray(dd_s_np)
        sig_m = jnp.asarray(sig_m_np)
        sig_s = jnp.asarray(sig_s_np)

        def _causal_model():
            phi_z = numpyro.sample("phi_z", dist.Normal(0.0, 1.0).expand([J]))
            phi_ar = numpyro.deterministic("phi_ar", jnp.clip(phi_m + phi_s * phi_z, -0.35, 0.90))
            lam_z = numpyro.sample("lam_z", dist.Normal(0.0, 1.0).expand([J]))
            lam_conv = numpyro.deterministic("lam_conv", jnp.clip(lam_m + lam_s * lam_z, 0.001, 0.12))
            numpyro.sample("delta_d", dist.Normal(dd_m, dd_s))
            numpyro.sample("sigma_eps", dist.TruncatedNormal(sig_m, sig_s, low=0.02))
            _causal_body(phi_ar, lam_conv)

        mcmc = MCMC(
            NUTS(_causal_model, target_accept_prob=target_accept_prob, max_tree_depth=10, init_strategy=init_to_median(num_samples=20)),
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method=cm,
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(seed))
        by_c = mcmc.get_samples(group_by_chain=True)
        check_keys = [
            k for k in [
                "gamma", "rho", "phi_ar", "lam_conv",
                "theta_imp", "theta_mem", "theta_lvl",
                "gamma_imp", "gamma_mem", "delta_d",
                "w_rd", "w_open", "w_debt", "sigma_s", "s_i", "sigma_eps",
                "fs_path_sel",
            ]
            if k in by_c
        ]
        summ = numpyro_summary({k: np.asarray(by_c[k]) for k in check_keys}, prob=0.90)
        rhats = np.concatenate([np.atleast_1d(np.asarray(summ[k]["r_hat"])).ravel() for k in check_keys])
        esses = np.concatenate([np.atleast_1d(np.asarray(summ[k]["n_eff"])).ravel() for k in check_keys])
        divs = int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"])))
        flat = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=False).items()}
        feedback_diag = {
            "cut_mode": "sequential_prior",
            "max_abs_phi_shift_vs_s1_full": float(np.max(np.abs(flat["phi_ar"].mean(axis=0) - np.clip(phi_m_np, -0.35, 0.90)))),
            "max_abs_lam_shift_vs_s1_full": float(np.max(np.abs(flat["lam_conv"].mean(axis=0) - np.clip(lam_m_np, 0.001, 0.12)))),
        }

    # Recover implied country baseline intercepts mu_i for OOS forecasting
    S = flat["phi_ar"].shape[0]
    mu_i = np.zeros((S, N, J))
    dx_cm = stage1_prior["dx_cm"]
    dxl_cm = stage1_prior["dxl_cm"]
    xg_cm = stage1_prior["xg_cm"]
    dt_cm = stage1_prior["dt_cm"]
    tl_cm = stage1_prior["tl_cm"]
    db_cm = stage1_prior["db_cm"]
    tm = flat["theta_mem"] if use_memory else np.zeros((S, J))
    for k in range(S):
        sk = flat["s_i"][k][:, None]
        mu_i[k] = (
            dx_cm
            - flat["phi_ar"][k][None, :] * dxl_cm
            + flat["lam_conv"][k][None, :] * xg_cm
            + sk * (flat["theta_imp"][k] + tm[k])[None, :] * dt_cm
            + sk * flat["theta_lvl"][k][None, :] * tl_cm
            + flat["delta_d"][k][None, :] * db_cm
        )
    flat["mu_i"] = mu_i

    param_summary: dict[str, Any] = {}
    for k in check_keys:
        arr = flat[k]
        rh = float(np.nanmax(summ[k]["r_hat"])) if k in summ else None
        es = float(np.nanmin(summ[k]["n_eff"])) if k in summ else None
        param_summary[k] = {
            "mean": np.mean(arr, axis=0).tolist(),
            "sd": np.std(arr, axis=0).tolist(),
            "q05": np.quantile(arr, 0.05, axis=0).tolist(),
            "q50": np.quantile(arr, 0.50, axis=0).tolist(),
            "q95": np.quantile(arr, 0.95, axis=0).tolist(),
            "r_hat_max": rh,
            "ess_min": es,
        }

    return {
        "config": {
            "kind": kind,
            "use_memory": use_memory,
            "memory_prior_scale": memory_prior_scale,
            "lambda_causal": lambda_causal,
            "obs_tax_weight": obs_tax_weight,
            "use_country_rel_irf": use_country_rel_irf,
            "cut_mode": cut_mode,
            "n_cut_outer": n_cut_outer if cut_mode == "nested" else 0,
            "n_diag_outer": n_diag_outer if cut_mode == "nested" else 0,
            "fs_mode": "joint_unrestricted" if use_joint_fs else "fixed_floored",
            "cov_mode": causal_targets["cov_mode"],
            "causal_source": causal_targets["source"],
            "num_warmup": num_warmup,
            "num_samples": num_samples,
            "num_chains": num_chains,
            "n_draws": int(S),
            "year_range": [tensors.years[0], tensors.years[-1]],
            "n_countries": N,
        },
        "diagnostics": {
            "max_r_hat": float(np.nanmax(rhats)),
            "min_ess": float(np.nanmin(esses)),
            "median_ess": float(np.nanmedian(esses)),
            "n_divergences": divs,
            "feedback": feedback_diag,
            "multi_outer_cond_audit": multi_outer_audit,
        },
        "param_summary": param_summary,
        "samples": flat,
    }


def evaluate_oos_forecast(
    fit: dict[str, Any],
    full_core_df: pd.DataFrame,
    train_end: int = 2007,
    eval_start: int = 2008,
    eval_end: int = 2019,
    max_h: int = 5,
    n_draw_sub: int = 500,
    seed: int = 123,
    shock_col: str = "afg_tax_total_imp",
    pass_through_scale: float = 0.60,
    streak_cap_pp: float | None = None,
) -> dict[str, Any]:
    """Strict chronological out-of-sample forecast evaluation on held-out transitions.

    Evaluates 1-, 3-, and 5-year-ahead cumulative real GDP per capita growth on:
      (a) all held-out country-years in [eval_start, eval_end] (conditional on
          exogenous narrative fiscal shocks or realized tax changes)
      (b) major narrative tax-consolidation episodes (afg_tax_total_imp >= 0.5% GDP)
          where causal response accuracy directly governs forecast error!
    """
    cfg = fit["config"]
    kind: DistortionKind = cfg["kind"]
    use_memory: bool = cfg["use_memory"]
    samples = fit["samples"]
    rng = np.random.default_rng(seed)
    S_all = samples["phi_ar"].shape[0]
    s_idx = rng.choice(S_all, size=min(n_draw_sub, S_all), replace=False)

    tensors, _ = build_panel_tensors(full_core_df, year_min=1972, year_max=eval_end)
    years = np.array(tensors.years)
    countries = tensors.countries
    N, T_tot = len(countries), len(years)

    sub_afg = full_core_df[full_core_df["iso3"].isin(countries) & full_core_df["year"].between(1972, eval_end)]
    afg_mat = sub_afg.pivot(index="iso3", columns="year", values=shock_col).loc[countries, tensors.years].fillna(0.0).to_numpy()
    dy_mat = 100.0 * sub_afg.pivot(index="iso3", columns="year", values="d_log_y_pc").loc[countries, tensors.years].to_numpy()
    irl_idx = countries.index("IRL")

    mu_i = samples["mu_i"][s_idx]
    phi_ar = samples["phi_ar"][s_idx]
    lam_conv = samples["lam_conv"][s_idx]
    th_imp = samples["theta_imp"][s_idx]
    th_mem = samples["theta_mem"][s_idx] if use_memory else np.zeros_like(th_imp)
    th_lvl = samples["theta_lvl"][s_idx]
    g_imp = samples["gamma_imp"][s_idx]
    g_mem = samples["gamma_mem"][s_idx] if use_memory else np.zeros_like(g_imp)
    delta_d = samples["delta_d"][s_idx]
    rho = samples["rho"][s_idx] if use_memory else np.zeros_like(th_imp)
    s_i = samples["s_i"][s_idx]
    sigma_eps = samples["sigma_eps"][s_idx]
    gamma = samples["gamma"][s_idx] if kind == "quadratic" else np.zeros(len(s_idx))

    w_cd = np.stack([
        tensors.alpha_i,
        np.ones(N),
        1.0 - tensors.alpha_i,
        1.0 - tensors.alpha_i,
    ], axis=-1)

    def _np_phi(t_arr: np.ndarray, g_val: float) -> np.ndarray:
        if kind == "linear":
            return 100.0 * (t_arr - TAU_REF)
        if kind == "quadratic":
            return 100.0 * ((t_arr - TAU_REF) + 0.5 * g_val * (t_arr ** 2 - TAU_REF ** 2)) / (1.0 + g_val * TAU_REF)
        return -100.0 * (1.0 - TAU_REF) * np.log(np.clip(1.0 - t_arr, 1e-4, 1.0) / (1.0 - TAU_REF))

    # Build counterfactual forecast conditional on exogenous narrative AFG shocks (pass-through 0.63)
    # AND conditional on realized tax-to-GDP changes!
    S = len(s_idx)
    pred_narr = np.zeros((S, N, T_tot, 4))
    pred_real = np.zeros((S, N, T_tot, 4))
    # Empirical narrative-only tax path (scaled by train-period average first-stage pass-through 0.63)
    dtau_exog = pass_through_scale * afg_mat  # in pp

    for k in range(S):
        phi_t = _np_phi(tensors.tau, float(gamma[k]))
        phi_l = _np_phi(tensors.tau_lag, float(gamma[k]))
        d_phi = phi_t - phi_l
        # Scale narrative shock by local curvature slope dPhi/d(100*tau) at tau_{t-1}
        if kind == "quadratic":
            slope_l = (1.0 + float(gamma[k]) * tensors.tau_lag) / (1.0 + float(gamma[k]) * TAU_REF)
        elif kind == "wedge":
            slope_l = (1.0 - TAU_REF) / np.clip(1.0 - tensors.tau_lag, 1e-4, 1.0)
        else:
            slope_l = np.ones_like(tensors.tau_lag)
        d_phi_ex = dtau_exog * slope_l

        m_r = np.zeros((N, 4))
        m_e = np.zeros((N, 4))
        m_inv = np.zeros((N, 4))
        for t in range(T_tot):
            base = (
                mu_i[k]
                + phi_ar[k][None, :] * tensors.dx_lag[:, t, :]
                - lam_conv[k][None, :] * tensors.x_gap_lag[:, t, :]
                + g_imp[k][None, :] * tensors.dg_inv[:, t:t + 1]
                + g_mem[k][None, :] * m_inv
                - delta_d[k][None, :] * ((tensors.debt_lag[:, t:t + 1] - 60.0) / 100.0)
            )
            drag_r = (
                th_imp[k][None, :] * d_phi[:, t:t + 1]
                + th_mem[k][None, :] * m_r
                + th_lvl[k][None, :] * phi_l[:, t:t + 1]
            ) * s_i[k][:, None]
            drag_e = (
                th_imp[k][None, :] * d_phi_ex[:, t:t + 1]
                + th_mem[k][None, :] * m_e
                + th_lvl[k][None, :] * phi_l[:, t:t + 1]
            ) * s_i[k][:, None]
            pred_real[k, :, t, :] = base - drag_r
            pred_narr[k, :, t, :] = base - drag_e
            if use_memory:
                m_r = m_r * rho[k][None, :] + d_phi[:, t:t + 1] * (1.0 - rho[k][None, :])
                m_e = m_e * rho[k][None, :] + d_phi_ex[:, t:t + 1] * (1.0 - rho[k][None, :])
                if streak_cap_pp is not None:
                    # Smooth soft-saturation tanh cap capturing diminishing memory on multi-year streaks
                    m_r = streak_cap_pp * np.tanh(m_r / streak_cap_pp)
                    m_e = streak_cap_pp * np.tanh(m_e / streak_cap_pp)
                m_inv = m_inv * rho[k][None, :] + tensors.dg_inv[:, t:t + 1] * (1.0 - rho[k][None, :])

    pred_dy_r = np.einsum("sntj,nj->snt", pred_real, w_cd)
    pred_dy_e = np.einsum("sntj,nj->snt", pred_narr, w_cd)
    sig_dy = np.sqrt(np.einsum("sj,nj->sn", sigma_eps ** 2, w_cd ** 2))

    metrics: dict[str, Any] = {
        "all_oos_realized_tau": {},
        "all_oos_narrative_tau": {},
        "consolidation_episodes": {},
        "consolidation_episodes_narr": {},
    }
    eval_mask_t = (years >= eval_start) & (years <= eval_end)
    for h in [1, 3, 5]:
        if h > max_h:
            continue
        for mode, pdy, key_all, key_ep in [
            ("real", pred_dy_r, "all_oos_realized_tau", "consolidation_episodes"),
            ("narr", pred_dy_e, "all_oos_narrative_tau", "consolidation_episodes_narr"),
        ]:
            ea_l, er_l, lpd_a = [], [], []
            ee_l, eer_l, lpd_e = [], [], []
            for t in np.where(eval_mask_t)[0]:
                if t + h - 1 >= T_tot or years[t + h - 1] > eval_end:
                    continue
                yt = np.sum(dy_mat[:, t:t + h], axis=1)
                yp_d = np.sum(pdy[:, :, t:t + h], axis=2)
                ym = np.mean(yp_d, axis=0)
                ys = np.sqrt(np.var(yp_d, axis=0) + h * np.mean(sig_dy ** 2, axis=0))
                valid = np.ones(N, dtype=bool)
                if 2015 in years[t:t + h]:
                    valid[irl_idx] = False
                ytv, ymv, ysv = yt[valid], ym[valid], np.maximum(ys[valid], 0.5)
                ea_l.extend((ytv - ymv).tolist())
                er_l.extend(((ytv - ytv.mean()) - (ymv - ymv.mean())).tolist())
                lpd_a.extend((-0.5 * np.log(2.0 * np.pi * ysv ** 2) - 0.5 * ((ytv - ymv) / ysv) ** 2).tolist())

                ep = (afg_mat[:, t] >= 0.5) & valid
                if np.any(ep):
                    ytc = yt - ytv.mean()
                    ymc = ym - ymv.mean()
                    ee_l.extend((yt[ep] - ym[ep]).tolist())
                    eer_l.extend((ytc[ep] - ymc[ep]).tolist())
                    yse = np.maximum(ys[ep], 0.5)
                    lpd_e.extend((-0.5 * np.log(2.0 * np.pi * yse ** 2) - 0.5 * ((yt[ep] - ym[ep]) / yse) ** 2).tolist())

            ea, er = np.asarray(ea_l), np.asarray(er_l)
            metrics[key_all][f"h{h}"] = {
                "n": int(len(ea)),
                "rmse": float(np.sqrt(np.mean(ea ** 2))) if len(ea) else None,
                "mae": float(np.mean(np.abs(ea))) if len(ea) else None,
                "rmse_xs_demeaned": float(np.sqrt(np.mean(er ** 2))) if len(er) else None,
                "mean_lpd": float(np.mean(lpd_a)) if len(lpd_a) else None,
            }
            ee, eer = np.asarray(ee_l), np.asarray(eer_l)
            metrics[key_ep][f"h{h}"] = {
                "n": int(len(ee)),
                "rmse": float(np.sqrt(np.mean(ee ** 2))) if len(ee) else None,
                "mae": float(np.mean(np.abs(ee))) if len(ee) else None,
                "rmse_xs_demeaned": float(np.sqrt(np.mean(eer ** 2))) if len(eer) else None,
                "bias_xs_demeaned": float(np.mean(eer)) if len(eer) else None,
                "mean_lpd": float(np.mean(lpd_e)) if len(lpd_e) else None,
            }
    return metrics
