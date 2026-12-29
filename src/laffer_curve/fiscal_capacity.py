"""Endogenous budget feedback, legislated-instrument optimization, certified fiscal space,
and four distinct fiscal optima.

Implements the structural & decision-certification layer for:
  "Beyond the Laffer Curve: How Governments Shape Their Fiscal Capacity"

Components:
  1. ``compute_endogenous_budget_surfaces``: Decouples productive public spending
     from the nonlinear tax distortion potential Phi(tau). Marginal spending is
     funded strictly out of REALIZED marginal tax revenue Delta R_t = R_t - R_{t,0},
     with separate dynamics for:
       - public capital stock K^G_{t+1} = (1 - delta_G) K^G_t + I^G_t entering output
         with concave diminishing returns eta_G * log(K^G_t / K^G_{t,0}),
       - government consumption/salaries via its own empirical LP kernel K_cons(t),
       - transfers via its own empirical LP kernel K_trans(t),
       - debt retirement reducing endogenous debt-service spreads.
  2. ``compute_legislated_instrument_optimization``: Optimizes
     R_T(u) = sum_{t=0}^T beta^t tau_t(u) Y_t(u) directly over legislated exogenous
     fiscal instruments u = (u_PIT, u_CIT, u_VAT, u_prop) within empirically
     supported reform bounds, drawing from empirical 27x27 joint covariance matrices.
     Demonstrates equivalence failure of aggregate tax-to-GDP targets achieved via
     different instruments and outputs implied realized tau_T(u*_T) endogenously.
  3. ``compute_certified_fiscal_space``: Giacomini-Kitagawa (2021) identification-
     robust Bayesian probability bounds [P_min, P_max] across credible causal
     specifications, classifying local marginal reforms into 3 regions:
       - Certified positive marginal revenue / favorable effect
       - Insufficient evidence (ambiguous under statistical + ID uncertainty)
       - Certified negative marginal revenue / adverse effect
     Also marks empirical support ([20%, 48%] GDP, T <= 10 yr) vs extrapolation
     and tracks upper-boundary (80%) right-censoring explicitly.
  4. ``compute_four_fiscal_optima``: Compares dynamic Laffer (revenue), output/growth,
     debt-sustainability, and CRRA social-welfare optima (with public-good weight
     sweep and Pigouvian externality illustration).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from laffer_curve.bayesian_model import DistortionKind, PanelTensors, TAU_REF
from laffer_curve.simulation import _np_phi_tilde, _simulate_unit_factor_kernels


def _extract_lp_kernel_0_to_T(
    lp_dict: dict[str, Any],
    shock_col: str,
    T_max: int,
    *,
    decay_after_10: float = 0.92,
) -> np.ndarray:
    """Interpolate empirical LP GDP response (% per +1pp shock) over 0..T_max (log units)."""
    rm = {r["h"]: r["coefs"][shock_col]["beta"] for r in lp_dict["horizons"] if shock_col in r["coefs"] and r["h"] >= 0}
    hx = sorted(rm.keys())
    h_last = hx[-1]
    out = np.zeros(T_max + 1)
    for t in range(T_max + 1):
        if t <= h_last:
            out[t] = float(np.interp(t, hx, [rm[h] for h in hx]))
        else:
            out[t] = out[h_last] * (decay_after_10 ** (t - h_last))
    return out / 100.0


def _solve_coupled_budget_grid(
    tau_grid: np.ndarray,
    tau0: float,
    k_tau_y: np.ndarray,          # (S, T_max+1) log-GDP loss per +1pp Phi_tilde
    eta_g: np.ndarray,            # (S,) concave public-capital output elasticity
    k_cons_y: np.ndarray,         # (T_max+1,) log-GDP effect per +1% GDP gov cons
    k_trans_y: np.ndarray,        # (T_max+1,) log-GDP effect per +1% GDP transfers
    kind: DistortionKind,
    gamma: np.ndarray,            # (S,)
    *,
    phi_inv: float,
    phi_cons: float = 0.0,
    phi_trans: float = 0.0,
    inv0_share: float = 0.033,    # OECD-16 mean public investment (~3.3% GDP = 0.074 * 0.445)
    delta_g: float = 0.05,
    g0: float = 0.015,
    beta: float = 0.96,
    horizons: tuple[int, ...] = (1, 5, 10, 20, 30),
    n_iter: int = 7,
    cap_log_y: float = 3.0,
) -> dict[str, Any]:
    """Vectorized fixed-point solver for coupled (Y_t, R_t, K^G_t) across (S, G, T)."""
    S, Tp1 = k_tau_y.shape
    T_max = Tp1 - 1
    G = len(tau_grid)
    t_arr = np.arange(Tp1, dtype=float)
    y0_t = np.exp(g0 * t_arr)  # (Tp1,)
    disc_t = beta ** t_arr     # note: Y_t already includes exp(g0 * t)!
    eg = float(np.exp(g0))
    kg0_init = inv0_share * eg / max(eg - 1.0 + delta_g, 1e-4)
    kg0_t = kg0_init * y0_t
    ig0_t = inv0_share * y0_t
    r0_t = tau0 * y0_t

    phi_g = _np_phi_tilde(tau_grid, kind, gamma)  # (S, G) in pp
    phi0 = _np_phi_tilde(np.array([tau0]), kind, gamma)[:, 0]  # (S,)
    dphi = phi_g - phi0[:, None]  # (S, G)

    # Precompute tax drag (S, G, Tp1)
    tax_drag = dphi[:, :, None] * k_tau_y[:, None, :]
    y_rel = np.exp(np.clip(-tax_drag, -cap_log_y, cap_log_y))  # Y_t / Y_{t,0}

    if abs(phi_inv) > 1e-12 or abs(phi_cons) > 1e-12 or abs(phi_trans) > 1e-12:
        # Precompute lower-triangular depreciation weights for K^G_t = sum_{s<=t} (1-delta_g)^{t-s} I^G_s
        for _ in range(n_iter):
            # Realized marginal revenue as share of baseline Y_{t,0}: (tau * Y_t - tau0 * Y_{t,0}) / Y_{t,0}
            dr_share = tau_grid[None, :, None] * y_rel - tau0  # (S, G, Tp1)
            log_gain = np.zeros_like(y_rel)
            if abs(phi_inv) > 1e-12:
                # Accumulate K^G_t / K^G_{t,0} via explicit recursion along t
                kg_ratio = np.empty_like(y_rel)
                kg_prev = np.full((S, G), kg0_init)
                for t in range(Tp1):
                    ig_t = np.maximum(ig0_t[t] + phi_inv * dr_share[:, :, t] * y0_t[t], 0.10 * ig0_t[t])
                    if t == 0:
                        kg_cur = kg0_init + (ig_t - ig0_t[0])
                    else:
                        kg_cur = (1.0 - delta_g) * kg_prev + ig_t
                    kg_cur = np.maximum(kg_cur, 0.15 * kg0_t[t])
                    kg_ratio[:, :, t] = kg_cur / kg0_t[t]
                    kg_prev = kg_cur
                log_gain = log_gain + eta_g[:, None, None] * np.log(kg_ratio)
            if abs(phi_cons) > 1e-12:
                # 100 * dr_share converts share to % GDP to match LP unit (k_cons_y is log-GDP per +1% GDP)
                log_gain = log_gain + (phi_cons * 100.0) * np.clip(dr_share, -0.4, 0.4) * k_cons_y[None, None, :]
            if abs(phi_trans) > 1e-12:
                log_gain = log_gain + (phi_trans * 100.0) * np.clip(dr_share, -0.4, 0.4) * k_trans_y[None, None, :]
            y_new = np.exp(np.clip(-tax_drag + log_gain, -cap_log_y, cap_log_y))
            max_chg = float(np.max(np.abs(y_new - y_rel)))
            y_rel = 0.5 * y_rel + 0.5 * y_new
            if max_chg < 1e-5:
                break

    y_abs = y_rel * y0_t[None, None, :]
    rev_abs = tau_grid[None, :, None] * y_abs

    i0 = int(np.argmin(np.abs(tau_grid - tau0)))
    ilo, ihi = max(i0 - 1, 0), min(i0 + 1, G - 1)
    out_h: dict[str, Any] = {}
    stars_by_h: dict[int, np.ndarray] = {}
    for H in horizons:
        w = disc_t[: H + 1]
        pv_y = np.einsum("sgt,t->sg", y_abs[:, :, : H + 1], w)
        pv_r = np.einsum("sgt,t->sg", rev_abs[:, :, : H + 1], w)
        pk_idx = np.argmax(pv_r, axis=1)
        t_star = tau_grid[pk_idx]
        stars_by_h[H] = t_star
        drev = (pv_r[:, ihi] - pv_r[:, ilo]) / (tau_grid[ihi] - tau_grid[ilo])
        sfr = drev / np.maximum(pv_y[:, i0], 1e-12)
        gdp_pk_idx = np.argmax(pv_y, axis=1)
        out_h[str(H)] = {
            "T": int(H),
            "tau_star_median": float(np.median(t_star)),
            "tau_star_q05": float(np.quantile(t_star, 0.05)),
            "tau_star_q25": float(np.quantile(t_star, 0.25)),
            "tau_star_q75": float(np.quantile(t_star, 0.75)),
            "tau_star_q95": float(np.quantile(t_star, 0.95)),
            "frac_right_censored_80": float(np.mean(t_star >= tau_grid[-1] - 1e-6)),
            "frac_in_empirical_support_20_48": float(np.mean((t_star >= 0.20) & (t_star <= 0.48))),
            "sfr_at_tau0_median": float(np.median(sfr)),
            "sfr_at_tau0_q05": float(np.quantile(sfr, 0.05)),
            "sfr_at_tau0_q95": float(np.quantile(sfr, 0.95)),
            "prob_sfr_pos": float(np.mean(sfr > 0.0)),
            "prob_sfr_neg": float(np.mean(sfr < 0.0)),
            "prob_obs_above_star": float(np.mean(tau0 > t_star)),
            "tau_gdp_opt_median": float(np.median(tau_grid[gdp_pk_idx])),
            "tau_gdp_opt_q05": float(np.quantile(tau_grid[gdp_pk_idx], 0.05)),
            "tau_gdp_opt_q95": float(np.quantile(tau_grid[gdp_pk_idx], 0.95)),
        }

    sh30 = stars_by_h[30] - stars_by_h[1] if (30 in stars_by_h and 1 in stars_by_h) else np.zeros(S)
    return {
        "phi_inv": float(phi_inv),
        "phi_cons": float(phi_cons),
        "phi_trans": float(phi_trans),
        "phi_debt": float(max(0.0, 1.0 - phi_inv - phi_cons - phi_trans)),
        "horizons": out_h,
        "prob_leftward_30_1": float(np.mean(sh30 < -1e-6)),
        "median_shift_30_1_pp": float(100.0 * np.median(sh30)),
        "_y_abs": y_abs,
        "_rev_abs": rev_abs,
    }


def compute_endogenous_budget_surfaces(
    fit: dict[str, Any],
    tensors: PanelTensors,
    lp_results: dict[str, Any],
    core_df: pd.DataFrame,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
    delta_g: float = 0.05,
    n_draws: int = 800,
    seed: int = 314,
) -> dict[str, Any]:
    """Compare linear recycling vs decoupled concave endogenous public-capital feedback."""
    tau_grid = np.linspace(0.05, 0.80, 151)
    T_max = 30
    cfg = fit["config"]
    kind: DistortionKind = cfg["kind"]
    use_memory: bool = cfg["use_memory"]
    smp = fit["samples"]

    rng = np.random.default_rng(seed)
    S_all = smp["phi_ar"].shape[0]
    s_idx = rng.choice(S_all, size=min(n_draws, S_all), replace=False)
    S = len(s_idx)
    gamma = smp["gamma"][s_idx] if kind == "quadratic" else np.zeros(S)

    K_tau_f, K_inv_f = _simulate_unit_factor_kernels(smp, s_idx, T_max, use_memory)
    K_tau_f /= 100.0
    K_inv_f /= 100.0
    alpha_bar = float(np.mean(tensors.alpha_i))
    w_bar = np.array([alpha_bar, 1.0, 1.0 - alpha_bar, 1.0 - alpha_bar])
    k_tau_bar = K_tau_f @ w_bar  # (S, 31)
    k_inv_bar = K_inv_f @ w_bar  # (S, 31)

    # Empirical OECD-16 baseline public investment / GDP share (~3.3%)
    sub_pi = core_df[core_df["year"].between(1995, 2019)]["pub_inv_gdp"].dropna()
    inv0_share = float(sub_pi.mean() / 100.0) if len(sub_pi) else 0.033
    eg = float(np.exp(g0))
    kg0_init = inv0_share * eg / max(eg - 1.0 + delta_g, 1e-4)
    # 5-yr cumulative log increase in K^G from a permanent +0.01 (1% GDP) rise in I^G:
    t5 = np.arange(6, dtype=float)
    y0_5 = np.exp(g0 * t5)
    kg_base_5 = kg0_init * y0_5
    kg_shock = kg0_init
    for t in range(6):
        ig_t = (inv0_share + 0.01) * y0_5[t]
        kg_shock = kg0_init + 0.01 * y0_5[0] if t == 0 else (1.0 - delta_g) * kg_shock + ig_t
    dlog_kg_5 = float(np.log(kg_shock / kg_base_5[5]))
    # Calibrate draw-specific concave elasticity eta_g to match empirical 5-yr public-investment gain
    # (clipped non-negative to respect concave production, upper bounded at 0.25 to prevent explosive Cobb-Douglas)
    eta_g_raw = k_inv_bar[:, 5] / max(dlog_kg_5, 1e-4)
    eta_g = np.clip(eta_g_raw, 0.0, 0.25)

    # Empirical current spending & transfer kernels from pre-trend-augmented LP
    sp_blk = lp_results.get("spending_disagg_aug", lp_results["spending_disagg"])
    k_cons_y = _extract_lp_kernel_0_to_T(sp_blk["gdp_pc"], "sp_cons_inc", T_max)
    k_trans_y = _extract_lp_kernel_0_to_T(sp_blk["gdp_pc"], "sp_trans_inc", T_max)
    # Conservative cap on current-spending noise at long horizons
    k_cons_y = np.clip(k_cons_y, -0.025, 0.025)
    k_trans_y = np.clip(k_trans_y, -0.015, 0.015)

    mean_pi_sh = float(np.mean(tensors.cov_pubinv))
    mean_prod_sh = float(np.mean(tensors.cov_prod))
    broad_cur_sh = max(mean_prod_sh - mean_pi_sh, 0.0)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    policies = {
        "debt_or_lump_sum": _strip(_solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_cons_y, k_trans_y, kind, gamma,
            phi_inv=0.0, phi_cons=0.0, phi_trans=0.0, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
        )),
        "historical_transfers_100": _strip(_solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_cons_y, k_trans_y, kind, gamma,
            phi_inv=0.0, phi_cons=0.0, phi_trans=1.0, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
        )),
        "historical_pubinv_concave": _strip(_solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_cons_y, k_trans_y, kind, gamma,
            phi_inv=mean_pi_sh, phi_cons=0.0, phi_trans=0.0, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
        )),
        "historical_broad_decomposed": _strip(_solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_cons_y, k_trans_y, kind, gamma,
            phi_inv=mean_pi_sh, phi_cons=broad_cur_sh, phi_trans=0.0, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
        )),
        "historical_budget_mix": _strip(_solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_cons_y, k_trans_y, kind, gamma,
            phi_inv=mean_pi_sh, phi_cons=0.45, phi_trans=max(0.0, 1.0 - mean_pi_sh - 0.45),
            inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
        )),
        "half_pubinv_concave": _strip(_solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_cons_y, k_trans_y, kind, gamma,
            phi_inv=0.50, phi_cons=0.0, phi_trans=0.0, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
        )),
        "full_pubinv_concave": _strip(_solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_cons_y, k_trans_y, kind, gamma,
            phi_inv=1.00, phi_cons=0.0, phi_trans=0.0, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
        )),
    }

    # Sweep phi_inv in [0, 1] comparing CONCAVE endogenous public capital vs LINEAR recycling!
    phi_grid = np.linspace(0.0, 1.0, 11)
    sweep_concave = []
    for pv in phi_grid:
        sc = _solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_cons_y, k_trans_y, kind, gamma,
            phi_inv=float(pv), inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
            horizons=(1, 10, 30),
        )
        h30 = sc["horizons"]["30"]
        sweep_concave.append({
            "phi_inv": float(pv),
            "tau_star_30_median": h30["tau_star_median"],
            "tau_star_30_q05": h30["tau_star_q05"],
            "tau_star_30_q95": h30["tau_star_q95"],
            "frac_right_censored_80": h30["frac_right_censored_80"],
            "prob_leftward_30_1": sc["prob_leftward_30_1"],
            "tau_gdp_opt_30_median": h30["tau_gdp_opt_median"],
        })

    # Also compare spending-rule sensitivity on 20-year debt trajectories (fixed real vs GDP-share)
    debt_rule_comp: dict[str, Any] = {}
    psi_d = float(lp_results["debt_rate_sensitivity"]["excess60_pp_per_1pp_debt"])
    g_med = float(np.median(gamma))
    eta_med = float(np.median(eta_g))
    s_i_med = np.median(smp["s_i"][s_idx], axis=0)
    for iso in ["USA", "FRA", "ITA", "SWE", "DEU", "JPN"]:
        idx = tensors.countries.index(iso)
        wi = np.array([tensors.alpha_i[idx], 1.0, 1.0 - tensors.alpha_i[idx], 1.0 - tensors.alpha_i[idx]])
        kt_med = np.median(K_tau_f @ wi, axis=0) * float(s_i_med[idx])
        sub_all = core_df[core_df["iso3"] == iso].sort_values("year")
        d0 = float(sub_all["debt_gdp"].dropna().iloc[-1])
        t0 = float(sub_all["tax_total"].dropna().iloc[-1]) / 100.0
        sub_c = core_df[(core_df["iso3"] == iso) & (core_df["year"].isin([2017, 2018, 2019, 2022, 2023]))]
        pb_med_pct = float(sub_c["gov_pb_gdp"].median())
        rev_tot_sh = float(sub_c["gov_rev_gdp"].median()) / 100.0
        nontax_sh = max(rev_tot_sh - t0, 0.0)
        g_prim_base = t0 + nontax_sh - pb_med_pct / 100.0
        phi0_v = float(_np_phi_tilde(np.array([t0]), kind, np.array([g_med]))[0, 0])

        rules_out = {}
        for rule in ["fixed_real_spending", "constant_gdp_share_spending", "pubinv_recycle_25pct"]:
            res_deltas = {}
            for dtau in [-4.0, -2.0, 0.0, 2.0, 4.0]:
                t_new = float(np.clip(t0 + dtau / 100.0, 0.10, 0.70))
                dphi_v = float(_np_phi_tilde(np.array([t_new]), kind, np.array([g_med]))[0, 0] - phi0_v)
                if rule == "pubinv_recycle_25pct":
                    # Coupled concave K^G
                    y_rel_p = np.exp(np.clip(-dphi_v * kt_med, -3.0, 3.0))
                    for _ in range(6):
                        dr_s = t_new * y_rel_p - t0
                        kg_r = np.ones(T_max + 1)
                        kp = kg0_init
                        for tt in range(T_max + 1):
                            yt0 = np.exp(g0 * tt)
                            ig = max(inv0_share * yt0 + 0.25 * dr_s[tt] * yt0, 0.1 * inv0_share * yt0)
                            kp = kg0_init + (ig - inv0_share) if tt == 0 else (1.0 - delta_g) * kp + ig
                            kp = max(kp, 0.15 * kg0_init * yt0)
                            kg_r[tt] = kp / (kg0_init * yt0)
                        y_rel_p = 0.5 * y_rel_p + 0.5 * np.exp(np.clip(-dphi_v * kt_med + eta_med * np.log(kg_r), -3.0, 3.0))
                    log_y_p = g0 * np.arange(T_max + 1) + np.log(y_rel_p)
                else:
                    log_y_p = g0 * np.arange(T_max + 1) - dphi_v * kt_med
                d_path = [d0]
                for tt in range(1, 21):
                    gt = float(np.exp(log_y_p[tt] - log_y_p[tt - 1]) - 1.0)
                    dp = d_path[-1]
                    rt = min(0.012 + (psi_d / 100.0) * max(0.0, dp - 60.0), 0.065)
                    if rule == "constant_gdp_share_spending":
                        prim_rat = g_prim_base
                    elif rule == "pubinv_recycle_25pct":
                        dr_rat = max(0.0, t_new - t0 * float(np.exp(g0 * tt - log_y_p[tt])))
                        prim_rat = g_prim_base * float(np.exp(g0 * tt - log_y_p[tt])) + 0.25 * dr_rat
                    else:
                        prim_rat = g_prim_base * float(np.exp(g0 * tt - log_y_p[tt]))
                    dn = ((1.0 + rt) / max(1.0 + gt, 0.85)) * dp + 100.0 * (prim_rat - (t_new + nontax_sh))
                    d_path.append(float(np.clip(dn, 0.0, 350.0)))
                res_deltas[f"{dtau:+.0f}pp"] = d_path
            rules_out[rule] = res_deltas
        debt_rule_comp[iso] = {"d0": d0, "tau0": t0, "pb_base_pct": pb_med_pct, "rules": rules_out}

    return {
        "inv0_share_gdp": inv0_share,
        "delta_g": delta_g,
        "eta_g_calibrated": {
            "median": float(np.median(eta_g)),
            "mean": float(np.mean(eta_g)),
            "q05": float(np.quantile(eta_g, 0.05)),
            "q95": float(np.quantile(eta_g, 0.95)),
            "dlog_kg_5yr_per_1pp_gdp": dlog_kg_5,
        },
        "k_cons_y_h1_h3_h5_pct": [float(100 * k_cons_y[1]), float(100 * k_cons_y[3]), float(100 * k_cons_y[5])],
        "k_trans_y_h1_h3_h5_pct": [float(100 * k_trans_y[1]), float(100 * k_trans_y[3]), float(100 * k_trans_y[5])],
        "policies": policies,
        "phi_inv_sweep_concave": sweep_concave,
        "debt_rule_comparison": debt_rule_comp,
    }


def compute_legislated_instrument_optimization(
    lp_results: dict[str, Any],
    core_df: pd.DataFrame,
    *,
    tau0: float = 0.36,
    beta: float = 0.96,
    g0: float = 0.015,
    n_mc: int = 3000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Optimize R_T(u) = sum_{t=0}^T beta^t tau_t(u) Y_t(u) directly over legislated instruments u.

    Draws jointly from the empirical Ledoit-Wolf shrunk 27x27 covariance matrices across
    (gdp_pc, tax_gdp, real_rev_pc) x 9 horizons [0,1,2,3,4,5,6,8,10], preserving exact
    cross-equation correlations between output and revenue pass-through!

    Produces:
      1. Equivalence-failure test: achieving the EXACT SAME +2.0 pp realized tax-to-GDP
         increase over 5 years via Direct taxes vs Indirect/VAT vs PIT vs Property tax.
      2. Constrained optimal 4-instrument legislated reform portfolio u*_T in [-u_max, +u_max]^4
         (u_max in {2.0, 3.0}% of GDP) maximizing:
           (a) discounted real tax revenue R_T(u),
           (b) discounted real GDP Y_T(u) subject to iso-revenue R_T(u) >= R_T(0),
           (c) revenue-raising growth-efficient mix achieving R_T(u) >= 1.02 * R_T(0).
         Outputs the IMPLIED realized tax-to-GDP ratio tau_T(u*_T) endogenously!
    """
    rng = np.random.default_rng(seed)
    jc = lp_results["joint_cov"]
    hs_avail = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10])
    H_a = len(hs_avail)
    t_full = np.arange(11, dtype=float)
    disc_10 = (beta * np.exp(g0)) ** t_full

    def _draw_joint_inst(jkey: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = jc[jkey]
        b = np.asarray(d["beta"], dtype=float)
        C = np.asarray(d["cov_matrix"], dtype=float)
        Cs = 0.5 * (C + C.T) + 1e-8 * np.eye(len(b))
        L = np.linalg.cholesky(Cs)
        z = b[None, :] + rng.standard_normal((n_mc, len(b))) @ L.T
        # Ordering in compute_joint_irf_covariance: [gdp_pc(9), tax_gdp(9), real_rev_pc(9)]
        gdp_a = z[:, :H_a]
        tax_a = z[:, H_a:2 * H_a]
        rev_a = z[:, 2 * H_a:3 * H_a]
        # Vectorized linear interpolation for h=7, 9
        gdp = np.empty((n_mc, 11))
        tax = np.empty((n_mc, 11))
        rev = np.empty((n_mc, 11))
        for arr_in, arr_out in [(gdp_a, gdp), (tax_a, tax), (rev_a, rev)]:
            arr_out[:, [0, 1, 2, 3, 4, 5, 6, 8, 10]] = arr_in
            arr_out[:, 7] = 0.5 * (arr_in[:, 6] + arr_in[:, 7])
            arr_out[:, 9] = 0.5 * (arr_in[:, 7] + arr_in[:, 8])
        return gdp, tax, rev

    # 1. Exact equivalence-failure counterfactual: raise realized 5-yr avg tax/GDP by +2.0 pp!
    equiv_out: dict[str, Any] = {}
    w5 = disc_10[:6] / np.sum(disc_10[:6])
    w10 = disc_10 / np.sum(disc_10)
    inst_draws: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, jkey, label in [
        ("direct", "inst_direct", "Direct taxes (pooled)"),
        ("indirect", "inst_indirect", "Indirect / VAT"),
        ("pit", "inst_pit", "Personal income (PIT)"),
        ("cit", "inst_cit", "Corporate income (CIT)"),
        ("goods", "inst_goods", "Goods & services / VAT"),
        ("property", "inst_property", "Property tax"),
    ]:
        gdp_d, tax_d, rev_d = _draw_joint_inst(jkey)
        inst_draws[key] = (gdp_d, tax_d, rev_d)
        # Posterior mean pass-through over 5 yrs (using median/point to compute required ex-ante u)
        pt_5_med = float(np.median(tax_d[:, :6] @ w5))
        req_u = float(2.0 / pt_5_med) if pt_5_med > 0.15 else None
        if req_u is not None and abs(req_u) <= 8.0:
            # Propagate joint draws for GDP and realized revenue under u = req_u
            # Nonlinear exact formula: tau_t(u) = tau0 + (u/100)*tax_d, Y_t(u) = Y0 * exp(u * gdp_d / 100)
            tau_path = np.clip(tau0 + (req_u / 100.0) * tax_d[:, :6], 0.05, 0.85)
            y_path = np.exp(np.clip(req_u * gdp_d[:, :6] / 100.0, -1.5, 1.5))
            rev_ratio_5 = (tau_path * y_path) @ w5 / tau0
            gdp_chg_5 = 100.0 * (y_path @ w5 - 1.0)
            rev_chg_5 = 100.0 * (rev_ratio_5 - 1.0)
            tau_real_5 = 100.0 * (tau_path @ w5)
            equiv_out[key] = {
                "label": label,
                "pt_5yr_pp_per_1pp_u": pt_5_med,
                "required_legislated_u_pct_gdp": req_u,
                "realized_tau_5yr_q50": float(np.median(tau_real_5)),
                "gdp_chg_5yr_pct_q50": float(np.median(gdp_chg_5)),
                "gdp_chg_5yr_pct_q05": float(np.quantile(gdp_chg_5, 0.05)),
                "gdp_chg_5yr_pct_q95": float(np.quantile(gdp_chg_5, 0.95)),
                "rev_chg_5yr_pct_q50": float(np.median(rev_chg_5)),
                "rev_chg_5yr_pct_q05": float(np.quantile(rev_chg_5, 0.05)),
                "rev_chg_5yr_pct_q95": float(np.quantile(rev_chg_5, 0.95)),
                "prob_rev_gain": float(np.mean(rev_chg_5 > 0.0)),
            }
        else:
            equiv_out[key] = {
                "label": label,
                "pt_5yr_pp_per_1pp_u": pt_5_med,
                "required_legislated_u_pct_gdp": None,
                "note": "Insufficient 5-yr total pass-through to target +2.0 pp reliably",
            }

    # Unit (+1% GDP legislated shock) summary under empirical joint 27x27 covariance (pre-trend augmented!)
    unit_aug_summary: dict[str, Any] = {}
    for key in ["direct", "indirect", "pit", "cit", "goods", "property"]:
        gdp_d, tax_d, rev_d = inst_draws[key]
        unit_aug_summary[key] = {}
        for T in [1, 3, 5, 10]:
            wt = disc_10[: T + 1] / np.sum(disc_10[: T + 1])
            ga = gdp_d[:, : T + 1] @ wt
            ta = tax_d[:, : T + 1] @ wt
            ra = rev_d[:, : T + 1] @ wt
            # Also model-implied revenue change from tau_t(u)*Y_t(u)
            tp = np.clip(tau0 + 0.01 * tax_d[:, : T + 1], 0.05, 0.85)
            yp = np.exp(np.clip(0.01 * gdp_d[:, : T + 1], -1.5, 1.5))
            rmod = 100.0 * (((tp * yp) @ wt) / tau0 - 1.0)
            unit_aug_summary[key][str(T)] = {
                "avg_gdp_q50": float(np.median(ga)),
                "avg_gdp_q05": float(np.quantile(ga, 0.05)),
                "avg_gdp_q95": float(np.quantile(ga, 0.95)),
                "avg_total_pt_q50": float(np.median(ta)),
                "avg_total_pt_q05": float(np.quantile(ta, 0.05)),
                "avg_total_pt_q95": float(np.quantile(ta, 0.95)),
                "avg_rev_lp_q50": float(np.median(ra)),
                "avg_rev_lp_q05": float(np.quantile(ra, 0.05)),
                "avg_rev_lp_q95": float(np.quantile(ra, 0.95)),
                "avg_rev_struct_q50": float(np.median(rmod)),
                "prob_rev_lp_pos": float(np.mean(ra > 0.0)),
                "prob_rev_struct_pos": float(np.mean(rmod > 0.0)),
                "prob_gdp_neg": float(np.mean(ga < 0.0)),
            }

    # 2. Posterior-expected multi-instrument optimization over u = (u_PIT, u_CIT, u_VAT, u_prop)
    #    with modest convex quadratic adjustment/excess-burden regularization (0.04 * sum u_k^2)
    #    representing rising marginal Harberger deadweight loss inside each base.
    names4 = ["pit", "cit", "goods", "property"]
    n_opt_draws = 600
    G_mat = np.stack([inst_draws[k][0][:n_opt_draws] for k in names4], axis=1) / 100.0  # (D, 4, 11)
    P_mat = np.stack([inst_draws[k][1][:n_opt_draws] for k in names4], axis=1) / 100.0  # (D, 4, 11)
    # Mean quadratic curvature penalty matching Harberger gamma ~ 1.3 around tau0
    quad_pen = 0.008  # log GDP penalty per u_k^2 (convexity for large base shifts)

    def _eval_u(u: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (pv_rev_rel, pv_gdp_rel, avg_realized_tau) across D draws."""
        wt = disc_10[: T + 1] / np.sum(disc_10[: T + 1])
        # Linear response + quadratic convex excess burden
        log_y = np.einsum("k,dkt->dt", u, G_mat[:, :, : T + 1]) - quad_pen * float(np.sum(u ** 2))
        y_rel = np.exp(np.clip(log_y, -1.5, 1.5))
        tau_t = np.clip(tau0 + np.einsum("k,dkt->dt", u, P_mat[:, :, : T + 1]), 0.05, 0.80)
        pv_y = y_rel @ wt
        pv_r = (tau_t * y_rel) @ wt / tau0
        avg_tau = tau_t @ wt
        return pv_r, pv_y, avg_tau

    portfolios: dict[str, Any] = {}
    u_bound = 2.0  # empirically supported reform window: +/- 2.0% of GDP per instrument
    # Note: cap |sum u_k| <= 4.0% GDP and u_k in [-2, +2]
    bnds = [(-u_bound, u_bound)] * 4
    for T in [1, 5, 10]:
        # (a) Expected PV revenue maximizer E[R_T(u)] with risk-neutral objective
        res_rev = minimize(
            lambda u: -float(np.mean(_eval_u(u, T)[0])),
            x0=np.zeros(4), method="SLSQP", bounds=bnds,
            options={"ftol": 1e-8, "maxiter": 200},
        )
        # (b) Risk-adjusted (certainty-equivalent E[R] - 1.5 * Var[R]) revenue maximizer
        def _ce_rev(u):
            r, _, _ = _eval_u(u, T)
            return -float(np.mean(r) - 2.0 * np.var(r))
        res_ce = minimize(_ce_rev, x0=np.zeros(4), method="SLSQP", bounds=bnds, options={"ftol": 1e-8, "maxiter": 200})

        # (c) Iso-revenue GDP maximizer: max E[Y_T(u)] s.t. E[R_T(u)] >= 1.00 and sum |u_k|^2 <= 4.0
        res_iso = minimize(
            lambda u: -float(np.mean(_eval_u(u, T)[1])),
            x0=np.array([0.8, 0.2, -1.0, 0.2]), method="SLSQP", bounds=bnds,
            constraints=[
                {"type": "ineq", "fun": lambda u, _T=T: float(np.mean(_eval_u(u, _T)[0]) - 1.0)},
                {"type": "ineq", "fun": lambda u: 4.0 - float(np.sum(u ** 2))},
            ],
            options={"ftol": 1e-8, "maxiter": 200},
        )
        # (d) Uniform +2% GDP historical-mix hike (benchmark showing fixed-composition restriction!)
        d23 = core_df[core_df["year"] == 2023]
        sh4 = np.array([d23["tax_pit"].mean(), d23["tax_cit"].mean(), d23["tax_goods"].mean(), d23["tax_property"].mean()])
        sh4 = sh4 / np.sum(sh4)
        u_unif = 2.0 * sh4

        def _pack(u_vec: np.ndarray) -> dict[str, Any]:
            r, y, tv = _eval_u(u_vec, T)
            return {
                "u_pct_gdp": {nm: float(val) for nm, val in zip(names4, u_vec)},
                "sum_u_pct_gdp": float(np.sum(u_vec)),
                "implied_tau_pct_q50": float(100.0 * np.median(tv)),
                "implied_tau_pct_q05": float(100.0 * np.quantile(tv, 0.05)),
                "implied_tau_pct_q95": float(100.0 * np.quantile(tv, 0.95)),
                "rev_chg_pct_q50": float(100.0 * (np.median(r) - 1.0)),
                "rev_chg_pct_q05": float(100.0 * (np.quantile(r, 0.05) - 1.0)),
                "rev_chg_pct_q95": float(100.0 * (np.quantile(r, 0.95) - 1.0)),
                "gdp_chg_pct_q50": float(100.0 * (np.median(y) - 1.0)),
                "gdp_chg_pct_q05": float(100.0 * (np.quantile(y, 0.05) - 1.0)),
                "gdp_chg_pct_q95": float(100.0 * (np.quantile(y, 0.95) - 1.0)),
                "prob_rev_gain": float(np.mean(r > 1.0)),
                "prob_gdp_gain": float(np.mean(y > 1.0)),
            }

        portfolios[str(T)] = {
            "max_expected_rev": _pack(res_rev.x),
            "max_risk_adj_rev": _pack(res_ce.x),
            "iso_rev_max_gdp": _pack(res_iso.x),
            "uniform_2pp_mix": _pack(u_unif),
        }

    # Direct vs indirect 5-yr rebalancing under pre-trend-augmented joint empirical covariance
    d_gdp = inst_draws["direct"][0][:, :6] @ w5
    i_gdp = inst_draws["indirect"][0][:, :6] @ w5
    diff_5 = d_gdp - i_gdp
    return {
        "tau0": tau0,
        "u_bound_pct_gdp": u_bound,
        "quad_penalty": quad_pen,
        "equivalence_failure_plus2pp_realized_tau": equiv_out,
        "unit_shock_aug_joint_cov": unit_aug_summary,
        "optimal_portfolios": portfolios,
        "rebalance_1pp_indirect_to_direct_aug_5y": {
            "gdp_gain_pct_q50": float(np.median(diff_5)),
            "gdp_gain_pct_q05": float(np.quantile(diff_5, 0.05)),
            "gdp_gain_pct_q95": float(np.quantile(diff_5, 0.95)),
            "prob_direct_better": float(np.mean(diff_5 > 0.0)),
        },
    }


def compute_certified_fiscal_space(
    spec_surfaces: dict[str, dict[str, Any]],
    inst_opt: dict[str, Any],
    lp_results: dict[str, Any],
    *,
    core_specs: list[str],
    wide_specs: list[str],
    alpha_primary: float = 0.80,
    alpha_strict: float = 0.90,
) -> dict[str, Any]:
    """Compute Giacomini-Kitagawa (2021) identification-robust Bayesian probability bounds
    and 3-region causally certified fiscal space classification.

    Regions at threshold alpha:
      - ``certified_positive``: min_{m in M} P_m(SFR > 0 | D) >= alpha
      - ``certified_negative``: min_{m in M} P_m(SFR < 0 | D) >= alpha
      - ``insufficient_evidence``: otherwise
    """
    def _classify(p_pos_min: float, p_neg_min: float, alpha: float) -> str:
        if p_pos_min >= alpha:
            return "certified_positive"
        if p_neg_min >= alpha:
            return "certified_negative"
        return "insufficient_evidence"

    # 1. Pooled 2D (tau, T) certified fiscal-space map using each spec's unit kernels & curvature
    tau_pts = np.linspace(0.15, 0.70, 23)  # 2.5 pp grid
    hs_map = [1, 3, 5, 10, 20, 30]
    pooled_2d: dict[str, Any] = {"tau_grid_pct": (100.0 * tau_pts).tolist(), "horizons": hs_map, "core": {}, "wide": {}}
    for tag, slist in [("core", core_specs), ("wide", wide_specs)]:
        p_pos_min = np.ones((len(hs_map), len(tau_pts)))
        p_pos_max = np.zeros((len(hs_map), len(tau_pts)))
        p_pos_mix = np.zeros((len(hs_map), len(tau_pts)))
        p_neg_min = np.ones((len(hs_map), len(tau_pts)))
        for sp in slist:
            sfr_grid = np.asarray(spec_surfaces[sp]["pooled_sfr_grid_phi0"], dtype=float)  # (H, G) = P(SFR > 0)
            p_pos_min = np.minimum(p_pos_min, sfr_grid)
            p_pos_max = np.maximum(p_pos_max, sfr_grid)
            p_pos_mix += sfr_grid / len(slist)
            p_neg_min = np.minimum(p_neg_min, 1.0 - sfr_grid)
        zones_80 = [
            [_classify(float(p_pos_min[hi, gi]), float(p_neg_min[hi, gi]), alpha_primary) for gi in range(len(tau_pts))]
            for hi in range(len(hs_map))
        ]
        zones_90 = [
            [_classify(float(p_pos_min[hi, gi]), float(p_neg_min[hi, gi]), alpha_strict) for gi in range(len(tau_pts))]
            for hi in range(len(hs_map))
        ]
        pooled_2d[tag] = {
            "p_sfr_pos_min": p_pos_min.tolist(),
            "p_sfr_pos_max": p_pos_max.tolist(),
            "p_sfr_pos_mix": p_pos_mix.tolist(),
            "zones_alpha80": zones_80,
            "zones_alpha90": zones_90,
        }

    # 2. Pooled identification-robust peak range & right-censoring summary
    pooled_id_bounds: dict[str, Any] = {}
    for tag, slist in [("core", core_specs), ("wide", wide_specs)]:
        by_h = {}
        for H in ["1", "5", "10", "30"]:
            meds = [spec_surfaces[sp]["pooled_phi0_h"][H]["tau_star_median"] for sp in slist]
            q05s = [spec_surfaces[sp]["pooled_phi0_h"][H]["tau_star_q05"] for sp in slist]
            q95s = [spec_surfaces[sp]["pooled_phi0_h"][H]["tau_star_q95"] for sp in slist]
            cens = [spec_surfaces[sp]["pooled_phi0_h"][H]["frac_at_upper_bound"] for sp in slist]
            draws_mix = np.concatenate([np.asarray(spec_surfaces[sp]["pooled_tau_star_draws_phi0"][H]) for sp in slist])
            by_h[H] = {
                "median_min_pct": float(100.0 * min(meds)),
                "median_max_pct": float(100.0 * max(meds)),
                "envelope_q05_pct": float(100.0 * min(q05s)),
                "envelope_q95_pct": float(100.0 * max(q95s)),
                "mixture_median_pct": float(100.0 * np.median(draws_mix)),
                "mixture_q05_pct": float(100.0 * np.quantile(draws_mix, 0.05)),
                "mixture_q95_pct": float(100.0 * np.quantile(draws_mix, 0.95)),
                "mixture_frac_censored_80": float(np.mean(draws_mix >= 0.7999)),
                "spec_frac_censored_min": float(min(cens)),
                "spec_frac_censored_max": float(max(cens)),
            }
        pleft = [spec_surfaces[sp]["prob_leftward_30_1_phi0"] for sp in slist]
        pooled_id_bounds[tag] = {
            "specs": slist,
            "horizons": by_h,
            "prob_leftward_30_1_min": float(min(pleft)),
            "prob_leftward_30_1_max": float(max(pleft)),
            "prob_leftward_30_1_mix": float(np.mean(pleft)),
        }

    # 3. Country-level LOCAL fiscal-capacity certification right at tau_{i,2023} (ZERO extrapolation to 80%!)
    countries = sorted(spec_surfaces[core_specs[0]]["countries"].keys())
    by_country: dict[str, Any] = {}
    for iso in countries:
        c_entry: dict[str, Any] = {
            "tau_2023_pct": float(100.0 * spec_surfaces[core_specs[0]]["countries"][iso]["tau_2023"]),
            "horizons": {},
        }
        for H in ["1", "5", "10", "30"]:
            p_pos_core = [1.0 - spec_surfaces[sp]["countries"][iso][f"p_above_{H}_phi0"] for sp in core_specs]
            p_neg_core = [spec_surfaces[sp]["countries"][iso][f"p_above_{H}_phi0"] for sp in core_specs]
            sfr_meds = [spec_surfaces[sp]["countries"][iso][f"sfr_med_{H}_phi0"] for sp in core_specs]
            p_pos_inv = [1.0 - spec_surfaces[sp]["countries"][iso][f"p_above_{H}_inv"] for sp in core_specs]
            p_neg_inv = [spec_surfaces[sp]["countries"][iso][f"p_above_{H}_inv"] for sp in core_specs]
            p_pos_wide = [1.0 - spec_surfaces[sp]["countries"][iso][f"p_above_{H}_phi0"] for sp in wide_specs]
            p_neg_wide = [spec_surfaces[sp]["countries"][iso][f"p_above_{H}_phi0"] for sp in wide_specs]
            c_entry["horizons"][H] = {
                "core_p_pos_min": float(min(p_pos_core)),
                "core_p_pos_max": float(max(p_pos_core)),
                "core_p_pos_mix": float(np.mean(p_pos_core)),
                "core_p_neg_min": float(min(p_neg_core)),
                "core_p_neg_max": float(max(p_neg_core)),
                "core_sfr_med_min": float(min(sfr_meds)),
                "core_sfr_med_max": float(max(sfr_meds)),
                "zone_core_80": _classify(min(p_pos_core), min(p_neg_core), alpha_primary),
                "zone_core_90": _classify(min(p_pos_core), min(p_neg_core), alpha_strict),
                "zone_core_inv_80": _classify(min(p_pos_inv), min(p_neg_inv), alpha_primary),
                "wide_p_pos_min": float(min(p_pos_wide)),
                "wide_p_pos_max": float(max(p_pos_wide)),
                "zone_wide_80": _classify(min(p_pos_wide), min(p_neg_wide), alpha_primary),
            }
        by_country[iso] = c_entry

    # 4. Instrument-level local reform certification at T = 5 yr
    inst_cert: dict[str, Any] = {}
    usum = inst_opt["unit_shock_aug_joint_cov"]
    for key in ["direct", "indirect", "pit", "cit", "goods", "property"]:
        s5 = usum[key]["5"]
        p_rev_pos = float(s5["prob_rev_lp_pos"])
        p_gdp_pos = float(1.0 - s5["prob_gdp_neg"])
        inst_cert[key] = {
            "prob_rev_pos_5y": p_rev_pos,
            "rev_zone_80": _classify(p_rev_pos, 1.0 - p_rev_pos, alpha_primary),
            "rev_zone_90": _classify(p_rev_pos, 1.0 - p_rev_pos, alpha_strict),
            "prob_gdp_pos_5y": p_gdp_pos,
            "gdp_zone_80": _classify(p_gdp_pos, 1.0 - p_gdp_pos, alpha_primary),
        }

    # Count country classifications at T=1, 5, 10, 30
    counts = {}
    for H in ["1", "5", "10", "30"]:
        zs = [by_country[iso]["horizons"][H]["zone_core_80"] for iso in countries]
        counts[H] = {
            "certified_positive": zs.count("certified_positive"),
            "insufficient_evidence": zs.count("insufficient_evidence"),
            "certified_negative": zs.count("certified_negative"),
        }

    return {
        "alpha_primary": alpha_primary,
        "alpha_strict": alpha_strict,
        "core_specs": core_specs,
        "wide_specs": wide_specs,
        "empirical_support_box": {"tau_pct": [20.0, 48.0], "horizon_yr": [0, 10]},
        "pooled_id_bounds": pooled_id_bounds,
        "pooled_2d_map": pooled_2d,
        "by_country": by_country,
        "country_zone_counts_core80": counts,
        "instruments_5y": inst_cert,
    }


def compute_four_fiscal_optima(
    fit: dict[str, Any],
    tensors: PanelTensors,
    lp_results: dict[str, Any],
    core_df: pd.DataFrame,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
    delta_g: float = 0.05,
    crra_sigma: float = 1.5,
    n_draws: int = 600,
    seed: int = 777,
) -> dict[str, Any]:
    """Compare the four distinct fiscal optima (Revenue, Output/Growth, Debt, Social Welfare).

    Evaluated under decoupled concave endogenous public-capital feedback for the pooled
    OECD-16 economy (across horizons & spending shares) and 6 representative economies.
    Also illustrates Proposition 4's externality exception where tau^welf > tau^rev
    despite strictly positive marginal utility of private consumption (U_C > 0).
    """
    tau_grid = np.linspace(0.05, 0.80, 151)
    T_max = 30
    cfg = fit["config"]
    kind: DistortionKind = cfg["kind"]
    use_memory: bool = cfg["use_memory"]
    smp = fit["samples"]
    rng = np.random.default_rng(seed)
    s_idx = rng.choice(smp["phi_ar"].shape[0], size=min(n_draws, smp["phi_ar"].shape[0]), replace=False)
    S = len(s_idx)
    gamma = smp["gamma"][s_idx] if kind == "quadratic" else np.zeros(S)
    s_i = smp["s_i"][s_idx]

    K_tau_f, K_inv_f = _simulate_unit_factor_kernels(smp, s_idx, T_max, use_memory)
    K_tau_f /= 100.0
    K_inv_f /= 100.0
    alpha_bar = float(np.mean(tensors.alpha_i))
    w_bar = np.array([alpha_bar, 1.0, 1.0 - alpha_bar, 1.0 - alpha_bar])
    k_tau_bar = K_tau_f @ w_bar
    k_inv_bar = K_inv_f @ w_bar

    sub_pi = core_df[core_df["year"].between(1995, 2019)]["pub_inv_gdp"].dropna()
    inv0_share = float(sub_pi.mean() / 100.0) if len(sub_pi) else 0.033
    eg = float(np.exp(g0))
    kg0_init = inv0_share * eg / max(eg - 1.0 + delta_g, 1e-4)
    t5 = np.arange(6, dtype=float)
    y0_5 = np.exp(g0 * t5)
    kg_s = kg0_init
    for tt in range(6):
        ig = (inv0_share + 0.01) * y0_5[tt]
        kg_s = kg0_init + 0.01 if tt == 0 else (1.0 - delta_g) * kg_s + ig
    dlog_kg_5 = float(np.log(kg_s / (kg0_init * y0_5[5])))
    eta_g = np.clip(k_inv_bar[:, 5] / max(dlog_kg_5, 1e-4), 0.0, 0.25)

    k_zero = np.zeros(T_max + 1)
    disc_t = beta ** np.arange(T_max + 1, dtype=float)
    psi_d = float(lp_results["debt_rate_sensitivity"]["excess60_pp_per_1pp_debt"])

    def _u_crra(x: np.ndarray) -> np.ndarray:
        xc = np.maximum(x, 1e-6)
        if abs(crra_sigma - 1.0) < 1e-6:
            return np.log(xc)
        return (xc ** (1.0 - crra_sigma)) / (1.0 - crra_sigma)

    def _debt_opt_from_y(y_abs: np.ndarray, d0: float, t0: float, g_prim_base: float, nontax_sh: float, H: int, fixed_real: bool = True) -> np.ndarray:
        # Vectorized terminal debt d_H across (S, G)
        d = np.full(y_abs.shape[:2], d0)
        for tt in range(1, H + 1):
            gt = np.maximum(y_abs[:, :, tt] / np.maximum(y_abs[:, :, tt - 1], 1e-9) - 1.0, -0.15)
            rt = np.minimum(0.012 + (psi_d / 100.0) * np.maximum(0.0, d - 60.0), 0.065)
            if fixed_real:
                prim_rat = g_prim_base * (np.exp(g0 * tt) / np.maximum(y_abs[:, :, tt], 1e-9))
            else:
                prim_rat = g_prim_base
            d = np.clip(((1.0 + rt) / (1.0 + gt)) * d + 100.0 * (prim_rat - (tau_grid[None, :] + nontax_sh)), 0.0, 400.0)
        return tau_grid[np.argmin(d, axis=1)]

    def _summarize_vec(arr: np.ndarray) -> dict[str, float]:
        return {
            "median_pct": float(100.0 * np.median(arr)),
            "q05_pct": float(100.0 * np.quantile(arr, 0.05)),
            "q95_pct": float(100.0 * np.quantile(arr, 0.95)),
            "frac_censored_80": float(np.mean(arr >= 0.7999)),
        }

    # Pooled comparison across horizons at phi_inv = 0.20 (moderate productive investment recycling)
    # and at historical narrow public investment phi_inv = 0.074
    pooled_out: dict[str, Any] = {}
    for pol_lbl, pinv in [("phi_inv_0074_hist", float(np.mean(tensors.cov_pubinv))), ("phi_inv_025_mod", 0.25), ("phi_inv_000_none", 0.0)]:
        sol = _solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_zero, k_zero, kind, gamma,
            phi_inv=pinv, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
            horizons=(1, 5, 10, 20, 30),
        )
        y_abs, r_abs = sol["_y_abs"], sol["_rev_abs"]
        c_abs = (1.0 - tau_grid[None, :, None]) * y_abs
        by_h = {}
        for H in [1, 5, 10, 20, 30]:
            w = disc_t[: H + 1]
            pv_r = np.einsum("sgt,t->sg", r_abs[:, :, : H + 1], w)
            pv_y = np.einsum("sgt,t->sg", y_abs[:, :, : H + 1], w)
            t_rev = tau_grid[np.argmax(pv_r, axis=1)]
            t_gdp = tau_grid[np.argmax(pv_y, axis=1)]
            t_debt_fix = _debt_opt_from_y(y_abs, 85.0, TAU_REF, TAU_REF + 0.06, 0.06, H, fixed_real=True)
            t_debt_sh = _debt_opt_from_y(y_abs, 85.0, TAU_REF, TAU_REF + 0.06, 0.06, H, fixed_real=False)
            welf_map = {}
            for psi_g in [0.10, 0.25, 0.50]:
                u_flow = _u_crra(c_abs[:, :, : H + 1]) + psi_g * _u_crra(r_abs[:, :, : H + 1])
                pv_u = np.einsum("sgt,t->sg", u_flow, w)
                welf_map[f"psi_{psi_g:.2f}"] = _summarize_vec(tau_grid[np.argmax(pv_u, axis=1)])
            by_h[str(H)] = {
                "revenue_laffer": _summarize_vec(t_rev),
                "output_growth": _summarize_vec(t_gdp),
                "debt_fixed_real": _summarize_vec(t_debt_fix),
                "debt_gdp_share": _summarize_vec(t_debt_sh),
                "welfare": welf_map,
            }
        pooled_out[pol_lbl] = by_h

    # Proposition 4 analytical externality illustration (T = 30, median kernel, phi_inv = 0):
    # U = log(C) + 0.25 log(R) - kappa_ext * (C / Y0)  [Pigouvian congestion/carbon externality on C]
    y_med = np.median(
        _solve_coupled_budget_grid(
            tau_grid, TAU_REF, k_tau_bar, eta_g, k_zero, k_zero, kind, gamma,
            phi_inv=0.0, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta, horizons=(30,),
        )["_y_abs"],
        axis=0,
    )  # (G, 31)
    y0_t = np.exp(g0 * np.arange(31))
    r_med = tau_grid[:, None] * y_med
    c_med = (1.0 - tau_grid[:, None]) * y_med
    t_rev_med = float(100.0 * tau_grid[int(np.argmax(r_med @ disc_t))])
    pigou_demo = []
    for kappa_ext in [0.0, 0.8, 1.8, 3.0]:
        u_f = np.log(np.maximum(c_med, 1e-6)) + 0.25 * np.log(np.maximum(r_med, 1e-6)) - kappa_ext * (c_med / y0_t[None, :])
        t_w = float(100.0 * tau_grid[int(np.argmax(u_f @ disc_t))])
        pigou_demo.append({"kappa_ext": kappa_ext, "tau_welf_pct": t_w, "tau_rev_pct": t_rev_med, "exceeds_rev": t_w > t_rev_med})

    # 6 showcase countries at T = 20 (matching debt horizon!) under historical narrow pubinv
    by_country: dict[str, Any] = {}
    for iso in ["USA", "FRA", "ITA", "DEU", "SWE", "DNK"]:
        idx = tensors.countries.index(iso)
        wi = np.array([tensors.alpha_i[idx], 1.0, 1.0 - tensors.alpha_i[idx], 1.0 - tensors.alpha_i[idx]])
        kt_i = (K_tau_f @ wi) * s_i[:, idx:idx + 1]
        sub_all = core_df[core_df["iso3"] == iso].sort_values("year")
        d0 = float(sub_all["debt_gdp"].dropna().iloc[-1])
        t0 = float(sub_all["tax_total"].dropna().iloc[-1]) / 100.0
        sub_c = core_df[(core_df["iso3"] == iso) & (core_df["year"].isin([2017, 2018, 2019, 2022, 2023]))]
        pb_pct = float(sub_c["gov_pb_gdp"].median())
        rev_tot_sh = float(sub_c["gov_rev_gdp"].median()) / 100.0
        nontax_sh = max(rev_tot_sh - t0, 0.0)
        g_prim_base = t0 + nontax_sh - pb_pct / 100.0
        pinv_i = float(tensors.cov_pubinv[idx])
        sol = _solve_coupled_budget_grid(
            tau_grid, t0, kt_i, eta_g, k_zero, k_zero, kind, gamma,
            phi_inv=pinv_i, inv0_share=inv0_share, delta_g=delta_g, g0=g0, beta=beta,
            horizons=(10, 20, 30),
        )
        y_abs, r_abs = sol["_y_abs"], sol["_rev_abs"]
        c_abs = (1.0 - tau_grid[None, :, None]) * y_abs
        w20 = disc_t[:21]
        pv_r = np.einsum("sgt,t->sg", r_abs[:, :, :21], w20)
        pv_y = np.einsum("sgt,t->sg", y_abs[:, :, :21], w20)
        u_flow = _u_crra(c_abs[:, :, :21]) + 0.25 * _u_crra(r_abs[:, :, :21])
        pv_u = np.einsum("sgt,t->sg", u_flow, w20)
        by_country[iso] = {
            "tau_2023_pct": float(100.0 * t0),
            "debt_2023_pct": d0,
            "phi_inv": pinv_i,
            "revenue_laffer_T20": _summarize_vec(tau_grid[np.argmax(pv_r, axis=1)]),
            "output_growth_T20": _summarize_vec(tau_grid[np.argmax(pv_y, axis=1)]),
            "debt_fixed_real_T20": _summarize_vec(_debt_opt_from_y(y_abs, d0, t0, g_prim_base, nontax_sh, 20, fixed_real=True)),
            "debt_gdp_share_T20": _summarize_vec(_debt_opt_from_y(y_abs, d0, t0, g_prim_base, nontax_sh, 20, fixed_real=False)),
            "welfare_psi025_T20": _summarize_vec(tau_grid[np.argmax(pv_u, axis=1)]),
        }

    return {
        "crra_sigma": crra_sigma,
        "pooled": pooled_out,
        "pigouvian_counterexample_T30": pigou_demo,
        "by_country_T20": by_country,
    }


def extract_spec_certification_slice(
    fit: dict[str, Any],
    tensors: PanelTensors,
    core_df: pd.DataFrame,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
    n_draws: int = 1000,
    seed: int = 55,
) -> dict[str, Any]:
    """Extract compact SFR(tau, T) & country local SFR draws for cross-spec certification."""
    tau_pts = np.linspace(0.15, 0.70, 23)
    hs_map = [1, 3, 5, 10, 20, 30]
    tau_fine = np.linspace(0.05, 0.80, 151)
    T_max = 30
    cfg = fit["config"]
    kind: DistortionKind = cfg["kind"]
    use_memory: bool = cfg["use_memory"]
    smp = fit["samples"]
    rng = np.random.default_rng(seed)
    s_idx = rng.choice(smp["phi_ar"].shape[0], size=min(n_draws, smp["phi_ar"].shape[0]), replace=False)
    S = len(s_idx)
    gamma = smp["gamma"][s_idx] if kind == "quadratic" else np.zeros(S)
    s_i = smp["s_i"][s_idx]

    K_tau_f, K_inv_f = _simulate_unit_factor_kernels(smp, s_idx, T_max, use_memory)
    K_tau_f /= 100.0
    K_inv_f /= 100.0
    alpha_bar = float(np.mean(tensors.alpha_i))
    w_bar = np.array([alpha_bar, 1.0, 1.0 - alpha_bar, 1.0 - alpha_bar])
    k_tau_bar = K_tau_f @ w_bar
    k_inv_bar = K_inv_f @ w_bar
    disc = (beta * np.exp(g0)) ** np.arange(T_max + 1, dtype=float)

    # Pooled P(SFR(tau, T) > 0) on (H, 23) grid (phi_G = 0)
    eps = 0.005
    p_sfr_grid = np.zeros((len(hs_map), len(tau_pts)))
    for gi, tv in enumerate(tau_pts):
        t_pair = np.array([max(tv - eps, 0.02), min(tv + eps, 0.90)])
        phi_p = _np_phi_tilde(t_pair, kind, gamma)  # (S, 2)
        phi_0 = _np_phi_tilde(np.array([TAU_REF]), kind, gamma)[:, 0]
        dp = phi_p - phi_0[:, None]
        cum_y = np.zeros((S, 2))
        for t in range(T_max + 1):
            cum_y += disc[t] * np.exp(np.clip(-dp * k_tau_bar[:, t:t + 1], -3.5, 3.5))
            if t in hs_map:
                hi = hs_map.index(t)
                r_pair = t_pair[None, :] * cum_y
                p_sfr_grid[hi, gi] = float(np.mean(r_pair[:, 1] > r_pair[:, 0]))

    # Pooled tau* draws at T in {1, 5, 10, 30}
    phi_f = _np_phi_tilde(tau_fine, kind, gamma)
    phi_ref = _np_phi_tilde(np.array([TAU_REF]), kind, gamma)[:, 0]
    dp_f = phi_f - phi_ref[:, None]
    cum_f = np.zeros((S, len(tau_fine)))
    pooled_h = {}
    pooled_draws = {}
    stars = {}
    boundary_shape = {}
    for t in range(T_max + 1):
        cum_f += disc[t] * np.exp(np.clip(-dp_f * k_tau_bar[:, t:t + 1], -3.5, 3.5))
        if t in (1, 5, 10, 30):
            rev_f = tau_fine[None, :] * cum_f
            pk_i = np.argmax(rev_f, axis=1)
            ts = tau_fine[pk_i]
            stars[t] = ts
            pooled_draws[str(t)] = ts.tolist()
            # Global curve-shape audit for upper-boundary (80%) corner draws
            at_hi = pk_i == (len(tau_fine) - 1)
            n_hi = int(np.sum(at_hi))
            if n_hi > 0:
                sub_r = rev_f[at_hi]
                diffs_r = np.diff(sub_r, axis=1)
                idx_20 = int(np.argmin(np.abs(tau_fine - 0.20)))
                strict_mono_all = int(np.sum(np.all(diffs_r > 0, axis=1)))
                strict_mono_20 = int(np.sum(np.all(diffs_r[:, idx_20:] > 0, axis=1)))
                pos_slope_end = int(np.sum(diffs_r[:, -1] > 0))
                # Has any interior local maximum before hitting 80%
                has_int_peak = int(np.sum(np.any((diffs_r[:, :-1] > 0) & (diffs_r[:, 1:] < 0), axis=1)))
                boundary_shape[str(t)] = {
                    "n_at_80": n_hi,
                    "frac_at_80": float(n_hi / S),
                    "frac_strict_mono_05_80": float(strict_mono_all / n_hi),
                    "frac_strict_mono_20_80": float(strict_mono_20 / n_hi),
                    "frac_pos_slope_at_80": float(pos_slope_end / n_hi),
                    "frac_nonmonotone_bimodal": float(has_int_peak / n_hi),
                }
            else:
                boundary_shape[str(t)] = {
                    "n_at_80": 0, "frac_at_80": 0.0,
                    "frac_strict_mono_05_80": 1.0, "frac_strict_mono_20_80": 1.0,
                    "frac_pos_slope_at_80": 1.0, "frac_nonmonotone_bimodal": 0.0,
                }
            pooled_h[str(t)] = {
                "tau_star_median": float(np.median(ts)),
                "tau_star_q05": float(np.quantile(ts, 0.05)),
                "tau_star_q95": float(np.quantile(ts, 0.95)),
                "frac_at_upper_bound": float(np.mean(ts >= tau_fine[-1] - 1e-6)),
            }

    # Partially identified post-year-10 continuations (h = 11..30) anchored to h <= 10!
    k10 = k_tau_bar[:, 10:11]
    slope10 = 0.5 * (k_tau_bar[:, 10:11] - k_tau_bar[:, 8:9])
    dt_post = np.arange(1, T_max - 10 + 1, dtype=float)[None, :]  # (1, 20)
    cont_kernels: dict[str, np.ndarray] = {}
    for cname, post in [
        ("fast_mean_rev_hl5", k10 * (0.87055 ** dt_post)),
        ("slow_mean_rev_hl10", k10 * (0.93303 ** dt_post)),
        ("flat_permanent_level", np.repeat(k10, T_max - 10, axis=1)),
        ("continued_sluggish", k10 + np.maximum(slope10, 0.05 * np.abs(k10)) * np.cumsum(0.82 ** (dt_post - 1.0), axis=1)),
        ("parametric_model", k_tau_bar[:, 11:]),
    ]:
        cont_kernels[cname] = np.concatenate([k_tau_bar[:, :11], post], axis=1)

    cont_pooled_30: dict[str, Any] = {}
    cont_country_30_ppos: dict[str, dict[str, float]] = {iso: {} for iso in tensors.countries}
    for cname, kc in cont_kernels.items():
        cy_f = np.zeros((S, len(tau_fine)))
        for t in range(T_max + 1):
            cy_f += disc[t] * np.exp(np.clip(-dp_f * kc[:, t:t + 1], -3.5, 3.5))
        ts_c = tau_fine[np.argmax(tau_fine[None, :] * cy_f, axis=1)]
        # Pooled SFR at TAU_REF
        i_ref = int(np.argmin(np.abs(tau_fine - TAU_REF)))
        r_c = tau_fine[None, :] * cy_f
        sfr_c = ((r_c[:, i_ref + 1] - r_c[:, i_ref - 1]) / (tau_fine[i_ref + 1] - tau_fine[i_ref - 1])) / np.maximum(cy_f[:, i_ref], 1e-12)
        cont_pooled_30[cname] = {
            "tau_star_30_median_pct": float(100.0 * np.median(ts_c)),
            "tau_star_30_q05_pct": float(100.0 * np.quantile(ts_c, 0.05)),
            "tau_star_30_q95_pct": float(100.0 * np.quantile(ts_c, 0.95)),
            "frac_censored_80": float(np.mean(ts_c >= tau_fine[-1] - 1e-6)),
            "sfr_30_at_tau0_med": float(np.median(sfr_c)),
            "prob_sfr_30_pos": float(np.mean(sfr_c > 0.0)),
        }
        # Per-country local P(SFR_30 > 0) under this post-year-10 continuation!
        for idx, iso in enumerate(tensors.countries):
            sub = core_df[core_df["iso3"] == iso].sort_values("year")
            t0 = float(sub["tax_total"].dropna().iloc[-1]) / 100.0
            wi = np.array([tensors.alpha_i[idx], 1.0, 1.0 - tensors.alpha_i[idx], 1.0 - tensors.alpha_i[idx]])
            kt_raw = (K_tau_f @ wi) * s_i[:, idx:idx + 1]
            k10_i = kt_raw[:, 10:11]
            sl_i = 0.5 * (kt_raw[:, 10:11] - kt_raw[:, 8:9])
            if cname == "fast_mean_rev_hl5":
                pi = k10_i * (0.87055 ** dt_post)
            elif cname == "slow_mean_rev_hl10":
                pi = k10_i * (0.93303 ** dt_post)
            elif cname == "flat_permanent_level":
                pi = np.repeat(k10_i, T_max - 10, axis=1)
            elif cname == "continued_sluggish":
                pi = k10_i + np.maximum(sl_i, 0.05 * np.abs(k10_i)) * np.cumsum(0.82 ** (dt_post - 1.0), axis=1)
            else:
                pi = kt_raw[:, 11:]
            kci = np.concatenate([kt_raw[:, :11], pi], axis=1)
            t_pair = np.array([t0 - eps, t0, t0 + eps])
            dp_i = _np_phi_tilde(t_pair, kind, gamma) - _np_phi_tilde(np.array([t0]), kind, gamma)
            cy0_i = np.zeros((S, 3))
            for t in range(T_max + 1):
                cy0_i += disc[t] * np.exp(np.clip(-dp_i * kci[:, t:t + 1], -3.5, 3.5))
            r0_i = t_pair[None, :] * cy0_i
            cont_country_30_ppos[iso][cname] = float(np.mean(r0_i[:, 2] > r0_i[:, 0]))

    # Country local SFR at observed 2023 tax-to-GDP (no extrapolation!)
    c_out: dict[str, Any] = {}
    for idx, iso in enumerate(tensors.countries):
        sub = core_df[core_df["iso3"] == iso].sort_values("year")
        t0 = float(sub["tax_total"].dropna().iloc[-1]) / 100.0
        wi = np.array([tensors.alpha_i[idx], 1.0, 1.0 - tensors.alpha_i[idx], 1.0 - tensors.alpha_i[idx]])
        kt_i = (K_tau_f @ wi) * s_i[:, idx:idx + 1]
        ki_i = K_inv_f @ wi
        pinv_i = float(tensors.cov_pubinv[idx])
        t_pair = np.array([t0 - eps, t0, t0 + eps])
        dp_i = _np_phi_tilde(t_pair, kind, gamma) - _np_phi_tilde(np.array([t0]), kind, gamma)
        dg_inv = pinv_i * 100.0 * (t_pair[None, :] - t0)
        cy0 = np.zeros((S, 3))
        cyi = np.zeros((S, 3))
        rec: dict[str, float] = {"tau_2023": t0}
        for t in range(T_max + 1):
            cy0 += disc[t] * np.exp(np.clip(-dp_i * kt_i[:, t:t + 1], -3.5, 3.5))
            cyi += disc[t] * np.exp(np.clip(-dp_i * kt_i[:, t:t + 1] + dg_inv * ki_i[:, t:t + 1], -3.5, 3.5))
            if t in (1, 5, 10, 30):
                r0 = t_pair[None, :] * cy0
                ri = t_pair[None, :] * cyi
                sfr0 = ((r0[:, 2] - r0[:, 0]) / (2.0 * eps)) / np.maximum(cy0[:, 1], 1e-12)
                sfri = ((ri[:, 2] - ri[:, 0]) / (2.0 * eps)) / np.maximum(cyi[:, 1], 1e-12)
                rec[f"p_above_{t}_phi0"] = float(np.mean(sfr0 < 0.0))
                rec[f"sfr_med_{t}_phi0"] = float(np.median(sfr0))
                rec[f"p_above_{t}_inv"] = float(np.mean(sfri < 0.0))
                rec[f"sfr_med_{t}_inv"] = float(np.median(sfri))
        c_out[iso] = rec

    return {
        "pooled_sfr_grid_phi0": p_sfr_grid.tolist(),
        "pooled_phi0_h": pooled_h,
        "pooled_tau_star_draws_phi0": pooled_draws,
        "prob_leftward_30_1_phi0": float(np.mean(stars[30] < stars[1] - 1e-6)),
        "boundary_shape": boundary_shape,
        "continuation_pooled_30": cont_pooled_30,
        "continuation_country_30_ppos": cont_country_30_ppos,
        "countries": c_out,
    }


def compute_joint_instrument_portfolios_and_asymmetry(
    joint_108: dict[str, Any],
    inst_opt: dict[str, Any],
    core_df: pd.DataFrame,
    *,
    tau0: float = 0.36,
    beta: float = 0.96,
    g0: float = 0.015,
    n_mc: int = 1200,
    seed: int = 2027,
) -> dict[str, Any]:
    """Optimize legislated portfolios using the FULL 108x108 cross-instrument covariance!

    Captures same-package correlation between PIT, CIT, Goods/VAT, and Property shocks,
    compares against:
      - synchronized Webb wild-cluster bootstrap draws (from cluster scores Psi_e),
      - 3-instrument no-CIT portfolios (u_CIT = 0),
      - hike-only constrained portfolios (u_k >= 0, zero reliance on VAT cuts),
      - asymmetric VAT-cut damping omega_cut in {0.0, 0.25, 0.50, 1.0} (so a VAT cut
        delivers only omega_cut of the negative of a historical VAT hike!).
    Also computes exact +1.0 pp realized tax-to-GDP equivalence-failure rows cleanly.
    """
    rng = np.random.default_rng(seed)
    names4 = joint_108["instruments"]  # ['pit', 'cit', 'goods', 'property']
    hs = joint_108["horizons"]         # [0,1,2,3,4,5,6,8,10]
    H = len(hs)
    b = np.asarray(joint_108["beta"], dtype=float)
    C = np.asarray(joint_108["cov_matrix"], dtype=float)
    Cs = 0.5 * (C + C.T) + 1e-8 * np.eye(len(b))
    L = np.linalg.cholesky(Cs)
    z = b[None, :] + rng.standard_normal((n_mc, len(b))) @ L.T  # (n_mc, 108)

    # Unpack (n_mc, 4, 11) via linear interpolation of h=7, 9
    def _unpack(draws_108: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        D = draws_108.shape[0]
        G_m = np.empty((D, 4, 11))
        P_m = np.empty((D, 4, 11))
        R_m = np.empty((D, 4, 11))
        blk = 3 * H
        for k in range(4):
            ga = draws_108[:, k * blk: k * blk + H]
            ta = draws_108[:, k * blk + H: k * blk + 2 * H]
            ra = draws_108[:, k * blk + 2 * H: k * blk + 3 * H]
            for ain, aout in [(ga, G_m), (ta, P_m), (ra, R_m)]:
                aout[:, k, [0, 1, 2, 3, 4, 5, 6, 8, 10]] = ain
                aout[:, k, 7] = 0.5 * (ain[:, 6] + ain[:, 7])
                aout[:, k, 9] = 0.5 * (ain[:, 7] + ain[:, 8])
        return G_m / 100.0, P_m / 100.0, R_m / 100.0

    G_joint, P_joint, _ = _unpack(z)

    # Also build synchronized Webb 6-point wild-cluster bootstrap draws (G=16)
    psi_e = np.asarray(joint_108["psi_e"], dtype=float)  # (16, 108)
    G_cl = psi_e.shape[0]
    webb_pts = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    W_b = rng.choice(webb_pts, size=(n_mc, G_cl))
    z_webb = b[None, :] + (W_b @ psi_e) * np.sqrt(G_cl / max(G_cl - 1.0, 1.0))
    G_webb, P_webb, _ = _unpack(z_webb)

    disc_10 = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    quad_pen = 0.008
    u_bound = 2.0

    def _eval(u: np.ndarray, T: int, Gm: np.ndarray, Pm: np.ndarray, vat_cut_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        wt = disc_10[: T + 1] / np.sum(disc_10[: T + 1])
        u_eff = u.copy()
        # Apply sign-asymmetry damping on negative goods/VAT shifts (index 2)
        if u_eff[2] < 0.0:
            u_eff_gdp = u_eff.copy()
            u_eff_gdp[2] = vat_cut_scale * u_eff[2]
            # First-stage mechanical revenue loss of a VAT cut remains full strength!
        else:
            u_eff_gdp = u_eff
        log_y = np.einsum("k,dkt->dt", u_eff_gdp, Gm[:, :, : T + 1]) - quad_pen * float(np.sum(u ** 2))
        y_rel = np.exp(np.clip(log_y, -1.5, 1.5))
        tau_t = np.clip(tau0 + np.einsum("k,dkt->dt", u_eff, Pm[:, :, : T + 1]), 0.05, 0.80)
        pv_y = y_rel @ wt
        pv_r = (tau_t * y_rel) @ wt / tau0
        avg_tau = tau_t @ wt
        return pv_r, pv_y, avg_tau

    def _solve_ce(T: int, bnds: list[tuple[float, float]], Gm: np.ndarray, Pm: np.ndarray, vat_cut_scale: float = 1.0) -> dict[str, Any]:
        x0 = np.array([0.3 if hi > 0 else 0.0 for lo, hi in bnds], dtype=float)
        x0 = np.clip(x0, [lo for lo, _ in bnds], [hi for _, hi in bnds])
        def _obj(u):
            r, _, _ = _eval(u, T, Gm, Pm, vat_cut_scale=vat_cut_scale)
            return -float(np.mean(r) - 2.0 * np.var(r))
        res = minimize(_obj, x0=x0, method="SLSQP", bounds=bnds, options={"ftol": 1e-8, "maxiter": 200})
        r, y, tv = _eval(res.x, T, Gm, Pm, vat_cut_scale=vat_cut_scale)
        return {
            "u_pct_gdp": {nm: float(v) for nm, v in zip(names4, res.x)},
            "sum_u_pct_gdp": float(np.sum(res.x)),
            "implied_tau_pct_q50": float(100.0 * np.median(tv)),
            "rev_chg_pct_q50": float(100.0 * (np.median(r) - 1.0)),
            "rev_chg_pct_q05": float(100.0 * (np.quantile(r, 0.05) - 1.0)),
            "rev_chg_pct_q95": float(100.0 * (np.quantile(r, 0.95) - 1.0)),
            "rev_sd_pct": float(100.0 * np.std(r)),
            "gdp_chg_pct_q50": float(100.0 * (np.median(y) - 1.0)),
            "prob_rev_gain": float(np.mean(r > 1.0)),
            "prob_gdp_gain": float(np.mean(y > 1.0)),
        }

    bnds_4 = [(-u_bound, u_bound)] * 4
    bnds_nocit = [(-u_bound, u_bound), (0.0, 0.0), (-u_bound, u_bound), (-u_bound, u_bound)]
    bnds_hike_only_nocit = [(0.0, u_bound), (0.0, 0.0), (0.0, u_bound), (0.0, u_bound)]
    bnds_hike_only_4 = [(0.0, u_bound)] * 4

    joint_4, joint_nocit, webb_nocit, hike_only_nocit, hike_only_4 = {}, {}, {}, {}, {}
    for T in [1, 5, 10]:
        joint_4[str(T)] = _solve_ce(T, bnds_4, G_joint, P_joint)
        joint_nocit[str(T)] = _solve_ce(T, bnds_nocit, G_joint, P_joint)
        webb_nocit[str(T)] = _solve_ce(T, bnds_nocit, G_webb, P_webb)
        hike_only_nocit[str(T)] = _solve_ce(T, bnds_hike_only_nocit, G_joint, P_joint)
        hike_only_4[str(T)] = _solve_ce(T, bnds_hike_only_4, G_joint, P_joint)

    # Asymmetric VAT-cut damping sweep at T = 5 and T = 10 (no-CIT 3-instrument portfolio)
    asym_sweep = {}
    for T in [5, 10]:
        asym_sweep[str(T)] = {
            f"omega_{om:.2f}": _solve_ce(T, bnds_nocit, G_joint, P_joint, vat_cut_scale=om)
            for om in [0.0, 0.25, 0.50, 0.75, 1.0]
        }

    # Also build exact +1.0 pp realized tax-to-GDP equivalence failure natively
    w5 = disc_10[:6] / np.sum(disc_10[:6])
    eq1: dict[str, Any] = {}
    eq2 = inst_opt.get("equivalence_failure_plus2pp_realized_tau", {})
    for k_i, k_nm in enumerate(names4):
        pt5 = float(np.median(100.0 * P_joint[:, k_i, :6] @ w5))
        req_u = float(1.0 / pt5) if pt5 > 0.10 else None
        if req_u is not None:
            tp = np.clip(tau0 + req_u * P_joint[:, k_i, :6], 0.05, 0.85)
            yp = np.exp(np.clip(req_u * G_joint[:, k_i, :6], -1.5, 1.5))
            rc = 100.0 * (((tp * yp) @ w5) / tau0 - 1.0)
            gc = 100.0 * (yp @ w5 - 1.0)
            eq1[k_nm] = {
                "pt_5yr_pp_per_1pp_u": pt5,
                "required_u_pct_gdp": req_u,
                "gdp_chg_5yr_q50": float(np.median(gc)),
                "gdp_chg_5yr_q05": float(np.quantile(gc, 0.05)),
                "gdp_chg_5yr_q95": float(np.quantile(gc, 0.95)),
                "rev_chg_5yr_q50": float(np.median(rc)),
                "rev_chg_5yr_q05": float(np.quantile(rc, 0.05)),
                "rev_chg_5yr_q95": float(np.quantile(rc, 0.95)),
                "prob_rev_gain": float(np.mean(rc > 0.0)),
            }
    # Add pooled direct & indirect from eq2 half-scaled ratio check directly via unit shock draws
    for key_di in ["direct", "indirect"]:
        if key_di in eq2 and eq2[key_di].get("pt_5yr_pp_per_1pp_u"):
            pt5 = float(eq2[key_di]["pt_5yr_pp_per_1pp_u"])
            eq1[key_di] = {
                "pt_5yr_pp_per_1pp_u": pt5,
                "required_u_pct_gdp": float(1.0 / pt5),
                "gdp_chg_5yr_q50": float(inst_opt["unit_shock_aug_joint_cov"][key_di]["5"]["avg_gdp_q50"] / pt5),
                "rev_chg_5yr_q50": float(inst_opt["unit_shock_aug_joint_cov"][key_di]["5"]["avg_rev_lp_q50"] / pt5),
                "prob_rev_gain": float(inst_opt["unit_shock_aug_joint_cov"][key_di]["5"]["prob_rev_lp_pos"]),
            }

    return {
        "cov_dim": 108,
        "lw_shrinkage_delta": joint_108["lw_shrinkage_delta"],
        "corr_cond_number": joint_108["corr_cond_number"],
        "cross_instrument_pair_corrs": joint_108["pair_corrs"],
        "joint_108_4inst_ce": joint_4,
        "joint_108_nocit_ce": joint_nocit,
        "webb_sync_nocit_ce": webb_nocit,
        "hike_only_nocit_ce": hike_only_nocit,
        "hike_only_4inst_ce": hike_only_4,
        "vat_cut_asymmetry_sweep_nocit": asym_sweep,
        "equivalence_failure_plus1pp_realized_tau": eq1,
    }


def compute_three_tier_certification(
    spec_surfaces: dict[str, dict[str, Any]],
    audits: dict[str, Any],
    *,
    primary_spec: str,
    core_specs: list[str],
    wide_specs: list[str],
) -> dict[str, Any]:
    """Unified three-tier progressive fiscal-capacity certification framework.

    Tier 1 (Empirical): Direct LP discounted revenue D_T = sum_{h=0}^T beta^h dR_{t+h}/ds
      inside observed horizons T <= 10 (no Laffer curve reconstruction, no first-stage division).
    Tier 2 (Structural): Single-model nested cut-Bayes (unrestricted joint first stage)
      at observed and extrapolated horizons T in {1, 5, 10, 30}.
    Tier 3 (Robust): Combined Giacomini-Kitagawa (2021) cross-model identification bounds
      AND partially identified post-year-10 continuation bounds (fast/slow mean reversion,
      flat permanent level, continued sluggish drag, parametric), evaluated at BOTH
      alpha = 0.80 and alpha = 0.90!
    """
    def _cls(p_pos_lo: float, p_pos_hi: float, alpha: float) -> str:
        if p_pos_lo >= alpha:
            return "certified_positive"
        if (1.0 - p_pos_hi) >= alpha:
            return "certified_negative"
        return "insufficient_evidence"

    # 1. Pooled continuation bounds across primary spec and across core_specs x 5 continuations
    cont_names = ["fast_mean_rev_hl5", "slow_mean_rev_hl10", "flat_permanent_level", "continued_sluggish", "parametric_model"]
    prim_cont = spec_surfaces[primary_spec]["continuation_pooled_30"]
    all_core_cont_meds = [spec_surfaces[sp]["continuation_pooled_30"][c]["tau_star_30_median_pct"] for sp in core_specs for c in cont_names]
    all_core_cont_ppos = [spec_surfaces[sp]["continuation_pooled_30"][c]["prob_sfr_30_pos"] for sp in core_specs for c in cont_names]
    all_wide_cont_ppos = [spec_surfaces[sp]["continuation_pooled_30"][c]["prob_sfr_30_pos"] for sp in wide_specs for c in cont_names]

    # 2. Country-level 3-tier comparison & Tier-1 vs Tier-2 sign agreement at T = 1, 5, 10!
    countries = sorted(spec_surfaces[primary_spec]["countries"].keys())
    c_dt = audits["country_direct_D_T"]
    by_country: dict[str, Any] = {}
    sign_agree: dict[str, dict[str, Any]] = {}
    for T in ["1", "5", "10"]:
        same, total = 0, 0
        raw_vals, str_vals = [], []
        for iso in countries:
            if iso in c_dt[T]["by_country"]:
                d_eb = c_dt[T]["by_country"][iso]["D_eb"]
                s_med = spec_surfaces[primary_spec]["countries"][iso][f"sfr_med_{T}_phi0"]
                total += 1
                if (d_eb >= 0 and s_med >= 0) or (d_eb < 0 and s_med < 0):
                    same += 1
                raw_vals.append(d_eb)
                str_vals.append(s_med)
        r_corr = float(np.corrcoef(raw_vals, str_vals)[0, 1]) if len(raw_vals) >= 4 else None
        sign_agree[T] = {"n_countries": total, "n_same_sign": same, "frac_same_sign": float(same / max(total, 1)), "corr_eb_vs_sfr": r_corr}

    for iso in countries:
        # Tier 1 empirical EB at T = 1, 5, 10
        t1 = {
            T: {
                "D_eb": c_dt[T]["by_country"][iso]["D_eb"],
                "prob_pos_eb": c_dt[T]["by_country"][iso]["prob_pos_eb"],
                "zone_80": c_dt[T]["by_country"][iso]["zone_80_eb"],
                "zone_90": c_dt[T]["by_country"][iso]["zone_90_eb"],
            }
            for T in ["1", "5", "10"] if iso in c_dt[T]["by_country"]
        }
        # Tier 2 structural (primary model) at T = 1, 5, 10, 30
        t2 = {}
        for T in ["1", "5", "10", "30"]:
            pp = 1.0 - spec_surfaces[primary_spec]["countries"][iso][f"p_above_{T}_phi0"]
            t2[T] = {
                "sfr_med": spec_surfaces[primary_spec]["countries"][iso][f"sfr_med_{T}_phi0"],
                "prob_pos": float(pp),
                "zone_80": _cls(pp, pp, 0.80),
                "zone_90": _cls(pp, pp, 0.90),
            }
        # Tier 3 robust: (a) cross-model parametric at T=10, 30; (b) primary x continuations at T=30; (c) core x continuations at T=30; (d) wide x continuations at T=30
        pp_core_10 = [1.0 - spec_surfaces[sp]["countries"][iso]["p_above_10_phi0"] for sp in core_specs]
        pp_core_30 = [1.0 - spec_surfaces[sp]["countries"][iso]["p_above_30_phi0"] for sp in core_specs]
        pp_wide_30 = [1.0 - spec_surfaces[sp]["countries"][iso]["p_above_30_phi0"] for sp in wide_specs]
        pp_prim_cont = [spec_surfaces[primary_spec]["continuation_country_30_ppos"][iso][c] for c in cont_names]
        pp_core_cont = [spec_surfaces[sp]["continuation_country_30_ppos"][iso][c] for sp in core_specs for c in cont_names]
        pp_wide_cont = [spec_surfaces[sp]["continuation_country_30_ppos"][iso][c] for sp in wide_specs for c in cont_names]
        by_country[iso] = {
            "tau_2023_pct": float(100.0 * spec_surfaces[primary_spec]["countries"][iso]["tau_2023"]),
            "tier1_empirical_eb": t1,
            "tier2_structural_primary": t2,
            "tier3_core_T10": {
                "bounds": [float(min(pp_core_10)), float(max(pp_core_10))],
                "zone_80": _cls(min(pp_core_10), max(pp_core_10), 0.80),
                "zone_90": _cls(min(pp_core_10), max(pp_core_10), 0.90),
            },
            "tier3_core_param_T30": {
                "bounds": [float(min(pp_core_30)), float(max(pp_core_30))],
                "zone_80": _cls(min(pp_core_30), max(pp_core_30), 0.80),
                "zone_90": _cls(min(pp_core_30), max(pp_core_30), 0.90),
            },
            "tier3_wide_param_T30": {
                "bounds": [float(min(pp_wide_30)), float(max(pp_wide_30))],
                "zone_80": _cls(min(pp_wide_30), max(pp_wide_30), 0.80),
                "zone_90": _cls(min(pp_wide_30), max(pp_wide_30), 0.90),
            },
            "tier3_primary_cont_T30": {
                "bounds": [float(min(pp_prim_cont)), float(max(pp_prim_cont))],
                "by_cont": spec_surfaces[primary_spec]["continuation_country_30_ppos"][iso],
                "zone_80": _cls(min(pp_prim_cont), max(pp_prim_cont), 0.80),
                "zone_90": _cls(min(pp_prim_cont), max(pp_prim_cont), 0.90),
            },
            "tier3_core_x_cont_T30": {
                "bounds": [float(min(pp_core_cont)), float(max(pp_core_cont))],
                "zone_80": _cls(min(pp_core_cont), max(pp_core_cont), 0.80),
                "zone_90": _cls(min(pp_core_cont), max(pp_core_cont), 0.90),
            },
            "tier3_wide_x_cont_T30": {
                "bounds": [float(min(pp_wide_cont)), float(max(pp_wide_cont))],
                "zone_80": _cls(min(pp_wide_cont), max(pp_wide_cont), 0.80),
                "zone_90": _cls(min(pp_wide_cont), max(pp_wide_cont), 0.90),
            },
        }

    def _cnt(getter) -> dict[str, int]:
        zs = [getter(by_country[iso]) for iso in countries]
        return {
            "certified_positive": zs.count("certified_positive"),
            "insufficient_evidence": zs.count("insufficient_evidence"),
            "certified_negative": zs.count("certified_negative"),
        }

    counts_summary = {
        "tier1_eb_T1_a80": c_dt["1"]["counts_eb_80"],
        "tier1_eb_T5_a80": c_dt["5"]["counts_eb_80"],
        "tier1_eb_T10_a80": c_dt["10"]["counts_eb_80"],
        "tier1_eb_T10_a90": c_dt["10"]["counts_eb_90"],
        "tier2_prim_T10_a80": _cnt(lambda r: r["tier2_structural_primary"]["10"]["zone_80"]),
        "tier2_prim_T10_a90": _cnt(lambda r: r["tier2_structural_primary"]["10"]["zone_90"]),
        "tier2_prim_T30_a80": _cnt(lambda r: r["tier2_structural_primary"]["30"]["zone_80"]),
        "tier2_prim_T30_a90": _cnt(lambda r: r["tier2_structural_primary"]["30"]["zone_90"]),
        "tier3_core_T10_a80": _cnt(lambda r: r["tier3_core_T10"]["zone_80"]),
        "tier3_core_T10_a90": _cnt(lambda r: r["tier3_core_T10"]["zone_90"]),
        "tier3_core_param_T30_a80": _cnt(lambda r: r["tier3_core_param_T30"]["zone_80"]),
        "tier3_core_param_T30_a90": _cnt(lambda r: r["tier3_core_param_T30"]["zone_90"]),
        "tier3_wide_param_T30_a80": _cnt(lambda r: r["tier3_wide_param_T30"]["zone_80"]),
        "tier3_wide_param_T30_a90": _cnt(lambda r: r["tier3_wide_param_T30"]["zone_90"]),
        "tier3_prim_cont_T30_a80": _cnt(lambda r: r["tier3_primary_cont_T30"]["zone_80"]),
        "tier3_prim_cont_T30_a90": _cnt(lambda r: r["tier3_primary_cont_T30"]["zone_90"]),
        "tier3_core_x_cont_T30_a80": _cnt(lambda r: r["tier3_core_x_cont_T30"]["zone_80"]),
        "tier3_core_x_cont_T30_a90": _cnt(lambda r: r["tier3_core_x_cont_T30"]["zone_90"]),
        "tier3_wide_x_cont_T30_a80": _cnt(lambda r: r["tier3_wide_x_cont_T30"]["zone_80"]),
        "tier3_wide_x_cont_T30_a90": _cnt(lambda r: r["tier3_wide_x_cont_T30"]["zone_90"]),
    }

    boundary_audit = {sp: spec_surfaces[sp]["boundary_shape"] for sp in spec_surfaces}

    return {
        "continuation_classes": cont_names,
        "pooled_tier1_empirical_bounds": audits["tier1_empirical_bounds"],
        "pooled_primary_continuations_T30": prim_cont,
        "pooled_core_x_cont_T30": {
            "tau_star_median_range_pct": [float(min(all_core_cont_meds)), float(max(all_core_cont_meds))],
            "prob_sfr_pos_bounds": [float(min(all_core_cont_ppos)), float(max(all_core_cont_ppos))],
            "zone_80": _cls(min(all_core_cont_ppos), max(all_core_cont_ppos), 0.80),
            "zone_90": _cls(min(all_core_cont_ppos), max(all_core_cont_ppos), 0.90),
        },
        "pooled_wide_x_cont_T30": {
            "prob_sfr_pos_bounds": [float(min(all_wide_cont_ppos)), float(max(all_wide_cont_ppos))],
            "zone_80": _cls(min(all_wide_cont_ppos), max(all_wide_cont_ppos), 0.80),
            "zone_90": _cls(min(all_wide_cont_ppos), max(all_wide_cont_ppos), 0.90),
        },
        "tier1_vs_tier2_country_sign_agreement": sign_agree,
        "country_counts": counts_summary,
        "by_country": by_country,
        "boundary_shape_audit": boundary_audit,
    }
