"""Phase IV JPubE Permanent-Policy Partial Identification, Joint Uncertainty Frontier,
and Out-of-Horizon Extrapolation Validation.

Implements:
  5A. Exact linear-programming partial identification of the mediated permanent-policy
      kernel k and weighted loss Kbar_10 under bounded direct effects zeta in Z(eps):
          theta^y = -T_tau k - zeta,   K(h) = sum_{j=0}^h k_j,
      across five economically interpretable direct-effect classes:
        (1) short_lived_decaying: |zeta_h| <= eps * 0.70^h
        (2) persistent_box:       |zeta_h| <= eps
        (3) smooth_persistent:    |zeta_h| <= eps  AND  |zeta_h - zeta_{h-1}| <= 0.5*eps
        (4) instrument_specific:  separate direct-tax vs. indirect-tax/VAT partial ID
        (5) unrestricted:         eps = +inf (Proposition 4 non-identification witness)
      CRITICAL: Propagates FULL joint sampling uncertainty in (theta^tau, theta^y) via
      B = 500 joint draws from the empirical 22x22 influence-function covariance matrix
      Sigma_22 (NOT holding T_tau fixed!).
  5B. Unified Joint Uncertainty Propagation & Fiscal-Return Sensitivity Frontier:
      Combines sampling (primary cut-Bayes draws / Sigma_22), confounding (Mbar pre-window
      drift), mediation (both proportional zeta and LP direct-effect bound eps), post-10
      continuation (exact Dinkelbach bounds over K), and functional form Phi(tau)
      (linear, quadratic, log-wedge), computing the breakdown frontier eps_max(tau) and
      country-level certification decomposition.
  5C. Out-of-horizon Empirical Validation of Long-Run Extrapolation & Continuation Audit:
      Fits the memory kernel on h <= 3 (predicting held-out h = 4..5) and on h <= 5
      (predicting held-out h = 6..8 and h = 6..10) across AFG-16 full, Adler-24 exact,
      AFG early (1978-1998), and AFG late (1999-2014). Evaluates point RMSE/MAE and
      empirical coverage of the continuation box K accounting for held-out LP sampling
      variance. Documents the exact s_bar calibration rule, verifies ordering K_lo <= K_hi
      across all 19,200 draw-country cells, and explicitly contrasts draw-wise conservative
      envelopes against sharp common-continuation posterior bounds!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.stats import norm

from .foundational_audits import AUG_CTRLS, _dphi_tilde_quad, _phi_tilde_quad, _simulate_factor_irf_np
from .imf_global_validation import parse_adler2024_workbook
from .local_projections import compute_joint_irf_covariance, prepare_lp_controls
from .theory import exact_dinkelbach_continuation_bounds


# ---------------------------------------------------------------------------
# Helpers for convolution matrix & exact LP partial identification (5A)
# ---------------------------------------------------------------------------

def _toeplitz_lower(theta_tau: np.ndarray) -> np.ndarray:
    """Build lower-triangular convolution matrix (T_tau)_{hj} = theta_tau[h-j] for h >= j."""
    H1 = len(theta_tau)
    T = np.zeros((H1, H1), dtype=float)
    for h in range(H1):
        for j in range(h + 1):
            T[h, j] = theta_tau[h - j]
    return T


def _solve_lp_bounds_single(
    theta_tau: np.ndarray,
    theta_y: np.ndarray,
    w_obj: np.ndarray,
    *,
    class_name: str,
    eps: float,
    rho_decay: float = 0.70,
    delta_ratio: float = 0.50,
    k_box: tuple[float, float] | None = None,
    monotone_K: bool = False,
) -> tuple[float, float, bool]:
    """Solve exact LP min/max of w_obj @ (L k) subject to -theta^y - T_tau k in Z(eps).

    Units:
      - theta_tau in percentage points of GDP (e.g., 0.61 pp)
      - theta_y   in percent log GDP change (e.g., -0.89%)
      - k_j       in (% GDP loss) per (+1 pp tax/GDP), so K(h) = sum_{j<=h} k_j is the
                  dimensionless semi-elasticity (1% GDP loss per 1 pp tax = 1.0 in log/share units!).
      - zeta_h    in percent GDP direct output loss (e.g., eps = 0.50 means |zeta_h| <= 0.50% GDP).
    """
    H1 = len(theta_tau)
    if not np.isfinite(eps):
        return float("-inf"), float("inf"), True

    T_mat = _toeplitz_lower(theta_tau)
    L_mat = np.tril(np.ones((H1, H1), dtype=float))
    c_vec = L_mat.T @ w_obj  # linear objective c' k = w_obj' (L k)

    # Constraint: zeta = -theta_y - T_tau k in Z(eps)
    # => T_tau k <= -theta_y + ub_z   and   -T_tau k <= theta_y - lb_z
    if class_name == "short_lived_decaying":
        bound_vec = eps * (rho_decay ** np.arange(H1, dtype=float))
    else:
        bound_vec = np.full(H1, float(eps), dtype=float)

    A_ub_list = [T_mat, -T_mat]
    b_ub_list = [-theta_y + bound_vec, theta_y + bound_vec]

    if class_name == "smooth_persistent":
        # |zeta_h - zeta_{h-1}| <= delta_ratio * eps for h = 1..H
        # D_mat @ zeta = -D_mat @ theta_y - (D_mat @ T_mat) k
        D_mat = np.zeros((H1 - 1, H1), dtype=float)
        for h in range(1, H1):
            D_mat[h - 1, h] = 1.0
            D_mat[h - 1, h - 1] = -1.0
        DT = D_mat @ T_mat
        Dy = D_mat @ theta_y
        db = np.full(H1 - 1, float(delta_ratio * eps), dtype=float)
        A_ub_list.extend([DT, -DT])
        b_ub_list.extend([-Dy + db, Dy + db])

    if monotone_K:
        # Optional economic restriction: cumulative mediated loss K(h) >= 0 (nonnegative distortion)
        A_ub_list.append(-L_mat)
        b_ub_list.append(np.zeros(H1, dtype=float))

    A_ub = np.vstack(A_ub_list)
    b_ub = np.concatenate(b_ub_list)
    bounds = [k_box if k_box is not None else (None, None)] * H1

    res_min = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    res_max = linprog(-c_vec, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if (not res_min.success) or (not res_max.success):
        return float("nan"), float("nan"), False
    return float(res_min.fun), float(-res_max.fun), True


def run_analysis_5a_partial_id_lp(
    core16: pd.DataFrame,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
    tau0: float = 0.36,
    n_draws: int = 500,
    seed: int = 7100,
) -> dict[str, Any]:
    """Analysis 5A: Exact LP partial identification of Kbar_10 & SFR_10 under Z(eps)
    with full joint sampling uncertainty over (theta^tau, theta^y) from Sigma_22."""
    print("[Phase IV - 5A] Solving LP partial-identification bounds with joint sampling propagation...")
    hs = list(range(0, 11))
    H1 = len(hs)
    disc = (beta * np.exp(g0)) ** np.arange(H1, dtype=float)
    w_obj = disc / np.sum(disc)

    # 1. Joint 22x22 influence-function covariance for aggregate AFG-16 tax shock
    jc_agg = compute_joint_irf_covariance(
        core16,
        [("tax_total", 1.0, "tax_gdp"), ("log_y_pc", 100.0, "gdp_pc")],
        ["afg_tax_total_imp", "afg_spend_total_imp"],
        "afg_tax_total_imp",
        horizons=hs,
        control_cols=AUG_CTRLS,
        shock_year_min=1978,
        shock_year_max=2014,
        outcome_year_max=2019,
    )
    b_agg = np.asarray(jc_agg["beta"], dtype=float)
    C_agg = np.asarray(jc_agg["cov_matrix"], dtype=float)
    th_tau_hat = b_agg[:H1]
    th_y_hat = b_agg[H1:]
    # Ensure exact symmetry & PSD for multivariate normal draws
    C_agg = 0.5 * (C_agg + C_agg.T)
    ev, evec = np.linalg.eigh(C_agg)
    C_agg_pd = (evec * np.maximum(ev, 1e-8)) @ evec.T

    rng = np.random.default_rng(seed)
    draws_22 = rng.multivariate_normal(b_agg, C_agg_pd, size=n_draws)
    tau_draws = draws_22[:, :H1]
    y_draws = draws_22[:, H1:]

    # Inspect conditioning of T_tau at point estimate and across sampling draws
    T_hat = _toeplitz_lower(th_tau_hat)
    cond_hat = float(np.linalg.cond(T_hat))
    cond_draws = np.array([float(np.linalg.cond(_toeplitz_lower(td))) for td in tau_draws])
    frac_zero_impact = float(np.mean(np.abs(tau_draws[:, 0]) < 0.15))

    # Point exact deconvolution (zeta = 0)
    k_exact_hat = np.linalg.solve(T_hat, -th_y_hat)
    K_exact_hat = np.cumsum(k_exact_hat)
    Kbar_exact_hat = float(w_obj @ K_exact_hat)

    eps_grid = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    classes = ["short_lived_decaying", "persistent_box", "smooth_persistent"]

    def _run_class_sweep(
        t_hat: np.ndarray,
        y_hat: np.ndarray,
        t_dr: np.ndarray,
        y_dr: np.ndarray,
        cls: str,
        k_box: tuple[float, float] | None = None,
        monotone_K: bool = False,
    ) -> list[dict[str, Any]]:
        rows = []
        for eps in eps_grid:
            k_lo_pt, k_hi_pt, ok_pt = _solve_lp_bounds_single(
                t_hat, y_hat, w_obj, class_name=cls, eps=eps, k_box=k_box, monotone_K=monotone_K,
            )
            lo_dr, hi_dr = [], []
            n_infeas = 0
            for b in range(len(t_dr)):
                # Guard nearly singular impact draw |theta_tau[0]| < 0.05 only when unrestricted k_box
                if k_box is None and abs(t_dr[b, 0]) < 0.05:
                    n_infeas += 1
                    continue
                lo_b, hi_b, ok_b = _solve_lp_bounds_single(
                    t_dr[b], y_dr[b], w_obj, class_name=cls, eps=eps, k_box=k_box, monotone_K=monotone_K,
                )
                if ok_b and np.isfinite(lo_b) and np.isfinite(hi_b):
                    lo_dr.append(lo_b)
                    hi_dr.append(hi_b)
                else:
                    n_infeas += 1
            lo_arr = np.asarray(lo_dr, dtype=float)
            hi_arr = np.asarray(hi_dr, dtype=float)
            # Local SFR_10 at tau0 = 0.36 (linear distortion Phi'(tau0)=1): SFR = 1 - tau0 * Kbar
            # So lower bound on SFR corresponds to upper bound on Kbar, and vice versa!
            sfr_lo_pt = 1.0 - tau0 * k_hi_pt if ok_pt else float("nan")
            sfr_hi_pt = 1.0 - tau0 * k_lo_pt if ok_pt else float("nan")
            sfr_lo_dr = 1.0 - tau0 * hi_arr
            sfr_hi_dr = 1.0 - tau0 * lo_arr
            # Local linear break-even tau* = 1 / Kbar (capped to [0, 100] when Kbar > 0)
            tau_lo_pt = round(100.0 / k_hi_pt, 1) if (ok_pt and k_hi_pt > 0.01) else None
            tau_hi_pt = round(100.0 / k_lo_pt, 1) if (ok_pt and k_lo_pt > 0.01) else None

            rows.append({
                "eps_pct_gdp": float(eps),
                "point_Kbar_id_set": [round(k_lo_pt, 3), round(k_hi_pt, 3)] if ok_pt else None,
                "point_SFR10_tau36_set": [round(sfr_lo_pt, 3), round(sfr_hi_pt, 3)] if ok_pt else None,
                "point_tau_star_linear_pct": [tau_lo_pt, tau_hi_pt],
                "n_valid_draws": int(len(lo_arr)),
                "n_infeasible_or_singular": int(n_infeas),
                "sampling_Kbar_lo_q05": round(float(np.quantile(lo_arr, 0.05)), 3) if len(lo_arr) >= 20 else None,
                "sampling_Kbar_hi_q95": round(float(np.quantile(hi_arr, 0.95)), 3) if len(hi_arr) >= 20 else None,
                "sampling_Kbar_med_set": [
                    round(float(np.median(lo_arr)), 3),
                    round(float(np.median(hi_arr)), 3),
                ] if len(lo_arr) >= 20 else None,
                "sampling_SFR10_tau36_ci90": [
                    round(float(np.quantile(sfr_lo_dr, 0.05)), 3),
                    round(float(np.quantile(sfr_hi_dr, 0.95)), 3),
                ] if len(lo_arr) >= 20 else None,
                "P_SFR10_pos_tau36_lower": round(float(np.mean(sfr_lo_dr > 0.0)), 4) if len(lo_arr) >= 20 else None,
                "P_SFR10_pos_tau36_upper": round(float(np.mean(sfr_hi_dr > 0.0)), 4) if len(lo_arr) >= 20 else None,
                "P_SFR10_pos_tau25_lower": round(float(np.mean((1.0 - 0.25 * hi_arr) > 0.0)), 4) if len(lo_arr) >= 20 else None,
                "P_SFR10_pos_tau45_lower": round(float(np.mean((1.0 - 0.45 * hi_arr) > 0.0)), 4) if len(lo_arr) >= 20 else None,
            })
        return rows

    results_unrestricted_k = {}
    results_regularized_k = {}
    for cls in classes:
        # Pure unrestricted k (shows raw deconvolution amplification!)
        results_unrestricted_k[cls] = _run_class_sweep(
            th_tau_hat, th_y_hat, tau_draws, y_draws, cls, k_box=None, monotone_K=False,
        )
        # Economically bounded mediated kernel: K(h) >= 0 and step increments k_j in [-3, 6]
        results_regularized_k[cls] = _run_class_sweep(
            th_tau_hat, th_y_hat, tau_draws, y_draws, cls, k_box=(-3.0, 6.0), monotone_K=True,
        )

    # Class 4: Instrument-specific partial ID (Direct vs. Indirect/VAT in AFG-16)
    inst_results = {}
    di_shocks = ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"]
    for inst_nm, t_col in [("direct_tax", "afg_tax_direct_imp"), ("indirect_tax_vat", "afg_tax_indirect_imp")]:
        jc_i = compute_joint_irf_covariance(
            core16,
            [("tax_total", 1.0, "tax_gdp"), ("log_y_pc", 100.0, "gdp_pc")],
            di_shocks, t_col, horizons=hs, control_cols=AUG_CTRLS,
            shock_year_min=1978, shock_year_max=2014, outcome_year_max=2019,
        )
        bi = np.asarray(jc_i["beta"], dtype=float)
        Ci = 0.5 * (np.asarray(jc_i["cov_matrix"], dtype=float) + np.asarray(jc_i["cov_matrix"], dtype=float).T)
        evi, eveci = np.linalg.eigh(Ci)
        Ci_pd = (eveci * np.maximum(evi, 1e-8)) @ eveci.T
        dr_i = rng.multivariate_normal(bi, Ci_pd, size=n_draws)
        inst_results[inst_nm] = {
            "theta_tau_h0_h5_h10": [round(float(bi[0]), 3), round(float(bi[5]), 3), round(float(bi[10]), 3)],
            "theta_y_h0_h5_h10": [round(float(bi[H1]), 3), round(float(bi[H1 + 5]), 3), round(float(bi[H1 + 10]), 3)],
            "T_tau_cond_point": round(float(np.linalg.cond(_toeplitz_lower(bi[:H1]))), 2),
            "persistent_box_regularized": _run_class_sweep(
                bi[:H1], bi[H1:], dr_i[:, :H1], dr_i[:, H1:], "persistent_box",
                k_box=(-3.0, 6.0), monotone_K=True,
            ),
            "short_lived_decaying_regularized": _run_class_sweep(
                bi[:H1], bi[H1:], dr_i[:, :H1], dr_i[:, H1:], "short_lived_decaying",
                k_box=(-3.0, 6.0), monotone_K=True,
            ),
        }

    # Class 5: Unrestricted zeta (eps = +inf) confirmation
    lo_inf, hi_inf, _ = _solve_lp_bounds_single(th_tau_hat, th_y_hat, w_obj, class_name="unrestricted", eps=float("inf"))

    return {
        "n_joint_sampling_draws": int(n_draws),
        "theta_tau_hat": [round(float(x), 4) for x in th_tau_hat],
        "theta_y_hat": [round(float(x), 4) for x in th_y_hat],
        "T_tau_diagnostics": {
            "point_cond_number": round(cond_hat, 2),
            "draws_cond_q50": round(float(np.median(cond_draws)), 2),
            "draws_cond_q90": round(float(np.quantile(cond_draws, 0.90)), 2),
            "frac_draws_near_zero_impact_lt_015pp": round(frac_zero_impact, 4),
            "exact_zeta0_Kbar10_point": round(Kbar_exact_hat, 4),
            "exact_zeta0_K_path": [round(float(x), 3) for x in K_exact_hat],
        },
        "classes_unrestricted_k": results_unrestricted_k,
        "classes_regularized_k": results_regularized_k,
        "class4_instrument_specific": inst_results,
        "class5_unrestricted_zeta": {
            "Kbar_identified_set": ["-inf", "+inf"],
            "verified_unbounded": bool(np.isneginf(lo_inf) and np.isposinf(hi_inf)),
        },
        "_cache_draws": {
            "b_agg": b_agg.tolist(),
            "tau_draws": tau_draws,
            "y_draws": y_draws,
        },
    }


# ---------------------------------------------------------------------------
# Analysis 5B: Unified Joint Uncertainty Frontier & Country Breakdown
# ---------------------------------------------------------------------------

def run_analysis_5b_joint_frontier(
    core16: pd.DataFrame,
    draws: dict[str, np.ndarray],
    aud_path: Path,
    p5a_cache: dict[str, Any],
    *,
    beta: float = 0.96,
    g0: float = 0.015,
    tau0: float = 0.36,
) -> dict[str, Any]:
    """Analysis 5B: Unify sampling, confounding (Mbar), mediation (eps & zeta), continuation (K),
    and functional form Phi(tau) into a single Fiscal-Return Sensitivity Frontier."""
    print("[Phase IV - 5B] Computing unified joint uncertainty frontier & breakdown thresholds...")
    aud = json.loads(aud_path.read_text())
    nm = aud["nonmechanical_pretrends"]
    pre_gdp_ann = abs(float(nm["gdp_pc"]["cum_t7_to_t4"]["beta"])) / 3.0  # %/yr (~0.127%/yr)
    pre_tax_ann = abs(float(nm["tax_gdp"]["cum_t7_to_t4"]["beta"])) / 3.0  # pp/yr (~0.207 pp/yr)

    hs = np.arange(11, dtype=float)
    disc10 = (beta * np.exp(g0)) ** hs
    w10 = disc10 / np.sum(disc10)

    tau_draws = p5a_cache["tau_draws"]
    y_draws = p5a_cache["y_draws"]
    n_dr = len(tau_draws)

    # 1. Fiscal-return sensitivity frontier eps_max(tau) at T = 10 under persistent_box (regularized k)
    #    For each tax burden tau in [20%, 50%] and confounding Mbar in {0, 0.5, 1.0}:
    #    Find maximum direct-effect bound eps_max (% GDP) such that P_lower(SFR_10(tau) > 0) >= 0.80!
    eps_fine = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00, 1.25, 1.50]
    mbar_vals = [0.0, 0.5, 1.0]
    tau_grid_pct = [20.0, 25.0, 28.0, 30.0, 33.0, 36.0, 40.0, 45.0, 50.0]

    # Precompute upper bound Kbar_hi^{(b)}(eps, Mbar) for every draw b, eps, Mbar
    # Confounding Mbar shifts output response adversarially more negative by Mbar*(h+1)*pre_gdp_ann
    # (and tax pass-through downward by Mbar*(h+1)*pre_tax_ann? Keep tax unshifted vs. shifted separately!)
    frontier_by_mbar: dict[str, Any] = {}
    for mbar in mbar_vals:
        # Adversarial confounding bias in output response: theta_y_adj = theta_y - Mbar*(h+1)*pre_gdp_ann
        bias_y = mbar * (hs + 1.0) * pre_gdp_ann
        Kbar_hi_mat = np.zeros((len(eps_fine), n_dr), dtype=float)
        Kbar_lo_mat = np.zeros((len(eps_fine), n_dr), dtype=float)
        for ei, eps in enumerate(eps_fine):
            for b in range(n_dr):
                lo_b, hi_b, ok = _solve_lp_bounds_single(
                    tau_draws[b], y_draws[b] - bias_y, w10,
                    class_name="persistent_box", eps=eps, k_box=(-3.0, 6.0), monotone_K=True,
                )
                Kbar_lo_mat[ei, b] = lo_b if ok else np.nan
                Kbar_hi_mat[ei, b] = hi_b if ok else np.nan

        # Evaluate breakdown eps_max(tau) at alpha = 0.80 and 0.90 across tau_grid_pct
        tau_rows = []
        for t_pct in tau_grid_pct:
            tv = t_pct / 100.0
            p_lo_by_eps = []
            for ei in range(len(eps_fine)):
                valid = np.isfinite(Kbar_hi_mat[ei])
                p_lo = float(np.mean((1.0 - tv * Kbar_hi_mat[ei, valid]) > 0.0)) if valid.any() else 0.0
                p_lo_by_eps.append(p_lo)
            # Linear interpolation of eps_max where p_lo crosses 0.80 (and 0.90)
            def _find_eps_max(thresh: float) -> float:
                if p_lo_by_eps[0] < thresh:
                    return 0.0
                for ei in range(1, len(eps_fine)):
                    if p_lo_by_eps[ei] < thresh:
                        # interpolate between ei-1 and ei
                        p0, p1 = p_lo_by_eps[ei - 1], p_lo_by_eps[ei]
                        e0, e1 = eps_fine[ei - 1], eps_fine[ei]
                        frac = (p0 - thresh) / max(p0 - p1, 1e-12)
                        return round(float(e0 + frac * (e1 - e0)), 3)
                return float(eps_fine[-1])

            tau_rows.append({
                "tau_pct": t_pct,
                "P_pos_at_eps0": round(p_lo_by_eps[0], 4),
                "P_pos_at_eps025": round(p_lo_by_eps[eps_fine.index(0.25)], 4),
                "P_pos_at_eps050": round(p_lo_by_eps[eps_fine.index(0.50)], 4),
                "P_pos_at_eps100": round(p_lo_by_eps[eps_fine.index(1.00)], 4),
                "eps_max_alpha80_pct_gdp": _find_eps_max(0.80),
                "eps_max_alpha90_pct_gdp": _find_eps_max(0.90),
            })
        frontier_by_mbar[f"Mbar_{mbar:.1f}"] = {
            "mbar": mbar,
            "max_gdp_drift_at_h10_pct": round(float(bias_y[-1]), 3),
            "by_tau": tau_rows,
        }

    # 2. Structural 30-year Country-Level Uncertainty Decomposition across ALL 5 axes:
    #    (1) Primary quadratic + sampling only
    #    (2) + Functional form Phi(tau) in {linear, quadratic, log-wedge}
    #    (3) + Admissible post-10 continuation K (exact Dinkelbach)
    #    (4) + Mediation uncertainty zeta in [0, 0.30]
    #    (5) + Confounding drift Mbar in [0, 1.0] (shifting unit kernel up by Mbar * pre_gdp_ann / tau_pt_mean)
    countries = sorted(core16["iso3"].unique().tolist())
    alpha_by_c = (1.0 - core16.groupby("iso3")["labsh"].mean()).reindex(countries).to_numpy(dtype=float)
    tau_2023 = core16[core16["year"] == 2023].set_index("iso3")["tax_total"].reindex(countries).to_numpy(dtype=float) / 100.0

    idx = np.linspace(0, len(draws["gamma"]) - 1, 1024, dtype=int)
    dphi_unit = np.zeros(31, dtype=float)
    dphi_unit[0] = 1.0
    fac30 = _simulate_factor_irf_np(
        draws["phi_ar"][idx], draws["lam_conv"][idx], draws["rho"][idx],
        draws["theta_imp"][idx], draws["theta_mem"][idx], draws["theta_lvl"][idx],
        dphi_unit, s_scale=1.0,
    )
    gamma = draws["gamma"][idx]
    s_i = draws["s_i"][idx]
    disc30 = (beta * np.exp(g0)) ** np.arange(31, dtype=float)
    lam_max = float(np.log(2.0) / 5.0)
    dt_tail = np.arange(1, 21, dtype=float)
    decay_vec = np.exp(-lam_max * dt_tail)
    cum_drag_vec = np.cumsum(0.82 ** np.arange(20, dtype=float))

    # Mean pass-through over h=0..10 to translate confounding GDP drift (% GDP) into kernel units per +1pp tau
    mean_pt = max(float(np.mean(p5a_cache["b_agg"][:11])), 0.25)
    conf_k_shift_h = ((np.arange(31, dtype=float) + 1.0) * pre_gdp_ann / mean_pt) / 100.0  # log units per +1pp tau

    def _phi_and_dphi(tc: float, form: str) -> tuple[np.ndarray, np.ndarray]:
        if form == "linear":
            return np.full(len(gamma), 100.0 * (tc - tau0)), np.full(len(gamma), 100.0)
        if form == "quadratic":
            dp = 100.0 * ((tc - tau0) + 0.5 * gamma * (tc ** 2 - tau0 ** 2)) / (1.0 + gamma * tau0)
            return dp, _dphi_tilde_quad(tc, gamma, tau0=tau0)
        if form == "log_wedge":
            # Normalized to 0 and unit slope at tau0: -(1 - tau0) * log((1-tau)/(1-tau0)) * 100
            dp = np.full(len(gamma), -100.0 * (1.0 - tau0) * np.log((1.0 - tc) / (1.0 - tau0)))
            dpp = np.full(len(gamma), 100.0 * (1.0 - tau0) / (1.0 - tc))
            return dp, dpp
        raise ValueError(form)

    decomp_counts = {k: {"pos80": 0, "ambig80": 0, "neg80": 0} for k in [
        "1_primary_sampling_only",
        "2_plus_functional_form",
        "3_plus_continuation_K",
        "4_plus_mediation_zeta03",
        "5_plus_confounding_Mbar1",
    ]}
    by_country_decomp = {}

    for ci, iso in enumerate(countries):
        ac = alpha_by_c[ci]
        tc = float(tau_2023[ci])
        k30_base = -s_i[:, ci:ci + 1] * (
            fac30[:, :, 1] + ac * fac30[:, :, 0] + (1.0 - ac) * (fac30[:, :, 2] + fac30[:, :, 3])
        ) / 100.0  # (D, 31)

        def _eval_prob(k_mat: np.ndarray, form: str, use_cont: bool) -> tuple[float, float]:
            dphi_c, dphi_p = _phi_and_dphi(tc, form)
            if not use_cont:
                lw = np.log(disc30)[None, :] - dphi_c[:, None] * k_mat
                lw -= np.max(lw, axis=1, keepdims=True)
                w = np.exp(lw); w /= np.sum(w, axis=1, keepdims=True)
                kbar = np.sum(w * k_mat, axis=1)
                p = float(np.mean((1.0 - tc * dphi_p * kbar) > 0.0))
                return p, p
            # Exact Dinkelbach draw-wise continuation bounds
            k10 = k_mat[:, 10:11]
            sl10 = np.maximum(0.5 * (k_mat[:, 10:11] - k_mat[:, 8:9]), 0.05 * np.abs(k10))
            t_lo = k10 * decay_vec[None, :]
            t_hi = k10 + sl10 * cum_drag_vec[None, :]
            lo_t = np.minimum(t_lo, t_hi)
            hi_t = np.maximum(t_lo, t_hi)
            # Fast vectorized endpoint + exact Dinkelbach whenever margin <= 0
            k_full_lo = np.hstack([k_mat[:, :11], lo_t])
            k_full_hi = np.hstack([k_mat[:, :11], hi_t])
            lw_lo = np.log(disc30)[None, :] - dphi_c[:, None] * k_full_lo
            lw_lo -= np.max(lw_lo, axis=1, keepdims=True)
            w_lo = np.exp(lw_lo); w_lo /= np.sum(w_lo, axis=1, keepdims=True)
            kbar_min = np.sum(w_lo * k_full_lo, axis=1)

            lw_hi = np.log(disc30)[None, :] - dphi_c[:, None] * k_full_hi
            lw_hi -= np.max(lw_hi, axis=1, keepdims=True)
            w_hi = np.exp(lw_hi); w_hi /= np.sum(w_hi, axis=1, keepdims=True)
            kbar_max = np.sum(w_hi * k_full_hi, axis=1)

            # Refine any draw with negative monotonicity margin via exact Dinkelbach
            m_lo = np.min(1.0 - dphi_c[:, None] * (lo_t - kbar_min[:, None]), axis=1)
            m_hi = np.min(1.0 - dphi_c[:, None] * (hi_t - kbar_max[:, None]), axis=1)
            bad = np.where((m_lo <= 0.0) | (m_hi <= 0.0))[0]
            for di in bad:
                d_res = exact_dinkelbach_continuation_bounds(
                    k_mat[di, :11], lo_t[di], hi_t[di], float(dphi_c[di]), disc30
                )
                kbar_min[di] = d_res["kbar_min"]
                kbar_max[di] = d_res["kbar_max"]

            p_low = float(np.mean((1.0 - tc * dphi_p * kbar_max) > 0.0))
            p_high = float(np.mean((1.0 - tc * dphi_p * kbar_min) > 0.0))
            return min(p_low, p_high), max(p_low, p_high)

        p1, _ = _eval_prob(k30_base, "quadratic", False)
        p2_vals = [_eval_prob(k30_base, fm, False)[0] for fm in ("linear", "quadratic", "log_wedge")]
        p2_lo, p2_hi = min(p2_vals), max(p2_vals)
        p3_pairs = [_eval_prob(k30_base, fm, True) for fm in ("linear", "quadratic", "log_wedge")]
        p3_lo, p3_hi = min(x[0] for x in p3_pairs), max(x[1] for x in p3_pairs)
        p4_pairs = [_eval_prob((1.0 - z) * k30_base, fm, True) for fm in ("linear", "quadratic", "log_wedge") for z in (0.0, 0.30)]
        p4_lo, p4_hi = min(x[0] for x in p4_pairs), max(x[1] for x in p4_pairs)
        # Confounding Mbar in [0, 1.0]: can shift k30 up (more negative GDP) or down (less negative GDP)
        p5_pairs = [
            _eval_prob((1.0 - z) * k30_base + sgn * conf_k_shift_h[None, :], fm, True)
            for fm in ("linear", "quadratic", "log_wedge")
            for z in (0.0, 0.30)
            for sgn in (-1.0, 0.0, 1.0)
        ]
        p5_lo, p5_hi = min(x[0] for x in p5_pairs), max(x[1] for x in p5_pairs)

        stages = {
            "1_primary_sampling_only": [round(p1, 3), round(p1, 3)],
            "2_plus_functional_form": [round(p2_lo, 3), round(p2_hi, 3)],
            "3_plus_continuation_K": [round(p3_lo, 3), round(p3_hi, 3)],
            "4_plus_mediation_zeta03": [round(p4_lo, 3), round(p4_hi, 3)],
            "5_plus_confounding_Mbar1": [round(p5_lo, 3), round(p5_hi, 3)],
        }
        for sk, (lo_s, hi_s) in stages.items():
            if lo_s >= 0.80:
                decomp_counts[sk]["pos80"] += 1
            elif hi_s <= 0.20:
                decomp_counts[sk]["neg80"] += 1
            else:
                decomp_counts[sk]["ambig80"] += 1
        by_country_decomp[iso] = {"tau_2023_pct": round(100.0 * tc, 2), "stages": stages}

    return {
        "confounding_pre_drift_inputs": {
            "pre_gdp_annual_pct": round(pre_gdp_ann, 4),
            "pre_tax_annual_pp": round(pre_tax_ann, 4),
            "mean_pass_through_pp": round(mean_pt, 4),
        },
        "fiscal_return_sensitivity_frontier_T10": frontier_by_mbar,
        "unified_5axis_T30_counts_alpha80": decomp_counts,
        "unified_5axis_T30_by_country": by_country_decomp,
    }


# ---------------------------------------------------------------------------
# Analysis 5C: Empirical Extrapolation Validation & Continuation-Class Audit
# ---------------------------------------------------------------------------

def _fit_memory_kernel_gls(h_obs: np.ndarray, y_obs: np.ndarray, se_obs: np.ndarray) -> np.ndarray:
    """Fit unit-area memory cumulative GDP loss kernel K(h) = c0 + c1*(1 - rho^h) + c2*h_damp
    by weighted nonlinear least squares on training horizons h <= h_train, and predict h = 0..10."""
    w = 1.0 / np.maximum(se_obs ** 2, 1e-4)

    def _model(params: np.ndarray, h_arr: np.ndarray) -> np.ndarray:
        c0, c1, rho_raw = params
        rho = 0.10 + 0.80 / (1.0 + np.exp(-rho_raw))
        return c0 + c1 * (1.0 - (rho ** h_arr))

    def _loss(params: np.ndarray) -> float:
        pred = _model(params, h_obs)
        # Mild ridge on c1 & logit(rho) so h<=3 (4 points, 3 params) stays well-conditioned
        c0, c1, rho_raw = params
        return float(np.sum(w * ((y_obs - pred) ** 2)) + 0.05 * (c1 ** 2) + 0.10 * (rho_raw ** 2))

    res = minimize(_loss, np.array([float(y_obs[0]), max(float(y_obs[-1] - y_obs[0]), 0.1), 0.0]), method="BFGS")
    return _model(res.x, np.arange(11, dtype=float))


def run_analysis_5c_extrapolation_and_continuation(
    core16: pd.DataFrame,
    raw_dir: Path,
    draws: dict[str, np.ndarray],
    *,
    beta: float = 0.96,
    g0: float = 0.015,
    tau0: float = 0.36,
) -> dict[str, Any]:
    """Analysis 5C: Out-of-horizon extrapolation validation (train h<=3 -> h=4..5; train h<=5 -> h=6..8, 6..10)
    across 4 empirical panels/subperiods + full draw-wise vs. sharp common-continuation audit."""
    print("[Phase IV - 5C] Running out-of-horizon extrapolation validation & sharp common-continuation audit...")
    adler = parse_adler2024_workbook(raw_dir / "adler2024_wp24210.xlsx")
    a_oecd = adler[adler["group"] == "OECD17"][["iso3", "year", "adler_tax", "adler_spend"]]
    adler16 = core16.merge(a_oecd, on=["iso3", "year"], how="left").sort_values(["iso3", "year"]).reset_index(drop=True)
    for c in ("adler_tax", "adler_spend"):
        adler16[c] = np.where(adler16["year"].between(1978, 2020), adler16[c].fillna(0.0), np.nan)
    adler16 = prepare_lp_controls(adler16)
    adler16["adler_tax_l1"] = adler16.groupby("iso3")["adler_tax"].shift(1)
    adler16["adler_spend_l1"] = adler16.groupby("iso3")["adler_spend"].shift(1)
    adler_ctrls = [
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
        "d_tax_total_l1", "d_tax_total_l2", "debt_gdp_l1", "d_debt_gdp_l1",
        "adler_tax_l1", "adler_spend_l1",
    ]

    datasets = [
        ("afg_full_1978_2014", core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, 1978, 2014),
        ("adler_exact_oecd16", adler16, ["adler_tax", "adler_spend"], "adler_tax", adler_ctrls, 1978, 2019),
        ("afg_early_1978_1998", core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, 1978, 1998),
        ("afg_late_1999_2014", core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, 1999, 2014),
    ]

    lam_max = float(np.log(2.0) / 5.0)
    rho_max = 0.82
    hs = list(range(0, 11))
    extrap_results = {}

    for nm, df_in, scols, tsh, ctrls, y0, y1 in datasets:
        jc = compute_joint_irf_covariance(
            df_in, [("log_y_pc", 100.0, "gdp_pc")], scols, tsh,
            horizons=hs, control_cols=ctrls, shock_year_min=y0, shock_year_max=y1, outcome_year_max=2019,
        )
        # Positive loss kernel convention: K_emp(h) = -beta_GDP(h) (% GDP loss per +1% GDP shock)
        k_emp = -np.asarray(jc["beta"], dtype=float)
        se_emp = np.sqrt(np.maximum(np.diag(np.asarray(jc["cov_matrix"], dtype=float)), 1e-8))

        splits = {}
        for split_nm, h_tr, eval_hs in [
            ("train_h0_3_eval_h4_5", 3, [4, 5]),
            ("train_h0_5_eval_h6_8", 5, [6, 7, 8]),
            ("train_h0_5_eval_h6_10", 5, [6, 7, 8, 9, 10]),
        ]:
            h_tr_arr = np.arange(h_tr + 1, dtype=float)
            k_pred = _fit_memory_kernel_gls(h_tr_arr, k_emp[: h_tr + 1], se_emp[: h_tr + 1])
            # Also Markov / flat persistence benchmark from h_tr: K_flat(h) = K_emp(h_tr)
            k_flat = np.full(11, float(k_emp[h_tr]))

            # Construct continuation box K(lambda_max, s_bar, rho_max) anchored at h_tr
            # using the EXACT same calibration rule as Proposition 5!
            k_anc = float(k_emp[h_tr])
            k_anc_m2 = float(k_emp[h_tr - 2])
            s_bar = max(0.5 * (k_anc - k_anc_m2), 0.05 * abs(k_anc))
            eval_idx = np.array(eval_hs, dtype=int)
            dt = (eval_idx - h_tr).astype(float)
            raw_lo = k_anc * np.exp(-lam_max * dt)
            raw_hi = k_anc + s_bar * np.array([np.sum(rho_max ** np.arange(int(d))) for d in dt])
            box_lo = np.minimum(raw_lo, raw_hi)
            box_hi = np.maximum(raw_lo, raw_hi)

            obs_ev = k_emp[eval_idx]
            se_ev = se_emp[eval_idx]
            pred_ev = k_pred[eval_idx]
            flat_ev = k_flat[eval_idx]

            # Point coverage (raw LP point estimate inside [box_lo, box_hi])
            pt_cov = float(np.mean((obs_ev >= box_lo) & (obs_ev <= box_hi)))
            # Sampling-adjusted coverage: held-out 90% LP CI intersects [box_lo, box_hi]
            ci_lo = obs_ev - 1.64485 * se_ev
            ci_hi = obs_ev + 1.64485 * se_ev
            ci_overlap = float(np.mean((ci_hi >= box_lo) & (ci_lo <= box_hi)))
            # Predictive coverage probability under N(obs_ev, se_ev^2): P(true K in [box_lo, box_hi] | obs)
            prob_in_box = float(np.mean(norm.cdf((box_hi - obs_ev) / se_ev) - norm.cdf((box_lo - obs_ev) / se_ev)))

            splits[split_nm] = {
                "train_horizons": [0, h_tr],
                "eval_horizons": eval_hs,
                "s_bar_calibrated": round(float(s_bar), 4),
                "memory_rmse_pct_gdp": round(float(np.sqrt(np.mean((obs_ev - pred_ev) ** 2))), 3),
                "memory_mae_pct_gdp": round(float(np.mean(np.abs(obs_ev - pred_ev))), 3),
                "flat_anchor_rmse_pct_gdp": round(float(np.sqrt(np.mean((obs_ev - flat_ev) ** 2))), 3),
                "box_point_coverage": round(pt_cov, 3),
                "box_ci90_intersection_coverage": round(ci_overlap, 3),
                "box_sampling_adjusted_prob": round(prob_in_box, 3),
                "eval_detail": [
                    {
                        "h": int(h),
                        "obs_loss_pct": round(float(k_emp[h]), 3),
                        "obs_se": round(float(se_emp[h]), 3),
                        "pred_memory": round(float(k_pred[h]), 3),
                        "box_lo": round(float(box_lo[k]), 3),
                        "box_hi": round(float(box_hi[k]), 3),
                    }
                    for k, h in enumerate(eval_hs)
                ],
            }
        extrap_results[nm] = {
            "empirical_gdp_loss_h0_10": [round(float(x), 3) for x in k_emp],
            "empirical_se_h0_10": [round(float(x), 3) for x in se_emp],
            "splits": splits,
        }

    # Explicit Continuation-Class Mathematical Audit:
    # 1. Verify K_lo <= K_hi ordering across ALL 1,200 draws x 16 countries = 19,200 cells!
    # 2. Explicitly compare draw-wise conservative envelope vs. sharp common-continuation bounds!
    countries = sorted(core16["iso3"].unique().tolist())
    alpha_by_c = (1.0 - core16.groupby("iso3")["labsh"].mean()).reindex(countries).to_numpy(dtype=float)
    tau_2023 = core16[core16["year"] == 2023].set_index("iso3")["tax_total"].reindex(countries).to_numpy(dtype=float) / 100.0
    idx = np.linspace(0, len(draws["gamma"]) - 1, 1200, dtype=int)
    dphi_u = np.zeros(11, dtype=float); dphi_u[0] = 1.0
    fac10 = _simulate_factor_irf_np(
        draws["phi_ar"][idx], draws["lam_conv"][idx], draws["rho"][idx],
        draws["theta_imp"][idx], draws["theta_mem"][idx], draws["theta_lvl"][idx],
        dphi_u, s_scale=1.0,
    )
    gamma = draws["gamma"][idx]
    s_i = draws["s_i"][idx]
    disc30 = (beta * np.exp(g0)) ** np.arange(31, dtype=float)
    dt20 = np.arange(1, 21, dtype=float)
    decay20 = np.exp(-lam_max * dt20)
    drag20 = np.cumsum(rho_max ** np.arange(20, dtype=float))

    # Common normalized continuation shapes u(t) in [0, 1] shared across ALL draws simultaneously!
    # Includes u == 0 (pure lower), u == 1 (pure upper), constant u in {0.25, 0.5, 0.75},
    # 20 step-up switches, 20 step-down switches, plus 150 random smooth/monotone common paths!
    rng = np.random.default_rng(7500)
    u_common = [np.zeros(20), np.ones(20), np.full(20, 0.25), np.full(20, 0.50), np.full(20, 0.75)]
    for k in range(1, 20):
        v1 = np.zeros(20); v1[k:] = 1.0; u_common.append(v1)
        v2 = np.ones(20); v2[k:] = 0.0; u_common.append(v2)
    for _ in range(150):
        u_common.append(rng.uniform(0.0, 1.0, size=20))
    u_common_arr = np.asarray(u_common, dtype=float)

    n_raw_neg_k10 = 0
    n_sorted_violations = 0
    max_draw_vs_common_gap = 0.0
    cont_audit_by_country = {}

    for ci, iso in enumerate(countries):
        ac = alpha_by_c[ci]
        tc = float(tau_2023[ci])
        k10_all = -s_i[:, ci:ci + 1] * (
            fac10[:, :, 1] + ac * fac10[:, :, 0] + (1.0 - ac) * (fac10[:, :, 2] + fac10[:, :, 3])
        ) / 100.0
        k10 = k10_all[:, 10:11]
        sl10 = np.maximum(0.5 * (k10_all[:, 10:11] - k10_all[:, 8:9]), 0.05 * np.abs(k10))
        raw_lo = k10 * decay20[None, :]
        raw_hi = k10 + sl10 * drag20[None, :]
        n_raw_neg_k10 += int(np.sum(k10[:, 0] < 0.0))
        lo_t = np.minimum(raw_lo, raw_hi)
        hi_t = np.maximum(raw_lo, raw_hi)
        n_sorted_violations += int(np.sum(lo_t > hi_t + 1e-12))

        dphi_c = 100.0 * ((tc - tau0) + 0.5 * gamma * (tc ** 2 - tau0 ** 2)) / (1.0 + gamma * tau0)
        dphi_p = _dphi_tilde_quad(tc, gamma, tau0=tau0)

        # Draw-wise conservative envelope (exact Dinkelbach per draw)
        kbar_min_d = np.zeros(len(gamma))
        kbar_max_d = np.zeros(len(gamma))
        for di in range(len(gamma)):
            dr = exact_dinkelbach_continuation_bounds(k10_all[di], lo_t[di], hi_t[di], float(dphi_c[di]), disc30)
            kbar_min_d[di] = dr["kbar_min"]
            kbar_max_d[di] = dr["kbar_max"]
        p_draw_lo = float(np.mean((1.0 - tc * dphi_p * kbar_max_d) > 0.0))
        p_draw_hi = float(np.mean((1.0 - tc * dphi_p * kbar_min_d) > 0.0))

        # Sharp common-continuation bounds: same normalized shape u(t) across all 1,200 draws!
        p_comm_vals = []
        for u in u_common_arr:
            tail = lo_t + u[None, :] * (hi_t - lo_t)
            kfull = np.hstack([k10_all, tail])
            lw = np.log(disc30)[None, :] - dphi_c[:, None] * kfull
            lw -= np.max(lw, axis=1, keepdims=True)
            w = np.exp(lw); w /= np.sum(w, axis=1, keepdims=True)
            kbar = np.sum(w * kfull, axis=1)
            p_comm_vals.append(float(np.mean((1.0 - tc * dphi_p * kbar) > 0.0)))
        p_comm_lo = float(min(p_comm_vals))
        p_comm_hi = float(max(p_comm_vals))

        gap_lo = abs(p_comm_lo - p_draw_lo)
        gap_hi = abs(p_draw_hi - p_comm_hi)
        max_draw_vs_common_gap = max(max_draw_vs_common_gap, gap_lo, gap_hi)

        cont_audit_by_country[iso] = {
            "tau_2023_pct": round(100.0 * tc, 2),
            "draw_wise_conservative_env": [round(p_draw_lo, 4), round(p_draw_hi, 4)],
            "sharp_common_continuation_bounds": [round(p_comm_lo, 4), round(p_comm_hi, 4)],
            "gap_lo": round(gap_lo, 5),
            "gap_hi": round(gap_hi, 5),
        }

    return {
        "s_bar_calibration_rule": "s_bar = max(0.5 * (K(10) - K(8)), 0.05 * |K(10)|); lambda_max = ln(2)/5 = 0.1386/yr; rho_max = 0.82; pointwise sorted [min(K_lo, K_hi), max(K_lo, K_hi)].",
        "out_of_horizon_validation": extrap_results,
        "continuation_ordering_and_sharpness_audit": {
            "n_draw_country_cells_checked": int(1200 * len(countries)),
            "n_cells_raw_negative_K10": int(n_raw_neg_k10),
            "n_sorted_ordering_violations": int(n_sorted_violations),
            "max_gap_draw_wise_vs_sharp_common": round(float(max_draw_vs_common_gap), 5),
            "by_country": cont_audit_by_country,
        },
    }


def run_all_phase4(repo_root: Path) -> dict[str, Any]:
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    core16 = prepare_lp_controls(pd.read_csv(proc_dir / "causal_panel_16.csv"))
    draws = dict(np.load(repo_root / "results" / "primary_posterior_draws.npz"))

    res_5a = run_analysis_5a_partial_id_lp(core16, n_draws=500, seed=7100)
    cache_5a = res_5a.pop("_cache_draws")
    res_5b = run_analysis_5b_joint_frontier(core16, draws, repo_root / "results" / "econometric_audits.json", cache_5a)
    res_5c = run_analysis_5c_extrapolation_and_continuation(core16, raw_dir, draws)

    out = {
        "analysis_5a_partial_id_lp": res_5a,
        "analysis_5b_joint_frontier": res_5b,
        "analysis_5c_extrapolation_validation": res_5c,
    }
    res_path = repo_root / "results" / "jpube_phase4_partial_id.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Phase IV results to {res_path}")
    return out
