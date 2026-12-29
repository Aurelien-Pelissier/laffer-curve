"""Dynamic Laffer surface reconstruction, spending-policy recycling, and tax-mix optimization.

Simulates the fitted hierarchical Bayesian memory-dependent dynamical system
across posterior draws theta^(s) to compute:
  1. Aggregate & country-specific horizon-dependent Laffer curves R_{i,T}(tau; phi_G, beta)
     over tau in [0.05, 0.80] and horizons T in {1, 3, 5, 10, 20, 30, 50}.
  2. Posterior summaries of tau*_{i,T}: median, mean, 50% & 90% credible intervals,
     99%-of-peak flat-top plateau width, P(tau*_30 < tau*_1), P(tau_obs > tau*_T),
     and marginal dynamic self-financing ratio SFR_{i,T}(tau_obs).
  3. Endogenous debt-to-GDP trajectories with empirically estimated real interest-rate
     spread r_{i,t} = r_0 + psi_d * max(0, d_{i,t-1} - 60) and fiscal feasibility bounds.
  4. History-dependent memory-overhang counterfactual: two economies with identical
     (Y_0, tau_0) but opposite past fiscal reform trajectories (m_0 = +3 pp vs -3 pp).
  5. Multi-instrument dynamic revenue efficiency (direct vs indirect; PIT, CIT,
     goods/VAT, property) and revenue-neutral rebalancing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from laffer_curve.bayesian_model import DistortionKind, PanelTensors, TAU_REF
from laffer_curve.data import COUNTRY_NAME, COUNTRY_REGIME


def _np_phi_tilde(tau: np.ndarray, kind: DistortionKind, gamma: np.ndarray) -> np.ndarray:
    """Evaluate normalized distortion index for arrays tau: (G,) and gamma: (S,)."""
    if kind == "linear":
        return np.broadcast_to(100.0 * (tau[None, :] - TAU_REF), (len(gamma), len(tau))).copy()
    if kind == "quadratic":
        num = (tau[None, :] - TAU_REF) + 0.5 * gamma[:, None] * (tau[None, :] ** 2 - TAU_REF ** 2)
        den = 1.0 + gamma[:, None] * TAU_REF
        return 100.0 * (num / den)
    if kind == "wedge":
        val = -100.0 * (1.0 - TAU_REF) * np.log(np.clip(1.0 - tau, 1e-4, 1.0) / (1.0 - TAU_REF))
        return np.broadcast_to(val[None, :], (len(gamma), len(tau))).copy()
    raise ValueError(f"Unknown kind: {kind}")


def _simulate_unit_factor_kernels(
    samples: dict[str, np.ndarray],
    s_idx: np.ndarray,
    T_max: int,
    use_memory: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cumulative unit-step factor response kernels K_tau(s, t, j) and K_inv(s, t, j).

    Because the growth system is linear in the transformed distortion Phi_tilde(tau)
    and in g_inv, a permanent step at t=0 of +1 pp gives exact cumulative deviation
    x_t (in %) for t = 0..T_max across all draws s in s_idx!
    """
    S = len(s_idx)
    phi_ar = samples["phi_ar"][s_idx]        # (S, 4)
    lam_conv = samples["lam_conv"][s_idx]    # (S, 4)
    th_imp = samples["theta_imp"][s_idx]     # (S, 4)
    th_mem = samples["theta_mem"][s_idx] if use_memory else np.zeros((S, 4))
    th_lvl = samples["theta_lvl"][s_idx]     # (S, 4)
    g_imp = samples["gamma_imp"][s_idx]      # (S, 4)
    g_mem = samples["gamma_mem"][s_idx] if use_memory else np.zeros((S, 4))
    rho = samples["rho"][s_idx] if use_memory else np.zeros((S, 4))

    K_tau = np.zeros((S, T_max + 1, 4))
    K_inv = np.zeros((S, T_max + 1, 4))

    x_t = np.zeros((S, 4))
    dx_t = np.zeros((S, 4))
    m_t = np.zeros((S, 4))
    xi_t = np.zeros((S, 4))
    dxi_t = np.zeros((S, 4))
    mi_t = np.zeros((S, 4))

    for t in range(T_max + 1):
        ds = 1.0 if t == 0 else 0.0
        s_prev = 0.0 if t == 0 else 1.0
        # Positive K_tau represents output/factor LOSS (%) per +1 pp Phi_tilde step
        dx_new = (
            phi_ar * dx_t
            - lam_conv * x_t
            + th_imp * ds
            + (th_mem * m_t if use_memory else 0.0)
            + th_lvl * s_prev
        )
        x_t = x_t + dx_new
        dx_t = dx_new
        if use_memory:
            m_t = rho * m_t + (1.0 - rho) * ds
        K_tau[:, t, :] = x_t

        # Positive K_inv represents output/factor GAIN (%) per +1 pp permanent public-investment step
        dxi_new = (
            phi_ar * dxi_t
            - lam_conv * xi_t
            + g_imp * ds
            + (g_mem * mi_t if use_memory else 0.0)
        )
        xi_t = xi_t + dxi_new
        dxi_t = dxi_new
        if use_memory:
            mi_t = rho * mi_t + (1.0 - rho) * ds
        K_inv[:, t, :] = xi_t

    return K_tau, K_inv


def compute_laffer_suite(
    fit: dict[str, Any],
    tensors: PanelTensors,
    core_df: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 3, 5, 10, 20, 30, 50),
    beta: float = 0.96,
    g0: float = 0.015,
    tau_grid: np.ndarray | None = None,
    n_draws: int = 1200,
    seed: int = 7,
    debt_spread_psi: float = 0.0214,  # pp real rate per +1pp debt above 60% (empirically estimated)
    base_real_rate: float = 0.018,
    cap_log_y: float = 3.5,           # guards numerical overflow only at extreme tau -> 0.80
) -> dict[str, Any]:
    """Reconstruct pooled and country-specific horizon-dependent Laffer surfaces."""
    if tau_grid is None:
        tau_grid = np.linspace(0.05, 0.80, 151)  # 0.5 pp resolution
    T_max = max(horizons)
    cfg = fit["config"]
    kind: DistortionKind = cfg["kind"]
    use_memory: bool = cfg["use_memory"]
    samples = fit["samples"]

    rng = np.random.default_rng(seed)
    S_all = samples["phi_ar"].shape[0]
    s_idx = rng.choice(S_all, size=min(n_draws, S_all), replace=False)
    S = len(s_idx)

    gamma = samples["gamma"][s_idx] if kind == "quadratic" else np.zeros(S)
    s_i = samples["s_i"][s_idx]  # (S, N)
    delta_d = samples["delta_d"][s_idx]  # (S, 4)

    # Cumulative unit factor kernels (%) for t=0..T_max
    K_tau_f, K_inv_f = _simulate_unit_factor_kernels(samples, s_idx, T_max, use_memory)

    # Convert % to natural log units (/ 100)
    K_tau_f = K_tau_f / 100.0
    K_inv_f = K_inv_f / 100.0

    phi_grid = _np_phi_tilde(tau_grid, kind, gamma)  # (S, G) in pp units

    t_vec = np.arange(T_max + 1, dtype=float)
    disc_vec = (beta * np.exp(g0)) ** t_vec  # (T_max+1,)

    # Latest 2023 baseline tax, debt, and spending per country
    countries = tensors.countries
    tau_obs_2023 = np.zeros(len(countries))
    debt_obs_2023 = np.zeros(len(countries))
    exp_obs_2023 = np.zeros(len(countries))
    for idx, iso in enumerate(countries):
        sub = core_df[core_df["iso3"] == iso].sort_values("year")
        tau_obs_2023[idx] = float(sub["tax_total"].dropna().iloc[-1]) / 100.0
        debt_obs_2023[idx] = float(sub["debt_gdp"].dropna().iloc[-1])
        exp_obs_2023[idx] = float(sub["gov_exp_gdp"].dropna().iloc[-1]) / 100.0

    def _summarize_surface(
        k_tau_y: np.ndarray,   # (S, T_max+1) log-GDP loss per +1pp Phi_tilde
        k_inv_y: np.ndarray,   # (S, T_max+1) log-GDP gain per +1pp pub investment
        tau0: float,
        phi_g: float,
        beta_val: float = beta,
        include_curves: bool = False,
    ) -> dict[str, Any]:
        # Reference Phi_tilde at country's baseline tau0
        phi0 = _np_phi_tilde(np.array([tau0]), kind, gamma)[:, 0]  # (S,)
        dphi = phi_grid - phi0[:, None]                            # (S, G) in pp
        # Marginal productive spending change (in % GDP): phi_g * 100 * (tau - tau0)
        # Note: conservative linear spending recycling (avoid runaway self-funding loop!)
        dg_step = phi_g * 100.0 * (tau_grid[None, :] - tau0)       # (1, G) in pp

        d_vec = (beta_val * np.exp(g0)) ** t_vec
        # Output path log Y_t(tau)/Y_t(tau0) = -dphi * k_tau_y + dg_step * k_inv_y
        # Shape: (S, G, T_max+1) computed horizon-by-horizon for low memory footprint
        cum_pv_y = np.zeros((S, len(tau_grid)))
        out_h: dict[str, Any] = {}
        tau_stars_by_h: dict[int, np.ndarray] = {}
        for t in range(T_max + 1):
            log_y_t = -dphi * k_tau_y[:, t:t + 1] + dg_step * k_inv_y[:, t:t + 1]
            log_y_t = np.clip(log_y_t, -cap_log_y, cap_log_y)
            cum_pv_y += d_vec[t] * np.exp(log_y_t)
            if t in horizons:
                pv_rev = tau_grid[None, :] * cum_pv_y  # (S, G)
                # Normalize relative to baseline tau0 PV revenue
                i0 = int(np.argmin(np.abs(tau_grid - tau0)))
                rev_rel = pv_rev / np.maximum(pv_rev[:, i0:i0 + 1], 1e-12)
                # Also independently peak-normalized per draw (or normalized to peak of median)
                peak_idx = np.argmax(pv_rev, axis=1)
                t_star = tau_grid[peak_idx]
                tau_stars_by_h[t] = t_star
                peak_vals = pv_rev[np.arange(S), peak_idx]
                # 99% flat-top plateau width around median curve's peak
                med_rev = np.median(rev_rel, axis=0)
                med_peak_idx = int(np.argmax(med_rev))
                plat = tau_grid[med_rev >= 0.99 * med_rev[med_peak_idx]]
                # Local marginal dynamic self-financing ratio at tau0 via central difference
                ilo = max(i0 - 1, 0)
                ihi = min(i0 + 1, len(tau_grid) - 1)
                drev_dtau = (pv_rev[:, ihi] - pv_rev[:, ilo]) / (tau_grid[ihi] - tau_grid[ilo])
                sfr_draws = drev_dtau / np.maximum(cum_pv_y[:, i0], 1e-12)
                # Dynamic revenue gain of moving from tau0 to median peak (%)
                gain_to_opt = 100.0 * (peak_vals / np.maximum(pv_rev[:, i0], 1e-12) - 1.0)
                entry: dict[str, Any] = {
                    "T": int(t),
                    "tau_star_median": float(np.median(t_star)),
                    "tau_star_mean": float(np.mean(t_star)),
                    "tau_star_sd": float(np.std(t_star)),
                    "tau_star_q05": float(np.quantile(t_star, 0.05)),
                    "tau_star_q25": float(np.quantile(t_star, 0.25)),
                    "tau_star_q75": float(np.quantile(t_star, 0.75)),
                    "tau_star_q95": float(np.quantile(t_star, 0.95)),
                    "frac_at_upper_bound": float(np.mean(t_star >= tau_grid[-1] - 1e-6)),
                    "frac_interior": float(np.mean((t_star > tau_grid[0] + 1e-6) & (t_star < tau_grid[-1] - 1e-6))),
                    "plateau_99_lo": float(plat[0]),
                    "plateau_99_hi": float(plat[-1]),
                    "prob_obs_above_star": float(np.mean(tau0 > t_star)),
                    "sfr_at_tau0_median": float(np.median(sfr_draws)),
                    "sfr_at_tau0_q05": float(np.quantile(sfr_draws, 0.05)),
                    "sfr_at_tau0_q95": float(np.quantile(sfr_draws, 0.95)),
                    "rev_gain_to_peak_pct_median": float(np.median(gain_to_opt)),
                    "rev_gain_to_peak_pct_q95": float(np.quantile(gain_to_opt, 0.95)),
                }
                if include_curves:
                    # Independently peak-normalized for shape plots + baseline-relative for revenue gain plots
                    norm_draws = pv_rev / np.maximum(peak_vals[:, None], 1e-12)
                    entry["curve_rel_q50"] = np.quantile(rev_rel, 0.50, axis=0).tolist()
                    entry["curve_rel_q05"] = np.quantile(rev_rel, 0.05, axis=0).tolist()
                    entry["curve_rel_q25"] = np.quantile(rev_rel, 0.25, axis=0).tolist()
                    entry["curve_rel_q75"] = np.quantile(rev_rel, 0.75, axis=0).tolist()
                    entry["curve_rel_q95"] = np.quantile(rev_rel, 0.95, axis=0).tolist()
                    entry["curve_peaknorm_q50"] = np.quantile(norm_draws, 0.50, axis=0).tolist()
                    entry["curve_peaknorm_q05"] = np.quantile(norm_draws, 0.05, axis=0).tolist()
                    entry["curve_peaknorm_q95"] = np.quantile(norm_draws, 0.95, axis=0).tolist()
                out_h[str(t)] = entry

        shift_30_1 = tau_stars_by_h[30] - tau_stars_by_h[1]
        shift_10_1 = tau_stars_by_h[10] - tau_stars_by_h[1]
        return {
            "tau0": float(tau0),
            "phi_g": float(phi_g),
            "beta": float(beta_val),
            "horizons": out_h,
            "shift_10_vs_1": {
                "median_pp": float(100.0 * np.median(shift_10_1)),
                "q05_pp": float(100.0 * np.quantile(shift_10_1, 0.05)),
                "q95_pp": float(100.0 * np.quantile(shift_10_1, 0.95)),
                "prob_leftward": float(np.mean(shift_10_1 < -1e-6)),
            },
            "shift_30_vs_1": {
                "median_pp": float(100.0 * np.median(shift_30_1)),
                "q05_pp": float(100.0 * np.quantile(shift_30_1, 0.05)),
                "q95_pp": float(100.0 * np.quantile(shift_30_1, 0.95)),
                "prob_leftward": float(np.mean(shift_30_1 < -1e-6)),
            },
        }

    # 1. Pooled representative OECD-16 economy (mean alpha, s_i = 1, tau0 = 0.36)
    alpha_bar = float(np.mean(tensors.alpha_i))
    w_bar = np.array([alpha_bar, 1.0, 1.0 - alpha_bar, 1.0 - alpha_bar])
    k_tau_bar = K_tau_f @ w_bar  # (S, T_max+1)
    k_inv_bar = K_inv_f @ w_bar  # (S, T_max+1)
    mean_pubinv_sh = float(np.mean(tensors.cov_pubinv))   # ~0.073 narrow public investment
    mean_prod_sh = float(np.mean(tensors.cov_prod))       # ~0.367 broad productive spending

    pooled_policies = {
        "transfers_or_debt": _summarize_surface(k_tau_bar, k_inv_bar, TAU_REF, 0.0, include_curves=True),
        "historical_pubinv_share": _summarize_surface(k_tau_bar, k_inv_bar, TAU_REF, mean_pubinv_sh, include_curves=True),
        "historical_broad_prod_share": _summarize_surface(k_tau_bar, k_inv_bar, TAU_REF, mean_prod_sh, include_curves=True),
        "half_pubinv": _summarize_surface(k_tau_bar, k_inv_bar, TAU_REF, 0.50, include_curves=True),
        "full_pubinv": _summarize_surface(k_tau_bar, k_inv_bar, TAU_REF, 1.00, include_curves=True),
    }

    # Fine phi_g sweep at T=1, 5, 10, 30 to map critical transition boundary phi_G*!
    phi_sweep_grid = np.linspace(0.0, 1.0, 21)
    phi_sweep = []
    for pg in phi_sweep_grid:
        sr = _summarize_surface(k_tau_bar, k_inv_bar, TAU_REF, float(pg), include_curves=False)
        phi_sweep.append({
            "phi_g": float(pg),
            "tau_star_1": sr["horizons"]["1"]["tau_star_median"],
            "tau_star_5": sr["horizons"]["5"]["tau_star_median"],
            "tau_star_10": sr["horizons"]["10"]["tau_star_median"],
            "tau_star_30": sr["horizons"]["30"]["tau_star_median"],
            "tau_star_30_q05": sr["horizons"]["30"]["tau_star_q05"],
            "tau_star_30_q95": sr["horizons"]["30"]["tau_star_q95"],
            "prob_leftward_30_1": sr["shift_30_vs_1"]["prob_leftward"],
        })

    # Discount factor sensitivity
    beta_sens = {}
    for bv in [0.94, 0.96, 0.98, 0.99]:
        sr = _summarize_surface(k_tau_bar, k_inv_bar, TAU_REF, mean_pubinv_sh, beta_val=bv, include_curves=False)
        beta_sens[str(bv)] = {
            h: {
                "median": sr["horizons"][h]["tau_star_median"],
                "q05": sr["horizons"][h]["tau_star_q05"],
                "q95": sr["horizons"][h]["tau_star_q95"],
            }
            for h in ["1", "5", "10", "30", "50"]
        }

    # 2. Country-specific surfaces for all 16 core OECD economies
    # Save curves for selected showcase economies (USA, FRA, DEU, SWE, DNK, GBR, ITA, JPN)
    showcase = {"USA", "FRA", "DEU", "SWE", "DNK", "GBR", "ITA", "JPN", "ESP", "IRL"}
    by_country: dict[str, Any] = {}
    for idx, iso in enumerate(countries):
        wi = np.array([tensors.alpha_i[idx], 1.0, 1.0 - tensors.alpha_i[idx], 1.0 - tensors.alpha_i[idx]])
        kt_i = (K_tau_f @ wi) * s_i[:, idx:idx + 1]
        ki_i = K_inv_f @ wi
        pg_narrow = float(tensors.cov_pubinv[idx])
        pg_broad = float(tensors.cov_prod[idx])
        t0 = float(tau_obs_2023[idx])
        by_country[iso] = {
            "name": COUNTRY_NAME[iso],
            "regime": COUNTRY_REGIME[iso],
            "alpha_k": float(tensors.alpha_i[idx]),
            "tau_2023": t0,
            "debt_2023_pct": float(debt_obs_2023[idx]),
            "exp_2023": float(exp_obs_2023[idx]),
            "s_i_median": float(np.median(s_i[:, idx])),
            "s_i_q05": float(np.quantile(s_i[:, idx], 0.05)),
            "s_i_q95": float(np.quantile(s_i[:, idx], 0.95)),
            "phi_g_pubinv": pg_narrow,
            "phi_g_broad_prod": pg_broad,
            "cofog_imputed": iso in tensors.cov_pubinv_imputed,
            "transfers_or_debt": _summarize_surface(kt_i, ki_i, t0, 0.0, include_curves=(iso in showcase)),
            "historical_pubinv": _summarize_surface(kt_i, ki_i, t0, pg_narrow, include_curves=(iso in showcase)),
            "historical_broad_prod": _summarize_surface(kt_i, ki_i, t0, pg_broad, include_curves=False),
        }

    # 3. Endogenous debt-sustainability trajectories for representative economies
    # Include non-tax revenue (IMF total revenue minus OECD tax revenue) anchored to the
    # pre-pandemic/recent structural primary balance (2015-2023 median, excl. 2020 COVID spike)
    # so the baseline (0 pp) trajectory reflects genuine national fiscal accounts!
    debt_trajectories: dict[str, Any] = {}
    for iso in ["USA", "FRA", "ITA", "SWE", "JPN", "DEU"]:
        idx = countries.index(iso)
        wi = np.array([tensors.alpha_i[idx], 1.0, 1.0 - tensors.alpha_i[idx], 1.0 - tensors.alpha_i[idx]])
        kt_med = np.median((K_tau_f @ wi) * s_i[:, idx:idx + 1], axis=0)
        d0 = float(debt_obs_2023[idx])
        t0 = float(tau_obs_2023[idx])
        sub_c = core_df[(core_df["iso3"] == iso) & (core_df["year"].isin([2017, 2018, 2019, 2022, 2023]))]
        pb_med_pct = float(sub_c["gov_pb_gdp"].median())  # % of GDP (+ = primary surplus, - = deficit)
        prim_exp_share = float(sub_c["gov_prim_exp_gdp"].median()) / 100.0
        rev_tot_share = float(sub_c["gov_rev_gdp"].median()) / 100.0
        nontax_rev_share = max(rev_tot_share - t0, 0.0)
        # Keep baseline implied primary balance exact: rev_tot_share - prim_exp_share == pb_med_pct/100
        g_prim_base = t0 + nontax_rev_share - (pb_med_pct / 100.0)
        g_med_gam = float(np.median(gamma))
        phi0 = float(_np_phi_tilde(np.array([t0]), kind, np.array([g_med_gam]))[0, 0])
        scen = {}
        for delta_tau_pp in [-4.0, -2.0, 0.0, 2.0, 4.0]:
            t_new = np.clip(t0 + delta_tau_pp / 100.0, 0.10, 0.70)
            dphi = float(_np_phi_tilde(np.array([t_new]), kind, np.array([g_med_gam]))[0, 0] - phi0)
            d_path = [d0]
            log_y_prev = 0.0
            for t in range(1, 31):
                log_y_t = g0 * t - dphi * kt_med[t]
                g_t = np.exp(log_y_t - log_y_prev) - 1.0
                log_y_prev = log_y_t
                d_prev = d_path[-1]
                # Empirical real effective interest rate (anchored near recent 1.2% low-debt baseline
                # + empirical +21.4 bps per +10 pp excess debt above 60% of GDP, capped at 6.5%)
                r_t = min(0.012 + (debt_spread_psi / 100.0) * max(0.0, d_prev - 60.0), 0.065)
                # Real primary spending fixed on baseline trend (so slower Y raises G_prim/Y via denominator!)
                prim_ratio = g_prim_base * np.exp(g0 * t - log_y_t)
                tot_rev_ratio = t_new + nontax_rev_share
                d_next = ((1.0 + r_t) / max(1.0 + g_t, 0.85)) * d_prev + 100.0 * (prim_ratio - tot_rev_ratio)
                d_path.append(float(np.clip(d_next, 0.0, 350.0)))
            scen[f"{delta_tau_pp:+.0f}pp"] = d_path
        debt_trajectories[iso] = {
            "d0": d0,
            "tau0": t0,
            "pb_base_pct": pb_med_pct,
            "nontax_rev_pct": 100.0 * nontax_rev_share,
            "scenarios": scen,
        }

    # 4. Path-dependence / memory-overhang counterfactual (identical Y_0=1, tau_0=0.36, opposite history!)
    # Economy H+ experienced a +3 pp tax hike at t = -1 -> residual memory state m_0 = (1 - rho) * (+3.0)
    # Economy H- experienced a -3 pp tax cut  at t = -1 -> residual memory state m_0 = (1 - rho) * (-3.0)
    # By geometric sum conservation, sum_{t>=0} rho^t m_0 = +/-3.0 pp (exact remaining impulse!).
    memory_overhang: dict[str, Any] = {"years": list(range(21))}
    if use_memory:
        rho_s = samples["rho"][s_idx]          # (S, 4)
        phi_ar_s = samples["phi_ar"][s_idx]    # (S, 4)
        lam_s = samples["lam_conv"][s_idx]     # (S, 4)
        th_mem_s = samples["theta_mem"][s_idx] # (S, 4)
        for label, d_tau_prior in [("prior_hike_+3pp", 3.0), ("neutral_0pp", 0.0), ("prior_cut_-3pp", -3.0)]:
            x = np.zeros((S, 4))
            dx = np.zeros((S, 4))
            m = (1.0 - rho_s) * d_tau_prior
            y_paths = np.zeros((S, 21))
            for t in range(21):
                if t > 0:
                    dx_new = phi_ar_s * dx - lam_s * x - th_mem_s * m
                    x = x + dx_new
                    dx = dx_new
                    m = rho_s * m
                log_y_dev = (x @ w_bar) / 100.0
                y_paths[:, t] = 100.0 * np.exp(log_y_dev)
            memory_overhang[label] = {
                "q50": np.quantile(y_paths, 0.50, axis=0).tolist(),
                "q05": np.quantile(y_paths, 0.05, axis=0).tolist(),
                "q95": np.quantile(y_paths, 0.95, axis=0).tolist(),
            }
        memory_overhang["gap_cut_minus_hike_t10_pct"] = float(
            memory_overhang["prior_cut_-3pp"]["q50"][10] - memory_overhang["prior_hike_+3pp"]["q50"][10]
        )

    # 5. Model-implied pooled factor & GDP IRFs (for clean posterior predictive check vs LP!)
    k_tau_summary = {
        "t": list(range(T_max + 1)),
        "gdp_loss_q50": (100.0 * np.quantile(k_tau_bar, 0.50, axis=0)).tolist(),
        "gdp_loss_q05": (100.0 * np.quantile(k_tau_bar, 0.05, axis=0)).tolist(),
        "gdp_loss_q95": (100.0 * np.quantile(k_tau_bar, 0.95, axis=0)).tolist(),
        "inv_gain_q50": (100.0 * np.quantile(k_inv_bar, 0.50, axis=0)).tolist(),
        "inv_gain_q05": (100.0 * np.quantile(k_inv_bar, 0.05, axis=0)).tolist(),
        "inv_gain_q95": (100.0 * np.quantile(k_inv_bar, 0.95, axis=0)).tolist(),
        "factors_loss_q50": {
            nm: (100.0 * np.quantile(K_tau_f[:, :, j], 0.50, axis=0)).tolist()
            for j, nm in enumerate(["capital_pc", "tfp", "human_capital", "hours_pc"])
        },
    }

    return {
        "tau_grid": tau_grid.tolist(),
        "horizons": list(horizons),
        "beta": beta,
        "g0": g0,
        "mean_pubinv_share": mean_pubinv_sh,
        "mean_broad_prod_share": mean_prod_sh,
        "pooled_policies": pooled_policies,
        "phi_g_sweep": phi_sweep,
        "beta_sensitivity": beta_sens,
        "by_country": by_country,
        "debt_trajectories": debt_trajectories,
        "memory_overhang": memory_overhang,
        "unit_kernels": k_tau_summary,
    }


def compute_instrument_efficiency(
    lp_results: dict[str, Any],
    core_df: pd.DataFrame,
    *,
    beta: float = 0.96,
    n_mc: int = 4000,
    seed: int = 99,
) -> dict[str, Any]:
    """Compute horizon-dependent marginal revenue efficiency across tax instruments (Q4: What?).

    Uses parametric Monte Carlo propagation of the empirical LP-IRFs & SEs across:
      - Direct taxes vs Indirect (goods & services / VAT) taxes
      - Granular categories: PIT, CIT, Goods/VAT, Property
    Reports:
      - Own-category cumulative revenue pass-through (first stage, % GDP per 1% GDP shock)
      - Cumulative discounted GDP change (% per 1% GDP ex-ante shock)
      - Real total tax revenue response (% per 1% GDP ex-ante shock)
      - Dynamic self-financing ratio & revenue-neutral rebalancing effect (shifting 1% GDP)
    """
    rng = np.random.default_rng(seed)
    hs_avail = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10])
    disc_10 = beta ** np.arange(11)

    def _interp_draw(lp_dict: dict[str, Any], shock: str) -> np.ndarray:
        rm = {r["h"]: r["coefs"][shock] for r in lp_dict["horizons"] if shock in r["coefs"]}
        b = np.array([rm[h]["beta"] for h in hs_avail])
        se = np.array([max(rm[h]["se_dk"], rm[h]["se_cl"]) for h in hs_avail])
        diff = np.abs(hs_avail[:, None] - hs_avail[None, :])
        R = 0.95 * np.exp(-diff / 2.5) + 0.05 * np.eye(len(hs_avail))
        L = np.linalg.cholesky((se[:, None] * se[None, :]) * R)
        draws = b[None, :] + rng.standard_normal((n_mc, len(hs_avail))) @ L.T
        # Linearly interpolate h=7, 9
        out = np.zeros((n_mc, 11))
        for k in range(n_mc):
            out[k] = np.interp(np.arange(11), hs_avail, draws[k])
        return out

    # Direct vs Indirect
    di_out: dict[str, Any] = {}
    for tag, shock, fs_key in [
        ("direct", "afg_tax_direct_imp", "direct_to_total"),
        ("indirect", "afg_tax_indirect_imp", "indirect_to_total"),
    ]:
        gdp_d = _interp_draw(lp_results["direct_indirect"]["gdp_pc"], shock)
        rev_d = _interp_draw(lp_results["direct_indirect"]["real_rev_pc"], shock)
        fs_d = _interp_draw(lp_results["first_stage_granular"][fs_key], shock)
        tfp_d = _interp_draw(lp_results["direct_indirect"]["tfp"], shock)
        cap_d = _interp_draw(lp_results["direct_indirect"]["capital_pc"], shock)
        hrs_d = _interp_draw(lp_results["direct_indirect"]["hours_pc"], shock)
        by_T = {}
        for T in [1, 3, 5, 10]:
            w = disc_10[: T + 1] / np.sum(disc_10[: T + 1])
            g_avg = gdp_d[:, : T + 1] @ w
            r_avg = rev_d[:, : T + 1] @ w
            f_avg = fs_d[:, : T + 1] @ w
            # Dynamic cumulative revenue change (% of baseline revenue) per +1% GDP ex-ante shock
            # Normalized by mechanical +1/0.36 = +2.78% gives ex-ante self-financing ratio!
            sfr_exante = r_avg / (100.0 / 36.0)
            by_T[str(T)] = {
                "avg_gdp_pct_q50": float(np.median(g_avg)),
                "avg_gdp_pct_q05": float(np.quantile(g_avg, 0.05)),
                "avg_gdp_pct_q95": float(np.quantile(g_avg, 0.95)),
                "avg_rev_pct_q50": float(np.median(r_avg)),
                "avg_rev_pct_q05": float(np.quantile(r_avg, 0.05)),
                "avg_rev_pct_q95": float(np.quantile(r_avg, 0.95)),
                "avg_passthrough_pp_q50": float(np.median(f_avg)),
                "avg_passthrough_pp_q05": float(np.quantile(f_avg, 0.05)),
                "avg_passthrough_pp_q95": float(np.quantile(f_avg, 0.95)),
                "sfr_exante_q50": float(np.median(sfr_exante)),
                "sfr_exante_q05": float(np.quantile(sfr_exante, 0.05)),
                "sfr_exante_q95": float(np.quantile(sfr_exante, 0.95)),
                "prob_rev_positive": float(np.mean(r_avg > 0.0)),
                "avg_tfp_pct_q50": float(np.median(tfp_d[:, : T + 1] @ w)),
                "avg_cap_pct_q50": float(np.median(cap_d[:, : T + 1] @ w)),
                "avg_hrs_pct_q50": float(np.median(hrs_d[:, : T + 1] @ w)),
            }
        di_out[tag] = by_T

    # Granular 4-instrument breakdown (own-category pass-through + GDP effect)
    gran_out: dict[str, Any] = {}
    recent_2023 = core_df[core_df["year"] == 2023]
    for tag, shock, fs_key, rev_col in [
        ("personal_income", "afg_tax_personal_imp", "pit_to_pit", "tax_pit"),
        ("corporate_income", "afg_tax_corporate_imp", "cit_to_cit", "tax_cit"),
        ("goods_services", "afg_tax_goods_imp", "goods_to_goods", "tax_goods"),
        ("property", "afg_tax_property_imp", "property_to_property", "tax_property"),
    ]:
        gdp_d = _interp_draw(lp_results["granular_tax"]["gdp_pc"], shock)
        rev_d = _interp_draw(lp_results["granular_tax"]["real_rev_pc"], shock)
        fs_d = _interp_draw(lp_results["first_stage_granular"][fs_key], shock)
        by_T = {}
        for T in [1, 3, 5, 10]:
            w = disc_10[: T + 1] / np.sum(disc_10[: T + 1])
            g_avg = gdp_d[:, : T + 1] @ w
            r_avg = rev_d[:, : T + 1] @ w
            f_avg = fs_d[:, : T + 1] @ w
            by_T[str(T)] = {
                "own_passthrough_q50": float(np.median(f_avg)),
                "own_passthrough_q05": float(np.quantile(f_avg, 0.05)),
                "own_passthrough_q95": float(np.quantile(f_avg, 0.95)),
                "avg_gdp_pct_q50": float(np.median(g_avg)),
                "avg_gdp_pct_q05": float(np.quantile(g_avg, 0.05)),
                "avg_gdp_pct_q95": float(np.quantile(g_avg, 0.95)),
                "avg_rev_pct_q50": float(np.median(r_avg)),
                "avg_rev_pct_q05": float(np.quantile(r_avg, 0.05)),
                "avg_rev_pct_q95": float(np.quantile(r_avg, 0.95)),
                "prob_own_leakage_gt_50pct": float(np.mean(f_avg < 0.50)),
            }
        gran_out[tag] = {
            "oecd16_mean_2023_pct_gdp": float(recent_2023[rev_col].mean()),
            "horizons": by_T,
        }

    # Difference indirect minus direct GDP effect at T=5, T=10 (using pre-2008 check too)
    gdp_dir = _interp_draw(lp_results["direct_indirect"]["gdp_pc"], "afg_tax_direct_imp")
    gdp_ind = _interp_draw(lp_results["direct_indirect"]["gdp_pc"], "afg_tax_indirect_imp")
    w5 = disc_10[:6] / np.sum(disc_10[:6])
    diff_5 = (gdp_ind[:, :6] - gdp_dir[:, :6]) @ w5
    rebalance_1pp = {
        "shift_1pp_indirect_to_direct_gdp_5y_q50": float(np.median(-diff_5)),
        "shift_1pp_indirect_to_direct_gdp_5y_q05": float(np.quantile(-diff_5, 0.05)),
        "shift_1pp_indirect_to_direct_gdp_5y_q95": float(np.quantile(-diff_5, 0.95)),
        "prob_direct_less_contractionary_5y": float(np.mean(diff_5 < 0.0)),
    }

    return {
        "direct_vs_indirect": di_out,
        "granular": gran_out,
        "rebalancing_counterfactual": rebalance_1pp,
    }
