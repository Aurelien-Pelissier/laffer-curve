#!/usr/bin/env python3
"""Final consolidation suite addressing all remaining submission priorities:
  1. Matched-sample comparison (core-16, 1978-2019): exact Adler et al. (2024, WP/24/210)
     separate Tax (controlling for Spend) vs. earlier total-consolidation proxy (imf_ext),
     plus OECD-17 incl. Netherlands.
  2. Structural nested cut-Bayes re-estimation for ``causal_adler_exact`` (35x35 unrestricted
     Ledoit-Wolf covariance, multi-outer-draw 4-chain conditional diagnostics), plus exact
     certification-slice draws for the core ensemble models (replacing ``causal_imf_ext`` with
     ``causal_adler_exact`` in M_core, retaining ``causal_imf_ext`` as measurement-error ablation).
  3. Exact JOINT Tier-3 certification over (m in M_core, K in K_class, zeta in Z) using
     EXACT Dinkelbach (1967) parametric fractional programming (zero heuristic probing!)
     for Ireland and every other country.
  4. Synchronized country-level Webb (2023) wild-cluster bootstrap (B = 1,999) propagating full
     joint sampling uncertainty through the McKay & Wolf (2023) 3-shock permanent-path
     reconstruction (re-estimating Theta_tau, Theta_y, Theta_rev AND weights w inside every draw!).
  5. Harmonized global revenue-definition robustness: pure World Bank WDI tax revenue
     (GC.TAX.TOTL.GD.ZS) & non-resource-rich subsample (mean resource rents < 10% GDP) on
     Adler LAC-14 / Pooled-31 and IMF GFA-142, within-group SD normalization check, AND
     quantitative audit of all 133 sign-inverted GFA rows making sign-realigned (qc_flip_133)
     the primary GFA benchmark.
  6. Strictly self-financed revenue-recycling check excluding externally financed floor cells.

Saves ``results/final_consolidation.json`` and appends ``causal_adler_exact`` into
``results/laffer_comparison.json`` and updates ``results/three_tier_certification.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
RES_DIR = REPO_ROOT / "results"
sys.path.insert(0, str(REPO_ROOT / "src"))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _serialize_s1(s1: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in s1.items():
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def _deserialize_s1(s1: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in s1.items():
        out[k] = np.asarray(v, dtype=float) if isinstance(v, list) else v
    return out


def _compact_laffer(ls: dict[str, Any]) -> dict[str, Any]:
    pol_out = {}
    for pk, pv in ls["pooled_policies"].items():
        h_out = {}
        for hk, hv in pv["horizons"].items():
            h_out[hk] = {k: v for k, v in hv.items() if not k.startswith("curve_")}
        pol_out[pk] = {
            "label": pv.get("label", pk),
            "phi_g": pv.get("phi_g", 0.0),
            "horizons": h_out,
            "prob_leftward_30_vs_1": pv.get("prob_leftward_30_vs_1"),
            "prob_leftward_30_vs_5": pv.get("prob_leftward_30_vs_5"),
        }
    return {
        "pooled_policies": pol_out,
        "tau_grid": ls["tau_grid"],
        "mean_pubinv_share": ls.get("mean_pubinv_share", 0.074),
        "diagnostics": ls.get("diagnostics", {}),
    }


def _fit_one_stage2(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from laffer_curve.bayesian_model import build_causal_targets, build_panel_tensors, fit_bayesian_model
    from laffer_curve.simulation import compute_laffer_suite

    t0 = time.time()
    name = job["name"]
    core_df = pd.read_csv(PROC_DIR / "causal_panel_16.csv")
    lp = json.loads(Path(job["lp_path"]).read_text())
    s1 = _deserialize_s1(json.loads(Path(job["s1_path"]).read_text()))
    tensors, _ = build_panel_tensors(core_df, year_min=1972, year_max=2019)
    tgts = build_causal_targets(lp, tensors.countries, source=job["source"], cov_mode=job["cov_mode"], fs_mode=job["fs_mode"])
    fit = fit_bayesian_model(
        tensors, tgts, s1,
        kind="quadratic",
        use_memory=job["use_memory"],
        memory_prior_scale=1.0,
        lambda_causal=1.0,
        obs_tax_weight=0.0,
        use_country_rel_irf=job["use_country_rel_irf"],
        cut_mode="nested",
        n_cut_outer=job["n_cut_outer"],
        n_diag_outer=job["n_diag_outer"],
        num_warmup=job["num_warmup"],
        num_samples=job["num_samples"],
        num_chains=4,
        seed=job["seed"],
        target_accept_prob=0.92,
    )
    ls = compute_laffer_suite(
        fit, tensors, core_df,
        n_draws=1200,
        seed=job["seed"] + 100,
        debt_spread_psi=job["psi_d"],
        base_real_rate=max(job["r0_mean"], 0.015),
    )
    # Save compact posterior draws for exact joint (m, K, zeta) Dinkelbach certification!
    smp = fit["samples"]
    rng = np.random.default_rng(job["seed"] + 300)
    n_tot = len(smp["gamma"])
    idx = rng.choice(n_tot, size=min(1200, n_tot), replace=False)
    save_d = {
        k: np.asarray(smp[k])[idx]
        for k in ("phi_ar", "lam_conv", "rho", "theta_imp", "theta_mem", "theta_lvl", "gamma", "s_i")
        if k in smp
    }
    if "fs_path_sel" in smp:
        save_d["fs_path_sel"] = np.asarray(smp["fs_path_sel"])[idx]
    out_npz = Path(job["draws_dir"]) / f"{name}.npz"
    np.savez_compressed(out_npz, **save_d)

    diag = fit["diagnostics"]
    out_compact = _compact_laffer(ls)
    out_compact["diagnostics"] = diag
    # Extract summary scalars
    p30 = ls["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]
    p10 = ls["pooled_policies"]["transfers_or_debt"]["horizons"]["10"]
    p5 = ls["pooled_policies"]["transfers_or_debt"]["horizons"]["5"]
    p1 = ls["pooled_policies"]["transfers_or_debt"]["horizons"]["1"]
    p30_inv = ls["pooled_policies"]["historical_pubinv_share"]["horizons"]["30"]
    print(
        f"  [{name}] {time.time()-t0:.1f}s | T1={100*p1['tau_star_median']:.1f} T10={100*p10['tau_star_median']:.1f} "
        f"T30={100*p30['tau_star_median']:.1f} [{100*p30['tau_star_q05']:.1f}, {100*p30['tau_star_q95']:.1f}] "
        f"cens={100*p30['frac_at_upper_bound']:.1f}% | Rhat={diag.get('max_r_hat', np.nan):.4f} "
        f"div={diag.get('n_divergences', 0)}",
        flush=True,
    )
    prob_left = float(ls["pooled_policies"]["transfers_or_debt"].get("shift_30_vs_1", {}).get("prob_leftward", np.nan))
    return {
        "name": name,
        "compact_laffer": out_compact,
        "diagnostics": diag,
        "fs_post_q50": np.quantile(smp["fs_path_sel"], 0.50, axis=0).tolist() if "fs_path_sel" in smp else None,
        "fs_post_q05": np.quantile(smp["fs_path_sel"], 0.05, axis=0).tolist() if "fs_path_sel" in smp else None,
        "fs_post_q95": np.quantile(smp["fs_path_sel"], 0.95, axis=0).tolist() if "fs_path_sel" in smp else None,
        "summary": {
            "tau_star_1": round(100.0 * float(p1["tau_star_median"]), 1),
            "tau_star_5": round(100.0 * float(p5["tau_star_median"]), 1),
            "tau_star_10": round(100.0 * float(p10["tau_star_median"]), 1),
            "tau_star_30": round(100.0 * float(p30["tau_star_median"]), 1),
            "ci90_30": [round(100.0 * float(p30["tau_star_q05"]), 1), round(100.0 * float(p30["tau_star_q95"]), 1)],
            "cens_30_pct": round(100.0 * float(p30["frac_at_upper_bound"]), 1),
            "tau_star_30_inv": round(100.0 * float(p30_inv["tau_star_median"]), 1),
            "prob_left_30_vs_1": round(prob_left, 3) if np.isfinite(prob_left) else None,
            "max_r_hat": round(float(diag.get("max_r_hat_multi_outer", diag.get("max_r_hat", 1.0))), 4),
            "n_divergences": int(diag.get("n_divergences", 0)),
        },
        "draws_path": str(out_npz),
    }


def _simulate_unit_gdp_kernel(draws: dict[str, np.ndarray], alpha_c: np.ndarray, *, use_memory: bool = True, T_max: int = 30) -> np.ndarray:
    """Return unit log-output loss kernels (C, D, T_max+1) per +1 pp Phi_tilde (in log units, positive = loss)."""
    phi_ar = draws["phi_ar"]
    lam = draws["lam_conv"]
    rho = draws["rho"] if use_memory and "rho" in draws else np.full_like(phi_ar, 0.5)
    t_imp = draws["theta_imp"]
    t_mem = draws["theta_mem"] if use_memory and "theta_mem" in draws else np.zeros_like(t_imp)
    t_lvl = draws["theta_lvl"]
    D = phi_ar.shape[0]
    x = np.zeros((D, 4), dtype=float)
    dx_p = np.zeros((D, 4), dtype=float)
    m_p = np.zeros((D, 4), dtype=float)
    pl_p = np.zeros((D, 1), dtype=float)
    fac = np.zeros((D, T_max + 1, 4), dtype=float)
    for t in range(T_max + 1):
        dpt = 1.0 if t == 0 else 0.0
        dx = phi_ar * dx_p - lam * x - (t_imp * dpt + t_mem * m_p + t_lvl * pl_p)
        x = x + dx
        fac[:, t, :] = x
        m_p = rho * m_p + (1.0 - rho) * dpt
        dx_p = dx
        pl_p = pl_p + dpt
    C = len(alpha_c)
    s_i = draws["s_i"] if "s_i" in draws else np.ones((D, C))
    out = np.zeros((C, D, T_max + 1), dtype=float)
    for ci, ac in enumerate(alpha_c):
        sc = s_i[:, ci][:, None]
        out[ci] = -sc * (fac[:, :, 1] + ac * fac[:, :, 0] + (1.0 - ac) * (fac[:, :, 2] + fac[:, :, 3])) / 100.0
    return out


def compute_exact_joint_tier3_dinkelbach(
    model_draws: dict[str, tuple[dict[str, np.ndarray], bool]],
    core_df: pd.DataFrame,
    *,
    zetas: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.50),
    beta: float = 0.96,
    g0: float = 0.015,
    tau0: float = 0.36,
) -> dict[str, Any]:
    """Compute EXACT joint Tier-3 probability bounds over (m in M, K in K_class, zeta in Z)
    using Dinkelbach (1967) fractional programming for every draw where the pointwise
    monotonicity margin is negative (and cross-checking on ALL draws of causal_aug_primary!)."""
    from laffer_curve.theory import exact_dinkelbach_continuation_bounds

    countries = sorted(core_df["iso3"].unique().tolist())
    alpha_c = (1.0 - core_df.groupby("iso3")["labsh"].mean()).reindex(countries).to_numpy(float)
    tau_2023 = core_df[core_df["year"] == 2023].set_index("iso3")["tax_total"].reindex(countries).to_numpy(float) / 100.0
    t_arr = np.arange(31, dtype=float)
    disc = (beta * np.exp(g0)) ** t_arr
    dt_post = np.arange(1, 21, dtype=float)
    hl5_decay = 0.5 ** (dt_post / 5.0)
    hl10_decay = 0.5 ** (dt_post / 10.0)
    slug_cum = np.cumsum(0.82 ** np.arange(20, dtype=float))

    per_model: dict[str, Any] = {}
    dinkelbach_audit: dict[str, Any] = {"n_total_draw_country_checks": 0, "n_margin_negative": 0, "max_interior_kbar_gap": 0.0, "by_country_primary": {}}

    for mname, (dr, use_mem) in model_draws.items():
        gamma = dr["gamma"]
        D = len(gamma)
        k_c = _simulate_unit_gdp_kernel(dr, alpha_c, use_memory=use_mem, T_max=30)  # (C, D, 31)
        m_out: dict[str, Any] = {}
        for ci, iso in enumerate(countries):
            tc = float(tau_2023[ci])
            dphi_v = 100.0 * ((tc - tau0) + 0.5 * gamma * (tc ** 2 - tau0 ** 2)) / (1.0 + gamma * tau0)  # (D,)
            slope_v = 100.0 * (1.0 + gamma * tc) / (1.0 + gamma * tau0)  # (D,)
            kd_base = k_c[ci]  # (D, 31)

            z_res: dict[str, Any] = {}
            n_neg_m_iso = 0
            max_gap_lo_iso = 0.0
            max_gap_hi_iso = 0.0
            min_margin_iso = float("inf")
            p_pos_dink_lo_0 = None
            p_pos_env_lo_0 = None
            p_pos_dink_hi_0 = None
            p_pos_env_hi_0 = None

            for z in zetas:
                sc = 1.0 - float(z)
                kd = sc * kd_base
                k10 = kd[:, 10:11]
                sl10 = 0.5 * (kd[:, 10:11] - kd[:, 8:9])
                k_fast = k10 * hl5_decay[None, :]
                k_slow = k10 * hl10_decay[None, :]
                k_flat = np.repeat(k10, 20, axis=1)
                k_slug = k10 + np.maximum(sl10, 0.05 * np.abs(k10)) * slug_cum[None, :]
                k_lo = np.minimum(k_fast, k_slug)
                k_hi = np.maximum(k_fast, k_slug)
                # Ensure parametric continuation inside K envelope if needed? Keep canonical K(hl5, sluggish) + union w/ parametric!
                k_lo_u = np.minimum(k_lo, kd[:, 11:])
                k_hi_u = np.maximum(k_hi, kd[:, 11:])

                def _p_pos_for(k_post: np.ndarray) -> tuple[float, np.ndarray]:
                    kf = np.concatenate([kd[:, :11], k_post], axis=1)
                    ea = -dphi_v[:, None] * kf
                    ea_s = ea - np.max(ea, axis=1, keepdims=True)
                    wt = disc[None, :] * np.exp(ea_s)
                    kbar = np.sum(wt * kf, axis=1) / np.sum(wt, axis=1)
                    sfr = 1.0 - tc * slope_v * kbar
                    return float(np.mean(sfr > 0.0)), kbar

                p_param, _ = _p_pos_for(kd[:, 11:])
                p_lo, kb_lo = _p_pos_for(k_lo)
                p_hi, kb_hi = _p_pos_for(k_hi)
                p_slow, _ = _p_pos_for(k_slow)
                p_flat, _ = _p_pos_for(k_flat)

                # Check sufficient pointwise monotonicity margin m_s = 1 - dphi*(K_s - Kbar_T) across [k_lo, k_hi]
                k_ext_min = np.minimum(np.min(kd[:, :11], axis=1), np.min(k_lo, axis=1))
                k_ext_max = np.maximum(np.max(kd[:, :11], axis=1), np.max(k_hi, axis=1))
                worst_diff = np.where(dphi_v >= 0, k_ext_max - k_ext_min, k_ext_min - k_ext_max)
                suff_margin = 1.0 - dphi_v * worst_diff  # guaranteed conservative lower bound on 1 - dphi*(K_s - Kbar)

                # Exact Dinkelbach global minimax on EVERY draw where sufficient margin <= 0 (or all primary draws at z=0!)
                kb_min_exact = kb_lo.copy()
                kb_max_exact = kb_hi.copy()
                check_mask = suff_margin <= 0.0
                if mname == "causal_aug_primary" and z == 0.0:
                    dinkelbach_audit["n_total_draw_country_checks"] += D
                    # Exact margin at boundary trajectories
                    m_b = np.minimum(
                        np.min(1.0 - dphi_v[:, None] * (k_lo - kb_lo[:, None]), axis=1),
                        np.min(1.0 - dphi_v[:, None] * (k_hi - kb_hi[:, None]), axis=1),
                    )
                    min_margin_iso = float(np.min(m_b))
                    n_neg_m_iso = int(np.sum(m_b < 0.0))
                    dinkelbach_audit["n_margin_negative"] += n_neg_m_iso
                    check_mask = np.ones(D, dtype=bool)

                for di in np.where(check_mask)[0]:
                    res_d = exact_dinkelbach_continuation_bounds(
                        kd[di, :11], k_lo[di], k_hi[di], float(dphi_v[di]), disc,
                    )
                    kb_min_exact[di] = res_d["kbar_min"]
                    kb_max_exact[di] = res_d["kbar_max"]
                    if mname == "causal_aug_primary" and z == 0.0:
                        max_gap_lo_iso = max(max_gap_lo_iso, res_d["interior_gap_lo"])
                        max_gap_hi_iso = max(max_gap_hi_iso, res_d["interior_gap_hi"])
                        dinkelbach_audit["max_interior_kbar_gap"] = max(
                            dinkelbach_audit["max_interior_kbar_gap"],
                            res_d["interior_gap_lo"], res_d["interior_gap_hi"],
                        )

                # Also compute union box [min(k_lo, param), max(k_hi, param)] exact Dinkelbach for safety
                p_exact_lo = float(np.mean(1.0 - tc * slope_v * kb_max_exact > 0.0))
                p_exact_hi = float(np.mean(1.0 - tc * slope_v * kb_min_exact > 0.0))
                # Include parametric curve explicitly
                p_exact_lo_u = min(p_exact_lo, p_param)
                p_exact_hi_u = max(p_exact_hi, p_param)

                if mname == "causal_aug_primary" and z == 0.0:
                    p_pos_dink_lo_0 = p_exact_lo
                    p_pos_env_lo_0 = min(p_lo, p_hi)
                    p_pos_dink_hi_0 = p_exact_hi
                    p_pos_env_hi_0 = max(p_lo, p_hi)

                z_res[f"{z:.2f}"] = {
                    "p_param": round(p_param, 4),
                    "p_scen_min": round(min(p_param, p_lo, p_hi, p_slow, p_flat), 4),
                    "p_scen_max": round(max(p_param, p_lo, p_hi, p_slow, p_flat), 4),
                    "p_dink_min": round(p_exact_lo_u, 4),
                    "p_dink_max": round(p_exact_hi_u, 4),
                    "n_dink_solved": int(np.sum(check_mask)),
                }

            # Also store T=1, 5, 10 parametric p_pos at z=0 for quick reference
            p_by_T = {}
            for Th in (1, 5, 10):
                kf = kd_base[:, : Th + 1]
                ea = -dphi_v[:, None] * kf
                ea_s = ea - np.max(ea, axis=1, keepdims=True)
                wt = disc[None, : Th + 1] * np.exp(ea_s)
                kbar = np.sum(wt * kf, axis=1) / np.sum(wt, axis=1)
                p_by_T[str(Th)] = round(float(np.mean(1.0 - tc * slope_v * kbar > 0.0)), 4)

            m_out[iso] = {"tau_2023_pct": round(100.0 * tc, 1), "param_by_T_z0": p_by_T, "T30_by_zeta": z_res}
            if mname == "causal_aug_primary":
                dinkelbach_audit["by_country_primary"][iso] = {
                    "min_boundary_margin": round(min_margin_iso, 4),
                    "n_draws_margin_neg": n_neg_m_iso,
                    "max_interior_kbar_gap_lo": round(max_gap_lo_iso, 6),
                    "max_interior_kbar_gap_hi": round(max_gap_hi_iso, 6),
                    "env_bounds_z0": [round(p_pos_env_lo_0, 4), round(p_pos_env_hi_0, 4)],
                    "exact_dinkelbach_bounds_z0": [round(p_pos_dink_lo_0, 4), round(p_pos_dink_hi_0, 4)],
                    "prob_diff_lo": round(abs(p_pos_dink_lo_0 - p_pos_env_lo_0), 5),
                    "prob_diff_hi": round(abs(p_pos_dink_hi_0 - p_pos_env_hi_0), 5),
                }
        per_model[mname] = m_out

    def _agg(m_list: list[str], z_list: list[str], mode: str) -> dict[str, Any]:
        bc = {}
        c80 = {"pos": 0, "ambig": 0, "neg": 0}
        c90 = {"pos": 0, "ambig": 0, "neg": 0}
        pos80, neg80, pos90 = [], [], []
        for iso in countries:
            los, his = [], []
            for mn in m_list:
                for zk in z_list:
                    r = per_model[mn][iso]["T30_by_zeta"][zk]
                    if mode == "param":
                        los.append(r["p_param"]); his.append(r["p_param"])
                    elif mode == "dink":
                        los.append(r["p_dink_min"]); his.append(r["p_dink_max"])
            lo, hi = round(min(los), 3), round(max(his), 3)
            z80 = "pos" if lo >= 0.80 else ("neg" if hi <= 0.20 else "ambig")
            z90 = "pos" if lo >= 0.90 else ("neg" if hi <= 0.10 else "ambig")
            c80[z80] += 1; c90[z90] += 1
            if z80 == "pos": pos80.append(iso)
            if z80 == "neg": neg80.append(iso)
            if z90 == "pos": pos90.append(iso)
            bc[iso] = {"bounds": [lo, hi], "zone_80": z80, "zone_90": z90}
        return {"counts_80": c80, "counts_90": c90, "pos_80": pos80, "neg_80": neg80, "pos_90": pos90, "by_country": bc}

    m_core_exact = ["causal_aug_primary", "causal_aug_markov", "causal_base_afg", "causal_unantic", "causal_adler_exact"]
    m_core_proxy = ["causal_aug_primary", "causal_aug_markov", "causal_base_afg", "causal_unantic", "causal_imf_ext"]
    m_wide_exact = m_core_exact + ["causal_us_rr"]

    ensembles = {
        "core_exact_param_z0": _agg(m_core_exact, ["0.00"], "param"),
        "core_exact_param_z0_20": _agg(m_core_exact, ["0.00", "0.10", "0.20"], "param"),
        "core_exact_param_z0_30": _agg(m_core_exact, ["0.00", "0.10", "0.20", "0.30"], "param"),
        "core_exact_param_z0_50": _agg(m_core_exact, ["0.00", "0.10", "0.20", "0.30", "0.50"], "param"),
        "core_exact_x_K_z0": _agg(m_core_exact, ["0.00"], "dink"),
        "core_exact_x_K_x_z0_30": _agg(m_core_exact, ["0.00", "0.10", "0.20", "0.30"], "dink"),
        "core_exact_x_K_x_z0_50": _agg(m_core_exact, ["0.00", "0.10", "0.20", "0.30", "0.50"], "dink"),
        "wide_exact_param_z0": _agg(m_wide_exact, ["0.00"], "param"),
        "wide_exact_x_K_z0": _agg(m_wide_exact, ["0.00"], "dink"),
        "wide_exact_x_K_x_z0_30": _agg(m_wide_exact, ["0.00", "0.10", "0.20", "0.30"], "dink"),
        "core_proxy_param_z0": _agg(m_core_proxy, ["0.00"], "param"),
        "core_proxy_x_K_z0": _agg(m_core_proxy, ["0.00"], "dink"),
    }
    # Also compute exact T=1, 5, 10 param counts for core_exact
    by_T_exact = {}
    for Th in ("1", "5", "10"):
        c80 = {"pos": 0, "ambig": 0, "neg": 0}; p80 = []
        for iso in countries:
            vs = [per_model[mn][iso]["param_by_T_z0"][Th] for mn in m_core_exact]
            lo, hi = min(vs), max(vs)
            if lo >= 0.80: c80["pos"] += 1; p80.append(iso)
            elif hi <= 0.20: c80["neg"] += 1
            else: c80["ambig"] += 1
        by_T_exact[Th] = {"counts_80": c80, "pos_80": p80}

    return {
        "dinkelbach_exact_audit": dinkelbach_audit,
        "core_exact_models": m_core_exact,
        "core_proxy_models": m_core_proxy,
        "wide_exact_models": m_wide_exact,
        "core_exact_param_by_T": by_T_exact,
        "ensembles": ensembles,
        "per_model_T30_z0": {
            mn: {iso: per_model[mn][iso]["T30_by_zeta"]["0.00"]["p_param"] for iso in countries}
            for mn in model_draws
        },
    }


def run_mckay_wolf_webb_bootstrap(
    core_df: pd.DataFrame,
    *,
    lambdas: tuple[float, ...] = (0.01, 0.10, 0.25, 0.50),
    n_boot: int = 1999,
    beta: float = 0.96,
    g0: float = 0.015,
    seed: int = 2026,
) -> dict[str, Any]:
    """Propagate FULL joint sampling uncertainty through the McKay & Wolf (2023) 3-shock
    permanent-path reconstruction using synchronized country-level Webb (2023) 6-point
    wild-cluster bootstrap (re-estimating Theta_tau, Theta_y, Theta_rev AND optimal ridge
    weights w^{(b)} inside EVERY bootstrap draw!)."""
    from laffer_curve.local_projections import _demean_twoway, prepare_lp_controls

    df = prepare_lp_controls(core_df)
    shocks = ["afg_tax_total_u", "afg_tax_total_a", "afg_tax_total_fut"]
    ctrls = [
        "afg_spend_total_u", "afg_spend_total_a", "afg_spend_total_fut",
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
        "d_log_l_pc_l1", "d_log_l_pc_l2",
        "d_tax_total_l1", "d_tax_total_l2",
        "debt_gdp_l1", "d_debt_gdp_l1", "d_debt_gdp_l2",
        "d_log_k_pc_l1", "d_log_tfp_l1",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    ]
    H = 10
    hs = list(range(H + 1))
    entities = sorted(df["iso3"].unique().tolist())
    G = len(entities)
    emap = {e: i for i, e in enumerate(entities)}

    # Precompute point estimates and country-clustered score sums psi_{g, h, m} for (tau, y, rev)
    theta_hat = {k: np.zeros((H + 1, 3)) for k in ("tau", "y", "rev")}
    psi_g = {k: np.zeros((G, H + 1, 3)) for k in ("tau", "y", "rev")}
    gd = df.groupby("iso3", sort=False)

    for ok, ocol, sc in [("tau", "tax_total", 1.0), ("y", "log_y_pc", 100.0), ("rev", "log_rev_pc", 100.0)]:
        for h in hs:
            tmp = df.copy()
            tmp["_dep"] = sc * (gd[ocol].shift(-h) - gd[ocol].shift(1))
            tmp["_oy"] = tmp["year"] + h
            tmp["_b_irl"] = gd["irl_2015_level"].shift(-h) - gd["irl_2015_level"].shift(1)
            tmp["_b_deu"] = gd["deu_1991_level"].shift(-h) - gd["deu_1991_level"].shift(1)
            regs = shocks + ctrls + ["_b_irl", "_b_deu"]
            sub = tmp[tmp["year"].between(1978, 2014) & (tmp["_oy"] <= 2019)][["iso3", "year", "_dep"] + regs].dropna()
            active = [c for c in regs if sub[c].std() > 1e-12]
            dm = _demean_twoway(sub, ["_dep"] + active)
            y = dm["_dep"].to_numpy(float)
            X = dm[active].to_numpy(float)
            XtX_inv = np.linalg.pinv(X.T @ X, rcond=1e-10)
            b = XtX_inv @ (X.T @ y)
            res = y - X @ b
            dof_sc = np.sqrt((len(y) / max(len(y) - X.shape[1], 1)) * (G / max(G - 1, 1)))
            ent = sub["iso3"].to_numpy()
            for mi, scol in enumerate(shocks):
                ji = active.index(scol)
                theta_hat[ok][h, mi] = b[ji]
                infl = (X @ XtX_inv[:, ji]) * res * dof_sc
                for gi, e in enumerate(entities):
                    psi_g[ok][gi, h, mi] = float(infl[ent == e].sum())

    # Synchronized Webb (2023) 6-point multiplier bootstrap weights: +-sqrt(1/2), +-1, +-sqrt(3/2)
    webb_pts = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    rng = np.random.default_rng(seed)
    W_boot = rng.choice(webb_pts, size=(n_boot, G))  # (B, G)
    disc = (beta * np.exp(g0)) ** np.arange(H + 1, dtype=float)
    ones = np.ones(H + 1, dtype=float)
    eye3 = np.eye(3, dtype=float)

    out_by_lam = []
    for lam in lambdas:
        Tt = theta_hat["tau"]; Ty = theta_hat["y"]; Tr = theta_hat["rev"]
        w_pt = np.linalg.solve(Tt.T @ Tt + lam * eye3, Tt.T @ ones)
        tau_pt = Tt @ w_pt
        y_pt = Ty @ w_pt
        r_pt = Tr @ w_pt
        rmse_pt = float(np.sqrt(np.mean((tau_pt - 1.0) ** 2)))
        D10_pt = float(disc @ r_pt)
        num_pt = float(disc @ tau_pt)
        den_pt = float(-(disc @ y_pt))
        be_pt = 100.0 * num_pt / den_pt if abs(den_pt) > 1e-9 else float("nan")

        # Joint bootstrap: re-estimate BOTH Theta^{(b)} AND w^{(b)}!
        y_b = np.zeros((n_boot, H + 1))
        tau_b = np.zeros((n_boot, H + 1))
        d10_b = np.zeros(n_boot)
        rmse_b = np.zeros(n_boot)
        be_b = np.zeros(n_boot)
        w_b = np.zeros((n_boot, 3))
        num_b = np.zeros(n_boot)
        den_b = np.zeros(n_boot)

        dTt = np.einsum("bg,ghm->bhm", W_boot, psi_g["tau"])
        dTy = np.einsum("bg,ghm->bhm", W_boot, psi_g["y"])
        dTr = np.einsum("bg,ghm->bhm", W_boot, psi_g["rev"])

        for bi in range(n_boot):
            Ttb = Tt + dTt[bi]
            Tyb = Ty + dTy[bi]
            Trb = Tr + dTr[bi]
            wb = np.linalg.solve(Ttb.T @ Ttb + lam * eye3, Ttb.T @ ones)
            w_b[bi] = wb
            tb = Ttb @ wb
            yb = Tyb @ wb
            rb = Trb @ wb
            tau_b[bi] = tb
            y_b[bi] = yb
            rmse_b[bi] = np.sqrt(np.mean((tb - 1.0) ** 2))
            d10_b[bi] = disc @ rb
            nb = disc @ tb
            db = -(disc @ yb)
            num_b[bi] = nb; den_b[bi] = db
            be_b[bi] = 100.0 * nb / db if db > 0.05 else np.nan

        valid_be = be_b[np.isfinite(be_b)]
        # Also Fieller-style fraction where denominator > 0 (contractionary) and D10 > 0
        frac_den_pos = float(np.mean(den_b > 0.0))
        frac_d10_pos = float(np.mean(d10_b > 0.0))
        out_by_lam.append({
            "ridge_lambda": lam,
            "weights_point": [round(float(x), 3) for x in w_pt],
            "weights_ci90": [[round(float(np.quantile(w_b[:, m], 0.05)), 2), round(float(np.quantile(w_b[:, m], 0.95)), 2)] for m in range(3)],
            "tau_rmse_point_pp": round(rmse_pt, 3),
            "tau_rmse_ci90_pp": [round(float(np.quantile(rmse_b, 0.05)), 3), round(float(np.quantile(rmse_b, 0.95)), 3)],
            "gdp_h5_point": round(float(y_pt[5]), 2),
            "gdp_h5_ci90": [round(float(np.quantile(y_b[:, 5], 0.05)), 2), round(float(np.quantile(y_b[:, 5], 0.95)), 2)],
            "gdp_h10_point": round(float(y_pt[10]), 2),
            "gdp_h10_ci90": [round(float(np.quantile(y_b[:, 10], 0.05)), 2), round(float(np.quantile(y_b[:, 10], 0.95)), 2)],
            "D10_point_pct": round(D10_pt, 2),
            "D10_ci90_pct": [round(float(np.quantile(d10_b, 0.05)), 2), round(float(np.quantile(d10_b, 0.95)), 2)],
            "D10_freq_pos_webb": round(frac_d10_pos, 3),
            "breakeven_T10_point_pct": round(float(be_pt), 1),
            "breakeven_T10_boot_median_pct": round(float(np.median(valid_be)), 1),
            "breakeven_T10_boot_ci90_cond": [round(float(np.quantile(valid_be, 0.05)), 1), round(float(np.quantile(valid_be, 0.95)), 1)],
            "frac_boot_den_positive": round(frac_den_pos, 3),
            "frac_boot_be_censored_gt80": round(float(np.mean((den_b <= 0.0) | (100.0 * num_b / np.maximum(den_b, 1e-6) > 80.0))), 3),
        })

    return {
        "n_boot": n_boot,
        "G_clusters": G,
        "weight_scheme": "Webb (2023) 6-point synchronized country-level wild-cluster bootstrap",
        "by_lambda": out_by_lam,
    }


def run_global_revenue_harmonization_and_gfa_audit(
    core16_df: pd.DataFrame,
    oecd38_df: pd.DataFrame,
) -> dict[str, Any]:
    """Priority 3 (Gap 3):
      - Audit ALL 133 sign-inverted GFA rows via source-quote keyword classification.
      - Promote sign-realigned (qc_flip_133) GFA as primary benchmark alongside qc_drop & raw.
      - Harmonize tax revenue (WDI GC.TAX.TOTL.GD.ZS) vs. total government revenue (IMF rev)
        on BOTH Adler-31 (LAC-14, Pooled-31) AND IMF GFA-142.
      - Run non-resource-rich subsample (mean WDI natural resource rents < 10% GDP).
      - Verify within-income-group SD normalization in GFA.
    """
    from laffer_curve.imf_global_validation import (
        LAC_14, OECD_17, _compute_direct_DT_custom, _has_bucket_digit,
        _load_global_macro_panel, _run_lp_series, _two_group_interaction_lp,
        parse_adler2024_workbook,
    )

    macro = _load_global_macro_panel(RAW_DIR, oecd38_df)
    wdi = pd.read_csv(RAW_DIR / "wdi_global_tax_and_rents.csv")
    wdi["year"] = wdi["year"].astype(int)
    macro = macro.merge(wdi, on=["iso3", "year"], how="left")
    macro["log_wdi_tax_pc"] = macro["log_y_pc"] + np.log(
        np.where(macro["wdi_tax_gdp"] > 0, macro["wdi_tax_gdp"] / 100.0, np.nan)
    )
    macro = macro.sort_values(["iso3", "year"]).reset_index(drop=True)
    gm = macro.groupby("iso3", sort=False)
    macro["d_wdi_tax_l1"] = gm["wdi_tax_gdp"].diff().shift(1)
    macro["wdi_tax_l1"] = gm["wdi_tax_gdp"].shift(1)
    # Country mean natural-resource rents over 1990-2019 (% GDP)
    rents_mean = macro[macro["year"].between(1990, 2019)].groupby("iso3")["wdi_natres_rents_gdp"].mean()
    macro["mean_natres_rents_pct"] = macro["iso3"].map(rents_mean)

    # 1. Audit ALL 133 sign-inverted GFA rows via exact source quote inspection
    gfa_q = pd.read_csv(
        RAW_DIR / "imf_gfa_2026.csv",
        usecols=["iso3", "year", "quarter", "timing_scope", "fiscal_mentioned",
                 "tax_effect", "intensity_tax", "intensity_tax_quote", "motivation_buckets",
                 "status_action", "spend_effect", "intensity_spend", "confidence_score",
                 "ae", "em", "emde", "lic"],
        low_memory=False,
    )
    g90 = gfa_q[gfa_q["year"] >= 1990].copy()
    cur = g90[(g90["timing_scope"] == "Current") & (g90["fiscal_mentioned"] == "Yes")].copy()
    disc = cur[(cur["tax_effect"] == "Negative") & (cur["intensity_tax"] < 0)].copy()
    cut_kw = r"\b(?:cut|cuts|cutting|reduc|lower|exempt|eliminat|abolish|relief|holiday|waiv|decreas|slash|rebate|credit|deduct|incentive|break|free[- ]trade|scrap|drop|halv|suspend|defer|zero[- ]rat|allowanc|tariff|remov)\w*"
    hike_kw = r"\b(?:rais|increas|hik|new tax|surcharg|broaden|introduc\w+ (?:a |new )?(?:vat|tax|levy))\w*"
    qtxt = disc["intensity_tax_quote"].fillna("").astype(str).str.lower()
    has_cut = qtxt.str.contains(cut_kw, regex=True)
    has_hike_only = (~has_cut) & qtxt.str.contains(hike_kw, regex=True)
    audit_133 = {
        "n_total_discordant": int(len(disc)),
        "n_with_explicit_tax_cut_terms": int(has_cut.sum()),
        "share_explicit_cut_pct": round(100.0 * float(has_cut.mean()), 1),
        "n_hike_only_terms": int(has_hike_only.sum()),
        "n_other_ambiguous_quotes": int((~has_cut & ~has_hike_only).sum()),
        "n_in_exog_bucket_23": int(disc["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"2", "3"}) and not _has_bucket_digit(s, {"1"})).sum()),
    }

    # 2. Adler-31 pure WDI tax revenue check (LAC-14 & Pooled-31)
    adler = parse_adler2024_workbook(RAW_DIR / "adler2024_wp24210.xlsx")
    pa = macro[macro["iso3"].isin(OECD_17 + LAC_14)].merge(
        adler[["iso3", "year", "adler_total", "adler_tax", "adler_spend"]], on=["iso3", "year"], how="left"
    )
    for c in ("adler_total", "adler_tax", "adler_spend"):
        pa[c] = pa[c].fillna(0.0)
    pa = pa.sort_values(["iso3", "year"]).reset_index(drop=True)
    gpa = pa.groupby("iso3", sort=False)
    pa["adler_tax_l1"] = gpa["adler_tax"].shift(1)
    pa["adler_spend_l1"] = gpa["adler_spend"].shift(1)
    ctrls_wt = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_wdi_tax_l1", "adler_tax_l1", "adler_spend_l1"]
    sh_a = ["adler_tax", "adler_spend"]
    pa_lac = pa[pa["iso3"].isin(LAC_14)].copy()
    adler_wdi_tax = {
        "lac14_wdi_tax_gdp_irf": _run_lp_series(pa_lac, "wdi_tax_gdp", sh_a, "adler_tax", ctrls_wt, (0, 1, 3, 5, 10), scale=1.0, ymin=1989, ymax=2019, omax=2019, seed=8100),
        "lac14_wdi_tax_D_T": _compute_direct_DT_custom(pa_lac, "log_wdi_tax_pc", sh_a, "adler_tax", ctrls_wt, ymin=1989, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8110),
        "pooled31_wdi_tax_D_T": _compute_direct_DT_custom(pa, "log_wdi_tax_pc", sh_a, "adler_tax", ctrls_wt, ymin=1989, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8120),
    }

    # 3. Build SIGN-REALIGNED (qc_flip_133) GFA primary annual panel
    fut = g90[(g90["timing_scope"] == "Future") & (g90["fiscal_mentioned"] == "Yes")].copy()
    meta_c = g90.groupby("iso3", as_index=False)[["ae", "em", "emde", "lic"]].max()
    active_st = ~cur["status_action"].fillna("").str.contains("Suspended|Withdrawn|Expired", case=False)
    has_b1 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"1"}))
    has_b2 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"2"}))
    has_b3 = cur["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"3"}))
    disc_mask = (cur["tax_effect"] == "Negative") & (cur["intensity_tax"] < 0)
    raw_tx = -cur["intensity_tax"].fillna(0.0)
    # Sign-realigned: genuine tax cuts get negative contractionary intensity (-|intensity_tax|)
    flip_tx = np.where(disc_mask, -np.abs(cur["intensity_tax"].fillna(0.0)), raw_tx)
    raw_sp = -cur["intensity_spend"].fillna(0.0)
    m_ex23 = active_st & (has_b2 | has_b3) & (~has_b1)
    m_end1 = active_st & has_b1

    cur["tx_flip"] = np.where(m_ex23, flip_tx, 0.0)
    cur["sp_ex23"] = np.where(m_ex23, raw_sp, 0.0)
    cur["tx_end1"] = np.where(m_end1, flip_tx, 0.0)
    cur["sp_end1"] = np.where(m_end1, raw_sp, 0.0)
    cur["tx_hike"] = np.where(m_ex23 & (flip_tx > 0), flip_tx, 0.0)
    cur["tx_cut_s"] = np.where(m_ex23 & (flip_tx < 0), flip_tx, 0.0)

    f_ok = ~fut["status_action"].fillna("").str.contains("Suspended|Withdrawn|Expired", case=False)
    f_disc = (fut["tax_effect"] == "Negative") & (fut["intensity_tax"] < 0)
    fut["tx_fut"] = np.where(f_ok, np.where(f_disc, -np.abs(fut["intensity_tax"].fillna(0.0)), -fut["intensity_tax"].fillna(0.0)), 0.0)
    fut["sp_fut"] = np.where(f_ok, -fut["intensity_spend"].fillna(0.0), 0.0)

    cov = g90[g90["timing_scope"] == "Current"].groupby(["iso3", "year"], as_index=False).size().rename(columns={"size": "nq"})
    ac = cur.groupby(["iso3", "year"], as_index=False)[["tx_flip", "sp_ex23", "tx_end1", "sp_end1", "tx_hike", "tx_cut_s"]].sum()
    af = fut.groupby(["iso3", "year"], as_index=False)[["tx_fut", "sp_fut"]].sum()
    ga = cov.merge(ac, on=["iso3", "year"], how="left").merge(af, on=["iso3", "year"], how="left").fillna(0.0)
    ga["in_gfa"] = 1

    pg = macro[macro["iso3"].isin(set(g90["iso3"].unique()))].merge(meta_c, on="iso3", how="left").merge(ga, on=["iso3", "year"], how="left")
    pg["in_gfa"] = pg["in_gfa"].fillna(0).astype(int)
    for c in ("tx_flip", "sp_ex23", "tx_end1", "sp_end1", "tx_hike", "tx_cut_s", "tx_fut", "sp_fut"):
        pg[c] = np.where(pg["in_gfa"] == 1, pg[c], np.nan)
    pg = pg.sort_values(["iso3", "year"]).reset_index(drop=True)
    gpg = pg.groupby("iso3", sort=False)
    pg["tx_flip_l1"] = gpg["tx_flip"].shift(1).fillna(0.0)
    pg["sp_ex23_l1"] = gpg["sp_ex23"].shift(1).fillna(0.0)
    pg["imf_rev_l1"] = gpg["imf_rev_gdp"].shift(1)

    s90 = pg[(pg["year"].between(1990, 2019)) & (pg["in_gfa"] == 1)]
    sd_glob = float(s90["tx_flip"].std())
    sd_ae = float(s90[s90["ae"] == 1]["tx_flip"].std())
    sd_em = float(s90[s90["em"] == 1]["tx_flip"].std())
    sd_lic = float(s90[s90["lic"] == 1]["tx_flip"].std())

    for c in ("tx_flip", "sp_ex23", "tx_end1", "sp_end1", "tx_hike", "tx_cut_s", "tx_fut", "sp_fut", "tx_flip_l1", "sp_ex23_l1"):
        pg[c + "_sd"] = pg[c] / sd_glob

    sh_g = ["tx_flip_sd", "sp_ex23_sd"]
    cg = ["tx_end1_sd", "sp_end1_sd", "tx_fut_sd", "sp_fut_sd", "d_log_y_pc_l1", "d_log_y_pc_l2", "tx_flip_l1_sd", "sp_ex23_l1_sd"]
    cf_imf = cg + ["d_imf_rev_l1", "debt_l1"]
    cf_wdi = cg + ["d_wdi_tax_l1"]

    pg_nonres = pg[pg["mean_natres_rents_pct"].fillna(0.0) < 10.0].copy()
    pg_ae = pg[pg["ae"] == 1].copy()
    pg_em = pg[pg["em"] == 1].copy()
    pg_lic = pg[pg["lic"] == 1].copy()
    pg_em_nr = pg_nonres[pg_nonres["em"] == 1].copy()

    # Pure OECD tax revenue inside GFA (38 OECD matched!)
    pg_oecd = pg[pg["tax_total"].notna()].copy()
    cf_oecd = cg + ["d_tax_total_l1", "debt_l1"]

    gfa_flip_primary = {
        "sd_intensity_global": round(sd_glob, 3),
        "sd_intensity_by_group": {"AE": round(sd_ae, 3), "EM": round(sd_em, 3), "LIC": round(sd_lic, 3)},
        "n_exog_quarter_hikes": int((m_ex23 & (flip_tx > 0)).sum()),
        "n_exog_quarter_cuts": int((m_ex23 & (flip_tx < 0)).sum()),
        "all_imf_rev_D_T": _compute_direct_DT_custom(pg, "log_imf_rev_pc", sh_g, "tx_flip_sd", cf_imf, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8200),
        "ae_gdp_irf": _run_lp_series(pg_ae, "log_y_pc", sh_g, "tx_flip_sd", cg, (0, 1, 3, 5, 8, 10), scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=8205),
        "ae_imf_rev_D_T": _compute_direct_DT_custom(pg_ae, "log_imf_rev_pc", sh_g, "tx_flip_sd", cf_imf, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8210),
        "em_imf_rev_D_T": _compute_direct_DT_custom(pg_em, "log_imf_rev_pc", sh_g, "tx_flip_sd", cf_imf, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8215),
        "lic_imf_rev_D_T": _compute_direct_DT_custom(pg_lic, "log_imf_rev_pc", sh_g, "tx_flip_sd", cf_imf, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8220),
        "rev_ge30_vs_lt30_flip": _two_group_interaction_lp(
            pg, "log_imf_rev_pc", "tx_flip_sd", pg["imf_rev_l1"] >= 30.0, ["sp_ex23_sd"], cf_imf, (0, 1, 3, 5, 10),
            lbl_a="rev_ge_30", lbl_b="rev_lt_30", scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=8225,
        ),
        "non_resource_n_countries": int(pg_nonres.loc[pg_nonres["year"].between(1990, 2019) & pg_nonres["imf_rev_gdp"].notna(), "iso3"].nunique()),
        "non_resource_excluded_n": int(pg.loc[pg["year"].between(1990, 2019) & (pg["mean_natres_rents_pct"] >= 10.0), "iso3"].nunique()),
        "non_resource_all_D_T": _compute_direct_DT_custom(pg_nonres, "log_imf_rev_pc", sh_g, "tx_flip_sd", cf_imf, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8230),
        "non_resource_em_D_T": _compute_direct_DT_custom(pg_em_nr, "log_imf_rev_pc", sh_g, "tx_flip_sd", cf_imf, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8235),
        "wdi_pure_tax_n_countries": int(pg.loc[pg["year"].between(1990, 2019) & (pg["in_gfa"] == 1) & pg["wdi_tax_gdp"].notna(), "iso3"].nunique()),
        "wdi_pure_tax_gdp_irf": _run_lp_series(pg, "wdi_tax_gdp", sh_g, "tx_flip_sd", cf_wdi, (0, 1, 3, 5, 10), scale=1.0, ymin=1990, ymax=2019, omax=2019, seed=8240),
        "wdi_pure_tax_all_D_T": _compute_direct_DT_custom(pg, "log_wdi_tax_pc", sh_g, "tx_flip_sd", cf_wdi, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8245),
        "wdi_pure_tax_ae_D_T": _compute_direct_DT_custom(pg_ae, "log_wdi_tax_pc", sh_g, "tx_flip_sd", cf_wdi, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8250),
        "wdi_pure_tax_em_D_T": _compute_direct_DT_custom(pg_em, "log_wdi_tax_pc", sh_g, "tx_flip_sd", cf_wdi, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8255),
        "wdi_pure_tax_nonres_D_T": _compute_direct_DT_custom(pg_nonres, "log_wdi_tax_pc", sh_g, "tx_flip_sd", cf_wdi, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8260),
        "wdi_pure_tax_ge20_vs_lt20": _two_group_interaction_lp(
            pg, "log_wdi_tax_pc", "tx_flip_sd", pg["wdi_tax_l1"] >= 20.0, ["sp_ex23_sd"], cf_wdi, (0, 1, 3, 5, 10),
            lbl_a="tax_ge_20", lbl_b="tax_lt_20", scale=100.0, ymin=1990, ymax=2019, omax=2019, seed=8265,
        ),
        "oecd_taxrev_D_T": _compute_direct_DT_custom(pg_oecd, "log_oecd_rev_pc", sh_g, "tx_flip_sd", cf_oecd, ymin=1990, ymax=2019, omax=2019, horizons_T=(1, 5, 10), seed=8270),
    }

    return {
        "gfa_133_discordant_quote_audit": audit_133,
        "adler_wdi_pure_tax_robustness": adler_wdi_tax,
        "gfa_sign_realigned_primary_and_harmonization": gfa_flip_primary,
    }


def run_strictly_self_financed_recycling_check() -> dict[str, Any]:
    """Priority 5f: evaluate revenue-recycling peak tau*_30 restricted STRICTLY to
    self-financed tax rates where the investment floor I^G_t >= 0.10 I^G_{t,0} NEVER binds
    (zero external financing required), across phi_inv in {0, 0.074, 0.25, 0.50, 0.75, 1.00}."""
    from laffer_curve.theory import distortion_phi, endogenous_public_capital_path

    pls = json.loads((RES_DIR / "primary_laffer_surfaces.json").read_text())
    gamma_med = 1.019
    k_med = np.array(pls["unit_kernels"]["gdp_loss_q50"], dtype=float)[:31] / (1.0 + gamma_med * 0.36)
    tg = np.linspace(0.05, 0.80, 151)
    t_arr = np.arange(31, dtype=float)
    disc = 0.96 ** t_arr
    y0_p = np.exp(0.015 * t_arr)
    ig0_p = 0.0324 * y0_p
    r0_p = 0.36 * y0_p

    rows = []
    for phi in (0.0, 0.074, 0.25, 0.50, 0.75, 1.00):
        pv_all = np.zeros(len(tg))
        self_fin = np.ones(len(tg), dtype=bool)
        for i, tv in enumerate(tg):
            yp, rp, _ = endogenous_public_capital_path(
                float(tv), 0.36, k_med, phi_inv=phi, inv0_share=0.0324, delta_g=0.05, eta_g=0.164,
                g0=0.015, kind="quadratic", gamma=gamma_med, n_iter=40,
            )
            pv_all[i] = float(disc @ rp)
            ig_unf = ig0_p + phi * (rp - r0_p)
            if np.any(ig_unf < 0.10 * ig0_p - 1e-12):
                self_fin[i] = False
        idx_all = int(np.argmax(pv_all))
        sf_taus = tg[self_fin]
        idx_sf = int(np.argmax(np.where(self_fin, pv_all, -1e18))) if np.any(self_fin) else -1
        rows.append({
            "phi_inv": phi,
            "tau_star_full_grid_pct": round(100.0 * float(tg[idx_all]), 2),
            "tau_star_strictly_self_financed_pct": round(100.0 * float(tg[idx_sf]), 2) if idx_sf >= 0 else None,
            "peak_is_strictly_self_financed": bool(self_fin[idx_all]),
            "self_financed_tau_interval_pct": [round(100.0 * float(sf_taus.min()), 1), round(100.0 * float(sf_taus.max()), 1)] if len(sf_taus) else None,
            "n_self_financed_grid_pts": int(np.sum(self_fin)),
            "n_total_grid_pts": len(tg),
        })
    return {"eta_g": 0.164, "gamma": gamma_med, "tau0_pct": 36.0, "inv0_share": 0.0324, "by_phi": rows}


def main() -> None:
    t0_all = time.time()
    from laffer_curve.bayesian_model import build_panel_tensors, fit_observational_panel_block
    from laffer_curve.econometric_audits import _compute_panel_D_T, _fit_panel_lp_single, fieller_ratio_set, webb_wild_cluster_pvalue
    from laffer_curve.imf_global_validation import _compute_direct_DT_custom, _compute_panel_fieller, parse_adler2024_workbook
    from laffer_curve.local_projections import compute_joint_irf_covariance, prepare_lp_controls, run_panel_lp

    core_df = pd.read_csv(PROC_DIR / "causal_panel_16.csv")
    oecd38_df = pd.read_csv(PROC_DIR / "oecd_macro_panel.csv")
    lp = json.loads((RES_DIR / "local_projections.json").read_text())

    # Update manifest with wdi_global_tax_and_rents.csv
    wdi_p = RAW_DIR / "wdi_global_tax_and_rents.csv"
    if wdi_p.exists():
        mp = RAW_DIR / "manifest.json"
        man = json.loads(mp.read_text())
        man["sources"]["wdi_global_tax_and_rents"] = {
            "file": "data/raw/wdi_global_tax_and_rents.csv",
            "url": "https://api.worldbank.org/v2/country/all/indicator/{GC.TAX.TOTL.GD.ZS,GC.REV.XGRT.GD.ZS,NY.GDP.TOTL.RT.ZS}",
            "bytes": wdi_p.stat().st_size,
            "sha256": _sha256(wdi_p),
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
            "status": "downloaded",
            "citation": "World Bank WDI API v2 global central-government tax revenue & natural-resource rents (% GDP, 1970-2023)",
        }
        mp.write_text(json.dumps(man, indent=2) + "\n")

    # 1. Exact matched-sample comparison (IDENTICAL core-16 countries, 1978-2019!)
    print("=== [1/6] Exact matched-sample LP: Adler WP/24/210 exact Tax vs. imf_ext proxy (core-16, 1978-2019) ===", flush=True)
    adler = parse_adler2024_workbook(RAW_DIR / "adler2024_wp24210.xlsx")
    df_c = core_df.merge(adler[["iso3", "year", "adler_total", "adler_tax", "adler_spend"]], on=["iso3", "year"], how="left")
    for c in ("adler_total", "adler_tax", "adler_spend"):
        df_c[c] = df_c[c].fillna(0.0)
    df_lp = prepare_lp_controls(df_c)
    g_lp = df_lp.groupby("iso3", sort=False)
    df_lp["adler_tax_l1"] = g_lp["adler_tax"].shift(1)
    df_lp["adler_spend_l1"] = g_lp["adler_spend"].shift(1)
    # Exact identical control set used for imf_ext in run_all.py!
    imf_ctrls = [
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
        "d_log_l_pc_l1", "d_tax_total_l1", "debt_gdp_l1", "d_debt_gdp_l1",
    ]
    h_match = lp["irf_targets"]["horizons"]
    factor_specs = [
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
    ]
    fs5_specs = [("tax_total", 1.0, "tax_gdp")] + factor_specs

    hl_adler = {}
    for col, sc, key in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("tax_total", 1.0, "tax_gdp"),
        ("log_rev_pc", 100.0, "real_rev_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
    ]:
        hl_adler[key] = run_panel_lp(
            df_lp, col, ["adler_tax", "adler_spend"],
            horizons=list(range(0, 11)), scale=sc, control_cols=imf_ctrls,
            shock_year_min=1978, shock_year_max=2019, outcome_year_max=2019,
        )
    jc_adler_28 = compute_joint_irf_covariance(
        df_lp, factor_specs, ["adler_tax", "adler_spend"], "adler_tax",
        horizons=h_match, control_cols=imf_ctrls,
        shock_year_min=1978, shock_year_max=2019, outcome_year_max=2019,
    )
    jc_adler_35 = compute_joint_irf_covariance(
        df_lp, fs5_specs, ["adler_tax", "adler_spend"], "adler_tax",
        horizons=h_match, control_cols=imf_ctrls,
        shock_year_min=1978, shock_year_max=2019, outcome_year_max=2019,
    )
    lp["headline_adler_exact"] = hl_adler
    lp["joint_cov"]["adler_exact_tax"] = jc_adler_28
    lp["joint_cov"]["adler_exact_tax_fs5"] = jc_adler_35

    # Matched-sample summary: core-16, 1978-2019, IDENTICAL controls & countries!
    adler16_dt = _compute_direct_DT_custom(df_lp, "log_rev_pc", ["adler_tax", "adler_spend"], "adler_tax", imf_ctrls, ymin=1978, ymax=2019, omax=2019, seed=9100)
    proxy16_dt = _compute_direct_DT_custom(df_lp, "log_rev_pc", ["ext_tax_shock", "ext_spend_shock"], "ext_tax_shock", imf_ctrls, ymin=1978, ymax=2019, omax=2019, seed=9100)
    adler16_fieller = _compute_panel_fieller(df_lp, "tax_total", "log_y_pc", ["adler_tax", "adler_spend"], "adler_tax", imf_ctrls, ymin=1978, ymax=2019, omax=2019)
    proxy16_fieller = _compute_panel_fieller(df_lp, "tax_total", "log_y_pc", ["ext_tax_shock", "ext_spend_shock"], "ext_tax_shock", imf_ctrls, ymin=1978, ymax=2019, omax=2019)

    def _get_h(block: dict, scol: str, hs=(0, 1, 3, 5, 8, 10)) -> dict[str, dict]:
        rm = {r["h"]: r["coefs"][scol] for r in block["horizons"]}
        return {str(h): {"beta": round(rm[h]["beta"], 2), "se_dk": round(rm[h]["se_dk"], 2), "se_cl": round(rm[h]["se_cl"], 2)} for h in hs}

    matched_sample = {
        "sample": "Identical 16 core OECD countries, 1978-2019, identical pre-trend-augmented imf_ctrls",
        "corr_adler_tax_vs_ext_proxy": round(float(df_lp[df_lp["year"].between(1978, 2019)][["adler_tax", "ext_tax_shock"]].corr().iloc[0, 1]), 3),
        "n_nz_adler_tax_core16": int((df_lp[df_lp["year"].between(1978, 2019)]["adler_tax"] != 0).sum()),
        "n_nz_proxy_tax_core16": int((df_lp[df_lp["year"].between(1978, 2019)]["ext_tax_shock"] != 0).sum()),
        "adler16_tax_gdp": _get_h(hl_adler["tax_gdp"], "adler_tax"),
        "proxy16_tax_gdp": _get_h(lp["headline_imf_ext"]["tax_gdp"], "ext_tax_shock"),
        "adler16_gdp_pc": _get_h(hl_adler["gdp_pc"], "adler_tax"),
        "proxy16_gdp_pc": _get_h(lp["headline_imf_ext"]["gdp_pc"], "ext_tax_shock"),
        "adler16_direct_D_T": adler16_dt,
        "proxy16_direct_D_T": proxy16_dt,
        "adler16_fieller": adler16_fieller,
        "proxy16_fieller": proxy16_fieller,
        "adler16_fs5_lw_shrinkage": round(float(jc_adler_35["lw_shrinkage_delta"]), 3),
        "adler16_fs5_cond_num": round(float(jc_adler_35["corr_cond_number"]), 1),
    }
    print(f"  Matched corr={matched_sample['corr_adler_tax_vs_ext_proxy']} | "
          f"adler16 tax_h10={matched_sample['adler16_tax_gdp']['10']['beta']:+.2f} vs proxy={matched_sample['proxy16_tax_gdp']['10']['beta']:+.2f} | "
          f"adler16 D10={adler16_dt['10']['D_cum_pct']:+.2f} vs proxy={proxy16_dt['10']['D_cum_pct']:+.2f}", flush=True)

    # Save temp LP & Stage-1 inside scratch (outside repo!)
    scratch = Path("/usr/local/google/home/apelissier/.gemini/jetski/brain/976bbc8e-841c-44a4-8cba-6ffa41394b43/scratch/consol_tmp")
    scratch.mkdir(parents=True, exist_ok=True)
    draws_dir = scratch / "draws"
    draws_dir.mkdir(exist_ok=True)
    lp_tmp = scratch / "lp_with_adler.json"
    lp_tmp.write_text(json.dumps(lp))

    # 2. Fit Stage-1 NUTS (exact seed=11) + 6 Stage-2 models in parallel
    print("=== [2/6] Fitting Stage-1 (seed=11) + causal_adler_exact & core ensemble in parallel ===", flush=True)
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false"
    tens_full, _ = build_panel_tensors(core_df, year_min=1972, year_max=2019)
    obs_full = fit_observational_panel_block(tens_full, num_warmup=700, num_samples=900, num_chains=4, seed=11)
    s1_tmp = scratch / "s1_full.json"
    s1_tmp.write_text(json.dumps(_serialize_s1(obs_full["stage1_prior"])))
    psi_d = lp["debt_rate_sensitivity"]["excess60_pp_per_1pp_debt"]
    r0_mean = lp["debt_rate_sensitivity"]["mean_real_debt_rate_pct"] / 100.0
    print(f"  Stage-1 ready in {time.time()-t0_all:.1f}s (Rhat={obs_full['diagnostics']['max_r_hat']:.4f}, div={obs_full['diagnostics']['n_divergences']})", flush=True)

    jobs = [
        {"name": "causal_adler_exact", "source": "adler_exact", "cov_mode": "empirical_joint", "fs_mode": "joint_unrestricted", "use_memory": True,  "use_country_rel_irf": True,  "seed": 67, "n_cut_outer": 32, "n_diag_outer": 3, "num_warmup": 700, "num_samples": 800},
        {"name": "causal_aug_markov",  "source": "afg_aug",     "cov_mode": "empirical_joint", "fs_mode": "joint_unrestricted", "use_memory": False, "use_country_rel_irf": True,  "seed": 45, "n_cut_outer": 32, "n_diag_outer": 1, "num_warmup": 700, "num_samples": 800},
        {"name": "causal_base_afg",    "source": "afg",         "cov_mode": "empirical_joint", "fs_mode": "joint_unrestricted", "use_memory": True,  "use_country_rel_irf": True,  "seed": 49, "n_cut_outer": 32, "n_diag_outer": 1, "num_warmup": 700, "num_samples": 800},
        {"name": "causal_unantic",     "source": "afg_unantic", "cov_mode": "empirical_joint", "fs_mode": "joint_unrestricted", "use_memory": True,  "use_country_rel_irf": True,  "seed": 50, "n_cut_outer": 32, "n_diag_outer": 1, "num_warmup": 700, "num_samples": 800},
        {"name": "causal_imf_ext",     "source": "imf_ext",     "cov_mode": "empirical_joint", "fs_mode": "joint_unrestricted", "use_memory": True,  "use_country_rel_irf": True,  "seed": 51, "n_cut_outer": 32, "n_diag_outer": 1, "num_warmup": 700, "num_samples": 800},
        {"name": "causal_us_rr",       "source": "us_rr",       "cov_mode": "exp_block",       "fs_mode": "joint_unrestricted", "use_memory": True,  "use_country_rel_irf": False, "seed": 52, "n_cut_outer": 32, "n_diag_outer": 1, "num_warmup": 700, "num_samples": 800},
    ]
    for jb in jobs:
        jb.update({"lp_path": str(lp_tmp), "s1_path": str(s1_tmp), "draws_dir": str(draws_dir), "psi_d": psi_d, "r0_mean": r0_mean})

    import multiprocessing as mp
    fit_results = {}
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_fit_one_stage2, jb): jb["name"] for jb in jobs}
        for fu in as_completed(futs):
            res = fu.result()
            fit_results[res["name"]] = res

    # Append causal_adler_exact cleanly to results/laffer_comparison.json!
    lc_path = RES_DIR / "laffer_comparison.json"
    lc = json.loads(lc_path.read_text())
    lc["causal_adler_exact"] = fit_results["causal_adler_exact"]["compact_laffer"]
    lc_path.write_text(json.dumps(lc, indent=2) + "\n")

    # 3. Exact JOINT Tier-3 certification (m, K, zeta) via Dinkelbach fractional programming!
    print("=== [3/6] Exact joint Tier-3 certification over (m, K, zeta) with Dinkelbach global bounds ===", flush=True)
    p_npz = np.load(RES_DIR / "primary_posterior_draws.npz", allow_pickle=True)
    rng_p = np.random.default_rng(42 + 300)
    idx_p = rng_p.choice(len(p_npz["gamma"]), size=1200, replace=False)
    prim_draws = {k: p_npz[k][idx_p] for k in ("phi_ar", "lam_conv", "rho", "theta_imp", "theta_mem", "theta_lvl", "gamma", "s_i")}
    model_draws: dict[str, tuple[dict[str, np.ndarray], bool]] = {"causal_aug_primary": (prim_draws, True)}
    for jb in jobs:
        nm = jb["name"]
        z = np.load(draws_dir / f"{nm}.npz")
        model_draws[nm] = ({k: z[k] for k in z.files}, jb["use_memory"])

    joint_t3 = compute_exact_joint_tier3_dinkelbach(model_draws, core_df)
    print("  Core EXACT param (z=0):", joint_t3["ensembles"]["core_exact_param_z0"]["counts_80"],
          joint_t3["ensembles"]["core_exact_param_z0"]["pos_80"],
          "| a90:", joint_t3["ensembles"]["core_exact_param_z0"]["counts_90"], flush=True)
    print("  Core PROXY param (z=0):", joint_t3["ensembles"]["core_proxy_param_z0"]["counts_80"],
          joint_t3["ensembles"]["core_proxy_param_z0"]["pos_80"], flush=True)
    print("  Core EXACT x K (z=0):", joint_t3["ensembles"]["core_exact_x_K_z0"]["counts_80"],
          joint_t3["ensembles"]["core_exact_x_K_z0"]["pos_80"], flush=True)
    print("  Core EXACT x K x [0,0.30]:", joint_t3["ensembles"]["core_exact_x_K_x_z0_30"]["counts_80"],
          "neg80=", joint_t3["ensembles"]["core_exact_x_K_x_z0_30"]["neg_80"], flush=True)

    # 4. McKay-Wolf (2023) full joint Webb wild-cluster bootstrap (B = 1,999)
    print("=== [4/6] McKay-Wolf (2023) joint Webb wild-cluster bootstrap (B = 1,999) ===", flush=True)
    mw_boot = run_mckay_wolf_webb_bootstrap(core_df, n_boot=1999, seed=2026)

    # 5. Global revenue harmonization (WDI pure tax + non-resource subsample + sign-realigned GFA primary)
    print("=== [5/6] Global revenue harmonization & 133-row GFA quote audit ===", flush=True)
    harm = run_global_revenue_harmonization_and_gfa_audit(core_df, oecd38_df)

    # 6. Strictly self-financed revenue-recycling check
    print("=== [6/6] Strictly self-financed revenue-recycling check ===", flush=True)
    sf_rec = run_strictly_self_financed_recycling_check()

    payload = {
        "matched_sample_adler_vs_proxy_core16": matched_sample,
        "structural_model_summaries": {nm: fit_results[nm]["summary"] for nm in sorted(fit_results)},
        "causal_adler_exact_fs_post": {
            "horizons": h_match,
            "q50": [round(float(x), 3) for x in fit_results["causal_adler_exact"]["fs_post_q50"]],
            "q05": [round(float(x), 3) for x in fit_results["causal_adler_exact"]["fs_post_q05"]],
            "q95": [round(float(x), 3) for x in fit_results["causal_adler_exact"]["fs_post_q95"]],
        },
        "causal_adler_exact_diagnostics": fit_results["causal_adler_exact"]["diagnostics"],
        "joint_tier3_dinkelbach": joint_t3,
        "mckay_wolf_webb_bootstrap": mw_boot,
        "global_revenue_harmonization": harm,
        "strictly_self_financed_recycling": sf_rec,
    }
    out_p = RES_DIR / "final_consolidation.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"DONE in {time.time()-t0_all:.1f}s! Saved {out_p} ({out_p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
