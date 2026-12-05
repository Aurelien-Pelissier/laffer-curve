#!/usr/bin/env python3
"""Master reproducible analysis runner for Beyond the Static Laffer Curve.

Executes the full empirical and Bayesian pipeline:
  1. Phase 1: Panel Local Projections (AFG 2019, extended IMF 1978-2020,
     U.S. Romer-Romer 1951-2007, clean pre-trends, granular instruments,
     disaggregated spending, nonlinear state dependence, heterogeneity tests).
  2. Phase 2: Stage-1 observational Bayesian state-space dynamics (FWL two-way FE
     projection) + 12 Stage-2 causally constrained hierarchical Bayesian NUTS
     models (primary quadratic, linear, wedge, Markov ablation, observational-only,
     partial-pooling endogeneity ablations, pre-trend-augmented, extended IMF,
     U.S. Romer-Romer, and causal tempering lambda in {0.25, 0.5, 2.0}).
  3. Phase 3: Dynamic Laffer surfaces, spending-policy recycling (phi_G sweep),
     16-country posterior atlas, endogenous debt dynamics, path-dependent
     memory-overhang counterfactual, and multi-instrument efficiency (Q4).
  4. Phase 4: Strict chronological out-of-sample validation (train 1972-2007 ->
     test 2008-2019 all transitions & consolidation episodes + 2020-2023 COVID).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.local_projections import (
    country_heterogeneity_meta,
    prepare_lp_controls,
    run_full_causal_suite,
    run_panel_lp,
)
from laffer_curve.simulation import compute_instrument_efficiency
from laffer_curve.theory import (
    critical_phi_g_horizon_invariant,
    exponential_memory_kernel,
    memory_reversal_witness,
    solve_optimal_tau,
)

PROC_DIR = REPO_ROOT / "data" / "processed"
RES_DIR = REPO_ROOT / "results"


def _strip_samples(fit: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in fit.items() if k not in {"samples", "stage1_prior"}}


def _compact_laffer(ls: dict[str, Any]) -> dict[str, Any]:
    out = {
        "beta": ls["beta"],
        "g0": ls["g0"],
        "mean_pubinv_share": ls["mean_pubinv_share"],
        "mean_broad_prod_share": ls["mean_broad_prod_share"],
        "pooled_policies": {},
        "by_country_summary": {},
        "unit_kernels": ls["unit_kernels"],
    }
    for pk, pv in ls["pooled_policies"].items():
        out["pooled_policies"][pk] = {
            "tau0": pv["tau0"],
            "phi_g": pv["phi_g"],
            "shift_10_vs_1": pv["shift_10_vs_1"],
            "shift_30_vs_1": pv["shift_30_vs_1"],
            "horizons": {
                hk: {k: v for k, v in hv.items() if not k.startswith("curve_")}
                for hk, hv in pv["horizons"].items()
            },
        }
    for iso, cv in ls["by_country"].items():
        out["by_country_summary"][iso] = {
            "tau_2023": cv["tau_2023"],
            "s_i_median": cv["s_i_median"],
            "t10_transfers": cv["transfers_or_debt"]["horizons"]["10"]["tau_star_median"],
            "t30_transfers": cv["transfers_or_debt"]["horizons"]["30"]["tau_star_median"],
            "t30_transfers_q05": cv["transfers_or_debt"]["horizons"]["30"]["tau_star_q05"],
            "t30_transfers_q95": cv["transfers_or_debt"]["horizons"]["30"]["tau_star_q95"],
            "t30_pubinv": cv["historical_pubinv"]["horizons"]["30"]["tau_star_median"],
            "t30_broad": cv["historical_broad_prod"]["horizons"]["30"]["tau_star_median"],
            "prob_above_30_transfers": cv["transfers_or_debt"]["horizons"]["30"]["prob_obs_above_star"],
            "prob_above_30_pubinv": cv["historical_pubinv"]["horizons"]["30"]["prob_obs_above_star"],
        }
    return out


def _serialize_s1(s1: dict[str, Any]) -> dict[str, Any]:
    return {k: v.tolist() for k, v in s1.items()}


def _deserialize_s1(d: dict[str, Any]) -> dict[str, Any]:
    return {k: np.asarray(v, dtype=float) for k, v in d.items()}


def _run_stage2_worker(job: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from laffer_curve.bayesian_model import build_causal_targets, build_panel_tensors, fit_bayesian_model
    from laffer_curve.simulation import compute_laffer_suite

    ts = time.time()
    name = job["name"]
    core_df = pd.read_csv(PROC_DIR / "causal_panel_16.csv")
    lp = json.loads((RES_DIR / "local_projections.json").read_text())
    s1 = _deserialize_s1(json.loads((RES_DIR / "_stage1_full.json").read_text()))
    tensors, _ = build_panel_tensors(core_df, year_min=1972, year_max=2019)
    tgts = build_causal_targets(lp, tensors.countries, source=job["source"])

    fit = fit_bayesian_model(
        tensors, tgts, s1,
        kind=job["kind"],
        use_memory=job["use_memory"],
        lambda_causal=job["lambda_causal"],
        obs_tax_weight=job["obs_tax_weight"],
        use_country_rel_irf=job["use_country_rel_irf"],
        num_warmup=job["num_warmup"],
        num_samples=job["num_samples"],
        num_chains=4,
        seed=job["seed"],
        target_accept_prob=0.90,
    )
    ls = compute_laffer_suite(
        fit, tensors, core_df,
        n_draws=2000 if job["is_primary"] else 1200,
        seed=job["seed"] + 100,
        debt_spread_psi=job["psi_d"],
        base_real_rate=max(job["r0_mean"], 0.015),
    )

    if job["is_primary"]:
        smp = fit["samples"]
        ppc = {
            "horizons": tgts["h_idx"].tolist(),
            "fs_path": tgts["fs_path"].tolist(),
            "gdp_q50": np.quantile(smp["irf_gdp_sel"], 0.50, axis=0).tolist(),
            "gdp_q05": np.quantile(smp["irf_gdp_sel"], 0.05, axis=0).tolist(),
            "gdp_q95": np.quantile(smp["irf_gdp_sel"], 0.95, axis=0).tolist(),
            "inv_gdp_q50": np.quantile(smp["irf_inv_gdp_sel"], 0.50, axis=0).tolist(),
            "inv_gdp_q05": np.quantile(smp["irf_inv_gdp_sel"], 0.05, axis=0).tolist(),
            "inv_gdp_q95": np.quantile(smp["irf_inv_gdp_sel"], 0.95, axis=0).tolist(),
            "factors_q50": np.quantile(smp["irf_tax_sel"], 0.50, axis=0).tolist(),
            "factors_q05": np.quantile(smp["irf_tax_sel"], 0.05, axis=0).tolist(),
            "factors_q95": np.quantile(smp["irf_tax_sel"], 0.95, axis=0).tolist(),
        }
        (RES_DIR / "primary_laffer_surfaces.json").write_text(json.dumps(ls, indent=2) + "\n")
        (RES_DIR / "primary_irf_ppc.json").write_text(json.dumps(ppc, indent=2) + "\n")
        np.savez_compressed(
            RES_DIR / "primary_posterior_draws.npz",
            **{k: v for k, v in smp.items() if k in {
                "gamma", "rho", "phi_ar", "lam_conv", "theta_imp", "theta_mem",
                "theta_lvl", "gamma_imp", "gamma_mem", "delta_d", "w_rd", "w_open",
                "w_debt", "sigma_s", "s_i", "sigma_eps",
            }},
        )

    compact = _compact_laffer(ls)
    if name in {
        "causal_memory_quad", "causal_memory_linear", "causal_memory_wedge",
        "causal_markov", "causal_imf_ext", "causal_us_rr", "partial_pool_obs1",
    }:
        compact["pooled_t30_curve_transfers_q50"] = (
            ls["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]["curve_peaknorm_q50"]
        )
        compact["pooled_t30_curve_rel_q50"] = (
            ls["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]["curve_rel_q50"]
        )
        compact["pooled_t30_curve_pubinv_q50"] = (
            ls["pooled_policies"]["historical_pubinv_share"]["horizons"]["30"]["curve_peaknorm_q50"]
        )
        smp = fit["samples"]
        compact["irf_gdp_q50"] = np.quantile(smp["irf_gdp_sel"], 0.50, axis=0).tolist()
        compact["irf_gdp_q05"] = np.quantile(smp["irf_gdp_sel"], 0.05, axis=0).tolist()
        compact["irf_gdp_q95"] = np.quantile(smp["irf_gdp_sel"], 0.95, axis=0).tolist()

    return {
        "type": "full",
        "name": name,
        "elapsed": time.time() - ts,
        "summary": _strip_samples(fit),
        "compact_laffer": compact,
    }


def _run_oos_worker(job: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from laffer_curve.bayesian_model import (
        build_causal_targets,
        build_panel_tensors,
        evaluate_oos_forecast,
        fit_bayesian_model,
    )

    ts = time.time()
    name = job["name"]
    core_df = pd.read_csv(PROC_DIR / "causal_panel_16.csv")
    lp_train = json.loads((RES_DIR / "_lp_train_2007.json").read_text())
    s1_tr = _deserialize_s1(json.loads((RES_DIR / "_stage1_train.json").read_text()))
    tensors_tr, _ = build_panel_tensors(core_df, year_min=1972, year_max=2007)
    tgts_tr = build_causal_targets(lp_train, tensors_tr.countries, source="afg")

    f_tr = fit_bayesian_model(
        tensors_tr, tgts_tr, s1_tr,
        kind=job["kind"],
        use_memory=job["use_memory"],
        lambda_causal=job["lambda_causal"],
        obs_tax_weight=job["obs_tax_weight"],
        use_country_rel_irf=job["use_country_rel_irf"],
        num_warmup=700,
        num_samples=900,
        num_chains=4,
        seed=job["seed"],
        target_accept_prob=0.90,
    )
    ev_pre = evaluate_oos_forecast(f_tr, core_df, train_end=2007, eval_start=2008, eval_end=2019, seed=job["seed"])
    ev_cov = evaluate_oos_forecast(f_tr, core_df, train_end=2007, eval_start=2020, eval_end=2023, max_h=3, seed=job["seed"])
    return {
        "type": "oos",
        "name": name,
        "elapsed": time.time() - ts,
        "result": {
            "train_diagnostics": f_tr["diagnostics"],
            "eval_2008_2019": ev_pre,
            "eval_2020_2023_covid": ev_cov,
        },
    }


def _build_train_only_lp(core_df: pd.DataFrame, train_end: int = 2007) -> dict[str, Any]:
    df = prepare_lp_controls(core_df)
    h_match = [0, 1, 2, 3, 5, 8, 10]
    base_shocks = ["afg_tax_total_imp", "afg_spend_total_imp"]
    base_ctrls = [
        "afg_tax_total_fut", "afg_spend_total_fut",
        "d_log_y_pc_l1", "d_log_y_pc_l2",
        "d_tax_total_l1", "d_tax_total_l2",
        "debt_gdp_l1",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    ]
    headline = {}
    for col, sc, key in [
        ("log_y_pc", 100.0, "gdp_pc"),
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
        ("tax_total", 1.0, "tax_gdp"),
    ]:
        headline[key] = run_panel_lp(
            df, col, base_shocks,
            horizons=list(range(0, 11)), scale=sc, control_cols=base_ctrls,
            shock_year_min=1978, shock_year_max=train_end, outcome_year_max=train_end,
        )
    df_sp = df.copy()
    df_sp["sp_inv_inc"] = -df_sp["afg_spend_inv_imp"]
    df_sp["sp_cons_inc"] = -(df_sp["afg_spend_cons_imp"] + df_sp["afg_spend_sal_imp"])
    df_sp["sp_trans_inc"] = -df_sp["afg_spend_trans_imp"]
    sp = {}
    for col, sc, key in [
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
    ]:
        sp[key] = run_panel_lp(
            df_sp, col, ["sp_inv_inc", "sp_cons_inc", "sp_trans_inc", "afg_tax_total_imp"],
            horizons=h_match, scale=sc, control_cols=base_ctrls,
            shock_year_min=1978, shock_year_max=train_end, outcome_year_max=train_end,
        )
    sd_gdp = run_panel_lp(
        df, "log_y_pc", base_shocks,
        horizons=h_match, scale=100.0, control_cols=base_ctrls,
        shock_year_min=1978, shock_year_max=train_end, outcome_year_max=train_end,
        interaction_col="tax_total_l1", interaction_shock="afg_tax_total_imp",
    )

    def _pick(ld, sh):
        rm = {r["h"]: r["coefs"][sh] for r in ld["horizons"] if sh in r["coefs"]}
        return {
            "h": h_match,
            "beta": [rm[h]["beta"] for h in h_match],
            "se_dk": [rm[h]["se_dk"] for h in h_match],
            "se_cl": [rm[h]["se_cl"] for h in h_match],
        }

    return {
        "headline": headline,
        "state_dep": {"tax_level_gdp": sd_gdp},
        "heterogeneity": {"meta_gdp_h5": country_heterogeneity_meta(df, "log_y_pc", horizon=5, outcome_year_max=train_end)},
        "irf_targets": {
            "horizons": h_match,
            "tax_shock_on_capital_pc": _pick(headline["capital_pc"], "afg_tax_total_imp"),
            "tax_shock_on_tfp": _pick(headline["tfp"], "afg_tax_total_imp"),
            "tax_shock_on_human_capital": _pick(headline["human_capital"], "afg_tax_total_imp"),
            "tax_shock_on_hours_pc": _pick(headline["hours_pc"], "afg_tax_total_imp"),
            "spend_inv_on_capital_pc": _pick(sp["capital_pc"], "sp_inv_inc"),
            "spend_inv_on_tfp": _pick(sp["tfp"], "sp_inv_inc"),
            "spend_inv_on_human_capital": _pick(sp["human_capital"], "sp_inv_inc"),
            "spend_inv_on_hours_pc": _pick(sp["hours_pc"], "sp_inv_inc"),
        },
    }


def main() -> None:
    t0_all = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    core_df = pd.read_csv(PROC_DIR / "causal_panel_16.csv")
    us_df = pd.read_csv(PROC_DIR / "us_ramey_panel.csv")

    print("=== [1/4] Phase 1: Panel Local Projections ===", flush=True)
    if (RES_DIR / "local_projections.json").exists() and (RES_DIR / "_lp_train_2007.json").exists():
        lp = json.loads((RES_DIR / "local_projections.json").read_text())
        print("  [cached] local_projections.json & _lp_train_2007.json", flush=True)
    else:
        lp = run_full_causal_suite(core_df, us_df)
        (RES_DIR / "local_projections.json").write_text(json.dumps(lp, indent=2) + "\n")
        lp_train = _build_train_only_lp(core_df, train_end=2007)
        (RES_DIR / "_lp_train_2007.json").write_text(json.dumps(lp_train, indent=2) + "\n")
    psi_d = lp["debt_rate_sensitivity"]["excess60_pp_per_1pp_debt"]
    r0_mean = lp["debt_rate_sensitivity"]["mean_real_debt_rate_pct"] / 100.0
    print(f"  debt spread={10*psi_d:+.3f} pp/10pp | mean real rate={100*r0_mean:.2f}%", flush=True)

    inst_eff = compute_instrument_efficiency(lp, core_df)
    (RES_DIR / "instrument_efficiency.json").write_text(json.dumps(inst_eff, indent=2) + "\n")

    mw = memory_reversal_witness()
    k_t_demo = exponential_memory_kernel(30, impact=0.8, memory_weight=1.4, rho=0.82, growth_slope=0.02)
    k_g_demo = exponential_memory_kernel(30, impact=0.5, memory_weight=2.2, rho=0.78, growth_slope=0.02)
    phi_crit = critical_phi_g_horizon_invariant(k_t_demo, k_g_demo)
    k_tr = exponential_memory_kernel(30, impact=2.5, memory_weight=0.4, rho=0.82, growth_slope=0.0)
    k_gr = exponential_memory_kernel(30, impact=0.3, memory_weight=1.6, rho=0.82, growth_slope=0.005)
    theory_out = {
        "memory_witness": {
            "tau0": mw.tau0, "horizons": mw.horizons,
            "tau_star_fast": mw.tau_star_fast, "tau_star_slow": mw.tau_star_slow,
            "sfr_at_tau0_fast": mw.sfr_at_tau0_fast, "sfr_at_tau0_slow": mw.sfr_at_tau0_slow,
        },
        "regime_flip_demo": {
            "phi_g_critical": phi_crit,
            "horizons": [0, 1, 5, 10, 20, 30],
            "tau_star_left_shift_phi0": [solve_optimal_tau(k_t_demo[: H + 1], k_g_demo[: H + 1], phi_g=0.0, kind="wedge")[0] for H in [0, 1, 5, 10, 20, 30]],
            "tau_star_flat_phicrit": [solve_optimal_tau(k_t_demo[: H + 1], k_g_demo[: H + 1], phi_g=phi_crit, kind="wedge")[0] for H in [0, 1, 5, 10, 20, 30]],
            "tau_star_right_shift_interior": [solve_optimal_tau(k_tr[: H + 1], k_gr[: H + 1], phi_g=1.0, kind="wedge")[0] for H in [0, 1, 5, 10, 20, 30]],
        },
    }
    (RES_DIR / "theory_witness.json").write_text(json.dumps(theory_out, indent=2) + "\n")

    print("=== [2/4] Stage-1 Observational Panel NUTS (full 1972-2019 & train 1972-2007) ===", flush=True)
    from laffer_curve.bayesian_model import (
        build_causal_targets,
        build_panel_tensors,
        evaluate_oos_forecast,
        fit_observational_panel_block,
        simulate_factor_irf_jax,
    )
    from laffer_curve.simulation import compute_laffer_suite
    import jax.numpy as jnp

    ts1 = time.time()
    tens_full, _ = build_panel_tensors(core_df, year_min=1972, year_max=2019)
    obs_full = fit_observational_panel_block(tens_full, num_warmup=700, num_samples=900, num_chains=4, seed=11)
    d_o = obs_full["diagnostics"]
    print(f"  [Stage-1 full ] {time.time()-ts1:.1f}s | Rhat={d_o['max_r_hat']:.4f} minESS={d_o['min_ess']:.0f} div={d_o['n_divergences']}", flush=True)
    print("    phi_ar mean:", np.round(obs_full["stage1_prior"]["phi_ar_mean"], 3).tolist())
    print("    obs theta_imp:", np.round(obs_full["stage1_prior"]["obs_theta_imp_mean"], 3).tolist())
    print("    obs theta_mem:", np.round(obs_full["stage1_prior"]["obs_theta_mem_mean"], 3).tolist())
    print("    obs theta_lvl:", np.round(obs_full["stage1_prior"]["obs_theta_lvl_mean"], 4).tolist())
    (RES_DIR / "_stage1_full.json").write_text(json.dumps(_serialize_s1(obs_full["stage1_prior"])) + "\n")

    # Compute Laffer & implied IRF for the naive observational-only benchmark!
    ls_obs = compute_laffer_suite(
        obs_full, tens_full, core_df, n_draws=1200, seed=111,
        debt_spread_psi=psi_d, base_real_rate=max(r0_mean, 0.015),
    )
    compact_obs = _compact_laffer(ls_obs)
    compact_obs["pooled_t30_curve_transfers_q50"] = ls_obs["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]["curve_peaknorm_q50"]
    compact_obs["pooled_t30_curve_rel_q50"] = ls_obs["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]["curve_rel_q50"]
    compact_obs["pooled_t30_curve_pubinv_q50"] = ls_obs["pooled_policies"]["historical_pubinv_share"]["horizons"]["30"]["curve_peaknorm_q50"]
    # Implied GDP IRF of obs_only to the AFG first-stage path (for Figure 3b!)
    tg_afg = build_causal_targets(lp, tens_full.countries, source="afg")
    w_bar = np.array([tens_full.alpha_i.mean(), 1.0, 1.0 - tens_full.alpha_i.mean(), 1.0 - tens_full.alpha_i.mean()])
    smp_o = obs_full["samples"]
    obs_irf_draws = np.array([
        np.asarray(simulate_factor_irf_jax(
            jnp.asarray(tg_afg["fs_path"]),
            jnp.asarray(smp_o["phi_ar"][k]), jnp.asarray(smp_o["lam_conv"][k]),
            jnp.asarray(smp_o["theta_imp"][k]), jnp.asarray(smp_o["theta_mem"][k]),
            jnp.asarray(smp_o["theta_lvl"][k]), jnp.asarray(smp_o["rho"][k]),
            use_memory=True,
        ))[tg_afg["h_idx"], :] @ w_bar
        for k in range(0, len(smp_o["phi_ar"]), 6)
    ])
    compact_obs["irf_gdp_q50"] = np.quantile(obs_irf_draws, 0.50, axis=0).tolist()
    compact_obs["irf_gdp_q05"] = np.quantile(obs_irf_draws, 0.05, axis=0).tolist()
    compact_obs["irf_gdp_q95"] = np.quantile(obs_irf_draws, 0.95, axis=0).tolist()
    p0o = compact_obs["pooled_policies"]["transfers_or_debt"]
    print(f"    obs_only tau*(phi=0): T1={100*p0o['horizons']['1']['tau_star_median']:.1f}% T10={100*p0o['horizons']['10']['tau_star_median']:.1f}% T30={100*p0o['horizons']['30']['tau_star_median']:.1f}%", flush=True)

    ts1t = time.time()
    tens_tr, _ = build_panel_tensors(core_df, year_min=1972, year_max=2007)
    obs_tr = fit_observational_panel_block(tens_tr, num_warmup=600, num_samples=800, num_chains=4, seed=12)
    print(f"  [Stage-1 train] {time.time()-ts1t:.1f}s | Rhat={obs_tr['diagnostics']['max_r_hat']:.4f} div={obs_tr['diagnostics']['n_divergences']}", flush=True)
    (RES_DIR / "_stage1_train.json").write_text(json.dumps(_serialize_s1(obs_tr["stage1_prior"])) + "\n")

    oos_results: dict[str, Any] = {
        "obs_only_memory": {
            "train_diagnostics": obs_tr["diagnostics"],
            "eval_2008_2019": evaluate_oos_forecast(obs_tr, core_df, train_end=2007, eval_start=2008, eval_end=2019, seed=204),
            "eval_2020_2023_covid": evaluate_oos_forecast(obs_tr, core_df, train_end=2007, eval_start=2020, eval_end=2023, max_h=3, seed=204),
        }
    }

    print("=== [3/4] Stage-2: 12 Causally Constrained + 3 OOS 4-chain NUTS models in parallel ===", flush=True)
    # (name, source, kind, use_mem, lam_causal, obs_w, use_crel, seed, is_primary, nw, ns)
    stage2_specs = [
        ("causal_memory_quad",   "afg",     "quadratic", True,  1.0,  0.0,  True,  42, True,  1000, 1250),
        ("causal_memory_linear", "afg",     "linear",    True,  1.0,  0.0,  True,  43, False,  800, 1000),
        ("causal_memory_wedge",  "afg",     "wedge",     True,  1.0,  0.0,  True,  44, False,  800, 1000),
        ("causal_markov",        "afg",     "quadratic", False, 1.0,  0.0,  True,  46, False,  800, 1000),
        ("causal_aug_ctrl",      "afg_aug", "quadratic", True,  1.0,  0.0,  True,  47, False,  800, 1000),
        ("causal_imf_ext",       "imf_ext", "quadratic", True,  1.0,  0.0,  True,  48, False,  800, 1000),
        ("causal_us_rr",         "us_rr",   "quadratic", True,  1.0,  0.0,  False, 49, False,  800, 1000),
        ("temper_lam025",        "afg",     "quadratic", True,  0.25, 0.0,  True,  50, False,  800, 1000),
        ("temper_lam050",        "afg",     "quadratic", True,  0.50, 0.0,  True,  51, False,  800, 1000),
        ("temper_lam200",        "afg",     "quadratic", True,  2.00, 0.0,  True,  52, False,  800, 1000),
        ("partial_pool_obs01",   "afg",     "quadratic", True,  1.0,  0.10, True,  53, False,  800, 1000),
        ("partial_pool_obs1",    "afg",     "quadratic", True,  1.0,  1.00, True,  54, False,  800, 1000),
    ]
    oos_specs = [
        ("causal_memory_quad",   "quadratic", True,  1.0, 0.0, True,  201),
        ("causal_memory_linear", "linear",    True,  1.0, 0.0, True,  202),
        ("causal_markov",        "quadratic", False, 1.0, 0.0, True,  203),
    ]

    model_summaries: dict[str, Any] = {"obs_only_memory": _strip_samples(obs_full)}
    laffer_comparison: dict[str, Any] = {"obs_only_memory": compact_obs}

    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=15, mp_context=mp_ctx) as pool:
        futs = []
        for nm, src, kind, umem, lam, ow, crel, sd, is_prim, nw, ns in stage2_specs:
            futs.append(pool.submit(_run_stage2_worker, {
                "name": nm, "source": src, "kind": kind, "use_memory": umem,
                "lambda_causal": lam, "obs_tax_weight": ow, "use_country_rel_irf": crel,
                "seed": sd, "is_primary": is_prim, "num_warmup": nw, "num_samples": ns,
                "psi_d": psi_d, "r0_mean": r0_mean,
            }))
        for nm, kind, umem, lam, ow, crel, sd in oos_specs:
            futs.append(pool.submit(_run_oos_worker, {
                "name": nm, "kind": kind, "use_memory": umem,
                "lambda_causal": lam, "obs_tax_weight": ow, "use_country_rel_irf": crel,
                "seed": sd,
            }))

        for fut in as_completed(futs):
            res = fut.result()
            if res["type"] == "full":
                nm = res["name"]
                model_summaries[nm] = res["summary"]
                laffer_comparison[nm] = res["compact_laffer"]
                d = res["summary"]["diagnostics"]
                p0 = res["compact_laffer"]["pooled_policies"]["transfers_or_debt"]
                pp = res["compact_laffer"]["pooled_policies"]["historical_pubinv_share"]
                pb = res["compact_laffer"]["pooled_policies"]["historical_broad_prod_share"]
                print(
                    f"  [FULL {nm:21s}] {res['elapsed']:5.1f}s | Rhat={d['max_r_hat']:.4f} "
                    f"minESS={d['min_ess']:5.0f} div={d['n_divergences']:2d} | "
                    f"tau*(phi=0) T1={100*p0['horizons']['1']['tau_star_median']:.1f}% "
                    f"T5={100*p0['horizons']['5']['tau_star_median']:.1f}% "
                    f"T10={100*p0['horizons']['10']['tau_star_median']:.1f}% "
                    f"T30={100*p0['horizons']['30']['tau_star_median']:.1f}% "
                    f"[{100*p0['horizons']['30']['tau_star_q05']:.1f},{100*p0['horizons']['30']['tau_star_q95']:.1f}] "
                    f"inv={100*pp['horizons']['30']['tau_star_median']:.1f}% "
                    f"br={100*pb['horizons']['30']['tau_star_median']:.1f}% "
                    f"P(left)={p0['shift_30_vs_1']['prob_leftward']:.3f}",
                    flush=True,
                )
            else:
                nm = res["name"]
                oos_results[nm] = res["result"]
                d = res["result"]["train_diagnostics"]
                a3 = res["result"]["eval_2008_2019"]["all_oos_narrative_tau"]["h3"]
                e3 = res["result"]["eval_2008_2019"]["consolidation_episodes_narr"]["h3"]
                print(
                    f"  [OOS  {nm:21s}] {res['elapsed']:5.1f}s | Rhat={d['max_r_hat']:.4f} "
                    f"div={d['n_divergences']:2d} | all_h3_narr={a3['rmse']:.2f}(xs={a3['rmse_xs_demeaned']:.2f}) "
                    f"ep_h3(n={e3['n']})={e3['rmse']:.2f}(xs={e3['rmse_xs_demeaned']:.2f}, bias={e3['bias_xs_demeaned']:+.2f})",
                    flush=True,
                )

    print("=== [4/4] Saving merged JSON outputs ===", flush=True)
    order_full = [s[0] for s in stage2_specs] + ["obs_only_memory"]
    order_oos = [s[0] for s in oos_specs] + ["obs_only_memory"]
    (RES_DIR / "model_summaries.json").write_text(json.dumps({k: model_summaries[k] for k in order_full}, indent=2) + "\n")
    (RES_DIR / "laffer_comparison.json").write_text(json.dumps({k: laffer_comparison[k] for k in order_full}, indent=2) + "\n")
    (RES_DIR / "oos_validation.json").write_text(json.dumps({k: oos_results[k] for k in order_oos}, indent=2) + "\n")
    for tmp in ["_lp_train_2007.json", "_stage1_full.json", "_stage1_train.json"]:
        p = RES_DIR / tmp
        if p.exists():
            p.unlink()
    print(f"ALL DONE in {time.time() - t0_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
