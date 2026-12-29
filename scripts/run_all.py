#!/usr/bin/env python3
"""Master reproducible analysis runner for:
  "Beyond the Laffer Curve: Causal Identification of Long-Run Fiscal Capacity"

Executes the full empirical, Bayesian, structural, and validation pipeline:
  1. Phase 1: Panel Local Projections with direct 4-factor estimation across
     pre-trend-augmented AFG (NEW PRIMARY), minimal-control AFG, unanticipated-only
     AFG, extended 1978-2019 IMF action-based shocks, and U.S. Romer-Romer (1951-2007);
     Ledoit-Wolf shrunk empirical joint 28x28 covariances across outcomes AND horizons;
     6-dimension regime-dependent memory diagnostics; and 2001-2014 OECD statutory
     rate vs. base-broadening / marginal-vs-average wedge diagnostics.
  2. Phase 2: Stage-1 observational Bayesian state-space NUTS (full 1972-2019 plus
     rolling training windows 1972-1999, 1972-2007, 1972-2014).
  3. Phase 3: 16 Stage-2 causally constrained Bayesian NUTS models in parallel
     using TRUE Plummer (2015) nested cut-Bayes sampling (blocking Stage-2 feedback
     into Stage-1 marginals), plus explicit ablations for sequential-prior feedback,
     parametric exponential covariance, Markov no-memory, shrunk memory, functional
     forms, shock archives, likelihood tempering, and partial observational pooling.
  4. Phase 4: Multi-origin chronological OOS validation (train<=1999 -> 2000-2007;
     train<=2007 -> 2008-2019 & 2020-2023 COVID; streak-saturated memory) plus
     independent cross-dataset transfer (train AFG<=2014 -> IMF 2015-2019 shocks &
     U.S. Romer-Romer GDP IRF).
  5. Phase 5: Endogenous budget & concave public-capital feedback surfaces,
     legislated-instrument portfolio optimization R_T(u), Giacomini-Kitagawa (2021)
     causally certified fiscal space (3-region decision certification), and
     four distinct fiscal optima (Revenue, Output, Debt, Social Welfare).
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

from laffer_curve.econometric_audits import run_all_econometric_audits
from laffer_curve.local_projections import (
    compute_joint_irf_covariance,
    country_heterogeneity_meta,
    prepare_lp_controls,
    run_full_causal_suite,
    run_panel_lp,
)
from laffer_curve.simulation import compute_instrument_efficiency
from laffer_curve.theory import (
    check_log_rev_single_crossing,
    check_public_capital_contraction,
    critical_phi_g_horizon_invariant,
    dynamic_envelope_sensitivity_bound,
    exponential_memory_kernel,
    memory_reversal_witness,
    solve_optimal_tau,
    unit_area_memory_kernel,
    unit_area_memory_reversal_witness,
)

RAW_DIR = REPO_ROOT / "data" / "raw"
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
        h30 = cv["transfers_or_debt"]["horizons"]["30"]
        out["by_country_summary"][iso] = {
            "tau_2023": cv["tau_2023"],
            "s_i_median": cv["s_i_median"],
            "t10_transfers": cv["transfers_or_debt"]["horizons"]["10"]["tau_star_median"],
            "t30_transfers": h30["tau_star_median"],
            "t30_transfers_q05": h30["tau_star_q05"],
            "t30_transfers_q95": h30["tau_star_q95"],
            "t30_frac_censored": h30["frac_at_upper_bound"],
            "t30_pubinv": cv["historical_pubinv"]["horizons"]["30"]["tau_star_median"],
            "t30_broad": cv["historical_broad_prod"]["horizons"]["30"]["tau_star_median"],
            "prob_above_30_transfers": h30["prob_obs_above_star"],
            "sfr_30_transfers": h30["sfr_at_tau0_median"],
            "prob_above_30_pubinv": cv["historical_pubinv"]["horizons"]["30"]["prob_obs_above_star"],
        }
    return out


def _serialize_s1(s1: dict[str, Any]) -> dict[str, Any]:
    return {k: v.tolist() for k, v in s1.items()}


def _deserialize_s1(d: dict[str, Any]) -> dict[str, Any]:
    return {k: np.asarray(v, dtype=float) for k, v in d.items()}


def _build_train_only_lp(core_df: pd.DataFrame, train_end: int) -> dict[str, Any]:
    """Build strictly leak-free training LP targets (outcomes <= train_end)."""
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
    aug_ctrls = base_ctrls + [
        "d_log_y_pc_l3", "d_log_l_pc_l1", "d_log_l_pc_l2",
        "d_debt_gdp_l1", "d_debt_gdp_l2", "d_log_k_pc_l1", "d_log_tfp_l1",
    ]
    headline, headline_aug = {}, {}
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
            shock_year_min=1978, shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        )
        headline_aug[key] = run_panel_lp(
            df, col, base_shocks,
            horizons=list(range(0, 11)), scale=sc, control_cols=aug_ctrls,
            shock_year_min=1978, shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        )
    df_sp = df.copy()
    df_sp["sp_inv_inc"] = -df_sp["afg_spend_inv_imp"]
    df_sp["sp_cons_inc"] = -(df_sp["afg_spend_cons_imp"] + df_sp["afg_spend_sal_imp"])
    df_sp["sp_trans_inc"] = -df_sp["afg_spend_trans_imp"]
    sp_base, sp_aug = {}, {}
    for col, sc, key in [
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
    ]:
        sp_base[key] = run_panel_lp(
            df_sp, col, ["sp_inv_inc", "sp_cons_inc", "sp_trans_inc", "afg_tax_total_imp"],
            horizons=h_match, scale=sc, control_cols=base_ctrls,
            shock_year_min=1978, shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        )
        sp_aug[key] = run_panel_lp(
            df_sp, col, ["sp_inv_inc", "sp_cons_inc", "sp_trans_inc", "afg_tax_total_imp"],
            horizons=h_match, scale=sc, control_cols=aug_ctrls,
            shock_year_min=1978, shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        )
    sd_base = run_panel_lp(
        df, "log_y_pc", base_shocks,
        horizons=h_match, scale=100.0, control_cols=base_ctrls,
        shock_year_min=1978, shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        interaction_col="tax_total_l1", interaction_shock="afg_tax_total_imp",
    )
    sd_aug = run_panel_lp(
        df, "log_y_pc", base_shocks,
        horizons=h_match, scale=100.0, control_cols=aug_ctrls,
        shock_year_min=1978, shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        interaction_col="tax_total_l1", interaction_shock="afg_tax_total_imp",
    )
    factor_specs = [
        ("log_k_pc", 100.0, "capital_pc"),
        ("log_tfp", 100.0, "tfp"),
        ("log_hc", 100.0, "human_capital"),
        ("log_l_pc", 100.0, "hours_pc"),
    ]
    fs5_specs = [("tax_total", 1.0, "tax_gdp")] + factor_specs
    jc = {
        "afg_aug_tax": compute_joint_irf_covariance(
            df, factor_specs, base_shocks, "afg_tax_total_imp",
            horizons=h_match, control_cols=aug_ctrls,
            shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        ),
        "afg_base_tax": compute_joint_irf_covariance(
            df, factor_specs, base_shocks, "afg_tax_total_imp",
            horizons=h_match, control_cols=base_ctrls,
            shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        ),
        "afg_aug_tax_fs5": compute_joint_irf_covariance(
            df, fs5_specs, base_shocks, "afg_tax_total_imp",
            horizons=h_match, control_cols=aug_ctrls,
            shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        ),
        "afg_base_tax_fs5": compute_joint_irf_covariance(
            df, fs5_specs, base_shocks, "afg_tax_total_imp",
            horizons=h_match, control_cols=base_ctrls,
            shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        ),
        "afg_aug_inv": compute_joint_irf_covariance(
            df_sp, factor_specs, ["sp_inv_inc", "sp_cons_inc", "sp_trans_inc", "afg_tax_total_imp"], "sp_inv_inc",
            horizons=h_match, control_cols=aug_ctrls,
            shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        ),
        "afg_base_inv": compute_joint_irf_covariance(
            df_sp, factor_specs, ["sp_inv_inc", "sp_cons_inc", "sp_trans_inc", "afg_tax_total_imp"], "sp_inv_inc",
            horizons=h_match, control_cols=base_ctrls,
            shock_year_max=min(train_end, 2014), outcome_year_max=train_end,
        ),
    }
    return {
        "headline": headline,
        "headline_aug": headline_aug,
        "spending_disagg": sp_base,
        "spending_disagg_aug": sp_aug,
        "state_dep": {"tax_level_gdp": sd_base},
        "state_dep_aug": {"tax_level_gdp": sd_aug},
        "heterogeneity": {
            "meta_gdp_h5": country_heterogeneity_meta(df, "log_y_pc", horizon=5, outcome_year_max=train_end),
            "meta_gdp_h5_aug": country_heterogeneity_meta(df, "log_y_pc", horizon=5, outcome_year_max=train_end, augmented=True),
        },
        "joint_cov": jc,
        "irf_targets": {"horizons": h_match},
    }


def _run_stage2_worker(job: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from laffer_curve.bayesian_model import build_causal_targets, build_panel_tensors, fit_bayesian_model
    from laffer_curve.fiscal_capacity import (
        compute_endogenous_budget_surfaces,
        compute_four_fiscal_optima,
        extract_spec_certification_slice,
    )
    from laffer_curve.simulation import compute_laffer_suite

    ts = time.time()
    name = job["name"]
    core_df = pd.read_csv(PROC_DIR / "causal_panel_16.csv")
    lp = json.loads((RES_DIR / "local_projections.json").read_text())
    s1 = _deserialize_s1(json.loads((RES_DIR / "_stage1_full.json").read_text()))
    tensors, _ = build_panel_tensors(core_df, year_min=1972, year_max=2019)
    fs_mode = job.get("fs_mode", "joint_unrestricted")
    tgts = build_causal_targets(lp, tensors.countries, source=job["source"], cov_mode=job["cov_mode"], fs_mode=fs_mode)

    fit = fit_bayesian_model(
        tensors, tgts, s1,
        kind=job["kind"],
        use_memory=job["use_memory"],
        memory_prior_scale=job["mem_scale"],
        lambda_causal=job["lambda_causal"],
        obs_tax_weight=job["obs_tax_weight"],
        use_country_rel_irf=job["use_country_rel_irf"],
        cut_mode=job["cut_mode"],
        n_cut_outer=job["n_cut_outer"],
        n_diag_outer=job.get("n_diag_outer", 1),
        num_warmup=job["num_warmup"],
        num_samples=job["num_samples"],
        num_chains=4,
        seed=job["seed"],
        target_accept_prob=0.92 if fs_mode == "joint_unrestricted" else 0.90,
    )
    ls = compute_laffer_suite(
        fit, tensors, core_df,
        n_draws=2000 if job["is_primary"] else 1200,
        seed=job["seed"] + 100,
        debt_spread_psi=job["psi_d"],
        base_real_rate=max(job["r0_mean"], 0.015),
    )

    cert_slice = None
    if job.get("extract_cert", False):
        cert_slice = extract_spec_certification_slice(fit, tensors, core_df, n_draws=1200, seed=job["seed"] + 300)

    if job["is_primary"]:
        smp = fit["samples"]
        ppc = {
            "source": job["source"],
            "fs_mode": fs_mode,
            "cov_mode": job["cov_mode"],
            "cut_mode": job["cut_mode"],
            "fs5_cov_meta": tgts["fs5_cov_meta"],
            "horizons": tgts["h_idx"].tolist(),
            "fs_path_raw": tgts["fs_path_raw"].tolist(),
            "fs_beta_raw": tgts["fs_beta_raw"].tolist(),
            "fs_se_raw": tgts["fs_se_raw"].tolist(),
            "fs_post_q50": np.quantile(smp["fs_path_sel"], 0.50, axis=0).tolist() if "fs_path_sel" in smp else tgts["fs_beta_raw"].tolist(),
            "fs_post_q05": np.quantile(smp["fs_path_sel"], 0.05, axis=0).tolist() if "fs_path_sel" in smp else tgts["fs_beta_raw"].tolist(),
            "fs_post_q95": np.quantile(smp["fs_path_sel"], 0.95, axis=0).tolist() if "fs_path_sel" in smp else tgts["fs_beta_raw"].tolist(),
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
                "w_debt", "sigma_s", "s_i", "sigma_eps", "fs_path_sel",
            }},
        )
        # Endogenous budget + concave public capital feedback & four fiscal optima
        eb = compute_endogenous_budget_surfaces(fit, tensors, lp, core_df, n_draws=900, seed=314)
        (RES_DIR / "endogenous_budget.json").write_text(json.dumps(eb, indent=2) + "\n")
        fo = compute_four_fiscal_optima(fit, tensors, lp, core_df, n_draws=700, seed=777)
        (RES_DIR / "four_fiscal_optima.json").write_text(json.dumps(fo, indent=2) + "\n")

    compact = _compact_laffer(ls)
    if name in {
        "causal_aug_primary", "causal_aug_linear", "causal_aug_wedge",
        "causal_aug_markov", "causal_aug_shrunk", "causal_base_afg",
        "causal_unantic", "causal_imf_ext", "causal_us_rr", "partial_pool_obs1",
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
        "cert_slice": cert_slice,
    }


def _run_oos_worker(job: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import jax.numpy as jnp
    from laffer_curve.bayesian_model import (
        build_causal_targets,
        build_panel_tensors,
        evaluate_oos_forecast,
        fit_bayesian_model,
        simulate_factor_irf_jax,
    )

    ts = time.time()
    name = job["name"]
    split = job["split"]
    train_end = job["train_end"]
    core_df = pd.read_csv(PROC_DIR / "causal_panel_16.csv")
    lp_train = json.loads((RES_DIR / f"_lp_train_{train_end}.json").read_text())
    s1_tr = _deserialize_s1(json.loads((RES_DIR / f"_stage1_train_{train_end}.json").read_text()))
    tensors_tr, _ = build_panel_tensors(core_df, year_min=1972, year_max=train_end)
    tgts_tr = build_causal_targets(
        lp_train, tensors_tr.countries, source=job["source"],
        cov_mode="empirical_joint", fs_mode="joint_unrestricted",
    )

    f_tr = fit_bayesian_model(
        tensors_tr, tgts_tr, s1_tr,
        kind=job["kind"],
        use_memory=job["use_memory"],
        memory_prior_scale=job["mem_scale"],
        lambda_causal=1.0,
        obs_tax_weight=0.0,
        use_country_rel_irf=True,
        cut_mode="nested",
        n_cut_outer=16,
        num_warmup=500,
        num_samples=550,
        num_chains=4,
        seed=job["seed"],
        target_accept_prob=0.92,
    )
    pt_scale = float(tgts_tr["fs_path_raw"][0])
    out: dict[str, Any] = {"train_diagnostics": f_tr["diagnostics"], "train_fs_h0": pt_scale}
    if split == "2007":
        out["eval_2008_2019"] = evaluate_oos_forecast(
            f_tr, core_df, train_end=2007, eval_start=2008, eval_end=2019,
            pass_through_scale=pt_scale, seed=job["seed"],
        )
        out["eval_2008_2019_streak_caps"] = {
            f"cap_{cap:.2f}": evaluate_oos_forecast(
                f_tr, core_df, train_end=2007, eval_start=2008, eval_end=2019,
                pass_through_scale=pt_scale, streak_cap_pp=cap, seed=job["seed"],
            )
            for cap in (0.60, 0.80, 1.00, 1.50)
        }
        out["eval_2008_2019_streak_cap"] = out["eval_2008_2019_streak_caps"]["cap_0.80"]
        out["eval_2020_2023_covid"] = evaluate_oos_forecast(
            f_tr, core_df, train_end=2007, eval_start=2020, eval_end=2023,
            max_h=3, pass_through_scale=pt_scale, seed=job["seed"],
        )
    elif split == "1999":
        out["eval_2000_2007"] = evaluate_oos_forecast(
            f_tr, core_df, train_end=1999, eval_start=2000, eval_end=2007,
            pass_through_scale=pt_scale, seed=job["seed"],
        )
        out["eval_2000_2007_streak_caps"] = {
            f"cap_{cap:.2f}": evaluate_oos_forecast(
                f_tr, core_df, train_end=1999, eval_start=2000, eval_end=2007,
                pass_through_scale=pt_scale, streak_cap_pp=cap, seed=job["seed"],
            )
            for cap in (0.60, 0.80, 1.00, 1.50)
        }
    elif split == "2014":
        # Independent cross-dataset transfer to post-AFG 2015-2019 IMF action-based shocks!
        out["eval_imf_2015_2019"] = evaluate_oos_forecast(
            f_tr, core_df, train_end=2014, eval_start=2015, eval_end=2019,
            max_h=3, shock_col="ext_tax_shock", pass_through_scale=0.41, seed=job["seed"],
        )
        # Cross-dataset transfer to independent U.S. Romer-Romer (1951-2007) GDP IRF (UNFLOORED!)
        lp_full = json.loads((RES_DIR / "local_projections.json").read_text())
        ur = lp_full["us_ramey"]["outcomes"]
        rm_tax = {r["h"]: r["beta"] for r in ur["fed_tax_gdp"] if r["h"] >= 0}
        rm_gdp = {r["h"]: r for r in ur["gdp_pc"] if r["h"] in {0, 1, 2, 3, 5, 8, 10}}
        hx = sorted(rm_tax.keys())
        fs_us = np.interp(np.arange(11), hx, [rm_tax[h] for h in hx])
        h_ev = sorted(rm_gdp.keys())
        y_us = np.array([rm_gdp[h]["beta"] for h in h_ev])
        se_us = np.array([max(rm_gdp[h]["se_nw"], 0.15) for h in h_ev])
        smp = f_tr["samples"]
        usa_idx = tensors_tr.countries.index("USA")
        a_us = float(tensors_tr.alpha_i[usa_idx])
        w_us = np.array([a_us, 1.0, 1.0 - a_us, 1.0 - a_us])
        use_m = job["use_memory"]
        step_k = max(len(smp["phi_ar"]) // 250, 1)
        preds = []
        for k in range(0, len(smp["phi_ar"]), step_k):
            tm = smp["theta_mem"][k] if use_m else np.zeros(4)
            rh = smp["rho"][k] if use_m else np.zeros(4)
            irf_k = np.asarray(simulate_factor_irf_jax(
                jnp.asarray(fs_us),
                jnp.asarray(smp["phi_ar"][k]), jnp.asarray(smp["lam_conv"][k]),
                jnp.asarray(smp["theta_imp"][k]), jnp.asarray(tm),
                jnp.asarray(smp["theta_lvl"][k]), jnp.asarray(rh),
                use_memory=use_m,
            ))
            preds.append((irf_k[h_ev, :] @ w_us) * float(smp["s_i"][k, usa_idx]))
        pm = np.median(np.asarray(preds), axis=0)
        out["eval_us_rr_irf_transfer"] = {
            "horizons": h_ev,
            "us_rr_beta": y_us.tolist(),
            "pred_q50": pm.tolist(),
            "rmse_pct": float(np.sqrt(np.mean((pm - y_us) ** 2))),
            "rmse_h0_h5": float(np.sqrt(np.mean((pm[:5] - y_us[:5]) ** 2))),
            "z_weighted_rmse": float(np.sqrt(np.mean(((pm - y_us) / se_us) ** 2))),
        }

    return {"type": "oos", "split": split, "name": name, "elapsed": time.time() - ts, "result": out}


def write_theory_witness() -> None:
    # Analytical theory verifiers: Prop 2a (rate-decay), Prop 2b (unit-area timing!), Prop 1b (envelope bound), Corollary 1
    mw = memory_reversal_witness()
    mw_ua = unit_area_memory_reversal_witness()
    k_oecd_th = unit_area_memory_kernel(30, impact=0.65, total_delayed_drag=1.60, rho=0.70)
    k_tilt_th = unit_area_memory_kernel(30, impact=0.15, total_delayed_drag=3.20, rho=0.86)
    k_t_demo = exponential_memory_kernel(30, impact=0.8, memory_weight=1.4, rho=0.82, growth_slope=0.0)
    k_g_demo = exponential_memory_kernel(30, impact=0.5, memory_weight=2.2, rho=0.78, growth_slope=0.0)
    phi_crit = critical_phi_g_horizon_invariant(k_t_demo, k_g_demo)
    k_tr = exponential_memory_kernel(30, impact=2.5, memory_weight=0.4, rho=0.82, growth_slope=0.0)
    k_gr = exponential_memory_kernel(30, impact=0.3, memory_weight=1.6, rho=0.82, growth_slope=0.0)
    sc_diffs = check_log_rev_single_crossing(np.linspace(0.05, 0.90, 86), k_t_demo[:12], np.zeros(12), kind="wedge")
    theory_out = {
        "memory_witness": {
            "tau0": mw.tau0,
            "impact_c0": mw.impact,
            "drag_amp_c1": mw.drag_amp,
            "growth_trend_c2": 0.0,
            "rho_fast": mw.rho_fast,
            "rho_slow": mw.rho_slow,
            "horizons": mw.horizons,
            "tau_star_fast": mw.tau_star_fast,
            "tau_star_slow": mw.tau_star_slow,
            "sfr_at_tau0_fast": mw.sfr_at_tau0_fast,
            "sfr_at_tau0_slow": mw.sfr_at_tau0_slow,
        },
        "unit_area_memory_witness": mw_ua,
        "envelope_theorem_verification": {
            "contraction_oecd_phi1": check_public_capital_contraction(
                np.linspace(0.05, 0.80, 76), 0.36, k_oecd_th, phi_inv=1.0,
                inv0_share=0.0324, delta_g=0.05, eta_g=0.156, kind="quadratic", gamma=1.1,
            ),
            "bound_oecd_phi0074": dynamic_envelope_sensitivity_bound(
                0.36, k_oecd_th, phi_inv=0.074, inv0_share=0.0324, delta_g=0.05, eta_g=0.156, kind="quadratic", gamma=1.1,
            ),
            "bound_oecd_phi025": dynamic_envelope_sensitivity_bound(
                0.36, k_oecd_th, phi_inv=0.25, inv0_share=0.0324, delta_g=0.05, eta_g=0.156, kind="quadratic", gamma=1.1,
            ),
            "bound_oecd_phi050": dynamic_envelope_sensitivity_bound(
                0.36, k_oecd_th, phi_inv=0.50, inv0_share=0.0324, delta_g=0.05, eta_g=0.156, kind="quadratic", gamma=1.1,
            ),
            "bound_high_tilt_breakdown": dynamic_envelope_sensitivity_bound(
                0.28, k_tilt_th, phi_inv=0.80, inv0_share=0.015, delta_g=0.02, eta_g=0.22, kind="linear", gamma=0.0,
            ),
        },
        "single_crossing_max_diff_T10_to_11": float(np.max(sc_diffs)),
        "regime_flip_demo": {
            "phi_g_critical": phi_crit,
            "horizons": [0, 1, 5, 10, 20, 30],
            "tau_star_left_shift_phi0": [solve_optimal_tau(k_t_demo[: H + 1], k_g_demo[: H + 1], phi_g=0.0, kind="wedge")[0] for H in [0, 1, 5, 10, 20, 30]],
            "tau_star_flat_phicrit": [solve_optimal_tau(k_t_demo[: H + 1], k_g_demo[: H + 1], phi_g=phi_crit, kind="wedge")[0] for H in [0, 1, 5, 10, 20, 30]],
            "tau_star_right_shift_interior": [solve_optimal_tau(k_tr[: H + 1], k_gr[: H + 1], phi_g=1.0, kind="wedge")[0] for H in [0, 1, 5, 10, 20, 30]],
        },
    }
    (RES_DIR / "theory_witness.json").write_text(json.dumps(theory_out, indent=2) + "\n")
    print(f"  Pure-rho witness: fast(rho={mw.rho_fast}) T30={100*mw.tau_star_fast[-1]:.2f}% (SFR={mw.sfr_at_tau0_fast[-1]:+.3f}) | "
          f"slow(rho={mw.rho_slow}) T30={100*mw.tau_star_slow[-1]:.2f}% (SFR={mw.sfr_at_tau0_slow[-1]:+.3f})", flush=True)


def main() -> None:
    resume_flag = "--resume" in sys.argv
    t0_all = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = RES_DIR / "_cache"
    cache_dir.mkdir(exist_ok=True)
    core_df = pd.read_csv(PROC_DIR / "causal_panel_16.csv")
    us_df = pd.read_csv(PROC_DIR / "us_ramey_panel.csv")

    if resume_flag and (RES_DIR / "local_projections.json").exists() and all((RES_DIR / f"_lp_train_{t}.json").exists() for t in (1999, 2007, 2014)):
        print("=== [1/5] Phase 1: Reusing cached local_projections.json & train LPs (--resume) ===", flush=True)
        lp = json.loads((RES_DIR / "local_projections.json").read_text())
    else:
        print("=== [1/5] Phase 1: Panel Local Projections & Empirical Joint Covariances ===", flush=True)
        lp = run_full_causal_suite(core_df, us_df)
        (RES_DIR / "local_projections.json").write_text(json.dumps(lp, indent=2) + "\n")
        for tend in (1999, 2007, 2014):
            lp_tr = _build_train_only_lp(core_df, train_end=tend)
            (RES_DIR / f"_lp_train_{tend}.json").write_text(json.dumps(lp_tr) + "\n")
    psi_d = lp["debt_rate_sensitivity"]["excess60_pp_per_1pp_debt"]
    r0_mean = lp["debt_rate_sensitivity"]["mean_real_debt_rate_pct"] / 100.0
    print(f"  Phase 1 ready in {time.time()-t0_all:.1f}s | debt spread={10*psi_d:+.3f} pp/10pp", flush=True)

    # Instrument efficiency + Legislated instrument optimization R_T(u) + Foundational Econometric Audits
    inst_eff = compute_instrument_efficiency(lp, core_df)
    (RES_DIR / "instrument_efficiency.json").write_text(json.dumps(inst_eff, indent=2) + "\n")
    from laffer_curve.fiscal_capacity import (
        compute_certified_fiscal_space,
        compute_joint_instrument_portfolios_and_asymmetry,
        compute_legislated_instrument_optimization,
        compute_three_tier_certification,
    )
    inst_opt = compute_legislated_instrument_optimization(lp, core_df, n_mc=3000, seed=2026)
    (RES_DIR / "legislated_instruments.json").write_text(json.dumps(inst_opt, indent=2) + "\n")

    print("=== [1b/5] Foundational Econometric Audits (D_T, Fieller, IPWRA, Webb, 108x108, MR2013/MMO2018) ===", flush=True)
    t_aud = time.time()
    df_lp = prepare_lp_controls(core_df)
    base_ctrls = [
        "afg_tax_total_fut", "afg_spend_total_fut",
        "d_log_y_pc_l1", "d_log_y_pc_l2",
        "d_tax_total_l1", "d_tax_total_l2",
        "debt_gdp_l1",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
    ]
    aug_ctrls = base_ctrls + [
        "d_log_y_pc_l3", "d_log_l_pc_l1", "d_log_l_pc_l2",
        "d_debt_gdp_l1", "d_debt_gdp_l2", "d_log_k_pc_l1", "d_log_tfp_l1",
    ]
    unantic_ctrls = ["afg_tax_total_a", "afg_spend_total_a"] + aug_ctrls
    imf_ctrls = [
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
        "d_log_l_pc_l1", "d_tax_total_l1", "debt_gdp_l1", "d_debt_gdp_l1",
    ]
    audits = run_all_econometric_audits(df_lp, us_df, RAW_DIR, aug_ctrls, base_ctrls, unantic_ctrls, imf_ctrls)
    joint_port = compute_joint_instrument_portfolios_and_asymmetry(
        audits["joint_cross_instrument_108"], inst_opt, core_df, n_mc=1500, seed=2027,
    )
    (RES_DIR / "joint_instrument_portfolios.json").write_text(json.dumps(joint_port, indent=2) + "\n")
    # Save compact audits JSON (omit raw 108x108 cov matrix & psi_e from main file to keep repo small)
    audits_compact = {
        k: ({sk: sv for sk, sv in v.items() if sk not in {"cov_matrix", "psi_e"}} if k == "joint_cross_instrument_108" else v)
        for k, v in audits.items()
    }
    (RES_DIR / "econometric_audits.json").write_text(json.dumps(audits_compact, indent=2) + "\n")
    print(f"  Audits done in {time.time()-t_aud:.1f}s | IPWRA AUC={audits['ipwra_jorda_taylor']['propensity_diagnostics']['roc_auc']:.3f}", flush=True)

    write_theory_witness()

    print("=== [2/5] Stage-1 Observational Panel NUTS (full + 1999/2007/2014 splits) ===", flush=True)
    import jax.numpy as jnp
    from laffer_curve.bayesian_model import (
        build_causal_targets,
        build_panel_tensors,
        evaluate_oos_forecast,
        fit_observational_panel_block,
        simulate_factor_irf_jax,
    )
    from laffer_curve.simulation import compute_laffer_suite

    ts1 = time.time()
    tens_full, _ = build_panel_tensors(core_df, year_min=1972, year_max=2019)
    obs_full = fit_observational_panel_block(tens_full, num_warmup=700, num_samples=900, num_chains=4, seed=11)
    d_o = obs_full["diagnostics"]
    print(f"  [Stage-1 full] {time.time()-ts1:.1f}s | Rhat={d_o['max_r_hat']:.4f} minESS={d_o['min_ess']:.0f} div={d_o['n_divergences']}", flush=True)
    (RES_DIR / "_stage1_full.json").write_text(json.dumps(_serialize_s1(obs_full["stage1_prior"])) + "\n")

    ls_obs = compute_laffer_suite(
        obs_full, tens_full, core_df, n_draws=1200, seed=111,
        debt_spread_psi=psi_d, base_real_rate=max(r0_mean, 0.015),
    )
    compact_obs = _compact_laffer(ls_obs)
    compact_obs["pooled_t30_curve_transfers_q50"] = ls_obs["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]["curve_peaknorm_q50"]
    compact_obs["pooled_t30_curve_rel_q50"] = ls_obs["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]["curve_rel_q50"]
    compact_obs["pooled_t30_curve_pubinv_q50"] = ls_obs["pooled_policies"]["historical_pubinv_share"]["horizons"]["30"]["curve_peaknorm_q50"]
    tg_aug = build_causal_targets(lp, tens_full.countries, source="afg_aug")
    w_bar = np.array([tens_full.alpha_i.mean(), 1.0, 1.0 - tens_full.alpha_i.mean(), 1.0 - tens_full.alpha_i.mean()])
    smp_o = obs_full["samples"]
    obs_irf_draws = np.array([
        np.asarray(simulate_factor_irf_jax(
            jnp.asarray(tg_aug["fs_path"]),
            jnp.asarray(smp_o["phi_ar"][k]), jnp.asarray(smp_o["lam_conv"][k]),
            jnp.asarray(smp_o["theta_imp"][k]), jnp.asarray(smp_o["theta_mem"][k]),
            jnp.asarray(smp_o["theta_lvl"][k]), jnp.asarray(smp_o["rho"][k]),
            use_memory=True,
        ))[tg_aug["h_idx"], :] @ w_bar
        for k in range(0, len(smp_o["phi_ar"]), 6)
    ])
    compact_obs["irf_gdp_q50"] = np.quantile(obs_irf_draws, 0.50, axis=0).tolist()
    compact_obs["irf_gdp_q05"] = np.quantile(obs_irf_draws, 0.05, axis=0).tolist()
    compact_obs["irf_gdp_q95"] = np.quantile(obs_irf_draws, 0.95, axis=0).tolist()

    oos_results: dict[str, dict[str, Any]] = {"split_2007": {}, "split_1999": {}, "split_2014_transfer": {}}
    for tend, sd_t in [(1999, 13), (2007, 12), (2014, 14)]:
        tt = time.time()
        t_sub, _ = build_panel_tensors(core_df, year_min=1972, year_max=tend)
        ob_sub = fit_observational_panel_block(t_sub, num_warmup=550, num_samples=700, num_chains=4, seed=sd_t)
        print(f"  [Stage-1 <={tend}] {time.time()-tt:.1f}s | Rhat={ob_sub['diagnostics']['max_r_hat']:.4f} div={ob_sub['diagnostics']['n_divergences']}", flush=True)
        (RES_DIR / f"_stage1_train_{tend}.json").write_text(json.dumps(_serialize_s1(ob_sub["stage1_prior"])) + "\n")
        if tend == 2007:
            oos_results["split_2007"]["obs_only_memory"] = {
                "train_diagnostics": ob_sub["diagnostics"],
                "eval_2008_2019": evaluate_oos_forecast(ob_sub, core_df, train_end=2007, eval_start=2008, eval_end=2019, pass_through_scale=0.60, seed=204),
                "eval_2020_2023_covid": evaluate_oos_forecast(ob_sub, core_df, train_end=2007, eval_start=2020, eval_end=2023, max_h=3, pass_through_scale=0.60, seed=204),
            }
        elif tend == 1999:
            oos_results["split_1999"]["obs_only_memory"] = {
                "train_diagnostics": ob_sub["diagnostics"],
                "eval_2000_2007": evaluate_oos_forecast(ob_sub, core_df, train_end=1999, eval_start=2000, eval_end=2007, pass_through_scale=0.60, seed=304),
            }
        elif tend == 2014:
            oos_results["split_2014_transfer"]["obs_only_memory"] = {
                "train_diagnostics": ob_sub["diagnostics"],
                "eval_imf_2015_2019": evaluate_oos_forecast(ob_sub, core_df, train_end=2014, eval_start=2015, eval_end=2019, max_h=3, shock_col="ext_tax_shock", pass_through_scale=0.41, seed=404),
            }

    print("=== [3/5] Stage-2: 21 Full-Sample + 15 OOS Nested Cut-Bayes Models in Parallel ===", flush=True)
    # (name, source, cov_mode, fs_mode, cut_mode, kind, use_mem, mem_scale, lam, obs_w, crel, seed, is_prim, n_out, n_diag, nw, ns, cert)
    stage2_specs = [
        ("causal_aug_primary",  "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  42, True,  128, 5, 800, 1024, True),
        ("causal_aug_floored",  "afg_aug",     "empirical_joint", "fixed_floored",      "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  62, False,  32, 1, 700,  800, False),
        ("causal_aug_k24",      "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  63, False,  24, 1, 700,  800, False),
        ("causal_aug_k64",      "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  64, False,  64, 1, 700,  800, False),
        ("causal_aug_k200",     "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  65, False, 200, 1, 700, 1200, False),
        ("causal_aug_linear",   "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "linear",    True,  1.00, 1.00, 0.00, True,  43, False,  32, 1, 700,  800, False),
        ("causal_aug_wedge",    "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "wedge",     True,  1.00, 1.00, 0.00, True,  44, False,  32, 1, 700,  800, False),
        ("causal_aug_markov",   "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", False, 1.00, 1.00, 0.00, True,  45, False,  32, 1, 700,  800, True),
        ("causal_aug_shrunk",   "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  0.35, 1.00, 0.00, True,  46, False,  32, 1, 700,  800, False),
        ("causal_aug_seqprior", "afg_aug",     "empirical_joint", "joint_unrestricted", "sequential_prior", "quadratic", True,  1.00, 1.00, 0.00, True,  47, False,   0, 1, 800,  900, False),
        ("causal_aug_expcov",   "afg_aug",     "exp_block",       "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  48, False,  32, 1, 700,  800, False),
        ("causal_base_afg",     "afg",         "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  49, False,  32, 1, 700,  800, True),
        ("causal_unantic",      "afg_unantic", "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  50, False,  32, 1, 700,  800, True),
        ("causal_imf_ext",      "imf_ext",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  51, False,  32, 3, 700,  800, True),
        ("causal_imf_floored",  "imf_ext",     "empirical_joint", "fixed_floored",      "nested",           "quadratic", True,  1.00, 1.00, 0.00, True,  66, False,  32, 1, 700,  800, True),
        ("causal_us_rr",        "us_rr",       "exp_block",       "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.00, False, 52, False,  32, 1, 700,  800, True),
        ("temper_lam025",       "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 0.25, 0.00, True,  53, False,  24, 1, 700,  800, False),
        ("temper_lam050",       "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 0.50, 0.00, True,  54, False,  24, 1, 700,  800, False),
        ("temper_lam200",       "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 2.00, 0.00, True,  55, False,  24, 1, 700,  800, False),
        ("partial_pool_obs01",  "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 0.10, True,  56, False,  24, 1, 700,  800, False),
        ("partial_pool_obs1",   "afg_aug",     "empirical_joint", "joint_unrestricted", "nested",           "quadratic", True,  1.00, 1.00, 1.00, True,  57, False,  24, 1, 700,  800, False),
    ]
    oos_specs = [
        # (split, train_end, name, source, kind, use_mem, mem_scale, seed)
        # Inner CV grid on split 1999 (<=1999 -> 2000-2007) for leakage-free hyperparameter selection!
        ("1999", 1999, "causal_aug_primary",   "afg_aug", "quadratic", True,  1.00, 301),
        ("1999", 1999, "causal_aug_shrunk050", "afg_aug", "quadratic", True,  0.50, 305),
        ("1999", 1999, "causal_aug_shrunk",    "afg_aug", "quadratic", True,  0.35, 302),
        ("1999", 1999, "causal_aug_shrunk020", "afg_aug", "quadratic", True,  0.20, 306),
        ("1999", 1999, "causal_aug_markov",    "afg_aug", "quadratic", False, 1.00, 303),
        # Held-out 2008-2019 evaluation (trained <= 2007)
        ("2007", 2007, "causal_aug_primary",   "afg_aug", "quadratic", True,  1.00, 201),
        ("2007", 2007, "causal_aug_shrunk050", "afg_aug", "quadratic", True,  0.50, 206),
        ("2007", 2007, "causal_aug_shrunk",    "afg_aug", "quadratic", True,  0.35, 202),
        ("2007", 2007, "causal_aug_shrunk020", "afg_aug", "quadratic", True,  0.20, 207),
        ("2007", 2007, "causal_aug_markov",    "afg_aug", "quadratic", False, 1.00, 203),
        ("2007", 2007, "causal_base_afg",      "afg",     "quadratic", True,  1.00, 205),
        # Independent post-2014 cross-dataset transfer (IMF 2015-2019 & U.S. Romer-Romer)
        ("2014", 2014, "causal_aug_primary",   "afg_aug", "quadratic", True,  1.00, 401),
        ("2014", 2014, "causal_aug_shrunk",    "afg_aug", "quadratic", True,  0.35, 402),
        ("2014", 2014, "causal_aug_markov",    "afg_aug", "quadratic", False, 1.00, 403),
        ("2014", 2014, "causal_base_afg",      "afg",     "quadratic", True,  1.00, 405),
    ]

    model_summaries: dict[str, Any] = {"obs_only_memory": _strip_samples(obs_full)}
    laffer_comparison: dict[str, Any] = {"obs_only_memory": compact_obs}
    cert_slices: dict[str, Any] = {}

    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(int(os.environ.get("LAFFER_WORKERS","2")), 24), mp_context=mp_ctx) as pool:
        futs = []
        for nm, src, cmode, fsmode, cutm, kind, umem, msc, lam, ow, crel, sd, is_prim, nout, ndiag, nw, ns, ecert in stage2_specs:
            cp = cache_dir / f"full_{nm}.json"
            if resume_flag and cp.exists():
                res = json.loads(cp.read_text())
                model_summaries[nm] = res["summary"]
                laffer_comparison[nm] = res["compact_laffer"]
                if res.get("cert_slice") is not None:
                    cert_slices[nm] = res["cert_slice"]
                print(f"  [CACHED FULL {nm:20s}] loaded from _cache", flush=True)
                continue
            futs.append(pool.submit(_run_stage2_worker, {
                "name": nm, "source": src, "cov_mode": cmode, "fs_mode": fsmode, "cut_mode": cutm,
                "kind": kind, "use_memory": umem, "mem_scale": msc,
                "lambda_causal": lam, "obs_tax_weight": ow, "use_country_rel_irf": crel,
                "seed": sd, "is_primary": is_prim, "n_cut_outer": nout, "n_diag_outer": ndiag,
                "num_warmup": nw, "num_samples": ns, "extract_cert": ecert,
                "psi_d": psi_d, "r0_mean": r0_mean,
            }))
        for sp, tend, nm, src, kind, umem, msc, sd in oos_specs:
            cp = cache_dir / f"oos_{sp}_{nm}.json"
            if resume_flag and cp.exists():
                res = json.loads(cp.read_text())
                bucket = "split_2014_transfer" if sp == "2014" else f"split_{sp}"
                oos_results[bucket][nm] = res["result"]
                print(f"  [CACHED OOS {sp} {nm:19s}] loaded from _cache", flush=True)
                continue
            futs.append(pool.submit(_run_oos_worker, {
                "split": sp, "train_end": tend, "name": nm, "source": src,
                "kind": kind, "use_memory": umem, "mem_scale": msc, "seed": sd,
            }))

        for fut in as_completed(futs):
            res = fut.result()
            if res["type"] == "full":
                nm = res["name"]
                (cache_dir / f"full_{nm}.json").write_text(json.dumps(res) + "\n")
                model_summaries[nm] = res["summary"]
                laffer_comparison[nm] = res["compact_laffer"]
                if res["cert_slice"] is not None:
                    cert_slices[nm] = res["cert_slice"]
                d = res["summary"]["diagnostics"]
                p0 = res["compact_laffer"]["pooled_policies"]["transfers_or_debt"]
                h30 = p0["horizons"]["30"]
                print(
                    f"  [FULL {nm:20s}] {res['elapsed']:5.1f}s | Rhat={d['max_r_hat']:.4f} "
                    f"minESS={d['min_ess']:5.0f} div={d['n_divergences']:2d} | "
                    f"T1={100*p0['horizons']['1']['tau_star_median']:4.1f}% "
                    f"T10={100*p0['horizons']['10']['tau_star_median']:4.1f}% "
                    f"T30={100*h30['tau_star_median']:4.1f}% "
                    f"[{100*h30['tau_star_q05']:4.1f},{100*h30['tau_star_q95']:4.1f}] "
                    f"cens={100*h30['frac_at_upper_bound']:4.1f}% "
                    f"P(left)={p0['shift_30_vs_1']['prob_leftward']:.3f}",
                    flush=True,
                )
            else:
                sp = res["split"]
                nm = res["name"]
                (cache_dir / f"oos_{sp}_{nm}.json").write_text(json.dumps(res) + "\n")
                bucket = "split_2014_transfer" if sp == "2014" else f"split_{sp}"
                oos_results[bucket][nm] = res["result"]
                d = res["result"]["train_diagnostics"]
                print(f"  [OOS {sp} {nm:19s}] {res['elapsed']:5.1f}s | Rhat={d['max_r_hat']:.4f} div={d['n_divergences']}", flush=True)

    print("=== [4/5] Computing Three-Tier Fiscal-Capacity Certification & Continuation Bounds ===", flush=True)
    core_specs = ["causal_aug_primary", "causal_aug_markov", "causal_base_afg", "causal_unantic", "causal_imf_ext"]
    wide_specs = core_specs + ["causal_us_rr"]
    cert = compute_certified_fiscal_space(
        cert_slices, inst_opt, lp,
        core_specs=core_specs, wide_specs=wide_specs,
        alpha_primary=0.80, alpha_strict=0.90,
    )
    (RES_DIR / "certified_fiscal_space.json").write_text(json.dumps(cert, indent=2) + "\n")
    three_tier = compute_three_tier_certification(
        cert_slices, audits,
        primary_spec="causal_aug_primary",
        core_specs=core_specs,
        wide_specs=wide_specs,
    )
    # Leakage-free nested CV selection (choose mem_scale & streak_cap strictly on 2000-2007 -> evaluate on 2008-2019!)
    s99 = oos_results["split_1999"]
    cand_models = ["causal_aug_primary", "causal_aug_shrunk050", "causal_aug_shrunk", "causal_aug_shrunk020", "causal_aug_markov"]
    cv_table = []
    for cm_nm in cand_models:
        if cm_nm in s99:
            h3 = s99[cm_nm]["eval_2000_2007"]["consolidation_episodes_narr"]["h3"]
            h5 = s99[cm_nm]["eval_2000_2007"]["consolidation_episodes_narr"]["h5"]
            cv_table.append({
                "model": cm_nm,
                "xs_rmse_h3_2000_07": float(h3["rmse_xs_demeaned"]),
                "ep_rmse_h3_2000_07": float(h3["rmse"]),
                "xs_rmse_h5_2000_07": float(h5["rmse_xs_demeaned"]),
                "ep_rmse_h5_2000_07": float(h5["rmse"]),
            })
    best_mem = min(cv_table, key=lambda r: r["xs_rmse_h3_2000_07"]) if cv_table else None
    cap_table = []
    if "causal_aug_primary" in s99 and "eval_2000_2007_streak_caps" in s99["causal_aug_primary"]:
        for ck, cv in s99["causal_aug_primary"]["eval_2000_2007_streak_caps"].items():
            h3c = cv["consolidation_episodes_narr"]["h3"]
            cap_table.append({
                "cap": ck,
                "xs_rmse_h3_2000_07": float(h3c["rmse_xs_demeaned"]),
                "bias_xs_h3_2000_07": float(h3c["bias_xs_demeaned"]),
            })
        h3u = s99["causal_aug_primary"]["eval_2000_2007"]["consolidation_episodes_narr"]["h3"]
        cap_table.append({
            "cap": "uncapped",
            "xs_rmse_h3_2000_07": float(h3u["rmse_xs_demeaned"]),
            "bias_xs_h3_2000_07": float(h3u["bias_xs_demeaned"]),
        })
    best_cap = min(cap_table, key=lambda r: r["xs_rmse_h3_2000_07"]) if cap_table else None
    oos_results["nested_cv_pre2008_selection"] = {
        "criterion": "min_episode_xs_rmse_h3_on_2000_2007_trained_le_1999",
        "mem_scale_candidates": cv_table,
        "selected_mem_model": best_mem,
        "streak_cap_candidates_primary": cap_table,
        "selected_streak_cap": best_cap,
    }
    (RES_DIR / "three_tier_certification.json").write_text(json.dumps(three_tier, indent=2) + "\n")
    print("  Country zone counts (core, alpha=0.80):", cert["country_zone_counts_core80"], flush=True)
    print("  Three-tier country counts T=30 (a80/a90):", {k: v for k, v in three_tier["country_counts"].items() if "T30" in k}, flush=True)
    print("  Nested CV selected (pre-2008):", best_mem, best_cap, flush=True)

    print("=== [5/5] Saving merged JSON outputs & cleaning temp files ===", flush=True)
    order_full = [s[0] for s in stage2_specs] + ["obs_only_memory"]
    (RES_DIR / "model_summaries.json").write_text(json.dumps({k: model_summaries[k] for k in order_full}, indent=2) + "\n")
    (RES_DIR / "laffer_comparison.json").write_text(json.dumps({k: laffer_comparison[k] for k in order_full}, indent=2) + "\n")
    (RES_DIR / "oos_validation.json").write_text(json.dumps(oos_results, indent=2) + "\n")
    for tmp in [
        "_stage1_full.json",
        "_stage1_train_1999.json", "_stage1_train_2007.json", "_stage1_train_2014.json",
        "_lp_train_1999.json", "_lp_train_2007.json", "_lp_train_2014.json",
    ]:
        p = RES_DIR / tmp
        if p.exists():
            p.unlink()
    if cache_dir.exists():
        for cf in cache_dir.glob("*.json"):
            cf.unlink()
        try:
            cache_dir.rmdir()
        except OSError:
            pass
    print(f"ALL DONE in {time.time() - t0_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
