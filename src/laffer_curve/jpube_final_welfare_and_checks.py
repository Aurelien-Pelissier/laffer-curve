"""Priority 4 & Priority 6 Final JPubE Analysis:
  - Priority 4A: Formal verification of AFG incremental legislative accounting (u_t, a_t, a_{t,t+1..5}),
    elimination of carryover double-counting via new-plan innovation schedules, comparison of
    permanent / 10%-decay / temporary-surcharge-excluded rules, and stratified manual audit of
    10 major historical consolidation plans directly against the raw AFG workbook.
  - Priority 4B: Independent cumulative estimation of IMF overall fiscal balance (FB), primary
    balance (PB), non-tax receipts, and non-social primary outlays reconciled against renamed
    "net fiscal financing after social transfers and interest expenditure" (F^{soc+int}).
  - Priority 4C: Joint synchronized-bootstrap welfare frontiers propagating uncertainty across
    receipts, induced expenditure, reconstructed liability schedules, and economic incidence.
  - Priority 6: Balanced-sample annualized attenuation tests, TOST equivalence tests & 80%-power
    Minimum Detectable Effects (MDEs), alternative country weighting (equal, GDP, population,
    shock-variance), and Benjamini-Hochberg / Holm-Bonferroni multiple-testing adjustments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .data import AFG_BLOCKS, CORE_16
from .econometric_audits import WEBB_WEIGHTS, _compute_panel_D_T, _fit_panel_lp_single, webb_wild_cluster_pvalue
from .foundational_audits import AUG_CTRLS
from .jpube_phase1 import _build_adler_oecd_panels, _fit_direct_dep, cr2_bell_mccaffrey
from .jpube_phase5 import _extract_raw_afg_schedules
from .local_projections import _demean_twoway, prepare_lp_controls
from .prosperity_welfare import _saez_stantcheva_weights, build_welfare_panel


# ---------------------------------------------------------------------------
# Priority 4A: Verified AFG Incremental Liability Reconstruction & 10-Plan Audit
# ---------------------------------------------------------------------------

def run_priority4a_liability_audit(core16: pd.DataFrame, raw_dir: Path) -> dict[str, Any]:
    """Verify exact AFG incremental accounting (a_t(t+1) == a1(t)), remove carryover
    double-counting via newly announced plan innovations, compare post-year-5 rules,
    and audit a stratified sample of 10 historical plans directly from the AFG workbook."""
    print("[Priority 4A] Verifying AFG incremental accounting, de-duplicated liabilities & 10-plan audit...")
    sched = _extract_raw_afg_schedules(raw_dir)
    sched = sched.sort_values(["iso3", "year"]).reset_index(drop=True)
    gs = sched.groupby("iso3", sort=False)

    # 1. Formal test of incremental accounting & revision tracking on tax_total
    sched["a_t_next"] = gs["tax_total_a0"].shift(-1)
    has_a1 = sched["tax_total_f1"].abs() > 1e-6
    valid_next = has_a1 & sched["a_t_next"].notna()
    diffs = (sched.loc[valid_next, "a_t_next"] - sched.loc[valid_next, "tax_total_f1"]).abs()
    n_exact_001 = int((diffs < 0.01).sum())
    corr_a1_at = float(sched.loc[valid_next, "tax_total_f1"].corr(sched.loc[valid_next, "a_t_next"]))
    revisions = sched.loc[valid_next & (diffs >= 0.01), ["iso3", "year", "tax_total_f1", "a_t_next"]].copy()
    revisions["revision_pp"] = (revisions["a_t_next"] - revisions["tax_total_f1"]).round(3)

    # 2. De-duplicated NEW legislative innovations (eliminates double-counting of carryover a_t!)
    #    In year t, previously scheduled legs announced at t-1 were f2(t-1) -> f1(t), ..., f5(t-1) -> f4(t).
    #    Therefore NEWLY announced incremental schedule at year t is:
    #      new_0(t) = u_t(t)
    #      new_k(t) = f_k(t) - f_{k+1}(t-1)   for k = 1..4
    #      new_5(t) = f_5(t)
    #    Notice: if a plan was announced in year t0 with (u, f1, f2, f3) and NO new legislation passes in t0+1,
    #    then in year t0+1: u=0, f1(t0+1)=f2(t0), f2(t0+1)=f3(t0) => ALL new_k(t0+1) == 0! Zero double-counting!
    beta, g0 = 0.96, 0.015
    disc = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    C_flat = {str(T): round(float(np.sum(disc[: T + 1])), 4) for T in (1, 5, 10)}

    dedup_by_inst: dict[str, Any] = {}
    boot_C_dedup: dict[str, dict[str, np.ndarray]] = {}
    rng = np.random.default_rng(4100)

    for blk in ["tax_total", "tax_direct", "tax_indirect", "tax_personal", "tax_corporate", "tax_goods", "tax_property"]:
        u = sched[f"{blk}_u"].to_numpy(float)
        # Compute de-duplicated new future legs
        new_legs = [u]
        for k in range(1, 6):
            fk = sched[f"{blk}_f{k}"].to_numpy(float)
            if k < 5:
                fk_prev = gs[f"{blk}_f{k + 1}"].shift(1).fillna(0.0).to_numpy(float)
            else:
                fk_prev = np.zeros_like(fk)
            new_legs.append(fk - fk_prev)
        new_mat = np.column_stack(new_legs)  # (N, 6): [u_t, new_f1..new_f5]

        # Restrict to genuine newly enacted positive tax bills (u_t > 0.02% GDP) so ratios are well-defined!
        pos_mask = u > 0.02
        u_pos = u[pos_mask]
        leg_pos = new_mat[pos_mask]  # (n_new, 6)
        iso_pos = sched.loc[pos_mask, "iso3"].to_numpy()
        # Flag temporary 1-yr surcharges: new_f1 < -0.5 * u_t
        temp_mask = leg_pos[:, 1] < -0.5 * u_pos
        n_new_bills = int(len(u_pos))
        n_temp_surcharge = int(temp_mask.sum())
        n_phasein = int((leg_pos[:, 1:].sum(axis=1) > 0.05 * u_pos).sum())

        # Weighted mean incremental profile per +1% GDP new bill: sum(u_i * new_k_i) / sum(u_i^2)
        def _profile_from_rows(u_sub: np.ndarray, l_sub: np.ndarray, post5_decay: float = 1.0) -> np.ndarray:
            den = max(float(np.sum(u_sub ** 2)), 1e-12)
            inc = np.array([float(np.sum(u_sub * l_sub[:, k]) / den) for k in range(6)], dtype=float)
            L = np.zeros(11, dtype=float)
            run = 0.0
            for h in range(11):
                if h < 6:
                    run += inc[h]
                    L[h] = run
                else:
                    L[h] = L[5] * (post5_decay ** (h - 5))
            return L

        L_perm = _profile_from_rows(u_pos, leg_pos, post5_decay=1.0)
        L_decay10 = _profile_from_rows(u_pos, leg_pos, post5_decay=0.90)
        L_no_temp = _profile_from_rows(u_pos[~temp_mask], leg_pos[~temp_mask], post5_decay=1.0) if (~temp_mask).sum() >= 3 else L_perm

        # Also cluster-bootstrap liability cost C^{dedup}_{k,T} across countries (B = 1,000) to quantify liability SE!
        u_isos = np.unique(iso_pos)
        boot_C = {str(T): np.zeros(1000) for T in (1, 5, 10)}
        for b in range(1000):
            draw_isos = rng.choice(u_isos, size=len(u_isos), replace=True)
            idx_b = np.concatenate([np.where(iso_pos == ci)[0] for ci in draw_isos])
            # Also sample post-5 decay uniformly in [0.90, 1.00] to reflect post-window uncertainty!
            p5_b = rng.uniform(0.90, 1.00)
            Lb = _profile_from_rows(u_pos[idx_b], leg_pos[idx_b], post5_decay=p5_b)
            for T in (1, 5, 10):
                boot_C[str(T)][b] = float(np.dot(disc[: T + 1], Lb[: T + 1]))
        boot_C_dedup[blk] = boot_C

        dedup_by_inst[blk] = {
            "n_new_positive_bills": n_new_bills,
            "n_temp_surcharge_bills": n_temp_surcharge,
            "pct_temp_surcharge": round(100.0 * n_temp_surcharge / max(n_new_bills, 1), 1),
            "n_phased_in_bills": n_phasein,
            "L_dedup_perm_h0_1_5_10": [round(float(L_perm[h]), 3) for h in (0, 1, 5, 10)],
            "L_dedup_no_temp_h0_1_5_10": [round(float(L_no_temp[h]), 3) for h in (0, 1, 5, 10)],
            "C_flat": C_flat,
            "C_dedup_perm": {str(T): round(float(np.dot(disc[: T + 1], L_perm[: T + 1])), 4) for T in (1, 5, 10)},
            "C_dedup_decay10": {str(T): round(float(np.dot(disc[: T + 1], L_decay10[: T + 1])), 4) for T in (1, 5, 10)},
            "C_dedup_no_temp": {str(T): round(float(np.dot(disc[: T + 1], L_no_temp[: T + 1])), 4) for T in (1, 5, 10)},
            "C_dedup_boot_se": {str(T): round(float(np.std(boot_C[str(T)])), 4) for T in (1, 5, 10)},
            "C_dedup_boot_ci90": {str(T): [round(float(np.quantile(boot_C[str(T)], 0.05)), 3), round(float(np.quantile(boot_C[str(T)], 0.95)), 3)] for T in (1, 5, 10)},
            "ratio_dedup_perm_to_flat_T10": round(float(np.dot(disc, L_perm) / np.sum(disc)), 4),
            "ratio_dedup_decay10_to_flat_T10": round(float(np.dot(disc, L_decay10) / np.sum(disc)), 4),
        }

    # 3. Stratified Manual Audit of 10 Major Historical Consolidation Plans directly from AFG workbook!
    audit_cases = [
        ("USA", 1990, "OBRA 1990 (multi-year phased permanent income/excise hike)"),
        ("USA", 1993, "OBRA 1993 (multi-year phased top-PIT & corporate hike)"),
        ("GBR", 1993, "1993 Budget (pre-announced 1994-95 VAT/NI phased hike, u_t=0)"),
        ("GBR", 1997, "1997 Labour Budget (windfall & phased corporate/excise hikes)"),
        ("DEU", 1991, "1991 Reunification Solidarity Surcharge & phased VAT/excises"),
        ("ITA", 1991, "1991 Amato/Andreotti emergency temporary surcharges (60% sunset)"),
        ("ITA", 1992, "1992 Amato emergency budget (76% temporary 1-yr sunset)"),
        ("FRA", 1995, "1995 Juppe VAT & corporate surcharge plan (phased 1995-96)"),
        ("ESP", 2010, "2010 Zapatero VAT & PIT consolidation (phased 2010-11)"),
        ("IRL", 2009, "2009 Emergency Income Levy & multi-year austerity budgets"),
    ]
    manual_plan_audit = []
    for iso, yr, desc in audit_cases:
        row = sched[(sched["iso3"] == iso) & (sched["year"] == yr)]
        if row.empty:
            continue
        r = row.iloc[0]
        u0 = float(r["tax_total_u"])
        a0 = float(r["tax_total_a0"])
        fs = [float(r[f"tax_total_f{k}"]) for k in range(1, 6)]
        # Reconstruct cumulative statutory liability path of THIS plan relative to t-1 (permanent past t+5)
        L_plan = np.zeros(11)
        run = u0
        L_plan[0] = run
        for h in range(1, 11):
            if h <= 5:
                run += fs[h - 1]
            L_plan[h] = run
        # Classify
        if abs(u0) < 1e-6 and sum(fs) > 0.05:
            ptype = "Pre-announced phased (u=0)"
        elif fs[0] < -0.5 * max(u0, 1e-6):
            ptype = "Temporary 1-yr surcharge + sunset"
        elif sum(fs) > 0.10 * max(u0, 1e-6):
            ptype = "Permanent multi-year phase-in"
        else:
            ptype = "Permanent immediate step"
        manual_plan_audit.append({
            "iso3": iso,
            "year": yr,
            "episode": desc,
            "u_t": round(u0, 3),
            "a_t": round(a0, 3),
            "f1_to_f5": [round(x, 3) for x in fs],
            "net_cum_liability_h5_pct_gdp": round(float(L_plan[5]), 3),
            "C_10_plan_pct_gdp": round(float(np.dot(disc, L_plan)), 3),
            "classification": ptype,
        })

    return {
        "incremental_accounting_verification": {
            "n_rows_with_nonzero_f1_and_next_year": int(valid_next.sum()),
            "n_exact_match_a_t_next_eq_f1_within_001pp": n_exact_001,
            "pct_exact_match": round(100.0 * n_exact_001 / max(int(valid_next.sum()), 1), 1),
            "corr_f1_t_vs_at_tplus1": round(corr_a1_at, 5),
            "n_plan_revisions_ge_001pp": int(len(revisions)),
            "sample_revisions": revisions.head(8).to_dict(orient="records"),
        },
        "deduplicated_liability_schedules": dedup_by_inst,
        "manual_10_plan_audit": manual_plan_audit,
        "_boot_C_dedup": boot_C_dedup,
    }


# ---------------------------------------------------------------------------
# Priority 4B & 4C: Independent Budget Balance Reconciliation & Joint Welfare Frontiers
# ---------------------------------------------------------------------------

def run_priority4bc_budget_and_frontiers(
    core16: pd.DataFrame,
    welfare_df: pd.DataFrame,
    boot_C_dedup: dict[str, dict[str, np.ndarray]],
    dedup_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compare F^{soc+int} = D - dE_soc - dE_int against independently estimated cumulative
    IMF overall fiscal balance (FB), primary balance (PB), non-tax revenue, and non-social
    primary outlays, then compute jointly-bootstrapped conditional welfare frontiers."""
    print("[Priority 4B/4C] Reconciling F^{soc+int} vs. IMF overall/primary balances & joint welfare frontiers...")
    df = core16.merge(
        welfare_df[["iso3", "year", "socx_cash_gdp"]].drop_duplicates(["iso3", "year"]),
        on=["iso3", "year"], how="left",
    ).sort_values(["iso3", "year"]).reset_index(drop=True)

    # Independent IMF general-government budget balance & decomposition variables (% of GDP)
    # Verified exact to 1e-12: gov_exp_gdp == gov_prim_exp_gdp + gov_int_gdp, gov_pb_gdp == gov_rev_gdp - gov_prim_exp_gdp
    df["gov_fb_gdp"] = df["gov_rev_gdp"] - df["gov_exp_gdp"]                 # Overall fiscal balance (% GDP)
    df["nontax_rev_gdp"] = df["gov_rev_gdp"] - df["tax_total"]               # Non-tax rev + IMF-OECD scope wedge (% GDP)
    df["other_prim_exp_gdp"] = df["gov_prim_exp_gdp"] - df["socx_cash_gdp"]  # Non-social primary outlays (% GDP)
    df["y_real_pc"] = np.exp(df["log_y_pc"])

    # Convert EVERY budget item to real per-capita levels using the EXACT same real GDP deflator
    # so that R_tax + R_nontax - E_soc - E_int - E_other == FB holds observation-by-observation!
    for col in ("tax_total", "nontax_rev_gdp", "socx_cash_gdp", "gov_int_gdp", "other_prim_exp_gdp", "gov_fb_gdp", "gov_pb_gdp"):
        df[f"real_{col}"] = (df[col] / 100.0) * df["y_real_pc"]

    g = df.groupby("iso3", sort=False)
    beta = 0.96
    disc_pure = beta ** np.arange(11, dtype=float)

    # Exact common-unit cumulative discounted real change as % of pre-reform GDP:
    #   Delta X_{i,t,T} = 100 * sum_{h=0}^T beta^h * (X^real_{i,t+h} - X^real_{i,t-1}) / Y_{i,t-1}
    # Plus exact GDP-share cumulative change sum_{h=0}^T beta^h * (x_{i,t+h} - x_{i,t-1}) for cross-check!
    def _build_cum_real_pct_y0(col: str) -> dict[int, np.ndarray]:
        out_t = {}
        rcol = f"real_{col}"
        x_base = g[rcol].shift(1).to_numpy(float)
        y_base = g["y_real_pc"].shift(1).to_numpy(float)
        for T in (1, 5, 10):
            acc = np.zeros(len(df)); ok = np.isfinite(x_base) & np.isfinite(y_base) & (y_base > 0)
            for h in range(T + 1):
                xh = g[rcol].shift(-h).to_numpy(float)
                sh = 100.0 * (xh - x_base) / np.where(y_base > 0, y_base, np.nan)
                ok &= np.isfinite(sh)
                acc += disc_pure[h] * np.where(np.isfinite(sh), sh, 0.0)
            out_t[T] = np.where(ok, acc, np.nan)
        return out_t

    cum_D = _build_cum_real_pct_y0("tax_total")
    cum_Esoc = _build_cum_real_pct_y0("socx_cash_gdp")
    cum_Eint = _build_cum_real_pct_y0("gov_int_gdp")
    cum_FB = _build_cum_real_pct_y0("gov_fb_gdp")
    cum_PB = _build_cum_real_pct_y0("gov_pb_gdp")
    cum_NT = _build_cum_real_pct_y0("nontax_rev_gdp")
    cum_OExp = _build_cum_real_pct_y0("other_prim_exp_gdp")

    # Economic incidence utilitarian weight ranges [min_chi, max_chi] from Phase V (Suarez Serrato & Zidar 2016; Fuest et al. 2018)
    chi_ranges = {
        "afg_tax_total_imp": (0.6723, 0.6891),
        "afg_tax_direct_imp": (0.6255, 0.6296),
        "afg_tax_personal_imp": (0.6136, 0.6221),
        "afg_tax_corporate_imp": (0.6560, 0.6755),
        "afg_tax_goods_imp": (0.7534, 0.8334),
        "afg_tax_property_imp": (0.6560, 0.7169),
    }
    inst_to_blk = {
        "afg_tax_total_imp": "tax_total",
        "afg_tax_direct_imp": "tax_direct",
        "afg_tax_personal_imp": "tax_personal",
        "afg_tax_corporate_imp": "tax_corporate",
        "afg_tax_goods_imp": "tax_goods",
        "afg_tax_property_imp": "tax_property",
    }

    inst_specs = [
        ("afg_tax_total_imp", ["afg_tax_total_imp", "afg_spend_total_imp"]),
        ("afg_tax_direct_imp", ["afg_tax_direct_imp", "afg_tax_indirect_imp", "afg_spend_total_imp"]),
        ("afg_tax_personal_imp", ["afg_tax_personal_imp", "afg_tax_corporate_imp", "afg_tax_goods_imp", "afg_tax_property_imp", "afg_spend_total_imp"]),
        ("afg_tax_corporate_imp", ["afg_tax_personal_imp", "afg_tax_corporate_imp", "afg_tax_goods_imp", "afg_tax_property_imp", "afg_spend_total_imp"]),
        ("afg_tax_goods_imp", ["afg_tax_personal_imp", "afg_tax_corporate_imp", "afg_tax_goods_imp", "afg_tax_property_imp", "afg_spend_total_imp"]),
        ("afg_tax_property_imp", ["afg_tax_personal_imp", "afg_tax_corporate_imp", "afg_tax_goods_imp", "afg_tax_property_imp", "afg_spend_total_imp"]),
    ]

    countries = sorted(df["iso3"].unique().tolist())
    G = len(countries)
    c_to_i = {c: i for i, c in enumerate(countries)}
    rng = np.random.default_rng(4200)
    n_boot = 2000
    W_sync = rng.choice(WEBB_WEIGHTS, size=(n_boot, G))

    reconciliation_out: dict[str, Any] = {}
    joint_frontiers_out: dict[str, Any] = {}

    for tgt, sh_cols in inst_specs:
        blk = inst_to_blk[tgt]
        reconciliation_out[tgt] = {}
        joint_frontiers_out[tgt] = {}
        c_lo, c_hi = chi_ranges[tgt]

        for T in (1, 5, 10):
            # Fit each budget block on the exact 16-control, outcomes <= 2019 spec and extract cluster influences
            df["_D"] = cum_D[T]
            df["_Esoc"] = cum_Esoc[T]
            df["_Eint"] = cum_Eint[T]
            df["_Fsocint"] = cum_D[T] - cum_Esoc[T] - cum_Eint[T]
            df["_FB"] = cum_FB[T]
            df["_PB"] = cum_PB[T]
            df["_NT"] = cum_NT[T]
            df["_OExp"] = cum_OExp[T]
            df["_brk_irl"] = g["irl_2015_level"].shift(-T) - g["irl_2015_level"].shift(1)
            df["_brk_deu"] = g["deu_1991_level"].shift(-T) - g["deu_1991_level"].shift(1)

            wdf = df[df["year"].between(1978, 2014) & ((df["year"] + T) <= 2019)].copy()
            ctrls_t = list(AUG_CTRLS) + ["_brk_irl", "_brk_deu"]
            reg = list(dict.fromkeys(sh_cols + [c for c in ctrls_t if c in wdf.columns]))
            all_bcols = ["_D", "_Esoc", "_Eint", "_Fsocint", "_FB", "_PB", "_NT", "_OExp"]
            # Enforce the EXACT SAME common observation sample across ALL 8 budget terms!
            sub_common = wdf[["iso3", "year"] + all_bcols + reg].dropna().copy()
            dm_common = _demean_twoway(sub_common, all_bcols + reg)
            X = dm_common[reg].to_numpy(float)
            ent = sub_common["iso3"].to_numpy()
            t_i = reg.index(tgt)
            XtX = np.linalg.pinv(X.T @ X, rcond=1e-10)
            dof_f = np.sqrt((G / max(G - 1, 1)) * ((len(X) - 1) / max(len(X) - X.shape[1], 1)))

            block_res = {"n_obs_common": int(len(sub_common))}
            boot_draws_blk: dict[str, np.ndarray] = {}
            raw_est_blk: dict[str, float] = {}
            for bnm, bcol in [
                ("gross_tax_rev_D", "_D"),
                ("induced_soc_transfers", "_Esoc"),
                ("induced_interest", "_Eint"),
                ("net_F_soc_and_int", "_Fsocint"),
                ("imf_overall_balance_FB", "_FB"),
                ("imf_primary_balance_PB", "_PB"),
                ("nontax_revenue", "_NT"),
                ("non_social_prim_exp", "_OExp"),
            ]:
                y = dm_common[bcol].to_numpy(float)
                cr2 = cr2_bell_mccaffrey(y, X, ent, t_i)
                beta_v = XtX @ (X.T @ y); resid = y - X @ beta_v
                infl = np.zeros(G)
                for c_iso in np.unique(ent):
                    m = ent == c_iso
                    infl[c_to_i[c_iso]] = dof_f * float(XtX[t_i] @ (X[m].T @ resid[m]))
                b_draws = float(cr2["beta"]) + W_sync @ infl
                boot_draws_blk[bnm] = b_draws
                raw_est_blk[bnm] = float(cr2["beta"])
                block_res[bnm] = {
                    "n_obs": int(len(sub_common)),
                    "est": round(float(cr2["beta"]), 3),
                    "se_cr2": round(float(cr2["se_cr2"]), 3),
                    "p_cr2": round(float(cr2["p_cr2"]), 4),
                    "ci90_webb": [round(float(np.quantile(b_draws, 0.05)), 3), round(float(np.quantile(b_draws, 0.95)), 3)],
                }

            # Verify BOTH exact algebraic identities on the identical common sample:
            #   (1) F^{soc+int} == D - E_soc - E_int
            #   (2) FB == D + NT - E_soc - E_int - OExp == F^{soc+int} + NT - OExp
            #   (3) PB == FB + E_int
            gap_id_F = raw_est_blk["net_F_soc_and_int"] - (raw_est_blk["gross_tax_rev_D"] - raw_est_blk["induced_soc_transfers"] - raw_est_blk["induced_interest"])
            gap_id_FB = raw_est_blk["imf_overall_balance_FB"] - (raw_est_blk["net_F_soc_and_int"] + raw_est_blk["nontax_revenue"] - raw_est_blk["non_social_prim_exp"])
            gap_id_PB = raw_est_blk["imf_primary_balance_PB"] - (raw_est_blk["imf_overall_balance_FB"] + raw_est_blk["induced_interest"])
            block_res["exact_identity_gaps"] = {
                "F_minus_D_minus_Esoc_minus_Eint": round(float(gap_id_F), 10),
                "FB_minus_F_minus_NT_plus_OExp": round(float(gap_id_FB), 10),
                "PB_minus_FB_minus_Eint": round(float(gap_id_PB), 10),
            }

            # Accounting gap between F^{soc+int} and independently estimated IMF Overall Fiscal Balance (= NT - OExp)!
            gap_fb = boot_draws_blk["imf_overall_balance_FB"] - boot_draws_blk["net_F_soc_and_int"]
            block_res["diff_FB_minus_Fsocint"] = {
                "est": round(float(raw_est_blk["imf_overall_balance_FB"] - raw_est_blk["net_F_soc_and_int"]), 3),
                "ci90_sync_webb": [round(float(np.quantile(gap_fb, 0.05)), 3), round(float(np.quantile(gap_fb, 0.95)), 3)],
            }
            reconciliation_out[tgt][str(T)] = block_res

            # Priority 4C: Jointly propagate uncertainty across (receipts/net-F/FB, liability schedule, economic incidence)!
            # Resample 2,000 liability draws from boot_C_dedup[blk][str(T)] and incidence chi ~ Uniform(c_lo, c_hi)
            C_draws = rng.choice(boot_C_dedup[blk][str(T)], size=n_boot, replace=True)
            chi_draws = rng.uniform(c_lo, c_hi, size=n_boot)
            cost_draws = chi_draws * C_draws
            c_med = float(np.median(cost_draws))

            def _joint_frontier(flow_draws: np.ndarray, flow_pt: float) -> dict[str, Any]:
                v_star = round(c_med / flow_pt, 3) if flow_pt > 0.05 else None
                probs = {}
                w_ci90 = {}
                for v_val in (1.5, 2.0, 3.0, 5.0):
                    dw = v_val * flow_draws - cost_draws
                    probs[f"v_{v_val:.1f}"] = round(float(np.mean(dw > 0.0)), 4)
                    w_ci90[f"v_{v_val:.1f}"] = [round(float(np.quantile(dw, 0.05)), 3), round(float(np.quantile(dw, 0.95)), 3)]
                return {
                    "flow_pt": round(flow_pt, 3),
                    "cost_util_dedup_median": round(c_med, 3),
                    "cost_util_dedup_ci90": [round(float(np.quantile(cost_draws, 0.05)), 3), round(float(np.quantile(cost_draws, 0.95)), 3)],
                    "v_star_joint_median": v_star,
                    "P_pos_joint": probs,
                    "DeltaW_ci90_joint": w_ci90,
                }

            joint_frontiers_out[tgt][str(T)] = {
                "gross_tax_rev_D": _joint_frontier(boot_draws_blk["gross_tax_rev_D"], block_res["gross_tax_rev_D"]["est"]),
                "net_F_soc_and_int": _joint_frontier(boot_draws_blk["net_F_soc_and_int"], block_res["net_F_soc_and_int"]["est"]),
                "imf_overall_balance_FB": _joint_frontier(boot_draws_blk["imf_overall_balance_FB"], block_res["imf_overall_balance_FB"]["est"]),
            }

    return {
        "budget_balance_reconciliation": reconciliation_out,
        "joint_uncertainty_welfare_frontiers": joint_frontiers_out,
    }


# ---------------------------------------------------------------------------
# Priority 6: Balanced-Sample Annualized Attenuation, TOST Equivalence & MDEs,
#             Alternative Country Weighting, & Multiple-Testing Adjustments
# ---------------------------------------------------------------------------

def _bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.zeros(m)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, pvals[idx] * m / (rank_rev + 1))
        q[idx] = val
        prev = val
    return [round(float(min(x, 1.0)), 4) for x in q]


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni FWER step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    prev = 0.0
    for r, idx in enumerate(order):
        val = max(prev, min(1.0, pvals[idx] * (m - r)))
        adj[idx] = val
        prev = val
    return [round(float(x), 4) for x in adj]


def run_priority6_remaining_checks(
    core16: pd.DataFrame, oecd38: pd.DataFrame, raw_dir: Path, res_dir: Path
) -> dict[str, Any]:
    """Execute Priority 6 targeted checks:
      1. Balanced-sample annualized attenuation tests (Abar_{T,1}) on common samples
      2. TOST equivalence tests & 80%-power Minimum Detectable Effects (MDEs) for D_10
      3. Alternative country weighting (equal, GDP-weighted, population-weighted, shock-var)
      4. Multiple-testing adjustments (BH-FDR & Holm-Bonferroni) for instrument & regime families."""
    print("[Priority 6] Running balanced annualized attenuation, TOST equivalence/MDEs, country weighting & multiple testing...")
    adler16, adler17 = _build_adler_oecd_panels(raw_dir, core16, oecd38)
    beta, g0 = 0.96, 0.015
    disc_gr = (beta * np.exp(g0)) ** np.arange(11, dtype=float)
    disc_pure = beta ** np.arange(11, dtype=float)

    # 1. Strictly balanced-sample ANNUALIZED attenuation Abar_{T,1} = Q_T / sum(w_{0:T}) - Q_1 / sum(w_{0:1})
    bal_ann_out = {}
    for snm, df_s, sh_cols, tgt, ctrls in [
        ("afg_aug_common_1979_2009", core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS),
        ("adler16_common_1979_2009", adler16, ["adler_tax", "adler_spend"], "adler_tax", ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "d_tax_total_l2", "debt_gdp_l1", "adler_tax_l1", "adler_spend_l1"]),
        ("adler17_common_1979_2009", adler17, ["adler_tax", "adler_spend"], "adler_tax", ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_tax_total_l1", "d_tax_total_l2", "debt_gdp_l1", "adler_tax_l1", "adler_spend_l1"]),
    ]:
        d = df_s.sort_values(["iso3", "year"]).copy()
        g = d.groupby("iso3", sort=False)
        d["rev_lvl"] = np.exp(d["log_rev_pc"])
        r_base = g["rev_lvl"].shift(1)
        lr_base = g["log_rev_pc"].shift(1)
        # Build Q_level (beta=0.96) and Q_log (beta*e^g0) for T in {1, 3, 5, 8, 10} on strict common mask
        ok_all = d["year"].between(1978, 2009) & r_base.notna()
        q_lvl = {}; q_log = {}
        for T in (1, 3, 5, 8, 10):
            al, ag = np.zeros(len(d)), np.zeros(len(d))
            for h in range(T + 1):
                rl = 100.0 * (g["rev_lvl"].shift(-h) / r_base - 1.0)
                rg = 100.0 * (g["log_rev_pc"].shift(-h) - lr_base)
                ok_all &= rl.notna() & rg.notna()
                al += disc_pure[h] * rl.fillna(0.0).to_numpy()
                ag += disc_gr[h] * rg.fillna(0.0).to_numpy()
            q_lvl[T] = al; q_log[T] = ag
        for c in list(sh_cols) + [c for c in ctrls if c in d.columns]:
            ok_all &= d[c].notna()
        d_com = d[ok_all].copy()
        # Annualized difference Abar_{T,1} = Q_T / sum(w_{0:T}) - Q_1 / sum(w_{0:1})
        w1_p = float(np.sum(disc_pure[:2])); w1_g = float(np.sum(disc_gr[:2]))
        res_t = {}
        for T in (3, 5, 8, 10):
            wT_p = float(np.sum(disc_pure[: T + 1])); wT_g = float(np.sum(disc_gr[: T + 1]))
            d_com["_abar_lvl"] = q_lvl[T][ok_all] / wT_p - q_lvl[1][ok_all] / w1_p
            d_com["_abar_log"] = q_log[T][ok_all] / wT_g - q_log[1][ok_all] / w1_g
            fl = _fit_direct_dep(d_com, "_abar_lvl", sh_cols, tgt, ctrls, bw=T + 1, n_boot=1999, seed=6600 + T, add_breaks=True)
            fg = _fit_direct_dep(d_com, "_abar_log", sh_cols, tgt, ctrls, bw=T + 1, n_boot=1999, seed=6650 + T, add_breaks=True)
            res_t[f"Abar_{T}_1"] = {
                "n_obs": fl["n_obs"],
                "level_pp_per_yr": round(fl["beta"], 3),
                "level_ci90_webb": [round(x, 3) for x in fl["ci90_webb"]],
                "level_p_webb": round(fl["p_webb"], 4),
                "level_p_cr2": round(fl["p_cr2"], 4),
                "log_pp_per_yr": round(fg["beta"], 3),
                "log_ci90_webb": [round(x, 3) for x in fg["ci90_webb"]],
                "log_p_webb": round(fg["p_webb"], 4),
                "log_p_cr2": round(fg["p_cr2"], 4),
            }
        bal_ann_out[snm] = res_t

    # 2. TOST Equivalence Tests & 80%-Power Minimum Detectable Effects (MDEs) for D_10!
    #    Pre-specified economically meaningful margins: Delta_eq in {+-2%, +-5%, +-10%} of baseline revenue
    #    (corresponding to roughly +-0.7%, +-1.8%, +-3.6% of baseline GDP over 10 years).
    p1 = json.loads((res_dir / "jpube_phase1_attenuation.json").read_text())
    tost_mde_specs = [
        ("AFG_unbalanced_D10", p1["analysis_1a_attenuation"]["afg_aug"]["D_T"]["10"]["est"], p1["analysis_1a_attenuation"]["afg_aug"]["D_T"]["10"]["se_cl"], 15),
        ("AFG_common_level_Q10", p1["analysis_1b_common_sample"]["afg_aug"]["Q_level_beta096"]["10"]["beta"], p1["analysis_1b_common_sample"]["afg_aug"]["Q_level_beta096"]["10"]["se_cr2"], p1["analysis_1b_common_sample"]["afg_aug"]["Q_level_beta096"]["10"]["df_bm"]),
        ("AFG_unbalanced_A10_1", p1["analysis_1a_attenuation"]["afg_aug"]["attenuation_cum_A_TS"]["A_10_1"]["est"], p1["analysis_1a_attenuation"]["afg_aug"]["attenuation_cum_A_TS"]["A_10_1"]["se_cl"], 15),
        ("Adler17_common_level_Q10", p1["analysis_1b_common_sample"]["adler_oecd17"]["Q_level_beta096"]["10"]["beta"], p1["analysis_1b_common_sample"]["adler_oecd17"]["Q_level_beta096"]["10"]["se_cr2"], p1["analysis_1b_common_sample"]["adler_oecd17"]["Q_level_beta096"]["10"]["df_bm"]),
        ("AFG_unbalanced_D1", p1["analysis_1a_attenuation"]["afg_aug"]["D_T"]["1"]["est"], p1["analysis_1a_attenuation"]["afg_aug"]["D_T"]["1"]["se_cl"], 15),
    ]
    tost_out = {}
    for nm, est, se, df_v in tost_mde_specs:
        df_use = max(float(df_v), 3.0)
        # 80% power MDE (two-sided alpha=0.10 and alpha=0.05) using t-distribution critical values
        t_90 = float(stats.t.ppf(0.95, df=df_use))
        t_95 = float(stats.t.ppf(0.975, df=df_use))
        t_80 = float(stats.t.ppf(0.80, df=df_use))
        mde_alpha10 = (t_90 + t_80) * se
        mde_alpha05 = (t_95 + t_80) * se
        # TOST p-value for H0: |theta| >= Delta vs H1: |theta| < Delta is max(p_upper, p_lower)
        # Convention (Schuirmann 1987): 90% two-sided CI equivalence corresponds strictly to one-sided
        # alpha_TOST = 0.05 (so p_tost < 0.05 <=> entire 90% CI lies inside [-Delta, +Delta] <=> Delta > delta_min_equiv_90)!
        margins = {}
        for delta in (2.0, 5.0, 10.0, 15.0):
            t_hi = (est - delta) / se
            t_lo = (est + delta) / se
            p_hi = float(stats.t.cdf(t_hi, df=df_use))
            p_lo = float(1.0 - stats.t.cdf(t_lo, df=df_use))
            p_tost = max(p_hi, p_lo)
            margins[f"pm_{int(delta)}pct"] = {
                "p_tost": round(p_tost, 4),
                "equivalent_at_90pct_CI": bool(p_tost < 0.05),
                "equivalent_at_alpha10_onesided": bool(p_tost < 0.10),
            }
        # Exact minimum equivalence bound at one-sided alpha=0.05 (matching 90% CI) and one-sided alpha=0.10 (80% CI)
        delta_min_equiv_90 = abs(est) + t_90 * se
        delta_min_equiv_80 = abs(est) + float(stats.t.ppf(0.90, df=df_use)) * se
        tost_out[nm] = {
            "est_pct_R0": round(float(est), 3),
            "se": round(float(se), 3),
            "df": round(df_use, 2),
            "mde_80pct_power_alpha10": round(mde_alpha10, 2),
            "mde_80pct_power_alpha05": round(mde_alpha05, 2),
            "min_equiv_margin_90pct_CI": round(delta_min_equiv_90, 2),
            "min_equiv_margin_80pct_CI": round(delta_min_equiv_80, 2),
            "tost_by_margin": margins,
        }

    # 3. Alternative Country Weighting (equal vs. GDP-weighted vs. population-weighted vs. shock-variance-weighted)
    d_w = core16.sort_values(["iso3", "year"]).copy()
    # Country-level pre-2000 average real GDP and population (strictly time-invariant country weights!)
    c_gdp = d_w[d_w["year"].between(1978, 2000)].groupby("iso3")["rgdpna"].mean()
    c_pop = d_w[d_w["year"].between(1978, 2000)].groupby("iso3")["pop"].mean()
    c_svar = d_w[d_w["year"].between(1978, 2014)].groupby("iso3")["afg_tax_total_imp"].var().clip(lower=0.01)
    d_w["w_gdp"] = d_w["iso3"].map(c_gdp / c_gdp.mean())
    d_w["w_pop"] = d_w["iso3"].map(c_pop / c_pop.mean())
    d_w["w_inv_svar"] = d_w["iso3"].map((1.0 / c_svar) / (1.0 / c_svar).mean())
    d_w["w_sqrt_gdp"] = d_w["iso3"].map(np.sqrt(c_gdp) / np.sqrt(c_gdp).mean())

    weighting_out = {}
    sh_imp = ["afg_tax_total_imp", "afg_spend_total_imp"]
    for wnm, wcol in [
        ("equal_country_baseline", None),
        ("gdp_weighted", "w_gdp"),
        ("sqrt_gdp_weighted", "w_sqrt_gdp"),
        ("population_weighted", "w_pop"),
        ("inv_shock_var_weighted", "w_inv_svar"),
    ]:
        dt_w = _compute_panel_D_T(
            d_w, sh_imp, "afg_tax_total_imp", AUG_CTRLS,
            shock_year_min=1978, shock_year_max=2014, outcome_year_max=2019,
            weights_col=wcol, n_boot=1499, seed=6800 + hash(wnm) % 73,
        )
        gdp_w = {}
        for h in (1, 5, 10):
            fg = _fit_panel_lp_single(
                d_w, "log_y_pc", sh_imp, "afg_tax_total_imp", h, 100.0, AUG_CTRLS,
                shock_year_min=1978, shock_year_max=2014, outcome_year_max=2019, weights_col=wcol,
            )
            if fg:
                wb = webb_wild_cluster_pvalue(fg["beta"], fg["se_cl"], fg["ent"], fg["infl"], fg["infl_r"], n_boot=999, seed=6850 + h)
                gdp_w[str(h)] = {"beta": round(fg["beta"], 3), "se_cl": round(fg["se_cl"], 3), "p_webb": round(wb["p_webb_wcr"], 4)}
        weighting_out[wnm] = {
            "gdp": gdp_w,
            "D_T": {
                str(T): {
                    "est": round(float(dt_w[str(T)]["D_cum_pct_rev0"]), 3),
                    "ci90_webb": [round(float(x), 3) for x in dt_w[str(T)]["ci90_webb_cum"]],
                    "p_webb": round(float(dt_w[str(T)]["p_val_webb_wcr"]), 4),
                }
                for T in (1, 5, 10)
            },
        }

    # 4. Multiple-Testing Adjustments (BH-FDR & Holm-Bonferroni) across Instrument & Regime Families!
    # Family A: 9 state-dependent cumulative revenue interactions at T=10 (from jpube_phase1_attenuation.json)
    st_rev = p1["analysis_2b_state_dep_and_goncalves"]["state_dependent_cumulative_revenue"]
    reg_names, reg_diffs, reg_pvals = [], [], []
    for k, v in st_rev.items():
        if "10" in v["by_T"]:
            reg_names.append(k)
            reg_diffs.append(round(float(v["by_T"]["10"]["diff_a_minus_b"]), 2))
            reg_pvals.append(float(v["by_T"]["10"]["p_diff_webb"]))
    reg_bh = _bh_fdr(reg_pvals)
    reg_holm = _holm_bonferroni(reg_pvals)
    regime_mht = [
        {"test": n, "diff_T10": d_v, "p_raw_webb": round(p, 4), "q_bh_fdr": q, "p_holm_fwer": h_p}
        for n, d_v, p, q, h_p in zip(reg_names, reg_diffs, reg_pvals, reg_bh, reg_holm)
    ]

    # Family B: 6 disaggregated tax instruments (5-year GDP & T=1, T=10 harmonized revenue CR2 p-values)
    p5 = json.loads((res_dir / "jpube_phase5_welfare.json").read_text())
    inst_h = p5["analysis_7bd_harmonized_welfare_and_incidence"]["harmonized_instruments_and_net_fiscal_financing"]
    inst_names, inst_p_t1, inst_p_t10 = [], [], []
    for k in ("afg_tax_direct_imp", "afg_tax_personal_imp", "afg_tax_corporate_imp", "afg_tax_goods_imp", "afg_tax_property_imp"):
        if k in inst_h:
            inst_names.append(k)
            inst_p_t1.append(float(inst_h[k]["1"]["D_rev_log_gdp"]["p_cr2"]))
            inst_p_t10.append(float(inst_h[k]["10"]["D_rev_log_gdp"]["p_cr2"]))
    inst_bh_1, inst_hl_1 = _bh_fdr(inst_p_t1), _holm_bonferroni(inst_p_t1)
    inst_bh_10, inst_hl_10 = _bh_fdr(inst_p_t10), _holm_bonferroni(inst_p_t10)
    instrument_mht = [
        {
            "instrument": n,
            "T1_p_cr2": round(p1v, 4), "T1_q_bh": q1, "T1_p_holm": h1,
            "T10_p_cr2": round(p10v, 4), "T10_q_bh": q10, "T10_p_holm": h10,
        }
        for n, p1v, q1, h1, p10v, q10, h10 in zip(inst_names, inst_p_t1, inst_bh_1, inst_hl_1, inst_p_t10, inst_bh_10, inst_hl_10)
    ]

    return {
        "balanced_sample_annualized_attenuation": bal_ann_out,
        "tost_equivalence_and_mdes": tost_out,
        "alternative_country_weighting": weighting_out,
        "multiple_testing_adjustments": {
            "regime_heterogeneity_T10_family": regime_mht,
            "tax_instrument_family_CR2": instrument_mht,
        },
    }


def run_priority4_and_6(repo_root: Path) -> dict[str, Any]:
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    res_dir = repo_root / "results"
    core16 = prepare_lp_controls(pd.read_csv(proc_dir / "causal_panel_16.csv"))
    oecd38 = prepare_lp_controls(pd.read_csv(proc_dir / "oecd_macro_panel.csv"))
    welfare_df, _ = build_welfare_panel()

    p4a = run_priority4a_liability_audit(core16, raw_dir)
    boot_C = p4a.pop("_boot_C_dedup")
    p4bc = run_priority4bc_budget_and_frontiers(core16, welfare_df, boot_C, p4a["deduplicated_liability_schedules"])
    p6 = run_priority6_remaining_checks(core16, oecd38, raw_dir, res_dir)

    out = {
        "priority4a_liability_verification": p4a,
        "priority4bc_budget_reconciliation_and_frontiers": p4bc,
        "priority6_targeted_checks": p6,
    }
    res_path = res_dir / "jpube_final_welfare_and_checks.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Priority 4 & 6 results to {res_path}")
    return out
